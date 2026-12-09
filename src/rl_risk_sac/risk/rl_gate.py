"""A reversible RL selector over two frozen S1 actions, not a risk classifier."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl_risk_sac.algorithms.networks import ObstacleSetEncoder, mlp
from rl_risk_sac.risk.static_gate import (
    STATE_DIM, RiskSettings, checkpoint_sha256, risk_contract, risk_features, candidate_features,
)

GATE_FORMAT = 'rl_risk_sac.static_rl_gate.v1'
GATE_STATE_DIM = STATE_DIM + 4  # previous alpha/valid, remaining time, final-pose hold progress
GATE_KEYS = ('state', 'obstacles', 'mask', 'base_action', 'residual_action')


def freeze_policy(policy):
    """Include Base, Residual, both encoders, value networks and log std."""
    for value in vars(policy).values():
        if isinstance(value, nn.Module):
            value.eval().requires_grad_(False)
        elif isinstance(value, nn.Parameter):
            value.requires_grad_(False)
    return policy


def load_frozen_context(checkpoint, scene_config, *, env_type=None, render_mode=None):
    from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
    from rl_risk_sac.envs.generalization_scenes import validate_scene_reference_actor
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
    from rl_risk_sac.utils.config import deep_update, load_config
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = deepcopy(payload['config'])
    if payload.get('stage', cfg['thesis']['stage']) != 's1':
        raise ValueError('RL gate v1 requires a frozen S1 Base+Residual checkpoint')
    deep_update(cfg, load_config(scene_config))
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis'].update(stage='s1', simple_reaching_mode=False, blocking_obstacle_mode=True,
                         terminate_on_collision=True)
    env = (env_type or ThesisHomotopyEnv)(cfg, render_mode=render_mode)
    try:
        policy = ThesisPPOAgent(env.observation_space.shape[0], 6, cfg)
        policy.load_state_dict(payload['agent'])
        freeze_policy(policy)
        validate_scene_reference_actor(policy, cfg)
        return env, policy
    except Exception:
        env.close()
        raise


def frozen_candidates(policy, observations, environment, *, worker_indices=None):
    """Use full deterministic Residual without any legacy latch or cutoff."""
    raw = np.asarray(observations, dtype=np.float32)
    prepared = policy.prepare_observations(raw, environment, worker_indices=worker_indices)
    full = policy.act(prepared, deterministic=True)[0]
    base = policy.predict_base_actions(raw)
    return base, full, prepared


def compose_gate_actions(base, full, modes):
    base, full, modes = np.asarray(base), np.asarray(full), np.asarray(modes)
    if (base.ndim != 2 or base.shape[-1] != 6 or full.shape != base.shape
            or modes.shape != base.shape[:-1] or not np.isin(modes, [0, 1]).all()
            or not np.isfinite(base).all() or not np.isfinite(full).all()):
        raise ValueError('gate requires finite six-joint candidates and binary modes')
    # Selecting the original arrays preserves both endpoints bit for bit.
    return np.where(modes[:, None] == 1, full, base).astype(np.float32)


def gate_features(env, observation, base_action, full_action, previous_mode=None, pose_hold=0, hold_steps=5,
                  *, swept_transfer=False):
    if getattr(env, 'target_dynamic_enabled', False) and env.contract.scene == 'hybrid':
        swept_transfer = True
    if previous_mode is not None and previous_mode not in (0, 1):
        raise ValueError('previous gate mode must be None, 0 or 1')
    if (not np.isfinite([pose_hold, hold_steps]).all() or pose_hold < 0 or hold_steps < 1
            or int(pose_hold) != pose_hold or int(hold_steps) != hold_steps):
        raise ValueError('gate pose hold must be nonnegative and hold_steps a positive integer')
    full = np.asarray(full_action, dtype=np.float32)
    if full.shape != (6,) or not np.isfinite(full).all():
        raise ValueError('full avoidance candidate must contain six finite increments')
    if swept_transfer:
        if (np.count_nonzero(env.obstacle_dynamic_mask) != 1
                or not env.dynamic_prediction_enabled or env.obstacle_feature_dim != 11):
            raise ValueError('swept transfer requires one predicted mover and the 11D observation contract')
        features = candidate_features(env, observation, base_action)
    else:
        features = risk_features(env, observation, base_action)
    residual_scale = env.config['thesis'].get('residual_joint_delta_limit_rad')
    if residual_scale is None or not np.isfinite(residual_scale) or residual_scale <= 0:
        raise ValueError('RL gate requires an explicit positive Residual action scale')
    remaining = max(0., (env.horizon - env.step_count) / env.horizon)
    state = np.r_[features['state'], float(previous_mode or 0),
                   float(previous_mode is not None), remaining,
                   min(1., pose_hold/hold_steps)].astype(np.float32)
    return dict(state=state, obstacles=features['obstacles'], mask=features['mask'],
                base_action=features['action'],
                residual_action=(full - np.asarray(base_action, dtype=np.float32)) / float(residual_scale))


def stack_gate_features(features):
    if not features:
        raise ValueError('gate feature batch is empty')
    result = {key: np.stack([f[key] for f in features]).astype(np.float32) for key in GATE_KEYS}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise FloatingPointError('nonfinite gate features')
    return result


@dataclass(frozen=True)
class GateRewardSettings:
    position_tolerance_m: float = .005
    orientation_tolerance_rad: float = .05
    final_hold_steps: int = 5
    position_scale_m: float = .10
    orientation_scale_rad: float = .50
    progress_weight: float = 2.
    success_bonus: float = 50.
    failure_penalty: float = 100.
    timeout_penalty: float = 20.
    step_penalty: float = .05
    pose_bonus: float = .20
    switch_penalty: float = .01
    stall_penalty: float = .05
    stall_joint_motion_rad: float = .0001

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'invalid gate reward setting {key}')
        for key in ('position_tolerance_m', 'orientation_tolerance_rad', 'position_scale_m',
                    'orientation_scale_rad', 'failure_penalty', 'success_bonus'):
            if getattr(self, key) <= 0:
                raise ValueError(f'gate reward {key} must be positive')
        if isinstance(self.final_hold_steps, bool) or int(self.final_hold_steps) != self.final_hold_steps or self.final_hold_steps < 1:
            raise ValueError('gate final_hold_steps must be a positive integer')


class GateEpisode:
    """Full-horizon final-pose task. A brief mid-episode arrival is not success."""
    def __init__(self, observation, info, horizon, settings: GateRewardSettings):
        if horizon < settings.final_hold_steps:
            raise ValueError('task horizon is shorter than final pose hold')
        self.settings, self.horizon = settings, int(horizon)
        self.previous_mode = None
        self.hold = self.steps = self.switches = self.avoidance_steps = 0
        self.return_ = 0.
        self.q = np.asarray(observation[:6]).copy()
        self.error = self._error(info)

    def _error(self, info):
        p, o = float(info['goal_error_norm']), float(info['orientation_error_norm'])
        if not np.isfinite([p, o]).all() or min(p, o) < 0:
            raise FloatingPointError('nonfinite/negative gate task pose error')
        return p / self.settings.position_scale_m + o / self.settings.orientation_scale_rad

    def advance(self, observation, info, mode, *, external_control=False):
        if mode not in (0, 1) or self.steps >= self.horizon:
            raise ValueError('invalid gate mode or already completed episode')
        s = self.settings
        failure = bool(info['collision'] or info['joint_limit'])
        error = self._error(info)
        pose = (not failure and float(info['goal_error_norm']) <= s.position_tolerance_m
                and float(info['orientation_error_norm']) <= s.orientation_tolerance_rad)
        self.hold = self.hold + 1 if pose else 0
        switched = not external_control and self.previous_mode is not None and mode != self.previous_mode
        stalled = (not pose and not failure
                   and np.max(np.abs(np.asarray(observation[:6]) - self.q)) < s.stall_joint_motion_rad)
        self.steps += 1
        timeout = self.steps >= self.horizon
        success = bool(timeout and not failure and self.hold >= s.final_hold_steps)
        fields = dict(progress=0. if failure else s.progress_weight * (self.error - error),
                      pose=s.pose_bonus * pose, time=-s.step_penalty,
                      switch=-s.switch_penalty * switched, stall=-s.stall_penalty * stalled,
                      terminal=(-s.failure_penalty if failure else s.success_bonus if success
                                else -s.timeout_penalty if timeout else 0.))
        reward = float(sum(fields.values()))
        if not np.isfinite(reward):
            raise FloatingPointError('nonfinite gate task reward')
        self.return_ += reward
        self.switches += int(switched)
        self.avoidance_steps += 0 if external_control else int(mode)
        # The frozen gate has never observed a third action label. Mark its
        # previous binary choice invalid after an external controller executes.
        self.previous_mode = None if external_control else int(mode)
        self.q = np.asarray(observation[:6]).copy()
        self.error = error
        return reward, bool(failure or timeout), dict(success=success, failure=failure,
            final_pose=bool(pose), final_hold=self.hold, reward_components=fields)


def gate_contract(env, policy_sha256, reward_settings):
    # Reuse compiled geometry/execution hashing, without a supervised forecast.
    contract = risk_contract(env, policy_sha256, RiskSettings(env.control_dt))
    for key in ('horizon_s', 'failure', 'state_dim'):
        contract.pop(key)
    contract.update(kind=GATE_FORMAT, state_dim=GATE_STATE_DIM,
        features='q_qdot_pose_controller_previous_mode_valid_remaining_time_pose_hold_base_residual_v1',
        actions=['pure_base', 'full_base_plus_residual'], task_horizon_steps=env.horizon,
        reward=asdict(reward_settings), task='real_contact_or_joint_limit_ends; final_pose_hold_at_full_horizon')
    if getattr(env, 'target_dynamic_enabled', False):
        prediction = deepcopy(env.config['thesis']['dynamic_prediction'])
        prediction['checkpoint_sha256'] = checkpoint_sha256(prediction['checkpoint'])
        contract['dynamic_observation'] = dict(prediction=prediction,
            times_s=env.dynamic_prediction_times.tolist(), motion='one_way_linear',
            objects=1, features='same_11D_swept_geometry',
            current_contact='checked_each_physics_substep')
    return contract


class GateBranch(nn.Module):
    def __init__(self, max_obstacles, feature_dim, hidden, output_dim):
        super().__init__()
        self.encoder = ObstacleSetEncoder(feature_dim, max_obstacles, 32, 32)
        self.head = mlp(GATE_STATE_DIM + 12 + 32, list(hidden), output_dim,
                        activation='tanh', orthogonal_init=True,
                        output_gain=.01 if output_dim == 2 else 1.)

    def forward(self, state, obstacles, mask, base_action, residual_action):
        return self.head(torch.cat([state, base_action, residual_action,
                                   self.encoder(obstacles, mask)], dim=-1))


class GateActorCritic(nn.Module):
    def __init__(self, max_obstacles=8, feature_dim=11, hidden=(128, 128)):
        super().__init__()
        self.model_config = dict(max_obstacles=max_obstacles, feature_dim=feature_dim, hidden=list(hidden))
        self.actor = GateBranch(max_obstacles, feature_dim, hidden, 2)
        self.critic = GateBranch(max_obstacles, feature_dim, hidden, 1)

    def distribution(self, features):
        logits = self.actor(**features)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('nonfinite RL gate logits')
        return torch.distributions.Categorical(logits=logits)

    def value(self, features):
        value = self.critic(**features).squeeze(-1)
        if not torch.isfinite(value).all():
            raise FloatingPointError('nonfinite RL gate value')
        return value


class RLStaticGate:
    """Deterministic deployment; probabilities are action preferences, not risks."""
    def __init__(self, checkpoint, expected_contract):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if payload.get('format') != GATE_FORMAT or payload.get('contract') != expected_contract:
            raise ValueError('RL gate policy/execution/task contract mismatch')
        self.model = GateActorCritic(**payload['model_config'])
        self.model.load_state_dict(payload['model'])
        self.model.eval().requires_grad_(False)
        # Frozen deployment has no consumer for optimizer/scene queue state.
        self.payload = {k: payload[k] for k in ('format', 'contract', 'model_config')}

    @torch.no_grad()
    def select(self, features):
        tensors = {k: torch.as_tensor(features[k], dtype=torch.float32) for k in GATE_KEYS}
        distribution = self.model.distribution(tensors)
        modes = distribution.logits.argmax(dim=-1).cpu().numpy()
        probabilities = distribution.probs[:, 1].cpu().numpy()
        return modes, probabilities


def load_gate_for_environment(gate_checkpoint, env, frozen_checkpoint):
    payload = torch.load(gate_checkpoint, map_location='cpu', weights_only=False)
    if payload.get('format') != GATE_FORMAT:
        raise ValueError('checkpoint is not an RL gate (supervised risk weights are incompatible)')
    settings = GateRewardSettings(**payload['contract']['reward'])
    contract = gate_contract(env, checkpoint_sha256(frozen_checkpoint), settings)
    return RLStaticGate(gate_checkpoint, contract), settings
