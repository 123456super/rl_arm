"""Candidate action, then frozen Base+Residual: finite-horizon static risk.

All oracle integration happens in a separate model/MjData/controller. A safe
label is conditional on this fixed backup and horizon, not a safety guarantee.
The gate is reversible; it never latches a permanent goal-distance handoff.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from rl_risk_sac.algorithms.networks import ObstacleSetEncoder, mlp
from rl_risk_sac.envs.thesis_scene_replay import (
    StaticSceneReplay, export_static_branch, import_static_branch,
)
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.tasks.reference_reaching import REFERENCE_BASE_OBSERVATION_DIM

FORMAT = 'rl_risk_sac.static_risk.v1'
STATE_DIM = 56  # q6, actual qdot6, pose-error6, controller arrays36, clock/flag2


@dataclass(frozen=True)
class RiskSettings:
    horizon_s: float = 4.0

    def steps(self, control_dt: float) -> int:
        ratio = self.horizon_s / control_dt
        if (not np.isfinite(ratio) or ratio < 1
                or not np.isclose(ratio, round(ratio), atol=1.e-9, rtol=0)):
            raise ValueError('risk horizon must be a positive multiple of control_dt')
        return int(round(ratio))


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def risk_contract(env, policy_sha256: str, settings: RiskSettings) -> dict:
    """Bind labels to the policy, input scales, geometry and execution rules."""
    t = env.config['thesis']
    keys = ('simulation_backend', 'physics_dt', 'control_dt', 'mujoco',
            'joint_motion_controller', 'joint_delta_limit_rad',
            'residual_joint_delta_limit_rad', 'joint_position_lower_limits_rad',
            'joint_position_upper_limits_rad', 'joint_limit_tolerance_rad',
            'reference_ppo', 'observation', 'ur5_envelopes')
    # The exact compiled geometry captures the URDF/envelope configuration too.
    world = sim._world(env.client_id)
    robot_geoms = world.geom_ids(env.robot_id)
    return json.loads(json.dumps(dict(
        policy_sha256=policy_sha256, horizon_s=settings.horizon_s,
        mujoco_version=mujoco.__version__,
        control_dt=env.control_dt, physics_dt=env.physics_dt,
        failure='current_or_future_obstacle_self_plane_contact_or_joint_limit',
        state_dim=STATE_DIM, robot=env.config['robot'],
        execution={k: t.get(k) for k in keys},
        robot_geom_types=world.model.geom_type[robot_geoms].tolist(),
        robot_geom_sizes=world.model.geom_size[robot_geoms].tolist(),
        robot_geom_positions=world.model.geom_pos[robot_geoms].tolist(),
        robot_geom_quaternions=world.model.geom_quat[robot_geoms].tolist(),
        mesh_vertices_sha256=hashlib.sha256(world.model.mesh_vert.tobytes()).hexdigest(),
        body_mass=world.model.body_mass.tolist(),
        body_inertia=world.model.body_inertia.tolist(),
        max_obstacles=env.max_obstacles, feature_dim=env.obstacle_feature_dim,
    ), sort_keys=True))


def require_static(env) -> None:
    if env.contract.scene != 'static' or np.any(env.obstacle_dynamic_mask):
        raise ValueError('risk gate v1 supports static scenes only')


def risk_features(env, observation: np.ndarray, action: np.ndarray) -> dict[str, np.ndarray]:
    require_static(env)
    return candidate_features(env, observation, action)


def candidate_features(env, observation: np.ndarray, action: np.ndarray) -> dict[str, np.ndarray]:
    """Observable candidate inputs; no static forecast or future labels.

    Static risk labels retain their guard in risk_features. A separately
    checked swept-volume transfer adapter may reuse these observable inputs.
    """
    raw = np.asarray(observation, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if raw.shape != env.observation_space.shape or not np.isfinite(raw).all():
        raise ValueError('risk features require the current raw environment observation')
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError('risk candidate must contain six finite joint increments')
    controller = env.motion_controller
    if not env.bounded_joint_motion_enabled or controller is None:
        raise ValueError('risk gate v1 requires the bounded joint controller')
    q, velocity = env.robot.joint_state_exact()
    lower, upper = env.effective_joint_position_limits()
    cs = controller._state_snapshot()
    scales = [controller.velocity_limits, controller.acceleration_limits,
              controller.velocity_limits, controller.velocity_limits,
              controller.velocity_limits, controller.velocity_limits]
    state = np.concatenate([
        2 * (q - lower) / (upper - lower) - 1,
        velocity / controller.velocity_limits,
        raw[22:25], raw[25:28] / np.pi,
        *[v / scale for v, scale in zip(cs[:6], scales, strict=True)],
        [cs[6] / controller.quintic_blend_duration_s, float(cs[7])],
    ]).astype(np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError('invalid static risk state')
    start = REFERENCE_BASE_OBSERVATION_DIM
    end = start + env.max_obstacles * env.obstacle_feature_dim
    return dict(state=state,
                obstacles=raw[start:end].reshape(env.max_obstacles, env.obstacle_feature_dim).copy(),
                mask=raw[end:end + env.max_obstacles].copy(),
                action=action / float(env.config['thesis']['joint_delta_limit_rad']))


class StaticRolloutOracle:
    def __init__(self, live_env, frozen_policy, settings: RiskSettings):
        from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
        self.live, self.policy, self.settings = live_env, frozen_policy, settings
        self.steps = settings.steps(live_env.control_dt)
        if not live_env.bounded_joint_motion_enabled or live_env.motion_controller is None:
            raise ValueError('risk oracle v1 requires the bounded joint controller')
        cfg = deepcopy(live_env.config)
        cfg['device'] = 'cpu'
        cfg['device_selection']['print_summary'] = False
        self.branch = ThesisHomotopyEnv(cfg)
        self._topology = None

    def close(self):
        self.branch.close()

    def _sync(self):
        require_static(self.live)
        source = sim._world(self.live.client_id)
        topology = (id(source.model), source.geom_revision)
        if self._topology != topology:
            import_static_branch(self.branch, export_static_branch(self.live))
            self._topology = topology
        target = sim._world(self.branch.client_id)
        mujoco.mj_copyData(target.data, target.model, source.data)
        for field in ('actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange'):
            getattr(target.model, field)[:] = getattr(source.model, field)
        target.dirty = source.dirty
        target.servo_configuration = None
        for field in StaticSceneReplay._FIELDS:
            setattr(self.branch, field, deepcopy(getattr(self.live, field)))
        for field in ('goal_position', 'goal_quaternion', 'goal_joint_positions'):
            setattr(self.branch, field, deepcopy(getattr(self.live, field)))
        for field in ('obstacle_positions', 'obstacle_velocities', 'obstacle_half_extents_all',
                      'obstacle_quaternions'):
            setattr(self.branch, field, getattr(self.live, field).copy())
        self.branch._sync_primary_obstacle()
        self.branch.motion_controller._restore_state(self.live.motion_controller._state_snapshot())
        self.branch.rng.bit_generator.state = deepcopy(self.live.rng.bit_generator.state)
        # A risk query must cover its full horizon even at the task's last step.
        self.branch.horizon = max(self.live.horizon, self.live.step_count + self.steps + 1)
        self.branch.contract = deepcopy(self.live.contract)
        self.branch.contract.terminate_on_success = False
        # Stop after the first obstacle/self contact, retaining every substep check.
        self.branch.terminate_on_collision = True

    def assess(self, observation, candidate) -> dict:
        candidate = np.asarray(candidate, dtype=np.float32)
        if candidate.shape != (6,) or not np.isfinite(candidate).all():
            raise ValueError('risk candidate must contain six finite joint increments')
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != self.live.observation_space.shape or not np.isfinite(observation).all():
            raise ValueError('risk oracle requires a finite current raw observation')
        self._sync()
        env = self.branch
        obs = np.asarray(observation, dtype=np.float32).copy()
        initial = env._collision_events()
        q, _ = env.robot.joint_state_exact()
        lo, hi = env.effective_joint_position_limits()
        already_unsafe = any(initial.values()) or bool(np.any(q < lo - env.joint_limit_tolerance)
                                                      or np.any(q > hi + env.joint_limit_tolerance))
        if already_unsafe:
            return dict(score=1.0, risky=True, first_failure_step=0, simulated_steps=0)
        for step in range(self.steps):
            if step == 0:
                action = candidate
            else:
                prepared = self.policy.prepare_observations(obs[None], env)
                action = self.policy.act(prepared, deterministic=True)[0][0]
            obs, _, _, _, _, info = env.step(action)
            if info['collision'] or info['joint_limit']:
                return dict(score=1.0, risky=True, first_failure_step=step + 1,
                            simulated_steps=step + 1)
        return dict(score=0.0, risky=False, first_failure_step=-1, simulated_steps=self.steps)


class StaticRiskNetwork(nn.Module):
    def __init__(self, max_obstacles=8, feature_dim=11, hidden=(128, 128)):
        super().__init__()
        self.model_config = dict(max_obstacles=max_obstacles, feature_dim=feature_dim,
                                 hidden=list(hidden))
        self.encoder = ObstacleSetEncoder(feature_dim, max_obstacles, 32, 32)
        self.head = mlp(STATE_DIM + 6 + 32, list(hidden), 1, activation='tanh')

    def forward(self, state, obstacles, mask, action):
        encoded = self.encoder(obstacles, mask)
        return self.head(torch.cat([state, action, encoded], dim=-1)).squeeze(-1)


class StaticRiskGate:
    def __init__(self, env, checkpoint, settings: RiskSettings, mode='oracle', risk_checkpoint=None):
        from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
        if mode not in {'oracle', 'learned'}:
            raise ValueError('risk mode must be oracle or learned')
        settings.steps(env.control_dt)
        self.env, self.mode = env, mode
        self.contract = risk_contract(env, checkpoint_sha256(checkpoint), settings)
        self.oracle = None
        self.network = None
        if mode == 'oracle':
            payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
            cfg = deepcopy(env.config)
            cfg['device'] = 'cpu'
            policy = ThesisPPOAgent(env.observation_space.shape[0], 6, cfg)
            policy.load_state_dict(payload['agent'])
            for modules in (policy._actor_modules(), policy._value_modules()):
                for module in modules.values():
                    module.eval()
                    module.requires_grad_(False)
            self.oracle = StaticRolloutOracle(env, policy, settings)
            self.threshold = .5
        else:
            payload = torch.load(risk_checkpoint, map_location='cpu', weights_only=False)
            if payload.get('format') != FORMAT or payload['contract'] != self.contract:
                raise ValueError('risk checkpoint policy/execution/horizon contract mismatch')
            self.threshold = float(payload['threshold'])
            if not np.isfinite(self.threshold) or not 0 < self.threshold < 1:
                raise ValueError('risk checkpoint threshold must be in (0, 1)')
            self.network = StaticRiskNetwork(**payload['model_config'])
            self.network.load_state_dict(payload['model'])
            self.network.eval().requires_grad_(False)

    def assess(self, observation, candidate):
        require_static(self.env)
        if self.oracle is not None:
            return self.oracle.assess(observation, candidate)
        features = risk_features(self.env, observation, candidate)
        with torch.no_grad():
            score = float(self.network(**{
                k: torch.from_numpy(v[None]) for k, v in features.items()
            }).sigmoid().item())
        if not np.isfinite(score):
            raise FloatingPointError('nonfinite learned risk score')
        return dict(score=score, risky=score >= self.threshold,
                    first_failure_step=-1, simulated_steps=0)

    def close(self):
        if self.oracle is not None:
            self.oracle.close()
