"""S0-only reaching PPO: no Residual, obstacle set or zero-padded Actor input."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from rl_risk_sac.algorithms.networks import mlp
from rl_risk_sac.algorithms.ppo_core import PPOTrainingCore, _require_finite
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM, S0_PLANE_FEATURE_DIM, S0_STATE_DIM, S0_POLICY_CONTRACT, s0_observation_affine


class S0PPOAgent(PPOTrainingCore):
    """Independent, plane-aware reaching Actor and Critic, without joint velocity."""

    policy_contract = S0_POLICY_CONTRACT

    def __init__(self, obs_dim, action_dim, config):
        thesis = config["thesis"]
        if thesis["stage"] != "s0":
            raise ValueError("S0PPOAgent requires stage s0")
        if thesis["reward"]["reward_mode"] != "reference_ppo" or thesis["action_mode"] != "joint_delta":
            raise ValueError("S0 supports only reference_ppo rewards and joint_delta actions")
        if obs_dim != S0_OBSERVATION_DIM:
            raise ValueError(f"S0 requires its independent {S0_OBSERVATION_DIM}-D observation")
        self._configure_ppo(obs_dim, action_dim, config)
        hidden = [int(v) for v in config["ppo"]["hidden_dims"]]
        if len(hidden) != 2:
            raise ValueError("reference PPO requires exactly two hidden layers")
        self.plane_enabled = bool(thesis["reference_ppo"]["mounting_plane"]["enabled"])
        self.observation_scaling = {
            "joint_lower_limits_rad": list(thesis["joint_position_lower_limits_rad"]),
            "joint_upper_limits_rad": list(thesis["joint_position_upper_limits_rad"]),
            "position_error_scale_m": float(thesis["s0_observation_scaling"]["position_error_scale_m"]),
        }
        scale, offset = s0_observation_affine(self.observation_scaling)
        self.observation_scale = torch.as_tensor(scale, device=self.device)
        self.observation_offset = torch.as_tensor(offset, device=self.device)
        self.actor = mlp(S0_OBSERVATION_DIM, hidden, action_dim,
                         activation="tanh", orthogonal_init=True, output_gain=0.01).to(self.device)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), np.log(self.action_std_init), device=self.device))
        self.value = mlp(S0_OBSERVATION_DIM, hidden, 1,
                         activation="tanh", orthogonal_init=True).to(self.device)
        self._initialize_training()

    def _actor_modules(self):
        return {"actor": self.actor}

    def _value_modules(self):
        return {"value": self.value}

    def _actor_parameters(self):
        return list(self.actor.parameters()) + [self.actor_log_std]

    def _base_actor_input(self, obs):
        return obs * self.observation_scale + self.observation_offset

    def _actor_output(self, obs):
        return torch.tanh(self.actor(self._base_actor_input(obs))) * self.action_limit

    def _value_output(self, obs):
        return self.value(self._base_actor_input(obs))

    def _dist(self, obs):
        mean = self._actor_output(obs)
        return Normal(mean, self.actor_log_std.clamp(-5.0, 1.0).exp().expand_as(mean))

    def _log_prob(self, obs, action, std_scale=None):
        dist = self._dist(obs)
        if std_scale is not None:
            dist = Normal(dist.mean, dist.stddev * std_scale)
        return dist.log_prob(action).sum(-1)

    def _policy_entropy(self, obs, dist, std_scale):
        return Normal(dist.mean, dist.stddev * std_scale).entropy().sum(-1).mean()

    def _policy_diagnostics(self, obs):
        return {"residual_action_abs_mean": 0.0, "residual_action_abs_max": 0.0,
                "residual_enabled_fraction": 0.0}

    def prepare_observations(self, observations, environment=None, *, worker_indices=None):
        raw = np.asarray(observations, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[-1] != self.obs_dim or not np.isfinite(raw).all():
            raise ValueError("invalid S0 observation batch")
        return raw

    @torch.no_grad()
    def predict_base_actions(self, observations):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        return self._actor_output(obs).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act(self, observations, deterministic=False, episode_fraction=0.0):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        mean = self._actor_output(obs)
        action, logp, scale = self._sample_gaussian(mean, deterministic, episode_fraction)
        executed = action.cpu().numpy().astype(np.float32)
        return executed, logp.cpu().numpy(), self._value_output(obs).squeeze(-1).cpu().numpy(), {
            "raw_actions": executed.copy(),
            "std_scale": np.full((*executed.shape[:-1], 1), scale, dtype=np.float32),
            # Common trainer diagnostics, not an avoidance network.
            "residual_actions": np.zeros_like(executed),
        }

    @torch.no_grad()
    def act_for_deployment(self, observations, goal_position_errors, *, residual_cutoff_position_m=None,
                           base_handoff_latched=None):
        actions, logp, values, policy = self.act(observations, deterministic=True)
        policy.update(base_actions=actions.copy(), policy_actions=actions.copy(),
                      residual_authority=np.zeros(actions.shape[:-1], dtype=np.float32),
                      base_handoff_latched=np.zeros(actions.shape[:-1], dtype=bool))
        return actions, logp, values, policy

    def state_dict(self):
        return {
            "policy_contract": self.policy_contract, "stage": "s0", "reference_ppo": True,
            "obs_dim": self.obs_dim, "environment_obs_dim": self.environment_obs_dim,
            "actor_input_dim": S0_OBSERVATION_DIM,
            "state_dim": S0_STATE_DIM,
            "plane_feature_dim": S0_PLANE_FEATURE_DIM,
            "plane_enabled": self.plane_enabled,
            "observation_scaling": self.observation_scaling,
            "actor": self.actor.state_dict(), "value": self.value.state_dict(),
            **self._training_state(),
        }

    def _native_checkpoint(self, state):
        return (state.get("stage", "s0") == "s0"
                and state.get("policy_contract") == self.policy_contract
                and state.get("obs_dim") == self.obs_dim
                and state.get("actor_input_dim") == S0_OBSERVATION_DIM
                and state.get("state_dim") == S0_STATE_DIM
                and state.get("plane_feature_dim") == S0_PLANE_FEATURE_DIM
                and state.get("observation_scaling") == self.observation_scaling
                and state.get("plane_enabled") == self.plane_enabled)

    def _load_modules(self, state):
        self.actor.load_state_dict(state["actor"])
        self.value.load_state_dict(state["value"])

    def load_state_dict(self, state):
        _require_finite(state, "checkpoint")
        if not self._native_checkpoint(state):
            raise ValueError("incompatible S0 checkpoint: requires direct 29-D Actor/Critic input; train from scratch")
        self._load_modules(state)
        self._restore_training_state(state)
        self.validate_training_state()

    def load_for_evaluation(self, state):
        self.load_state_dict(state)
        return "full_state"

    def initialize_from_stage_checkpoint(self, state, *, action_std):
        _require_finite(state, "stage_checkpoint")
        if state.get("stage", "s0") != "s0":
            raise ValueError("S0 initialization requires an S0 checkpoint")
        if not np.isfinite(action_std) or action_std <= 0.0:
            raise ValueError("stage initialization action_std must be positive")
        if not self._native_checkpoint(state):
            raise ValueError("incompatible S0 checkpoint: old Base migration is unsupported; train from scratch")
        self._load_modules(state)
        with torch.no_grad():
            self.actor_log_std.fill_(float(np.log(action_std)))
        self.actor_lr_scale = 1.0
        self.low_kl_streak = 0
        self.action_std_init = self.actor_std_ema = float(action_std)
        self.validate_training_state()
