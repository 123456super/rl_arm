from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from rl_risk_sac.algorithms.networks import ObstacleSetEncoder, mlp
from rl_risk_sac.tasks.reference_reaching import (
    BASE_CLEARANCE_DELTA_FEATURE_DIM,
    REFERENCE_BASE_OBSERVATION_DIM,
    REFERENCE_LEGACY_BASE_OBSERVATION_DIM,
    RESIDUAL_BASE_OBSERVATION_DIM,
    RESIDUAL_HANDOFF_GOAL_BASE_M,
    compose_base_residual_action,
    obstacle_feature_dim,
    reference_ppo_observation_dim,
)

from rl_risk_sac.algorithms.ppo_core import PPOTrainingCore, _require_finite
from rl_risk_sac.algorithms.reaching_network import load_reaching_actor
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM, S0_PLANE_FEATURE_DIM, S0_POLICY_CONTRACT, s0_state_from_reference, s0_observation_affine

def _quaternion_from_euler(euler_rad: list[float]) -> np.ndarray:
    """Extrinsic XYZ roll-pitch-yaw to ``[x, y, z, w]``."""
    roll, pitch, yaw = (float(value) for value in euler_rad)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.asarray(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float32,
    )


class AvoidancePPOAgent(PPOTrainingCore):
    """S1/S2 only: frozen reaching Actor plus trainable avoidance Residual."""

    def __init__(self, obs_dim: int, action_dim: int, config: dict[str, Any]) -> None:
        thesis = config["thesis"]
        reward_mode = str(thesis["reward"]["reward_mode"])
        if reward_mode != "reference_ppo":
            raise ValueError("ThesisPPOAgent supports only reference_ppo")
        action_mode = str(thesis["action_mode"])
        if action_mode != "joint_delta":
            raise ValueError("ThesisPPOAgent requires action_mode=joint_delta")
        observation_config = thesis["observation"]
        obstacle_config = observation_config["obstacle_set"]
        self.max_obstacles = int(obstacle_config["max_obstacles"])
        self.obstacle_feature_mode = str(
            obstacle_config.get("feature_mode", "clearance_direction")
        )
        self.obstacle_feature_dim = obstacle_feature_dim(
            self.obstacle_feature_mode
        )
        expected_obs_dim = reference_ppo_observation_dim(
            self.max_obstacles, self.obstacle_feature_dim
        )
        if obs_dim != expected_obs_dim:
            raise ValueError(
                f"reference PPO requires the {expected_obs_dim}-D masked "
                "obstacle-set observation"
            )
        self.reference_ppo = True
        self.reference_training_contract = True
        self.stage = str(thesis["stage"]).lower()
        if self.stage not in {"s1", "s2"}:
            raise ValueError("AvoidancePPOAgent requires stage s1 or s2")
        self.freeze_base_actor = True
        self.mounting_plane_in_safety_set = bool(
            thesis["reference_ppo"]["mounting_plane"]["enabled"]
        )
        ppo = config["ppo"]
        self.base_clearance_prediction_enabled = (
            self.freeze_base_actor
            and bool(observation_config.get("base_clearance_prediction", False))
        )
        self.base_clearance_prediction_dim = (
            BASE_CLEARANCE_DELTA_FEATURE_DIM
            if self.base_clearance_prediction_enabled else 0
        )
        contract_suffix = (
            "delta8_nopose_noqdot_noscalar_v24"
            if self.base_clearance_prediction_enabled
            else "nodelta_nopose_noqdot_noscalar_v23"
        )
        self.policy_contract = f"ppo_envelope8_{self.obstacle_feature_mode}_{contract_suffix}"
        self.environment_obs_dim = obs_dim
        self.obs_dim = obs_dim + self.base_clearance_prediction_dim
        self.action_dim = action_dim
        self._configure_ppo(obs_dim + self.base_clearance_prediction_dim, action_dim, config)
        self.environment_obs_dim = obs_dim
        hidden = [int(v) for v in ppo["hidden_dims"]]
        obstacle_embedding_dim = int(obstacle_config["embedding_dim"])
        self.obstacle_encoding_dim = int(obstacle_config["output_dim"])
        fixed_goal = thesis["fixed_orientation_goal"]
        if not bool(fixed_goal["enabled"]):
            raise ValueError("compact Residual requires a fixed goal orientation")
        self.fixed_goal_quaternion = torch.as_tensor(
            _quaternion_from_euler(fixed_goal["euler_rad"]),
            dtype=torch.float32,
            device=self.device,
        )
        configured_residual_limit = thesis.get("residual_joint_delta_limit_rad")
        if configured_residual_limit is not None and (
            isinstance(configured_residual_limit, bool)
            or not np.isfinite(float(configured_residual_limit))
            or float(configured_residual_limit) <= 0.0
        ):
            raise ValueError("residual_joint_delta_limit_rad must be null or positive")
        self.residual_action_limit = (
            float(configured_residual_limit)
            if self.freeze_base_actor and configured_residual_limit is not None
            else None
        )
        if len(hidden) != 2:
            raise ValueError("reference PPO requires exactly two hidden layers")
        self.actor_obstacle_encoder = ObstacleSetEncoder(
            self.obstacle_feature_dim,
            self.max_obstacles,
            obstacle_embedding_dim,
            self.obstacle_encoding_dim,
        ).to(self.device)
        self.value_obstacle_encoder = ObstacleSetEncoder(
            self.obstacle_feature_dim,
            self.max_obstacles,
            obstacle_embedding_dim,
            self.obstacle_encoding_dim,
        ).to(self.device)
        network_input_dim = REFERENCE_BASE_OBSERVATION_DIM + self.obstacle_encoding_dim
        self.actor = mlp(REFERENCE_BASE_OBSERVATION_DIM, hidden, action_dim, activation="tanh", orthogonal_init=True, output_gain=0.01).to(self.device)
        self.base_direct_plane_input = False
        self.base_plane_enabled = None
        self.base_observation_scaling = None
        self.base_observation_scale = self.base_observation_offset = None
        # A zero-mean incremental policy initially asks the controller to hold
        # the current pose; exploration supplies the first joint changes.
        with torch.no_grad():
            self.actor[-1].bias.zero_()
        # S1/S2 never rewrite the already learned reaching controller.  The
        # Residual starts at zero and has full authority whenever at least one
        # external obstacle is present.  The fixed plane alone does not turn
        # Residual on, preserving the obstacle-free Base contract.
        for parameter in self.actor.parameters():
            parameter.requires_grad_(not self.freeze_base_actor)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), np.log(self.action_std_init), device=self.device))
        self.value = mlp(
            network_input_dim + self.base_clearance_prediction_dim,
            hidden, 1, activation="tanh", orthogonal_init=True,
        ).to(self.device)
        # The avoidance policy must know which motion the frozen reaching
        # controller is asking it to correct.  Supplying the normalized Base
        # action removes that partial observability while keeping the Base
        # policy frozen. The plane is a regular row in the shared set encoder.
        # Optional eight-envelope Base predictions are computed once at the
        # actual controller state, then cached in the rollout observation.
        residual_input_dim = (
            RESIDUAL_BASE_OBSERVATION_DIM
            + self.obstacle_encoding_dim
            + action_dim
            + self.base_clearance_prediction_dim
        )
        self.residual_actor = mlp(
            residual_input_dim, hidden, action_dim, activation="tanh",
            orthogonal_init=True, output_gain=0.001,
        ).to(self.device)
        with torch.no_grad():
            self.residual_actor[-1].bias.zero_()
        self._initialize_training()


    def _actor_parameters(self) -> list[nn.Parameter]:
        return (list(self.residual_actor.parameters())
                + list(self.actor_obstacle_encoder.parameters())
                + [self.actor_log_std])


    def _encode_observation(
        self, obs: torch.Tensor, encoder: ObstacleSetEncoder
    ) -> torch.Tensor:
        feature_start = REFERENCE_BASE_OBSERVATION_DIM
        feature_end = feature_start + self.max_obstacles * self.obstacle_feature_dim
        features = obs[..., feature_start:feature_end].reshape(
            *obs.shape[:-1], self.max_obstacles, self.obstacle_feature_dim
        )
        mask = obs[..., feature_end:feature_end + self.max_obstacles]
        obstacle_encoding = encoder(features, mask)
        return torch.cat(
            [obs[..., :REFERENCE_BASE_OBSERVATION_DIM], obstacle_encoding,
             self._prediction_features(obs)], dim=-1
        )


    def _prediction_features(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"policy requires {self.obs_dim}-D prepared observations; "
                "use prepare_observations with the live environment/controller"
            )
        return obs[..., self.environment_obs_dim:]


    def prepare_observations(
        self,
        observations: np.ndarray,
        environment,
        *,
        worker_indices=None,
    ) -> np.ndarray:
        """Append controller-aware Base predictions without advancing physics.

        The raw environment observation and the queried controller must refer
        to the same state. Store the returned array in the rollout: PPO must
        not reconstruct these features after stepping or resetting a worker.
        Old prediction-free checkpoints and S0 require no geometry queries.
        """
        raw = np.asarray(observations, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[-1] != self.environment_obs_dim:
            raise ValueError("prepare_observations requires a batch of raw observations")
        if not np.isfinite(raw).all():
            raise ValueError("non-finite environment observations")
        if not self.base_clearance_prediction_enabled:
            return raw
        workers = tuple(range(len(raw))) if worker_indices is None else tuple(worker_indices)
        if len(workers) != len(raw) or len(set(workers)) != len(workers):
            raise ValueError("worker_indices must match observation rows uniquely")
        base_actions = self.predict_base_actions(raw)
        changes = np.zeros((len(raw), BASE_CLEARANCE_DELTA_FEATURE_DIM), dtype=np.float32)
        # Plane-only S0-style scenes bypass Residual; don't introduce a new
        # controller query into their execution path.
        mask_start = REFERENCE_BASE_OBSERVATION_DIM + self.max_obstacles * self.obstacle_feature_dim
        active = np.flatnonzero(
            (raw[:, mask_start:mask_start + self.max_obstacles] > 0).sum(axis=-1)
            > int(self.mounting_plane_in_safety_set)
        )
        if len(active):
            if hasattr(environment, "base_clearance_changes_many"):
                predicted = environment.base_clearance_changes_many({
                    workers[row]: base_actions[row] for row in active
                })
                for row in active:
                    prediction = np.asarray(predicted[workers[row]], dtype=np.float32)
                    if prediction.shape != (BASE_CLEARANCE_DELTA_FEATURE_DIM,):
                        raise RuntimeError("Base prediction must contain exactly eight values")
                    changes[row] = prediction
            else:
                if len(raw) != 1:
                    raise ValueError("single environment requires one observation row")
                prediction = np.asarray(
                    environment.base_clearance_changes(base_actions[0]), dtype=np.float32,
                )
                if prediction.shape != (BASE_CLEARANCE_DELTA_FEATURE_DIM,):
                    raise RuntimeError("Base prediction must contain exactly eight values")
                changes[0] = prediction
        if not np.isfinite(changes).all():
            raise RuntimeError("non-finite Base clearance predictions")
        return np.concatenate([raw, changes], axis=-1)


    @staticmethod
    def _residual_base_observation(obs: torch.Tensor) -> torch.Tensor:
        """Keep joint positions and pose-error vectors as Residual robot state.

        Base and Critic retain all original robot-state fields (Critic may
        additionally receive Base predictions). Only the avoidance Actor excludes absolute TCP/goal poses
        and qdot. Redundant scalar error columns are excluded as well.
        """
        compact = torch.cat(
            [
                # Joint positions only; omit absolute TCP/goal poses at 6:20.
                obs[..., :6],
                # Pose-error vectors only; omit scalar errors at 20:22.
                obs[..., 22:REFERENCE_LEGACY_BASE_OBSERVATION_DIM],
            ],
            dim=-1,
        )
        if compact.shape[-1] != RESIDUAL_BASE_OBSERVATION_DIM:
            raise RuntimeError("invalid compact Residual base observation")
        return compact


    def _encode_residual_observation(
        self, obs: torch.Tensor, encoder: ObstacleSetEncoder
    ) -> torch.Tensor:
        feature_start = REFERENCE_BASE_OBSERVATION_DIM
        feature_end = feature_start + self.max_obstacles * self.obstacle_feature_dim
        features = obs[..., feature_start:feature_end].reshape(
            *obs.shape[:-1], self.max_obstacles, self.obstacle_feature_dim
        )
        mask = obs[..., feature_end:feature_end + self.max_obstacles]
        obstacle_encoding = encoder(features, mask)
        return torch.cat(
            [self._residual_base_observation(obs), obstacle_encoding], dim=-1
        )


    def _base_actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.base_direct_plane_input:
            return obs[..., :REFERENCE_BASE_OBSERVATION_DIM]
        # The environment appends the mounting plane after external obstacles.
        # Feed only that row to the frozen S0 Base, never the obstacle set.
        start = REFERENCE_BASE_OBSERVATION_DIM
        end = start + self.max_obstacles * self.obstacle_feature_dim
        rows = obs[..., start:end].reshape(
            *obs.shape[:-1], self.max_obstacles, self.obstacle_feature_dim
        )
        mask = obs[..., end:end + self.max_obstacles]
        index = ((mask > 0).sum(-1) - 1).clamp(min=0)
        plane = rows.gather(-2, index[..., None, None].expand(
            *index.shape, 1, self.obstacle_feature_dim
        )).squeeze(-2)[..., 1:1 + S0_PLANE_FEATURE_DIM]
        if not self.base_plane_enabled:
            plane = torch.zeros_like(plane)
        raw = torch.cat([s0_state_from_reference(obs), plane], dim=-1)
        return raw * self.base_observation_scale + self.base_observation_offset

    def _residual_enabled(self, obs: torch.Tensor) -> torch.Tensor:
        """Enable Residual only for external obstacles, not the fixed plane."""
        mask_start = (
            REFERENCE_BASE_OBSERVATION_DIM
            + self.max_obstacles * self.obstacle_feature_dim
        )
        mask = obs[..., mask_start:mask_start + self.max_obstacles]
        active_count = (mask > 0.0).sum(dim=-1, keepdim=True)
        fixed_plane_count = int(self.mounting_plane_in_safety_set)
        return (active_count > fixed_plane_count).to(obs.dtype)


    def _latent_policy_components(
        self,
        obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_mean = torch.tanh(self.actor(self._base_actor_input(obs))) * self.action_limit
        normalized_base_action = (base_mean / self.action_limit).detach()
        residual_input = torch.cat(
            [
                self._encode_residual_observation(
                    obs, self.actor_obstacle_encoder
                ),
                normalized_base_action,
                self._prediction_features(obs),
            ],
            dim=-1,
        )
        residual_raw = self.residual_actor(
            residual_input
        )
        residual = residual_raw * self._residual_enabled(obs)
        mean = base_mean + residual
        return mean, base_mean, residual


    def _squash_residual(self, residual: torch.Tensor) -> torch.Tensor:
        if self.residual_action_limit is None:
            return residual
        limit = self.residual_action_limit
        return limit * torch.tanh(residual / limit)


    def _policy_components(
        self, obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, base, residual = self._latent_policy_components(obs)
        if self.residual_action_limit is None:
            return mean, base, residual
        residual = self._squash_residual(residual)
        return base + residual, base, residual


    def _actor_output(self, obs: torch.Tensor) -> torch.Tensor:
        """Compatibility helper returning the directly added policy mean."""
        return self._policy_components(obs)[0]


    def _value_output(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value(self._encode_observation(obs, self.value_obstacle_encoder))


    def _dist(
        self,
        obs: torch.Tensor,
    ) -> Normal:
        return self._distribution_and_base(obs)[0]


    def _distribution_and_base(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """Keep the frozen Base output for the bounded-action Jacobian too."""
        mean, base, _ = self._latent_policy_components(obs)
        log_std = self.actor_log_std.clamp(-5.0, 1.0).expand_as(mean)
        return Normal(mean, log_std.exp()), base


    def _log_prob(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        std_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dist, base = self._distribution_and_base(obs)
        if std_scale is not None:
            dist = Normal(dist.mean, dist.stddev * std_scale)
        log_prob = dist.log_prob(action).sum(-1)
        if self.residual_action_limit is not None:
            # Rollouts store the pre-squash total action, never an inverse tanh
            # of a rounded/saturated executed action. Base is frozen, so this
            # state-dependent bijection is identical for old/new PPO ratios.
            log_prob = log_prob - self._residual_log_jacobian(action, base)
        return log_prob


    def _residual_log_jacobian(
        self, latent_action: torch.Tensor, base: torch.Tensor,
    ) -> torch.Tensor:
        if self.residual_action_limit is None:
            return torch.zeros_like(latent_action[..., 0])
        z = (latent_action - base) / self.residual_action_limit
        # d[L*tanh((u-base)/L)]/du = sech(z)^2. This stable expression
        # stays finite even when float32 tanh rounds to exactly +/-1.
        return (2.0 * (float(np.log(2.0)) - z - nn.functional.softplus(-2.0 * z))).sum(-1)


    def _policy_entropy(
        self, obs: torch.Tensor, dist: Normal, std_scale: torch.Tensor,
    ) -> torch.Tensor:
        sampling_dist = Normal(dist.mean, dist.stddev * std_scale)
        entropy = sampling_dist.entropy().sum(-1)
        if self.residual_action_limit is not None:
            base = torch.tanh(self.actor(self._base_actor_input(obs))) * self.action_limit
            # H[f(U)] = H[U] + E log|df/dU|. Retain reparameterized
            # gradients; a Gaussian-only entropy would ignore the action bound.
            entropy = entropy + self._residual_log_jacobian(sampling_dist.rsample(), base)
        return entropy.mean()


    @torch.no_grad()
    def predict_base_actions(self, observations: np.ndarray) -> np.ndarray:
        """Return frozen Base means for scene validation and diagnostics."""
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        base = torch.tanh(self.actor(self._base_actor_input(obs))) * self.action_limit
        return base.cpu().numpy().astype(np.float32)


    @torch.no_grad()
    def act(
        self,
        observations: np.ndarray,
        deterministic: bool = False,
        episode_fraction: float = 0.0,
    ):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        mean, base_mean, residual_mean = self._latent_policy_components(obs)
        action, log_prob, std_scale = self._sample_gaussian(mean, deterministic, episode_fraction)
        raw_action = action.cpu().numpy().astype(np.float32)
        if self.residual_action_limit is not None:
            log_prob = log_prob - self._residual_log_jacobian(action, base_mean)
            action = base_mean + self._squash_residual(action - base_mean)
            residual_mean = self._squash_residual(residual_mean)
        executed_action = action.cpu().numpy().astype(np.float32)
        value = self._value_output(obs).squeeze(-1)
        return executed_action, log_prob.cpu().numpy(), value.cpu().numpy(), {
            # PPO likelihoods refer to these latent samples in bounded mode;
            # only the returned executed_action is sent to the environment.
            "raw_actions": raw_action,
            "std_scale": np.full((*raw_action.shape[:-1], 1), std_scale, dtype=np.float32),
            "residual_actions": residual_mean.cpu().numpy().astype(np.float32),
        }


    @torch.no_grad()
    def act_for_deployment(
        self,
        observations: np.ndarray,
        goal_position_errors: np.ndarray,
        *,
        residual_cutoff_position_m: float | None = RESIDUAL_HANDOFF_GOAL_BASE_M,
        base_handoff_latched: np.ndarray | None = None,
    ):
        """Return deterministic actions using the final Base handoff contract.

        Robot-facing inference, deterministic evaluation, and visualization
        must use this method instead of directly adding Base and Residual.
        ``None`` disables handoff only for an explicit full-Residual ablation.
        """
        policy_actions, log_prob, values, policy = self.act(
            observations,
            deterministic=True,
        )
        residual_actions = policy["residual_actions"]
        base_actions = policy_actions - residual_actions
        executed_actions, residual_authority = compose_base_residual_action(
            base_actions,
            residual_actions,
            goal_position_errors,
            residual_cutoff_position_m=residual_cutoff_position_m,
            base_handoff_latched=base_handoff_latched,
        )
        policy = dict(policy)
        policy.update({
            "base_actions": base_actions,
            "policy_actions": policy_actions,
            "residual_authority": residual_authority,
            "base_handoff_latched": residual_authority == 0.0,
        })
        return executed_actions, log_prob, values, policy


    def state_dict(self) -> dict[str, Any]:
        return {
            "policy_contract": self.policy_contract,
            "stage": self.stage,
            "obs_dim": self.obs_dim,
            "environment_obs_dim": self.environment_obs_dim,
            "base_clearance_prediction_dim": self.base_clearance_prediction_dim,
            "reference_ppo": self.reference_ppo,
            "max_obstacles": self.max_obstacles,
            "obstacle_feature_mode": self.obstacle_feature_mode,
            "obstacle_feature_dim": self.obstacle_feature_dim,
            "obstacle_encoding_dim": self.obstacle_encoding_dim,
            "residual_input_dim": self.residual_actor[0].in_features,
            "residual_joint_delta_limit_rad": self.residual_action_limit,
            "action_distribution": (
                "squashed_residual_gaussian" if self.residual_action_limit is not None
                else "gaussian"
            ),
            "actor": self.actor.state_dict(),
            "base_input_contract": S0_POLICY_CONTRACT if self.base_direct_plane_input else "legacy_state34",
            "base_plane_enabled": self.base_plane_enabled,
            "base_observation_scaling": self.base_observation_scaling,
            "base_checkpoint_provenance": getattr(self, 'base_checkpoint_provenance', None),
            "residual_actor": self.residual_actor.state_dict(),
            "actor_obstacle_encoder": self.actor_obstacle_encoder.state_dict(),
            "actor_log_std": self.actor_log_std.detach().cpu(),
            "value": self.value.state_dict(),
            "value_obstacle_encoder": self.value_obstacle_encoder.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "actor_lr_scale": self.actor_lr_scale,
            "low_kl_streak": self.low_kl_streak,
            "actor_std_ema": self.actor_std_ema,
            "action_std_lr_reference": self.action_std_init,
        }


    def _load_s0_actor(self, state: dict[str, Any]) -> None:
        """Reuse the frozen reaching network with direct plane-clearance inputs."""
        if state.get("stage", "s0") != "s0":
            raise ValueError("Base initialization requires an S0 checkpoint")
        if state.get("policy_contract") != S0_POLICY_CONTRACT:
            raise ValueError("Base initialization requires the new direct 29-D S0 input contract")
        _require_finite(state, "s0_actor_checkpoint")
        self._load_base_modules(state)

    def _load_base_modules(self, state):
        is_s0 = state.get("stage", "s0") == "s0"
        contract = state.get("policy_contract") if is_s0 else state.get("base_input_contract", "legacy_state34")
        if state.get("actor_plane_encoder") is not None or state.get("base_plane_encoder") is not None:
            raise ValueError("encoded-plane Base checkpoints are incompatible with direct plane inputs")
        if contract not in {S0_POLICY_CONTRACT, "legacy_state34"}:
            raise ValueError("unsupported frozen Base input contract")
        hidden = [self.actor[0].out_features, self.actor[2].out_features]
        direct_plane_input = contract == S0_POLICY_CONTRACT
        if direct_plane_input:
            enabled = state.get("plane_enabled") if is_s0 else state.get("base_plane_enabled")
            if enabled != self.mounting_plane_in_safety_set:
                raise ValueError("frozen Base mounting-plane setting differs from environment")
            scaling = state.get("observation_scaling") if is_s0 else state.get("base_observation_scaling")
            if scaling is None:
                raise ValueError("frozen Base checkpoint is missing observation scaling")
            scale, offset = s0_observation_affine(scaling)
            width = S0_OBSERVATION_DIM
            if self.actor[0].in_features != width:
                self.actor = mlp(width, hidden, self.action_dim, activation="tanh").to(self.device)
            self.actor.load_state_dict(state["actor"])
        else:
            enabled = None
            scaling = None
            if self.actor[0].in_features != REFERENCE_BASE_OBSERVATION_DIM:
                self.actor = mlp(REFERENCE_BASE_OBSERVATION_DIM, hidden, self.action_dim, activation="tanh").to(self.device)
            load_reaching_actor(self.actor, state["actor"])
        self.base_direct_plane_input = direct_plane_input
        self.base_plane_enabled = enabled
        self.base_observation_scaling = scaling
        self.base_observation_scale = torch.as_tensor(scale, device=self.device) if direct_plane_input else None
        self.base_observation_offset = torch.as_tensor(offset, device=self.device) if direct_plane_input else None
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)


    def _matches_envelope_contract(self, state: dict[str, Any]) -> bool:
        return (
            state.get("policy_contract") == self.policy_contract
            and state.get("obs_dim") == self.obs_dim
            and state.get("reference_ppo") == self.reference_ppo
            and state.get("max_obstacles") == self.max_obstacles
            and state.get("obstacle_feature_dim") == self.obstacle_feature_dim
            and state.get("obstacle_encoding_dim") == self.obstacle_encoding_dim
        )


    def _load_current_modules(self, state: dict[str, Any]) -> None:
        for key in (
            "actor", "residual_actor", "actor_obstacle_encoder",
            "value", "value_obstacle_encoder",
        ):
            if key == "actor":
                self._load_base_modules(state)
            else:
                getattr(self, key).load_state_dict(state[key])


    def _check_residual_action_contract(self, state: dict[str, Any]) -> None:
        saved_limit = state.get("residual_joint_delta_limit_rad")
        if saved_limit is not None and (
            self.residual_action_limit is None
            or not np.isclose(float(saved_limit), self.residual_action_limit, rtol=0, atol=1e-12)
        ):
            raise ValueError("checkpoint Residual action bound differs from configuration")
        if saved_limit is None and self.residual_action_limit is not None:
            warnings.warn(
                "Initializing bounded Residual actions from an unbounded checkpoint: "
                "network weights are retained, but executed actions now use the "
                "configured tanh bound; collect a fresh rollout before updating PPO.",
                UserWarning, stacklevel=2,
            )


    def initialize_from_stage_checkpoint(
        self, state: dict[str, Any], *, action_std: float
    ) -> None:
        """Transfer a current-stage model, or initialize fresh avoidance from S0."""
        if not np.isfinite(action_std) or action_std <= 0.0:
            raise ValueError("stage initialization action_std must be positive")
        _require_finite(state, "stage_checkpoint")
        if state.get("stage", "s0") == "s0":
            # S0 never supplies avoidance modules, even if a historical shared
            # checkpoint happened to carry the same obstacle contract string.
            self._load_s0_actor(state)
        elif self._matches_envelope_contract(state):
            self._check_residual_action_contract(state)
            self._load_current_modules(state)
        else:
            raise ValueError(
                "old obstacle geometry or Residual-input checkpoints cannot initialize "
                "this Residual; initialize a fresh avoidance stage from the frozen S0 Base"
            )
        with torch.no_grad():
            self.actor_log_std.fill_(float(np.log(action_std)))
        self.actor_lr_scale = 1.0
        self.low_kl_streak = 0
        self.action_std_init = float(action_std)
        self.actor_std_ema = float(action_std)
        self.validate_training_state()


    def replace_base_actor_from_s0_checkpoint(self, state: dict[str, Any]) -> None:
        """Replace the frozen reaching Actor without importing obsolete geometry."""
        if not self.freeze_base_actor or self.stage == "s0":
            raise ValueError("base Actor replacement requires an S1/S2 agent")
        self._load_s0_actor(state)
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
        self.validate_training_state()


    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not self._matches_envelope_contract(state)
            or state.get("stage", self.stage) != self.stage
        ):
            raise ValueError(
                "incompatible checkpoint: the eight-envelope/no-pose/no-qdot/no-scalar input contract "
                "and Base-prediction setting "
                "requires a fresh Residual; old S0 Actors remain reusable via initialization"
            )
        _require_finite(state, "checkpoint")
        self._check_residual_action_contract(state)
        self._load_current_modules(state)
        self.actor_log_std.data.copy_(state["actor_log_std"].to(self.device))
        if "actor_optimizer" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if "value_optimizer" in state:
            self.value_optimizer.load_state_dict(state["value_optimizer"])
        self.actor_lr_scale = float(state.get("actor_lr_scale", 1.0))
        self.low_kl_streak = int(state.get("low_kl_streak", 0))
        self.action_std_init = float(state.get("action_std_lr_reference", self.action_std_init))
        self.actor_std_ema = float(state.get(
            "actor_std_ema", self.actor_log_std.clamp(-5.0, 1.0).exp().mean().detach().cpu(),
        ))
        self.base_checkpoint_provenance = state.get('base_checkpoint_provenance')
        self.validate_training_state()


    def _actor_modules(self):
        return {"actor": self.actor, "residual_actor": self.residual_actor,
                "actor_obstacle_encoder": self.actor_obstacle_encoder}

    def _value_modules(self):
        return {"value": self.value, "value_obstacle_encoder": self.value_obstacle_encoder}

    def _policy_diagnostics(self, obs):
        _, _, actions = self._policy_components(obs)
        return {"residual_action_abs_mean": float(actions.abs().mean().cpu()),
                "residual_action_abs_max": float(actions.abs().max().cpu()),
                "residual_enabled_fraction": float(self._residual_enabled(obs).mean().cpu())}

