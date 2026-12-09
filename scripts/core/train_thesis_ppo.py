#!/usr/bin/env python3
"""PPO trainer for the thesis reaching task.

This is the on-policy PPO trainer for the thesis reaching task.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import PPONumericalError, ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.generalization_scenes import SCENE_INFO_FIELDS, validate_scene_reference_actor
from rl_risk_sac.envs.scene_prefetch import PrefetchedSceneValidator, validate_scene_prefetch
from rl_risk_sac.envs.target_scene_prefetch import TargetScenePrefetch, validate_target_scene_prefetch
from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS
from rl_risk_sac.tasks.reference_reaching import (
    composition_saturation_penalty,
    residual_action_penalty,
)
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.simulation import simulation_metadata, warn_checkpoint_engine

ROOT = Path(__file__).resolve().parents[2]


def compute_gae(rewards, values, next_values, terminated, dones, gammas, gae_lambda):
    """Bootstrap rollout cuts, never bootstrap task-terminal timeouts."""
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gammas[t] * next_values[t] * (1.0 - terminated[t]) - values[t]
        last = delta + gammas[t] * gae_lambda * (1.0 - dones[t]) * last
        advantages[t] = last
    return advantages, advantages + values


def fixed_discount_factors(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Use one stationary MDP discount for every transition."""
    discount = float(gamma)
    if not np.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError("PPO gamma must be finite and in (0, 1]")
    return np.full(rewards.shape, discount, dtype=np.float32)


def policy_sampling_fraction(episodes: int, budget: int, horizon: int, *, minimum: float = 0.0) -> float:
    """An explicit continuation floor preserves mature Gaussian sampling.

    Zero reproduces the existing budget-based rule. A floor of one retains
    the completed checkpoint's single-sample exploration without resetting std.
    """
    if not np.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
        raise ValueError('resume_episode_fraction_min must be in [0, 1]')
    return max(minimum, episodes / max(1.0, budget / float(horizon)))


def apply_resume_learning_rate_overrides(
    agent: ThesisPPOAgent, *, actor_lr: float | None, critic_lr: float | None,
) -> None:
    """Explicit CLI LRs override loaded optimizer LRs, not saved weights/std.

    With no overrides, historical continuation remains anchored to the exact
    checkpoint rates. New-objective fine tuning can deliberately choose new
    anchors without silently losing its requested LRs during optimizer load.
    """
    for optimizer, value in (
        (agent.actor_optimizer, actor_lr), (agent.value_optimizer, critic_lr),
    ):
        if value is not None:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("resume learning-rate overrides must be finite and positive")
            for group in optimizer.param_groups:
                group["lr"] = float(value)


def capture_random_state(pool: ParallelThesisEnvPool) -> dict:
    """Capture every random stream that affects rollout generation."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
        "environments": pool.rng_states(),
    }


def restore_random_state(state: dict, pool: ParallelThesisEnvPool) -> None:
    """Restore random streams saved by :func:`capture_random_state`."""
    required = {"python", "numpy", "torch_cpu", "torch_cuda", "environments"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"checkpoint random state is incomplete: {sorted(missing)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "checkpoint CUDA RNG state count does not match visible CUDA devices"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])
    environment_states = {
        int(index): value for index, value in state["environments"].items()
    }
    if set(environment_states) != set(range(len(pool))):
        raise ValueError("checkpoint environment RNG count does not match num-envs")
    pool.set_rng_states(environment_states)


def episode_stats(info):
    distances = np.asarray(info["reference_point_distances"])
    reference_error = float(
        0.5 * distances.sum() + 0.25 * info["orientation_error_norm"]
    )
    return {
        **{key: info.get(key) for key in SCENE_INFO_FIELDS},
        "return": 0.0, "length": 0, "collision": False,
        "sampling_source": str(info.get("sampling_source", "random")),
        "scene_seed": info.get("scene_seed"),
        "obstacle_count": int(info.get("obstacle_count", 0)),
        "dynamic_obstacle_count": int(info.get("dynamic_obstacle_count", 0)),
        "static_obstacle_count": int(info.get("static_obstacle_count", 0)),
        "obstacle_layout": str(info.get("obstacle_layout", "none")),
        "obstacle_shapes": "|".join(info.get("obstacle_shapes", ())),
        "shape_sampling_mode": str(info.get("shape_sampling_mode", "configured_shapes")),
        **{f"{kind}_obstacle_count": sum(item == kind for item in info.get("obstacle_shapes", ()))
           for kind in OBSTACLE_KINDS},
        "grounded_obstacle_count": int(info.get("grounded_obstacle_count", 0)),
        "suspended_obstacle_count": int(info.get("suspended_obstacle_count", 0)),
        "path_relevant_obstacle_count": int(
            info.get("path_relevant_obstacle_count", 0)
        ),
        "primary_obstacle_route_shape": str(
            info.get("primary_obstacle_route_shape", "none")
        ),
        "obstacle_collision": False, "self_collision": False,
        "environment_collision": False, "joint_limit": False,
        "success": False,
        "best_position_m": float(info["goal_error_norm"]),
        "best_orientation_rad": float(info["orientation_error_norm"]),
        "best_reference_error": reference_error,
        "max_hold": 0, "action_abs_mean": 0.0, "action_abs_max": 0.0,
        "dense_reward_sum": 0.0, "terminal_reward_sum": 0.0,
        "self_collision_penalty_sum": 0.0,
        "residual_penalty_sum": 0.0,
        "composition_penalty_sum": 0.0,
        "clearance_progress_reward_sum": 0.0,
        "clearance_guard_penalty_sum": 0.0,
        "training_diagnostics_mode": info.get('training_diagnostics_mode', 'full'),
        "swept_d_min": None if info.get('training_diagnostics_mode') == 'minimal' else float("inf"),
        "process_envelope_minimum_m": None,
        "endpoint_envelope_minimum_m": None,
        "process_envelope_below_margin_duration_s": 0.0,
        "process_envelope_violating_decisions": 0,
        "tcp_path_penalty_sum": 0.0,
        "tcp_path_length_m": 0.0,
        "joint_path_length_rad": 0.0,
        "direct_tcp_distance_m": 0.0,
        "tcp_path_efficiency_ratio": 0.0,
        "route_lateral_min_m": 0.0,
        "route_lateral_max_m": 0.0,
        "route_vertical_deviation_min_m": 0.0,
        "route_vertical_deviation_max_m": 0.0,
        "selected_avoidance_route": "none",
        "joint_limit_violation_max_rad": 0.0,
        "joint_speed_peak_rad_s": 0.0,
        "joint_acceleration_peak_rad_s2": 0.0,
        "joint_jerk_peak_rad_s3": 0.0,
        "commanded_joint_jerk_peak_rad_s3": 0.0,
        "joint_jerk_rms_rad_s3_square_sum": 0.0,
        "commanded_joint_jerk_rms_rad_s3_square_sum": 0.0,
        "tcp_linear_speed_peak_m_s": 0.0,
        "tcp_angular_speed_peak_rad_s": 0.0,
        "joint_velocity_limiter_fraction_sum": 0.0,
        "joint_acceleration_limiter_fraction_sum": 0.0,
        "tcp_velocity_limiter_fraction_sum": 0.0,
        "joint_position_clip_fraction_sum": 0.0,
        "joint_position_clip_max_rad": 0.0,
    }


def episode_csv_fields() -> tuple[str, ...]:
    """Explicit episode-log schema; keep DictWriter's strict extra-key check."""
    return (
        *SCENE_INFO_FIELDS,
        "episode", "step", "run_step", "scene", "sampling_source", "scene_seed", "obstacle_count",
        "dynamic_obstacle_count", "static_obstacle_count", "obstacle_layout",
        "obstacle_shapes", "shape_sampling_mode",
        *(f"{kind}_obstacle_count" for kind in OBSTACLE_KINDS),
        "grounded_obstacle_count", "suspended_obstacle_count",
        "path_relevant_obstacle_count", "primary_obstacle_route_shape",
        "selected_avoidance_route", "return", "length", "success", "collision",
        "obstacle_collision", "self_collision", "environment_collision",
        "terminal_collision", "timeout", "joint_limit", "termination_reason",
        "best_position_m", "best_orientation_rad", "best_reference_error",
        "final_position_m", "final_orientation_rad", "final_reference_error",
        "max_hold", "action_abs_mean", "action_abs_max", "dense_reward_sum",
        "terminal_reward_sum", "self_collision_penalty_sum", "residual_penalty_sum",
        "composition_penalty_sum", "clearance_progress_reward_sum",
        "clearance_guard_penalty_sum", "swept_d_min", "training_diagnostics_mode",
        "process_envelope_minimum_m", "endpoint_envelope_minimum_m",
        "process_envelope_below_margin_duration_s", "process_envelope_violating_decisions",
        "tcp_path_penalty_sum", "tcp_path_length_m", "joint_path_length_rad",
        "direct_tcp_distance_m", "tcp_path_efficiency_ratio", "route_lateral_min_m",
        "route_lateral_max_m", "route_vertical_deviation_min_m",
        "route_vertical_deviation_max_m", "joint_limit_violation_max_rad",
        "joint_speed_peak_rad_s", "joint_acceleration_peak_rad_s2",
        "joint_jerk_peak_rad_s3", "commanded_joint_jerk_peak_rad_s3",
        "joint_jerk_rms_rad_s3", "commanded_joint_jerk_rms_rad_s3",
        "tcp_linear_speed_peak_m_s", "tcp_angular_speed_peak_rad_s",
        "joint_velocity_limiter_fraction", "joint_acceleration_limiter_fraction",
        "tcp_velocity_limiter_fraction", "joint_position_clip_fraction",
        "joint_position_clip_max_rad",
    )


def stage_scene(stage: str, config: dict) -> str:
    probabilities = config["thesis"]["scene_mixture"][stage]
    scenes = tuple(probabilities)
    weights = np.asarray([probabilities[scene] for scene in scenes], dtype=np.float64)
    if not scenes or any(
        scene not in {"none", "static", "dynamic", "hybrid"}
        for scene in scenes
    ):
        raise ValueError(f"invalid scene mixture for {stage}")
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise ValueError(f"invalid scene probabilities for {stage}")
    weights /= weights.sum()
    return str(np.random.choice(scenes, p=weights))


def make_contract(stage: str, scene: str, config: dict) -> dict:
    del stage, config
    return {
        "scene": scene,
        # Keep the 100-step horizon after a threshold hit.  The dense
        # reference reward is positive near the goal, so terminating on a hit
        # would otherwise make an early success less valuable than hovering
        # just outside the threshold for the rest of the episode.
        "terminate_on_success": False,
    }


class BasePathSceneValidator:
    """Reject nominally path-blocking scenes that do not challenge Base.

    Scene construction remains inside the isolated MuJoCo workers. For each
    generated path-relevant scene, the trainer executes the frozen Base alone
    until it either contacts the obstacle, crosses the configured external
    clearance margin, reaches the target, or exhausts the horizon. Accepted
    scenes are then reset with the exact same seed before PPO sees them.
    Validation transitions never enter the rollout or the training step count.
    """

    def __init__(self, pool, agent, config: dict, *, rng=None, cancel_event=None) -> None:
        settings = config["thesis"].get("path_scene_base_validation", {})
        self.enabled = bool(settings.get("enabled", False))
        self.safety_margin_m = float(settings.get("safety_margin_m", 0.01))
        self.max_attempts = int(settings.get("max_attempts", 128))
        self.horizon = int(config["thesis"]["horizon"])
        self.sampling_max_attempts = int(config["train"].get("scene_reset_max_attempts", 16))
        if self.sampling_max_attempts < 1:
            raise ValueError("train.scene_reset_max_attempts must be positive")
        if not np.isfinite(self.safety_margin_m) or self.safety_margin_m < 0.0:
            raise ValueError("Base scene-validation margin must be non-negative")
        if self.max_attempts < 1:
            raise ValueError("Base scene-validation max_attempts must be positive")
        self.pool = pool
        self.agent = agent
        # The synchronous path retains the historical global RNG exactly.
        # A background sampler owns an isolated, checkpointed stream instead.
        self.rng = np.random if rng is None else rng
        self.cancel_event = cancel_event
        self.accepted_reset_requests = {}
        self.candidates = 0
        self.accepted_collision = 0
        self.accepted_clearance = 0
        self.rejected = 0
        self.sampling_retries = 0
        self.generation_seconds = self.validation_seconds = 0.0
        self.inference_seconds = self.replay_seconds = 0.0

    def reset_many(self, requests: dict[int, dict]) -> dict:
        self.accepted_reset_requests = {}
        pending = {index: dict(contract) for index, contract in requests.items()}
        attempts = {index: 0 for index in requests}
        sampling_attempts = {index: 0 for index in requests}
        required_path: set[int] = set()
        accepted: dict[int, tuple[np.ndarray, dict]] = {}
        while pending:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError('scene validation cancelled')
            candidate_seeds = {
                index: int(self.rng.randint(0, 2**31 - 1))
                for index in pending
            } if self.enabled else None
            reset_started = time.perf_counter()
            if hasattr(self.pool, "try_reset_many"):
                reset_results = self.pool.try_reset_many(pending, seeds=candidate_seeds)
            else:  # Minimal test adapters without worker sampling failures.
                values = (self.pool.reset_many(pending) if candidate_seeds is None
                          else self.pool.reset_many(pending, seeds=candidate_seeds))
                reset_results = {i: (True, obs, info, "") for i, (obs, info) in values.items()}
            self.generation_seconds += time.perf_counter() - reset_started
            candidate_reset = {}
            sampling_failed: set[int] = set()
            for index, (ok, observation, info, error) in reset_results.items():
                if ok:
                    candidate_reset[index] = (observation, info)
                    continue
                self.sampling_retries += 1
                sampling_attempts[index] += 1
                retry_contract = info["sampling_retry_contract"]
                pending[index] = {**pending[index], **retry_contract}
                if sampling_attempts[index] >= self.sampling_max_attempts:
                    raise RuntimeError(
                        f"scene sampling failed for worker {index} after "
                        f"{sampling_attempts[index]} reset attempts; "
                        f"contract={pending[index]}; last_error={error}"
                    )
                print(f"Scene sampling retry: worker={index} "
                      f"attempt={sampling_attempts[index]}/{self.sampling_max_attempts} "
                      f"contract={retry_contract}; {error}", flush=True)
                sampling_failed.add(index)
            active: dict[int, np.ndarray] = {}
            path_seeds: dict[int, int] = {}
            path_requests: dict[int, dict] = {}
            layout_retries: set[int] = set()
            for index, (observation, info) in candidate_reset.items():
                if not self.enabled:
                    accepted[index] = (observation, info)
                    self.accepted_reset_requests[index] = (dict(pending[index]), None)
                    continue
                # Save the exact original contract for deterministic replay.
                # A forced spec skips layout RNG draws, so it must be used
                # only with a NEW seed after a rejection, never for replay.
                replay_contract = dict(pending[index])
                if "obstacle_sampling_spec" in info:
                    pending[index] = {**pending[index],
                                      "obstacle_sampling_spec": info["obstacle_sampling_spec"]}
                if int(info.get("path_relevant_obstacle_count", 0)) <= 0:
                    if index in required_path:
                        attempts[index] += 1
                        layout_retries.add(index)
                    else:
                        accepted[index] = (observation, info)
                        self.accepted_reset_requests[index] = (replay_contract, candidate_seeds[index])
                    continue
                required_path.add(index)
                self.candidates += 1
                attempts[index] += 1
                active[index] = observation
                path_seeds[index] = candidate_seeds[index]
                path_requests[index] = replay_contract

            accepted_path: dict[int, str] = {}
            if active:
                self.pool.set_mesh_clearance_diagnostics(active, True)
            for _ in range(self.horizon):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    raise InterruptedError('scene validation cancelled')
                if not active:
                    break
                indices = tuple(active)
                observations = np.stack(
                    [active[index] for index in indices]
                ).astype(np.float32)
                inference_started = time.perf_counter()
                actions = self.agent.predict_base_actions(observations)
                self.inference_seconds += time.perf_counter() - inference_started
                validation_step = getattr(
                    self.pool, "step_base_validation_many", self.pool.step_many,
                )
                validation_started = time.perf_counter()
                results = validation_step({
                    index: actions[offset]
                    for offset, index in enumerate(indices)
                })
                self.validation_seconds += time.perf_counter() - validation_started
                for index, (
                    next_observation, _reward, _cost,
                    terminated, truncated, info,
                ) in results.items():
                    if bool(info.get("obstacle_collision", False)):
                        accepted_path[index] = "collision"
                        active.pop(index)
                    elif float(
                        info.get("external_mesh_d_min", np.inf)
                    ) <= self.safety_margin_m:
                        accepted_path[index] = "clearance"
                        active.pop(index)
                    elif bool(info.get("success", False)) or terminated or truncated:
                        active.pop(index)
                    else:
                        active[index] = next_observation

            if path_requests:
                self.pool.set_mesh_clearance_diagnostics(
                    path_requests, False
                )

            accepted_indices = tuple(accepted_path)
            if accepted_indices:
                # Real workers can restore the complete static reset state
                # instead of sampling the same accepted scene a second time.
                # Dynamic scenes and minimal adapters retain exact-seed reset.
                replay_reset = getattr(self.pool, "replay_reset_many", self.pool.reset_many)
                replay_started = time.perf_counter()
                exact_resets = replay_reset(
                    {index: path_requests[index] for index in accepted_indices},
                    seeds={index: path_seeds[index] for index in accepted_indices},
                )
                self.replay_seconds += time.perf_counter() - replay_started
                accepted.update(exact_resets)
                self.accepted_reset_requests.update({
                    index: (path_requests[index], path_seeds[index])
                    for index in accepted_indices
                })
                self.accepted_collision += sum(
                    reason == "collision" for reason in accepted_path.values()
                )
                self.accepted_clearance += sum(
                    reason == "clearance" for reason in accepted_path.values()
                )

            rejected_indices = (
                set(path_requests) - set(accepted_path)
            ) | layout_retries
            self.rejected += len(rejected_indices)
            next_pending: dict[int, dict] = {}
            for index in rejected_indices | sampling_failed:
                if attempts[index] >= self.max_attempts:
                    raise RuntimeError(
                        "failed to sample a Base-challenging path scene for "
                        f"worker {index} after {attempts[index]} attempts; "
                        f"margin={self.safety_margin_m:.6g} m"
                    )
                next_pending[index] = pending[index]
            pending = next_pending
        return accepted

    def metrics(self) -> dict[str, int | float]:
        return {
            "base_validation_candidates": self.candidates,
            "base_validation_accepted_collision": self.accepted_collision,
            "base_validation_accepted_clearance": self.accepted_clearance,
            "base_validation_rejected": self.rejected,
            "scene_sampling_reset_retries": self.sampling_retries,
            "scene_generation_seconds": self.generation_seconds,
            "base_validation_step_seconds": self.validation_seconds,
            "base_validation_inference_seconds": self.inference_seconds,
            "base_validation_replay_seconds": self.replay_seconds,
            "base_validation_acceptance_rate": (
                (self.accepted_collision + self.accepted_clearance)
                / max(1, self.candidates)
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train thesis reaching with PPO")
    parser.add_argument("--config", default="configs/experiments/paper_full.yaml")
    parser.add_argument("--stage", choices=("s0", "s1", "s2"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--num-envs", type=int, default=None)
    # Controlled PPO collects 4096 transitions per update. With the default
    # sixteen parallel environments this is 256 decisions per environment.
    parser.add_argument("--rollout-length", type=int, default=None)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument(
        "--reset-scene-prefetch", action="store_true",
        help=(
            "When resuming with a new scene distribution, discard saved "
            "prefetched scenes and rolling episode statistics; retain model, "
            "optimizers and random states."
        ),
    )
    parser.add_argument(
        "--initialize-from-stage-checkpoint",
        dest="initialize_from_stage_checkpoint",
        help=(
            "Transfer compatible model weights into a fresh training run; "
            "do not restore clocks or optimizers."
        ),
    )
    parser.add_argument(
        "--initial-action-std", type=float,
        help="Gaussian action standard deviation used for fresh stage initialization.",
    )
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--actor-lr-min", type=float)
    parser.add_argument("--critic-lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", help="Override configured device, e.g. cpu or cuda:0")
    parser.add_argument("--log-interval", type=int)
    args = parser.parse_args()
    if (args.log_interval is not None and args.log_interval < 1) or (args.steps is not None and args.steps < 1):
        parser.error("steps and log-interval must be positive")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("num-envs must be positive")
    if args.rollout_length is not None and args.rollout_length < 1:
        parser.error("rollout-length must be positive")
    if args.resume and args.initialize_from_stage_checkpoint:
        parser.error(
            "--resume and --initialize-from-stage-checkpoint are mutually exclusive"
        )
    if args.reset_scene_prefetch and not args.resume:
        parser.error("--reset-scene-prefetch requires --resume")
    if args.initial_action_std is not None and args.initial_action_std <= 0.0:
        parser.error("--initial-action-std must be positive")
    if args.actor_lr is not None and args.actor_lr <= 0.0:
        parser.error("--actor-lr must be positive")
    if args.actor_lr_min is not None and args.actor_lr_min < 0.0:
        parser.error("--actor-lr-min must be non-negative")
    if args.critic_lr is not None and args.critic_lr <= 0.0:
        parser.error("--critic-lr must be positive")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")

    config = load_config(ROOT / args.config)
    args.stage = str(config["thesis"]["stage"]) if args.stage is None else args.stage
    args.steps = int(config["train"]["total_steps"]) if args.steps is None else args.steps
    args.seed = int(config["seed"]) if args.seed is None else args.seed
    args.output_dir = str(config["train"]["output_dir"]) if args.output_dir is None else args.output_dir
    args.num_envs = int(config["train"]["num_envs"]) if args.num_envs is None else args.num_envs
    args.rollout_length = int(config["train"]["rollout_length"]) if args.rollout_length is None else args.rollout_length
    args.log_interval = int(config["train"]["update_log_interval"]) if args.log_interval is None else args.log_interval
    args.initial_action_std = float(config["train"]["stage_transfer_action_std"]) if args.initial_action_std is None else args.initial_action_std
    config["seed"] = args.seed
    if args.device:
        config["device"] = args.device
    config["thesis"].setdefault("reward", {})["reward_mode"] = "reference_ppo"
    if args.actor_lr is not None:
        config["ppo"]["actor_lr"] = args.actor_lr
    if args.actor_lr_min is not None:
        config["ppo"]["actor_lr_min"] = args.actor_lr_min
    if args.critic_lr is not None:
        config["ppo"]["critic_lr"] = args.critic_lr
    if args.epochs is not None:
        config["ppo"]["epochs"] = args.epochs
    config["train"]["num_envs"] = args.num_envs
    config["train"]["rollout_length"] = args.rollout_length
    config["thesis"]["simple_reaching_mode"] = args.stage == "s0"
    # S1/S2 static scenes should challenge the nominal S0 path. Random free-
    # space spheres often require no avoidance and teach no useful residual.
    config["thesis"]["blocking_obstacle_mode"] = args.stage in {"s1", "s2"}
    config["thesis"]["stage"] = args.stage
    validate_scene_prefetch(config)
    validate_target_scene_prefetch(config)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    run_name = args.run_name or f"{datetime.now():%Y%m%d_%H%M%S}_{args.stage}_ppo_seed{args.seed}"
    output = ROOT / args.output_dir / run_name

    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
    template = ThesisHomotopyEnv(config)
    obs_dim = int(template.observation_space.shape[0]); action_dim = int(template.action_space.shape[0])
    template.close()
    agent = ThesisPPOAgent(obs_dim, action_dim, config)
    resume_payload = None
    initial_global_step = 0
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=agent.device, weights_only=False)
        warn_checkpoint_engine(resume_payload)
        if args.reset_scene_prefetch:
            resume_payload.pop("scene_prefetch", None)
            resume_payload["recent_episodes"] = []
            print(
                "Discarding saved scene prefetch and rolling episode statistics; "
                "new scenes use the current configuration. Model, optimizers "
                "and random states are retained.", flush=True,
            )
        agent.load_state_dict(resume_payload["agent"] if "agent" in resume_payload else resume_payload)
        apply_resume_learning_rate_overrides(
            agent, actor_lr=args.actor_lr, critic_lr=args.critic_lr
        )
        resumed_actor_lr, resumed_critic_lr = agent.configure_continuation_schedule()
        if isinstance(resume_payload, dict):
            initial_global_step = int(resume_payload.get("global_step", resume_payload.get("step", 0)))
    if args.initialize_from_stage_checkpoint:
        initialization_payload = torch.load(
            args.initialize_from_stage_checkpoint,
            map_location=agent.device,
            weights_only=False,
        )
        warn_checkpoint_engine(initialization_payload)
        initialization_state = (
            initialization_payload["agent"]
            if "agent" in initialization_payload else initialization_payload
        )
        agent.initialize_from_stage_checkpoint(
            initialization_state, action_std=args.initial_action_std
        )
    validate_scene_reference_actor(agent, config)
    if initial_global_step < 0:
        parser.error("initial global step must be non-negative")
    global_target_steps = initial_global_step + args.steps
    config.setdefault("train", {}).update(
        total_steps=global_target_steps,
        additional_steps=args.steps,
        initial_global_step=initial_global_step,
        num_envs=args.num_envs,
        rollout_length=args.rollout_length,
        initialization_checkpoint=args.initialize_from_stage_checkpoint,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints").mkdir()
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    seeds = [args.seed + i * 9973 for i in range(args.num_envs)]
    affinity_enabled = bool(config.get("train", {}).get("cpu_affinity", False))
    configured_cpu_ids = config.get("train", {}).get("cpu_ids")
    cpu_ids = None
    if affinity_enabled:
        if configured_cpu_ids is None:
            raise ValueError("train.cpu_ids is required when cpu_affinity is enabled")
        cpu_ids = [int(value) for value in configured_cpu_ids[:args.num_envs]]
        if len(cpu_ids) != args.num_envs or len(set(cpu_ids)) != len(cpu_ids):
            raise ValueError(
                "train.cpu_ids must contain at least one unique CPU per environment"
            )
    pool = ParallelThesisEnvPool(
        config,
        seeds,
        cpu_ids=cpu_ids,
        step_info_keys=(
            'training_diagnostics_mode',
            "collision",
            "obstacle_collision",
            "self_collision",
            "environment_collision",
            "joint_limit",
            "success",
            "reference_error",
            "next_rho_position",
            "next_rho_orientation",
            "success_hold_count",
            "self_collision_step_penalty",
            "joint_limit_violation_max_rad",
            "timeout",
            "termination_reason",
            "d_min",
            "external_d_min",
            "external_mesh_d_min",
            "swept_d_min",
            "swept_clearance_queries",
            "near_clearance_source",
            "endpoint_envelope_minimum_m",
            "process_envelope_minimum_m",
            "process_envelope_below_margin_duration_s",
            "c_proximity",
            "c_proximity_ungated",
            "reference_obstacle_penalty",
            "clearance_gate_mean",
            "reference_clearance_progress_reward",
            "clearance_improvement_potential",
            "clearance_degradation_potential",
            "reference_clearance_guard_penalty",
            "goal_error_norm",
            "obstacle_count",
            "obstacle_layout",
            "target_scene_entry_crossed",
            "joint_speed_peak_rad_s",
            "joint_acceleration_peak_rad_s2",
            "joint_jerk_peak_rad_s3",
            "commanded_joint_jerk_peak_rad_s3",
            "joint_jerk_rms_rad_s3",
            "commanded_joint_jerk_rms_rad_s3",
            "tcp_linear_speed_peak_m_s",
            "tcp_angular_speed_peak_rad_s",
            "joint_velocity_limiter_fraction",
            "joint_acceleration_limiter_fraction",
            "tcp_velocity_limiter_fraction",
            "joint_position_clip_fraction",
            "joint_position_clip_max_rad",
            "reference_tcp_path_penalty",
            "tcp_path_length_m",
            "joint_path_length_rad",
            "direct_tcp_distance_m",
            "tcp_path_efficiency_ratio",
            "route_lateral_min_m", "route_lateral_max_m",
            "route_vertical_deviation_min_m",
            "route_vertical_deviation_max_m", "selected_avoidance_route",
        ),
    )
    pool.set_training_diagnostics(config['train'].get('environment_diagnostics', 'full'))
    prefetch = None
    scene_validator = BasePathSceneValidator(pool, agent, config)
    if resume_payload is not None and "random_state" in resume_payload:
        restore_random_state(resume_payload["random_state"], pool)
    elif resume_payload is not None:
        print(
            "warning: legacy checkpoint has no random_state; continuation is "
            "load-compatible but not random-stream exact",
            file=sys.stderr,
            flush=True,
        )
    scenes = [stage_scene(args.stage, config) for _ in range(args.num_envs)]
    obs = np.zeros((args.num_envs, obs_dim), dtype=np.float32)
    episodes = int(resume_payload.get("episodes", 0)) if resume_payload else 0
    completed_steps = 0
    update = int(resume_payload.get("update", 0)) if resume_payload else 0
    recent = deque(maxlen=100)
    if resume_payload:
        previous_reward = resume_payload.get("config", {}).get("thesis", {}).get("reward", {})
        current_reward = config["thesis"]["reward"]
        previous_engine = resume_payload.get("config", {}).get("thesis", {}).get("simulation_backend", "pybullet")
        if previous_reward == current_reward and previous_engine == "mujoco":
            recent.extend(resume_payload.get("recent_episodes", []))
        else:
            print(
                "Reward or physics backend changed; clearing old rolling episode statistics "
                "so return100 contains only the current experiment.", flush=True,
            )
    episodes_csv = (output / "episodes.csv").open("w", newline="", encoding="utf-8")
    fields = episode_csv_fields()
    writer = csv.DictWriter(episodes_csv, fieldnames=fields)
    writer.writeheader()
    updates_file = (output / "updates.jsonl").open("w", encoding="utf-8")
    failed = False
    rollout = {}
    kl_stop = None if agent.target_kl is None else 1.5 * agent.target_kl
    print(f"Training diagnostics={config['train'].get('environment_diagnostics', 'full')} "
          "(minimal: physical-mesh sweeps and handcrafted TTC/risk/cost are unmeasured; "
          "process-envelope gaps and real contacts remain per-substep)", flush=True)
    print(f"PPO mode=reference_ppo epochs={agent.epochs} "
          f"network={type(agent).__name__} observation={agent.environment_obs_dim} actor_input={agent.actor[0].in_features} "
          f"goal_reward_scale={config['thesis']['reward'].get('reference_goal_reward_scale', 1.0)} "
          f"residual_input={agent.residual_actor[0].in_features if args.stage != 's0' else None} "
          f"critic_input={agent.value[0].in_features} base_prediction={getattr(agent, 'base_clearance_prediction_dim', 0)} "
          f"residual_limit_deg={None if getattr(agent, 'residual_action_limit', None) is None else np.rad2deg(agent.residual_action_limit)} "
          f"normalize_advantage={agent.normalize_advantage} advantage_clip={agent.advantage_clip} "
          f"max_grad_norm={agent.max_grad_norm} "
          f"target_kl={agent.target_kl} kl_stop={kl_stop} "
          f"max_abs_log_ratio={agent.max_abs_log_ratio} "
          f"global_steps={initial_global_step}->{global_target_steps} "
          f"continuation_lr_anchor=("
          f"{agent._continuation_actor_lr_start if agent.continuation_schedule_active else None},"
          f"{agent._continuation_critic_lr_start if agent.continuation_schedule_active else None})", flush=True)
    motion = config["thesis"]["joint_motion_controller"]
    print(f"Simulation={simulation_metadata(config)}", flush=True)
    print(f"Controller enabled={motion['enabled']} "
          f"frequency_hz={motion['real_control_frequency_hz']} "
          f"position_gain={motion['position_gain_s_inv']} "
          f"velocity_deg_s={np.rad2deg(motion['joint_velocity_limits_rad_s']).tolist()} "
          f"acceleration_deg_s2={np.rad2deg(motion['joint_acceleration_limits_rad_s2']).tolist()} "
          f"smoothing={motion['trajectory_smoothing']['enabled']}", flush=True)

    def save_checkpoint():
        agent.validate_training_state()
        prefetch_state = None if prefetch is None else prefetch.state_dict()
        global_step = initial_global_step + completed_steps
        path = output / "checkpoints" / f"step_{global_step:07d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"agent": agent.state_dict(), "step": global_step,
                    "simulation": simulation_metadata(config),
                    "global_step": global_step, "run_step": completed_steps,
                    "stage": args.stage, "config": config, "update": update,
                    "episodes": episodes, "recent_episodes": list(recent),
                    "random_state": capture_random_state(pool),
                    "scene_prefetch": prefetch_state}, temporary)
        temporary.replace(path)

    last_checkpoint_step = initial_global_step

    try:
        if config['train'].get('target_scene_prefetch', {}).get('enabled', False):
            prefetch = TargetScenePrefetch(pool, config,
                state=None if resume_payload is None else resume_payload.get('scene_prefetch'))
            scene_validator = prefetch
            print(f'Target scene prefetch workers={prefetch.workers} capacity={prefetch.capacity} '
                  f'cpu_ids={prefetch.settings["cpu_ids"]} streams={prefetch.scenes} '
                  f'block_size={prefetch.block_size} fresh_certified_scenes=True '
                  f'format={prefetch.FORMAT}', flush=True)
        if config['train'].get('scene_prefetch', {}).get('enabled', False):
            if resume_payload is not None and (resume_payload.get('scene_prefetch') or {}).get('format') == 2:
                print('Migrating scene prefetch format 2: retaining saved FIFO scenes; '
                      'future scenes use independent ordered tasks.', flush=True)
            prefetch = PrefetchedSceneValidator(
                pool, agent, config, BasePathSceneValidator,
                state=None if resume_payload is None else resume_payload.get('scene_prefetch'),
            )
            scene_validator = prefetch
            print(f"Scene prefetch workers={prefetch.workers} capacity={prefetch.capacity} "
                  f"cpu_ids={prefetch.settings['cpu_ids']} isolated_rng=True "
                  f"scheduler=independent_ordered format={prefetch.FORMAT}", flush=True)
        reset = scene_validator.reset_many({
            i: make_contract(args.stage, scenes[i], config)
            for i in range(args.num_envs)
        })
        stats = {}
        for i, (value, info) in reset.items():
            obs[i] = value
            stats[i] = episode_stats(info)
        policy_obs = agent.prepare_observations(obs, pool)
        while completed_steps < args.steps:
            rollout_started = time.perf_counter()
            T = min(args.rollout_length, max(1, (args.steps - completed_steps + args.num_envs - 1) // args.num_envs))
            rollout = {k: [] for k in ("obs", "actions", "executed_actions", "std_scale", "logp", "values", "rewards", "residual_penalties", "composition_penalties", "clearance_progress_rewards", "clearance_guard_penalties", "clearance_gate_means", "proximity_costs", "ungated_proximity_costs", "dones", "terminated", "next_obs")}
            for _ in range(T):
                episode_fraction = policy_sampling_fraction(
                    episodes, args.steps, config['thesis']['horizon'],
                    minimum=(float(config['train'].get('resume_episode_fraction_min', 0.0))
                             if args.resume else 0.0),
                )
                actions, logp, values, policy_info = agent.act(
                    policy_obs,
                    episode_fraction=episode_fraction,
                )
                step_actions = {
                    i: actions[i] for i in range(args.num_envs)
                }
                result = pool.step_many(step_actions)
                next_obs = np.empty_like(obs); raw_next_obs = np.empty_like(obs)
                rewards = np.zeros(args.num_envs); dones = np.zeros(args.num_envs, dtype=np.float32)
                residual_penalties = np.zeros(args.num_envs, dtype=np.float32)
                composition_penalties = np.zeros(args.num_envs, dtype=np.float32)
                clearance_progress_rewards = np.zeros(args.num_envs, dtype=np.float32)
                clearance_guard_penalties = np.zeros(args.num_envs, dtype=np.float32)
                clearance_gate_means = np.zeros(args.num_envs, dtype=np.float32)
                proximity_costs = np.zeros(args.num_envs, dtype=np.float32)
                ungated_proximity_costs = np.zeros(args.num_envs, dtype=np.float32)
                terminated_flags = np.zeros(args.num_envs, dtype=np.float32)
                reset_requests = {}
                for i, (nobs, reward, _cost, terminated, truncated, info) in result.items():
                    reward_config = config["thesis"]["reward"]
                    residual_penalty, _ = residual_action_penalty(
                        policy_info["residual_actions"][i],
                        float(info["goal_error_norm"]),
                        float(info["d_min"]),
                        penalty_weight=float(
                            reward_config["reference_residual_penalty_weight"]
                        ),
                        goal_start_m=float(
                            reward_config["reference_residual_penalty_goal_start_m"]
                        ),
                        goal_full_m=float(
                            reward_config["reference_residual_penalty_goal_full_m"]
                        ),
                        clearance_start_m=float(
                            reward_config[
                                "reference_residual_penalty_clearance_start_m"
                            ]
                        ),
                        clearance_full_m=float(
                            reward_config[
                                "reference_residual_penalty_clearance_full_m"
                            ]
                        ),
                    )
                    reward = float(reward) - residual_penalty
                    composition_penalty, _ = composition_saturation_penalty(
                        actions[i],
                        float(config["thesis"]["joint_delta_limit_rad"]),
                        penalty_weight=float(
                            reward_config.get(
                                "reference_composition_saturation_weight", 0.0
                            )
                        ),
                    )
                    reward -= composition_penalty
                    residual_penalties[i] = residual_penalty
                    composition_penalties[i] = composition_penalty
                    clearance_progress_rewards[i] = float(
                        info.get("reference_clearance_progress_reward", 0.0)
                    )
                    clearance_guard_penalties[i] = float(
                        info.get("reference_clearance_guard_penalty", 0.0)
                    )
                    clearance_gate_means[i] = float(
                        info.get("clearance_gate_mean", 0.0)
                    )
                    proximity_costs[i] = float(
                        info.get("reference_obstacle_penalty", 0.0)
                    )
                    ungated_proximity_costs[i] = float(
                        info.get("c_proximity_ungated", 0.0)
                    )
                    raw_next_obs[i] = nobs
                    next_obs[i] = nobs; rewards[i] = reward
                    terminated_flags[i] = float(terminated)
                    dones[i] = float(terminated or truncated)
                    stat = stats[i]
                    stat["return"] += reward; stat["length"] += 1
                    stat["collision"] |= bool(info.get("collision", False))
                    stat["obstacle_collision"] |= bool(
                        info.get("obstacle_collision", False)
                    )
                    stat["self_collision"] |= bool(
                        info.get("self_collision", False)
                    )
                    stat["environment_collision"] |= bool(
                        info.get("environment_collision", False)
                    )
                    stat["joint_limit"] |= bool(info.get("joint_limit", False))
                    if stat.get('target_scene_family') is not None:
                        stat['target_scene_entry_crossed'] = bool(info.get('target_scene_entry_crossed', False))
                    # Preserve the old episode-success meaning (the threshold
                    # was reached at least once) now that a hit no longer ends
                    # the episode immediately.
                    stat["success"] |= bool(info.get("success", False))
                    reference_error = float(info["reference_error"])
                    stat["best_position_m"] = min(stat["best_position_m"], info["next_rho_position"])
                    stat["best_orientation_rad"] = min(stat["best_orientation_rad"], info["next_rho_orientation"])
                    stat["best_reference_error"] = min(
                        stat["best_reference_error"], reference_error
                    )
                    stat["max_hold"] = max(stat["max_hold"], info["success_hold_count"])
                    step_action_abs = np.abs(actions[i])
                    stat["action_abs_mean"] += float(np.mean(step_action_abs))
                    stat["action_abs_max"] = max(
                        stat["action_abs_max"], float(np.max(step_action_abs))
                    )
                    self_penalty = float(info.get("self_collision_step_penalty", 0.0))
                    stat["self_collision_penalty_sum"] += self_penalty
                    stat["residual_penalty_sum"] += residual_penalty
                    stat["composition_penalty_sum"] += composition_penalty
                    stat["clearance_progress_reward_sum"] += float(
                        clearance_progress_rewards[i]
                    )
                    stat["clearance_guard_penalty_sum"] += float(
                        clearance_guard_penalties[i]
                    )
                    swept_value = info.get('swept_d_min')
                    if swept_value is not None:
                        stat['swept_d_min'] = (float(swept_value) if stat['swept_d_min'] is None
                                              else min(stat['swept_d_min'], float(swept_value)))
                    for key in ("process_envelope_minimum_m", "endpoint_envelope_minimum_m"):
                        value = info.get(key)
                        if value is not None:
                            stat[key] = (
                                float(value) if stat[key] is None
                                else min(stat[key], float(value))
                            )
                    duration = float(info.get("process_envelope_below_margin_duration_s", 0.0))
                    stat["process_envelope_below_margin_duration_s"] += duration
                    process_gap = info.get("process_envelope_minimum_m")
                    stat["process_envelope_violating_decisions"] += int(
                        process_gap is not None and process_gap < config["thesis"]["reward"][
                            "reference_clearance_guard_distance_m"
                        ]
                    )
                    stat["tcp_path_penalty_sum"] += float(
                        info.get("reference_tcp_path_penalty", 0.0)
                    )
                    for key in (
                        "tcp_path_length_m", "joint_path_length_rad",
                        "direct_tcp_distance_m", "tcp_path_efficiency_ratio",
                        "route_lateral_min_m", "route_lateral_max_m",
                        "route_vertical_deviation_min_m",
                        "route_vertical_deviation_max_m",
                    ):
                        stat[key] = float(info.get(key, stat[key]))
                    stat["selected_avoidance_route"] = str(
                        info.get(
                            "selected_avoidance_route",
                            stat["selected_avoidance_route"],
                        )
                    )
                    stat["terminal_reward_sum" if dones[i] else "dense_reward_sum"] += reward - self_penalty
                    stat["joint_limit_violation_max_rad"] = max(stat["joint_limit_violation_max_rad"], info.get("joint_limit_violation_max_rad", 0.0))
                    for key in (
                        "joint_speed_peak_rad_s",
                        "joint_acceleration_peak_rad_s2",
                        "joint_jerk_peak_rad_s3",
                        "commanded_joint_jerk_peak_rad_s3",
                        "tcp_linear_speed_peak_m_s",
                        "tcp_angular_speed_peak_rad_s",
                    ):
                        stat[key] = max(stat[key], float(info.get(key, 0.0)))
                    for key in (
                        "joint_jerk_rms_rad_s3",
                        "commanded_joint_jerk_rms_rad_s3",
                    ):
                        stat[f"{key}_square_sum"] += float(info.get(key, 0.0)) ** 2
                    for key in (
                        "joint_velocity_limiter_fraction",
                        "joint_acceleration_limiter_fraction",
                        "tcp_velocity_limiter_fraction",
                        "joint_position_clip_fraction",
                    ):
                        stat[f"{key}_sum"] += float(info.get(key, 0.0))
                    stat["joint_position_clip_max_rad"] = max(
                        stat["joint_position_clip_max_rad"],
                        float(info.get("joint_position_clip_max_rad", 0.0)),
                    )
                    if dones[i]:
                        episodes += 1
                        stat["action_abs_mean"] /= stat["length"]
                        for key in (
                            "joint_jerk_rms_rad_s3",
                            "commanded_joint_jerk_rms_rad_s3",
                        ):
                            stat[key] = float(np.sqrt(
                                stat.pop(f"{key}_square_sum") / stat["length"]
                            ))
                        for key in (
                            "joint_velocity_limiter_fraction",
                            "joint_acceleration_limiter_fraction",
                            "tcp_velocity_limiter_fraction",
                            "joint_position_clip_fraction",
                        ):
                            stat[key] = stat.pop(f"{key}_sum") / stat["length"]
                        run_step = completed_steps + args.num_envs
                        episode_success = bool(stat["success"])
                        horizon_after_success = bool(
                            episode_success and info.get("timeout", False)
                        )
                        row = {**stat, "episode": episodes,
                               "step": initial_global_step + run_step,
                               "run_step": run_step, "scene": scenes[i],
                               "success": int(episode_success), "terminal_collision": int(info.get("collision", False)), "timeout": int(info.get("timeout", False) and not episode_success), "termination_reason": "success_horizon" if horizon_after_success else info.get("termination_reason", "unknown"), "final_position_m": info["next_rho_position"], "final_orientation_rad": info["next_rho_orientation"], "final_reference_error": reference_error}
                        for flag in (
                            "collision", "obstacle_collision", "self_collision",
                            "environment_collision", "joint_limit",
                        ):
                            row[flag] = int(row[flag])
                        writer.writerow(row); recent.append(row)
                        scenes[i] = stage_scene(args.stage, config)
                        reset_requests[i] = make_contract(args.stage, scenes[i], config)
                # Query endpoint features before resetting any worker. Terminal
                # bootstrap observations must never use the next episode's
                # controller/filter state. Reuse these features next step.
                raw_next_policy_obs = agent.prepare_observations(raw_next_obs, pool)
                next_policy_obs = raw_next_policy_obs.copy()
                if reset_requests:
                    reset_results = scene_validator.reset_many(reset_requests)
                    for i, (reset_observation, reset_info) in reset_results.items():
                        next_obs[i] = reset_observation
                        stats[i] = episode_stats(reset_info)
                    reset_indices = tuple(reset_results)
                    next_policy_obs[list(reset_indices)] = agent.prepare_observations(
                        next_obs[list(reset_indices)], pool, worker_indices=reset_indices,
                    )
                rollout["obs"].append(policy_obs.copy()); rollout["actions"].append(policy_info["raw_actions"]); rollout["std_scale"].append(policy_info["std_scale"]); rollout["logp"].append(logp); rollout["values"].append(values); rollout["rewards"].append(rewards); rollout["residual_penalties"].append(residual_penalties); rollout["composition_penalties"].append(composition_penalties); rollout["clearance_progress_rewards"].append(clearance_progress_rewards); rollout["clearance_guard_penalties"].append(clearance_guard_penalties); rollout["clearance_gate_means"].append(clearance_gate_means); rollout["proximity_costs"].append(proximity_costs); rollout["ungated_proximity_costs"].append(ungated_proximity_costs); rollout["dones"].append(dones); rollout["terminated"].append(terminated_flags); rollout["next_obs"].append(raw_next_policy_obs.copy())
                rollout["executed_actions"].append(actions.copy())
                policy_obs = next_policy_obs
                obs = next_obs; completed_steps += args.num_envs
                if completed_steps >= args.steps: break
            rollout_seconds = time.perf_counter() - rollout_started
            next_obs_rollout = np.asarray(rollout["next_obs"], dtype=np.float32)
            next_values_rollout = agent.predict_values(next_obs_rollout.reshape(-1, agent.obs_dim))
            next_values_rollout = next_values_rollout.reshape(len(next_obs_rollout), args.num_envs)
            rewards = np.asarray(rollout["rewards"], dtype=np.float32); values = np.asarray(rollout["values"], dtype=np.float32); dones = np.asarray(rollout["dones"], dtype=np.float32); terminated = np.asarray(rollout["terminated"], dtype=np.float32)
            gammas = fixed_discount_factors(rewards, agent.gamma)
            adv, value_targets = compute_gae(rewards, values, next_values_rollout, terminated, dones, gammas, agent.gae_lambda)
            batch = {"obs": np.asarray(rollout["obs"], dtype=np.float32).reshape(-1, agent.obs_dim), "actions": np.asarray(rollout["actions"], dtype=np.float32).reshape(-1, action_dim), "std_scale": np.asarray(rollout["std_scale"], dtype=np.float32).reshape(-1, 1), "logp": np.asarray(rollout["logp"], dtype=np.float32).reshape(-1), "advantages": adv.reshape(-1), "returns": value_targets.reshape(-1)}
            # The reference implementation applies its linear schedule after
            # an update.  Scheduling this update from the rollout's starting
            # step is equivalent and preserves the full initial learning rate.
            rollout_start_run_step = completed_steps - len(batch["obs"])
            rollout_start_step = initial_global_step + rollout_start_run_step
            schedule_progress = (
                rollout_start_run_step / max(1.0, float(args.steps))
                if agent.continuation_schedule_active
                else rollout_start_step / max(1.0, float(global_target_steps))
            )
            update_started = time.perf_counter()
            metrics = agent.update(
                batch,
                progress=schedule_progress,
                diagnostic_dir=output / "diagnostics",
                diagnostic_context={"step": initial_global_step + completed_steps,
                                    "run_step": completed_steps, "update": update + 1,
                                    "stage": args.stage, "config": config},
            ); update += 1
            update_seconds = time.perf_counter() - update_started
            training_seconds = rollout_seconds + update_seconds
            def mean(key):
                measured = [r[key] for r in recent if r.get(key) is not None]
                return float(np.mean(measured)) if measured else None
            record = {"step": initial_global_step + completed_steps,
                      "run_step": completed_steps, "update": update, "episodes": episodes,
                      "mean_return_last100": mean("return"), "success_rate_last100": mean("success"), "collision_rate_last100": mean("collision"),
                      "obstacle_collision_rate_last100": mean("obstacle_collision"),
                      "training_diagnostics_mode": config['train'].get('environment_diagnostics', 'full'),
                      "mean_swept_d_min_last100": (None if config['train'].get('environment_diagnostics') == 'minimal'
                                                  else mean("swept_d_min")),
                      "self_collision_rate_last100": mean("self_collision"),
                      "environment_collision_rate_last100": mean("environment_collision"),
                      "mean_length_last100": mean("length"), "mean_reward": float(rewards.mean()), "mean_residual_penalty": float(np.mean(rollout["residual_penalties"])), "mean_composition_penalty": float(np.mean(rollout["composition_penalties"])), "mean_clearance_progress_reward": float(np.mean(rollout["clearance_progress_rewards"])), "mean_clearance_guard_penalty": float(np.mean(rollout["clearance_guard_penalties"])), "mean_clearance_gate": float(np.mean(rollout["clearance_gate_means"])), "mean_proximity_cost": float(np.mean(rollout["proximity_costs"])), "mean_ungated_proximity_cost": float(np.mean(rollout["ungated_proximity_costs"])), "gamma_mean": float(gammas.mean()), "action_abs_mean": float(np.mean(np.abs(batch["actions"]))), "action_abs_max": float(np.max(np.abs(batch["actions"]))), **metrics}
            record.update(
                # With bounded Residuals PPO stores pre-squash latent samples;
                # the public action metrics must describe environment commands.
                action_abs_mean=float(np.mean(np.abs(rollout["executed_actions"]))),
                action_abs_max=float(np.max(np.abs(rollout["executed_actions"]))),
                latent_action_abs_max=float(np.max(np.abs(batch["actions"]))),
                rollout_seconds=float(rollout_seconds),
                update_seconds=float(update_seconds),
                training_steps_per_second=float(len(batch["obs"]) / training_seconds),
                mean_near_penalty=(
                    record["mean_proximity_cost"] + record["mean_clearance_guard_penalty"]
                ),
                proximity_mode=str(config["thesis"]["reward"].get(
                    "reference_proximity_mode", "legacy_base_gated"
                )),
            )
            record.update(scene_validator.metrics())
            process_samples = [
                episode for episode in recent
                if episode.get("process_envelope_minimum_m") is not None
            ]
            record.update(
                near_clearance_source=(
                    "envelope_process_minimum"
                    if config["thesis"]["reward"].get("reference_clearance_process_minimum", False)
                    else "historical"
                ),
                mean_process_envelope_minimum_last100=(
                    float(np.mean([e["process_envelope_minimum_m"] for e in process_samples]))
                    if process_samples else None
                ),
                process_margin_violation_rate_last100=(
                    float(np.mean([e["process_envelope_violating_decisions"] > 0 for e in process_samples]))
                    if process_samples else None
                ),
                mean_process_margin_violation_duration_last100=(
                    float(np.mean([e["process_envelope_below_margin_duration_s"] for e in process_samples]))
                    if process_samples else None
                ),
            )
            updates_file.write(json.dumps(record, allow_nan=False) + "\n"); updates_file.flush(); episodes_csv.flush()
            if metrics["actor_update_rejected"]:
                rejection_directory = output / "diagnostics"
                rejection_directory.mkdir(exist_ok=True)
                rejection = {
                    "step": record["step"],
                    "update": update,
                    "reason": metrics["actor_rejection_reason"],
                    "max_abs_log_ratio": metrics["max_abs_log_ratio"],
                    "max_approx_kl": metrics["max_approx_kl"],
                    "actor_lr": metrics["actor_lr"],
                    "advantage_clip_fraction": metrics["advantage_clip_fraction"],
                    "actor_optimizer_attempts": metrics["actor_optimizer_attempts"],
                    "accepted_actor_steps": metrics["optimizer_steps"],
                }
                rejection_path = rejection_directory / (
                    f"actor_rejection_step_{record['step']:07d}_update_{update:06d}.json"
                )
                rejection_path.write_text(
                    json.dumps(rejection, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if update % args.log_interval == 0:
                swept_text = (
                    "n/a" if record["mean_swept_d_min_last100"] is None
                    else f"{1000.0 * record['mean_swept_d_min_last100']:.1f}mm"
                )
                process_text = (
                    "n/a" if record["mean_process_envelope_minimum_last100"] is None
                    else f"{1000.0 * record['mean_process_envelope_minimum_last100']:.1f}mm"
                )
                print(f"step={record['step']}/{global_target_steps} run_step={completed_steps}/{args.steps} update={update} episodes={episodes} return100={record['mean_return_last100']} success100={record['success_rate_last100']} len100={record['mean_length_last100']} reward={record['mean_reward']:.3f} swept_min100={swept_text} envelope_process_min100={process_text} proximity_mode={record['proximity_mode']} near_penalty={record['mean_near_penalty']:.4f} clearance_progress={record['mean_clearance_progress_reward']:.4f} clearance_guard={record['mean_clearance_guard_penalty']:.4f} residual_penalty={record['mean_residual_penalty']:.4f} composition_penalty={record['mean_composition_penalty']:.4f} clearance_gate={record['mean_clearance_gate']:.3f} proximity_cost/raw={record['mean_proximity_cost']:.3f}/{record['mean_ungated_proximity_cost']:.3f} actor={metrics['actor_loss']:.4f} critic={metrics['critic_loss']:.4f} entropy={metrics['entropy']:.3f} std={metrics['action_std_mean']:.3f} std_ema={metrics['actor_std_ema']:.3f} residual_on={metrics['residual_enabled_fraction']:.3f} residual=({metrics['residual_action_abs_mean']:.4f},{metrics['residual_action_abs_max']:.4f}) action=({record['action_abs_mean']:.4f},{record['action_abs_max']:.4f}) kl={metrics['approx_kl']:.4f} kl_max={metrics['max_approx_kl']:.4f} kl_reject={int(metrics['actor_update_rejected'])} actor_steps={metrics['optimizer_steps']}/{metrics['actor_optimizer_attempts']} critic_steps={metrics['critic_optimizer_steps']} lr=({metrics['actor_lr']:.3g},{metrics['critic_lr']:.3g}) clip={metrics['clip_fraction']:.3f} adv_clip={metrics['advantage_clip_fraction']:.3f} grad=({metrics['actor_grad_norm']:.2f},{metrics['critic_grad_norm']:.2f}) time=({record['rollout_seconds']:.2f},{record['update_seconds']:.2f}) steps/s={record['training_steps_per_second']:.1f}", flush=True)
            if metrics["kl_early_stopped"]:
                if metrics["actor_rejection_reason"] == "target_kl":
                    rejection_detail = (
                        f"kl={metrics['max_approx_kl']:.6g} > {kl_stop:.6g}"
                    )
                else:
                    rejection_detail = (
                        f"max_abs_log_ratio={metrics['max_abs_log_ratio']:.6g} "
                        f"> {agent.max_abs_log_ratio:.6g}"
                    )
                print(f"Actor early stop: reason={metrics['actor_rejection_reason']} "
                      f"update={update} epoch={metrics['stop_epoch']} "
                      f"{rejection_detail}; "
                      f"Actor proposal rolled back; actor_lr={metrics['actor_lr']:.6g}; "
                      "Critic completed its independent update", flush=True)
            if record["step"] - last_checkpoint_step >= int(config["train"]["save_interval"]):
                save_checkpoint()
                last_checkpoint_step = record["step"]
    except Exception as error:
        failed = True
        if isinstance(error, PPONumericalError):
            diagnostic_path = error.diagnostic_path
        else:
            # Also retain partial rollouts for failures before agent.update().
            directory = output / "diagnostics"
            directory.mkdir(exist_ok=True)
            diagnostic_path = directory / f"trainer_failure_step_{completed_steps:07d}.pt"
            torch.save({"error": repr(error), "traceback": traceback.format_exc(),
                        "step": initial_global_step + completed_steps,
                        "run_step": completed_steps, "update": update, "config": config,
                        "obs": obs, "rollout": rollout, "agent": agent.state_dict()}, diagnostic_path)
        print(f"Training stopped: {error}\nDiagnostic saved: {diagnostic_path}\n"
              "No failure checkpoint will overwrite a valid checkpoint.", file=sys.stderr, flush=True)
        raise
    finally:
        try:
            if not failed:
                save_checkpoint()
        finally:
            episodes_csv.close(); updates_file.close()
            try:
                if prefetch is not None:
                    prefetch.close()
            finally:
                pool.close()
    (output / "summary.json").write_text(json.dumps({"algorithm": "PPO", "stage": args.stage,
        "simulation": simulation_metadata(config),
        "steps": initial_global_step + completed_steps, "global_step": initial_global_step + completed_steps,
        "run_steps": completed_steps, "episodes": episodes,
        "mean_return_last100": float(np.mean([r["return"] for r in recent])) if recent else None}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
