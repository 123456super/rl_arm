#!/usr/bin/env python3
"""PPO trainer for the thesis reaching task.

This is the on-policy PPO trainer for the thesis reaching task.
"""

from __future__ import annotations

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
from rl_risk_sac.envs.target_scene_prefetch import (
    TargetScenePrefetch,
)
from rl_risk_sac.envs.scene_reset import GeneratedSceneResetter
from rl_risk_sac.tasks.reference_reaching import (
    composition_saturation_penalty,
    residual_action_penalty,
)
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.simulation import simulation_metadata, warn_checkpoint_engine

from rl_risk_sac.training.ppo_support import (
    compute_gae,
    fixed_discount_factors,
    policy_sampling_fraction,
    apply_resume_learning_rate_overrides,
    capture_random_state,
    restore_random_state,
    stage_scene,
    make_contract,
)
from rl_risk_sac.training.episode_statistics import (
    episode_stats,
    episode_csv_fields,
    training_update_record,
)

from rl_risk_sac.training.configuration import (
    parse_training_arguments,
    configure_training,
)

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    args = parse_training_arguments()
    config = configure_training(load_config(ROOT / args.config), args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_name = (
        args.run_name
        or f"{datetime.now():%Y%m%d_%H%M%S}_{args.stage}_ppo_seed{args.seed}"
    )
    output = ROOT / args.output_dir / run_name

    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
        ThesisHomotopyEnv,
    )

    template = ThesisHomotopyEnv(config)
    obs_dim = int(template.observation_space.shape[0])
    action_dim = int(template.action_space.shape[0])
    template.close()
    agent = ThesisPPOAgent(obs_dim, action_dim, config)
    resume_payload = None
    initial_global_step = 0
    if args.resume:
        resume_payload = torch.load(
            args.resume, map_location=agent.device, weights_only=False
        )
        warn_checkpoint_engine(resume_payload)
        if args.reset_scene_prefetch:
            resume_payload.pop("scene_prefetch", None)
            resume_payload["recent_episodes"] = []
            print(
                "Discarding saved scene prefetch and rolling episode statistics; "
                "new scenes use the current configuration. Model, optimizers "
                "and random states are retained.",
                flush=True,
            )
        agent.load_state_dict(
            resume_payload["agent"] if "agent" in resume_payload else resume_payload
        )
        apply_resume_learning_rate_overrides(
            agent, actor_lr=args.actor_lr, critic_lr=args.critic_lr
        )
        resumed_actor_lr, resumed_critic_lr = agent.configure_continuation_schedule()
        if isinstance(resume_payload, dict):
            initial_global_step = int(
                resume_payload.get("global_step", resume_payload.get("step", 0))
            )
    if args.initialize_from_stage_checkpoint:
        initialization_payload = torch.load(
            args.initialize_from_stage_checkpoint,
            map_location=agent.device,
            weights_only=False,
        )
        warn_checkpoint_engine(initialization_payload)
        initialization_state = (
            initialization_payload["agent"]
            if "agent" in initialization_payload
            else initialization_payload
        )
        agent.initialize_from_stage_checkpoint(
            initialization_state, action_std=args.initial_action_std
        )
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
    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    seeds = [args.seed + i * 9973 for i in range(args.num_envs)]
    affinity_enabled = bool(config.get("train", {}).get("cpu_affinity", False))
    configured_cpu_ids = config.get("train", {}).get("cpu_ids")
    cpu_ids = None
    if affinity_enabled:
        if configured_cpu_ids is None:
            raise ValueError("train.cpu_ids is required when cpu_affinity is enabled")
        cpu_ids = [int(value) for value in configured_cpu_ids[: args.num_envs]]
        if len(cpu_ids) != args.num_envs or len(set(cpu_ids)) != len(cpu_ids):
            raise ValueError(
                "train.cpu_ids must contain at least one unique CPU per environment"
            )
    pool = ParallelThesisEnvPool(
        config,
        seeds,
        cpu_ids=cpu_ids,
        step_info_keys=(
            "training_diagnostics_mode",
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
            "route_lateral_min_m",
            "route_lateral_max_m",
            "route_vertical_deviation_min_m",
            "route_vertical_deviation_max_m",
            "selected_avoidance_route",
        ),
    )
    pool.set_training_diagnostics(
        config["train"].get("environment_diagnostics", "full")
    )
    prefetch = None
    scene_validator = GeneratedSceneResetter(
        pool, config["train"].get("scene_reset_max_attempts", 16)
    )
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
        previous_reward = (
            resume_payload.get("config", {}).get("thesis", {}).get("reward", {})
        )
        current_reward = config["thesis"]["reward"]
        previous_engine = (
            resume_payload.get("config", {})
            .get("thesis", {})
            .get("simulation_backend", "pybullet")
        )
        if previous_reward == current_reward and previous_engine == "mujoco":
            recent.extend(resume_payload.get("recent_episodes", []))
        else:
            print(
                "Reward or physics backend changed; clearing old rolling episode statistics "
                "so return100 contains only the current experiment.",
                flush=True,
            )
    episodes_csv = (output / "episodes.csv").open("w", newline="", encoding="utf-8")
    fields = episode_csv_fields()
    writer = csv.DictWriter(episodes_csv, fieldnames=fields)
    writer.writeheader()
    updates_file = (output / "updates.jsonl").open("w", encoding="utf-8")
    failed = False
    rollout = {}
    kl_stop = None if agent.target_kl is None else 1.5 * agent.target_kl
    print(
        f"Training diagnostics={config['train'].get('environment_diagnostics', 'full')} "
        "(minimal: physical-mesh sweeps and handcrafted TTC/risk/cost are unmeasured; "
        "process-envelope gaps and real contacts remain per-substep)",
        flush=True,
    )
    print(
        f"PPO mode=reference_ppo epochs={agent.epochs} "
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
        f"{agent._continuation_critic_lr_start if agent.continuation_schedule_active else None})",
        flush=True,
    )
    motion = config["thesis"]["joint_motion_controller"]
    print(f"Simulation={simulation_metadata(config)}", flush=True)
    print(
        f"Controller enabled={motion['enabled']} "
        f"frequency_hz={motion['real_control_frequency_hz']} "
        f"position_gain={motion['position_gain_s_inv']} "
        f"velocity_deg_s={np.rad2deg(motion['joint_velocity_limits_rad_s']).tolist()} "
        f"acceleration_deg_s2={np.rad2deg(motion['joint_acceleration_limits_rad_s2']).tolist()} "
        f"smoothing={motion['trajectory_smoothing']['enabled']}",
        flush=True,
    )

    def save_checkpoint():
        agent.validate_training_state()
        prefetch_state = None if prefetch is None else prefetch.state_dict()
        global_step = initial_global_step + completed_steps
        path = output / "checkpoints" / f"step_{global_step:07d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "agent": agent.state_dict(),
                "step": global_step,
                "simulation": simulation_metadata(config),
                "global_step": global_step,
                "run_step": completed_steps,
                "stage": args.stage,
                "config": config,
                "update": update,
                "episodes": episodes,
                "recent_episodes": list(recent),
                "random_state": capture_random_state(pool),
                "scene_prefetch": prefetch_state,
            },
            temporary,
        )
        temporary.replace(path)

    last_checkpoint_step = initial_global_step

    try:
        if config["train"].get("target_scene_prefetch", {}).get("enabled", False):
            prefetch = TargetScenePrefetch(
                pool,
                config,
                state=(
                    None
                    if resume_payload is None
                    else resume_payload.get("scene_prefetch")
                ),
                checkpoint_config=(
                    None if resume_payload is None else resume_payload.get("config")
                ),
            )
            scene_validator = prefetch
            print(
                f"Target scene prefetch workers={prefetch.workers} capacity={prefetch.capacity} "
                f'cpu_ids={prefetch.settings["cpu_ids"]} streams={prefetch.scenes} '
                f"block_size={prefetch.block_size} fresh_certified_scenes=True "
                f"format={prefetch.FORMAT}",
                flush=True,
            )
        reset = scene_validator.reset_many(
            {
                i: make_contract(args.stage, scenes[i], config)
                for i in range(args.num_envs)
            }
        )
        stats = {}
        for i, (value, info) in reset.items():
            obs[i] = value
            stats[i] = episode_stats(info)
        policy_obs = agent.prepare_observations(obs, pool)
        while completed_steps < args.steps:
            rollout_started = time.perf_counter()
            T = min(
                args.rollout_length,
                max(
                    1,
                    (args.steps - completed_steps + args.num_envs - 1) // args.num_envs,
                ),
            )
            rollout = {
                k: []
                for k in (
                    "obs",
                    "actions",
                    "executed_actions",
                    "std_scale",
                    "logp",
                    "values",
                    "rewards",
                    "residual_penalties",
                    "composition_penalties",
                    "clearance_progress_rewards",
                    "clearance_guard_penalties",
                    "clearance_gate_means",
                    "proximity_costs",
                    "ungated_proximity_costs",
                    "dones",
                    "terminated",
                    "next_obs",
                )
            }
            for _ in range(T):
                episode_fraction = policy_sampling_fraction(
                    episodes,
                    args.steps,
                    config["thesis"]["horizon"],
                    minimum=(
                        float(config["train"].get("resume_episode_fraction_min", 0.0))
                        if args.resume
                        else 0.0
                    ),
                )
                actions, logp, values, policy_info = agent.act(
                    policy_obs,
                    episode_fraction=episode_fraction,
                )
                step_actions = {i: actions[i] for i in range(args.num_envs)}
                result = pool.step_many(step_actions)
                next_obs = np.empty_like(obs)
                raw_next_obs = np.empty_like(obs)
                rewards = np.zeros(args.num_envs)
                dones = np.zeros(args.num_envs, dtype=np.float32)
                residual_penalties = np.zeros(args.num_envs, dtype=np.float32)
                composition_penalties = np.zeros(args.num_envs, dtype=np.float32)
                clearance_progress_rewards = np.zeros(args.num_envs, dtype=np.float32)
                clearance_guard_penalties = np.zeros(args.num_envs, dtype=np.float32)
                clearance_gate_means = np.zeros(args.num_envs, dtype=np.float32)
                proximity_costs = np.zeros(args.num_envs, dtype=np.float32)
                ungated_proximity_costs = np.zeros(args.num_envs, dtype=np.float32)
                terminated_flags = np.zeros(args.num_envs, dtype=np.float32)
                reset_requests = {}
                for i, (
                    nobs,
                    reward,
                    _cost,
                    terminated,
                    truncated,
                    info,
                ) in result.items():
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
                            reward_config["reference_residual_penalty_clearance_full_m"]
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
                    next_obs[i] = nobs
                    rewards[i] = reward
                    terminated_flags[i] = float(terminated)
                    dones[i] = float(terminated or truncated)
                    stat = stats[i]
                    stat["return"] += reward
                    stat["length"] += 1
                    stat["collision"] |= bool(info.get("collision", False))
                    stat["obstacle_collision"] |= bool(
                        info.get("obstacle_collision", False)
                    )
                    stat["self_collision"] |= bool(info.get("self_collision", False))
                    stat["environment_collision"] |= bool(
                        info.get("environment_collision", False)
                    )
                    stat["joint_limit"] |= bool(info.get("joint_limit", False))
                    if stat.get("target_scene_family") is not None:
                        stat["target_scene_entry_crossed"] = bool(
                            info.get("target_scene_entry_crossed", False)
                        )
                    # Preserve the old episode-success meaning (the threshold
                    # was reached at least once) now that a hit no longer ends
                    # the episode immediately.
                    stat["success"] |= bool(info.get("success", False))
                    reference_error = float(info["reference_error"])
                    stat["best_position_m"] = min(
                        stat["best_position_m"], info["next_rho_position"]
                    )
                    stat["best_orientation_rad"] = min(
                        stat["best_orientation_rad"], info["next_rho_orientation"]
                    )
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
                    swept_value = info.get("swept_d_min")
                    if swept_value is not None:
                        stat["swept_d_min"] = (
                            float(swept_value)
                            if stat["swept_d_min"] is None
                            else min(stat["swept_d_min"], float(swept_value))
                        )
                    for key in (
                        "process_envelope_minimum_m",
                        "endpoint_envelope_minimum_m",
                    ):
                        value = info.get(key)
                        if value is not None:
                            stat[key] = (
                                float(value)
                                if stat[key] is None
                                else min(stat[key], float(value))
                            )
                    duration = float(
                        info.get("process_envelope_below_margin_duration_s", 0.0)
                    )
                    stat["process_envelope_below_margin_duration_s"] += duration
                    process_gap = info.get("process_envelope_minimum_m")
                    stat["process_envelope_violating_decisions"] += int(
                        process_gap is not None
                        and process_gap
                        < config["thesis"]["reward"][
                            "reference_clearance_guard_distance_m"
                        ]
                    )
                    stat["tcp_path_penalty_sum"] += float(
                        info.get("reference_tcp_path_penalty", 0.0)
                    )
                    for key in (
                        "tcp_path_length_m",
                        "joint_path_length_rad",
                        "direct_tcp_distance_m",
                        "tcp_path_efficiency_ratio",
                        "route_lateral_min_m",
                        "route_lateral_max_m",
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
                    stat["terminal_reward_sum" if dones[i] else "dense_reward_sum"] += (
                        reward - self_penalty
                    )
                    stat["joint_limit_violation_max_rad"] = max(
                        stat["joint_limit_violation_max_rad"],
                        info.get("joint_limit_violation_max_rad", 0.0),
                    )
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
                            stat[key] = float(
                                np.sqrt(stat.pop(f"{key}_square_sum") / stat["length"])
                            )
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
                        row = {
                            **stat,
                            "episode": episodes,
                            "step": initial_global_step + run_step,
                            "run_step": run_step,
                            "scene": scenes[i],
                            "success": int(episode_success),
                            "terminal_collision": int(info.get("collision", False)),
                            "timeout": int(
                                info.get("timeout", False) and not episode_success
                            ),
                            "termination_reason": (
                                "success_horizon"
                                if horizon_after_success
                                else info.get("termination_reason", "unknown")
                            ),
                            "final_position_m": info["next_rho_position"],
                            "final_orientation_rad": info["next_rho_orientation"],
                            "final_reference_error": reference_error,
                        }
                        for flag in (
                            "collision",
                            "obstacle_collision",
                            "self_collision",
                            "environment_collision",
                            "joint_limit",
                        ):
                            row[flag] = int(row[flag])
                        writer.writerow(row)
                        recent.append(row)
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
                        next_obs[list(reset_indices)],
                        pool,
                        worker_indices=reset_indices,
                    )
                rollout["obs"].append(policy_obs.copy())
                rollout["actions"].append(policy_info["raw_actions"])
                rollout["std_scale"].append(policy_info["std_scale"])
                rollout["logp"].append(logp)
                rollout["values"].append(values)
                rollout["rewards"].append(rewards)
                rollout["residual_penalties"].append(residual_penalties)
                rollout["composition_penalties"].append(composition_penalties)
                rollout["clearance_progress_rewards"].append(clearance_progress_rewards)
                rollout["clearance_guard_penalties"].append(clearance_guard_penalties)
                rollout["clearance_gate_means"].append(clearance_gate_means)
                rollout["proximity_costs"].append(proximity_costs)
                rollout["ungated_proximity_costs"].append(ungated_proximity_costs)
                rollout["dones"].append(dones)
                rollout["terminated"].append(terminated_flags)
                rollout["next_obs"].append(raw_next_policy_obs.copy())
                rollout["executed_actions"].append(actions.copy())
                policy_obs = next_policy_obs
                obs = next_obs
                completed_steps += args.num_envs
                if completed_steps >= args.steps:
                    break
            rollout_seconds = time.perf_counter() - rollout_started
            next_obs_rollout = np.asarray(rollout["next_obs"], dtype=np.float32)
            next_values_rollout = agent.predict_values(
                next_obs_rollout.reshape(-1, agent.obs_dim)
            )
            next_values_rollout = next_values_rollout.reshape(
                len(next_obs_rollout), args.num_envs
            )
            rewards = np.asarray(rollout["rewards"], dtype=np.float32)
            values = np.asarray(rollout["values"], dtype=np.float32)
            dones = np.asarray(rollout["dones"], dtype=np.float32)
            terminated = np.asarray(rollout["terminated"], dtype=np.float32)
            gammas = fixed_discount_factors(rewards, agent.gamma)
            adv, value_targets = compute_gae(
                rewards,
                values,
                next_values_rollout,
                terminated,
                dones,
                gammas,
                agent.gae_lambda,
            )
            batch = {
                "obs": np.asarray(rollout["obs"], dtype=np.float32).reshape(
                    -1, agent.obs_dim
                ),
                "actions": np.asarray(rollout["actions"], dtype=np.float32).reshape(
                    -1, action_dim
                ),
                "std_scale": np.asarray(rollout["std_scale"], dtype=np.float32).reshape(
                    -1, 1
                ),
                "logp": np.asarray(rollout["logp"], dtype=np.float32).reshape(-1),
                "advantages": adv.reshape(-1),
                "returns": value_targets.reshape(-1),
            }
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
                diagnostic_context={
                    "step": initial_global_step + completed_steps,
                    "run_step": completed_steps,
                    "update": update + 1,
                    "stage": args.stage,
                    "config": config,
                },
            )
            update += 1
            update_seconds = time.perf_counter() - update_started
            record = training_update_record(
                step=initial_global_step + completed_steps,
                run_step=completed_steps,
                update=update,
                episodes=episodes,
                recent=recent,
                config=config,
                rewards=rewards,
                rollout=rollout,
                gammas=gammas,
                batch=batch,
                metrics=metrics,
                rollout_seconds=rollout_seconds,
                update_seconds=update_seconds,
                scene_metrics=scene_validator.metrics,
            )
            updates_file.write(json.dumps(record, allow_nan=False) + "\n")
            updates_file.flush()
            episodes_csv.flush()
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
                    "n/a"
                    if record["mean_swept_d_min_last100"] is None
                    else f"{1000.0 * record['mean_swept_d_min_last100']:.1f}mm"
                )
                process_text = (
                    "n/a"
                    if record["mean_process_envelope_minimum_last100"] is None
                    else f"{1000.0 * record['mean_process_envelope_minimum_last100']:.1f}mm"
                )
                print(
                    f"step={record['step']}/{global_target_steps} run_step={completed_steps}/{args.steps} update={update} episodes={episodes} return100={record['mean_return_last100']} success100={record['success_rate_last100']} len100={record['mean_length_last100']} reward={record['mean_reward']:.3f} swept_min100={swept_text} envelope_process_min100={process_text} proximity_mode={record['proximity_mode']} near_penalty={record['mean_near_penalty']:.4f} clearance_progress={record['mean_clearance_progress_reward']:.4f} clearance_guard={record['mean_clearance_guard_penalty']:.4f} residual_penalty={record['mean_residual_penalty']:.4f} composition_penalty={record['mean_composition_penalty']:.4f} clearance_gate={record['mean_clearance_gate']:.3f} proximity_cost/raw={record['mean_proximity_cost']:.3f}/{record['mean_ungated_proximity_cost']:.3f} actor={metrics['actor_loss']:.4f} critic={metrics['critic_loss']:.4f} entropy={metrics['entropy']:.3f} std={metrics['action_std_mean']:.3f} std_ema={metrics['actor_std_ema']:.3f} residual_on={metrics['residual_enabled_fraction']:.3f} residual=({metrics['residual_action_abs_mean']:.4f},{metrics['residual_action_abs_max']:.4f}) action=({record['action_abs_mean']:.4f},{record['action_abs_max']:.4f}) kl={metrics['approx_kl']:.4f} kl_max={metrics['max_approx_kl']:.4f} kl_reject={int(metrics['actor_update_rejected'])} actor_steps={metrics['optimizer_steps']}/{metrics['actor_optimizer_attempts']} critic_steps={metrics['critic_optimizer_steps']} lr=({metrics['actor_lr']:.3g},{metrics['critic_lr']:.3g}) clip={metrics['clip_fraction']:.3f} adv_clip={metrics['advantage_clip_fraction']:.3f} grad=({metrics['actor_grad_norm']:.2f},{metrics['critic_grad_norm']:.2f}) time=({record['rollout_seconds']:.2f},{record['update_seconds']:.2f}) steps/s={record['training_steps_per_second']:.1f}",
                    flush=True,
                )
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
                print(
                    f"Actor early stop: reason={metrics['actor_rejection_reason']} "
                    f"update={update} epoch={metrics['stop_epoch']} "
                    f"{rejection_detail}; "
                    f"Actor proposal rolled back; actor_lr={metrics['actor_lr']:.6g}; "
                    "Critic completed its independent update",
                    flush=True,
                )
            if record["step"] - last_checkpoint_step >= int(
                config["train"]["save_interval"]
            ):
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
            diagnostic_path = (
                directory / f"trainer_failure_step_{completed_steps:07d}.pt"
            )
            torch.save(
                {
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                    "step": initial_global_step + completed_steps,
                    "run_step": completed_steps,
                    "update": update,
                    "config": config,
                    "obs": obs,
                    "rollout": rollout,
                    "agent": agent.state_dict(),
                },
                diagnostic_path,
            )
        print(
            f"Training stopped: {error}\nDiagnostic saved: {diagnostic_path}\n"
            "No failure checkpoint will overwrite a valid checkpoint.",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        try:
            if not failed:
                save_checkpoint()
        finally:
            episodes_csv.close()
            updates_file.close()
            try:
                if prefetch is not None:
                    prefetch.close()
            finally:
                pool.close()
    (output / "summary.json").write_text(
        json.dumps(
            {
                "algorithm": "PPO",
                "stage": args.stage,
                "simulation": simulation_metadata(config),
                "steps": initial_global_step + completed_steps,
                "global_step": initial_global_step + completed_steps,
                "run_steps": completed_steps,
                "episodes": episodes,
                "mean_return_last100": (
                    float(np.mean([r["return"] for r in recent])) if recent else None
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
