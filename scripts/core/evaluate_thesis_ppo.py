#!/usr/bin/env python3
"""Deterministically evaluate an S0, S1, or S2 thesis PPO checkpoint."""

from __future__ import annotations
import argparse
from contextlib import ExitStack
import csv
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.risk.rl_gate import load_gate_for_environment
from rl_risk_sac.deployment import (
    load_evaluation_config,
    DeploymentTask,
    deterministic_policy_candidates,
    select_gate_actions,
    task_success_criterion,
)
from rl_risk_sac.tasks.reference_reaching import (
    composition_saturation_penalty,
    residual_action_penalty,
)
from rl_risk_sac.simulation import warn_checkpoint_engine

from rl_risk_sac.evaluation.statistics import (
    new_stats,
    metric,
    rates,
    grouped_report,
    update_episode_statistics,
    finish_episode_statistics,
)
from rl_risk_sac.evaluation.reporting import (
    build_evaluation_report,
    save_evaluation_report,
)

ROOT = Path(__file__).resolve().parents[2]


def load_evaluation_checkpoint(agent: ThesisPPOAgent, state: dict, **kwargs) -> str:
    """Load the stage's explicit policy/input contract without silent migration."""
    return load_policy_for_evaluation(agent, state, **kwargs)


def episode_contract(scene: str) -> dict[str, object]:
    return {"scene": scene, "terminate_on_success": False}


def append_episode_progress(stream, row: dict, writer=None):
    """Persist completed episodes even if a later reset or rollout fails."""
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    stream.flush()
    return writer


def evaluation_cpu_ids(
    config: dict, num_envs: int, override: list[int] | None
) -> list[int] | None:
    """Choose worker affinity only; never modify saved physics/policy settings."""
    if override is not None:
        if len(override) != num_envs or len(set(override)) != num_envs:
            raise ValueError("--cpu-ids must contain one distinct CPU per environment")
        available = (
            set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        )
        if any(
            (
                cpu < 0 or (available is not None and cpu not in available)
                for cpu in override
            )
        ):
            raise ValueError("--cpu-ids contains an unavailable CPU")
        return list(override)
    if config.get("train", {}).get("cpu_affinity", False):
        configured = config["train"].get("cpu_ids")
        if configured is not None and len(configured) >= num_envs:
            return [int(value) for value in configured[:num_envs]]
    return None


def scene_schedule(
    config: dict, stage: str, selection: str, episodes: int, seed: int
) -> list[str]:
    if selection != "mixture":
        return [selection] * episodes
    probabilities = config["thesis"]["scene_mixture"][stage]
    scenes = tuple(probabilities)
    weights = np.asarray([probabilities[item] for item in scenes], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    return [str(item) for item in rng.choice(scenes, size=episodes, p=weights)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--allow-stage-transfer",
        action="store_true",
        help="Explicitly initialize S2 evaluation from compatible S1 weights; no training.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional evaluation configuration applied after the checkpoint configuration; intended for controlled execution-layer ablations.",
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print completed episode counts at this interval; 0 disables progress logs.",
    )
    parser.add_argument(
        "--cpu-ids",
        type=int,
        nargs="+",
        help="Execution-only worker CPU affinity override, one CPU per environment.",
    )
    parser.add_argument(
        "--reset-prefetch-cpu-ids",
        type=int,
        nargs="+",
        help="Independent background CPUs for exact fixed-seed target scene generation.",
    )
    parser.add_argument("--reset-prefetch-capacity", type=int, default=24)
    parser.add_argument("--seed", type=int, default=41001)
    parser.add_argument("--stage", choices=("s0", "s1", "s2"))
    parser.add_argument(
        "--scene",
        choices=("mixture", "none", "static", "dynamic", "hybrid"),
        default="mixture",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Execute only this checkpoint's frozen Base; never evaluate Residual.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--hardware-config', type=Path,
        help='Simulation only: apply reviewed hardware motion limits after strict gate validation; preserve training input scales.')
    parser.add_argument('--neural-steps', type=int,
        help='Simulation hardware-parameter evaluation budget; preserves original scene reference and gate time encoding.')
    parser.add_argument(
        "--rl-gate-checkpoint",
        type=Path,
        help="Deterministic PPO gate: pure Base or full Base+Residual; replaces legacy handoffs.",
    )
    parser.add_argument(
        "--terminal-lqr",
        action="store_true",
        help="Enable local LQR precision refinement after policy/gate selection.",
    )
    parser.add_argument(
        "--terminal-lqr-config",
        type=Path,
        help="TerminalLQRSettings YAML; supplying it enables refinement.",
    )
    args = parser.parse_args()
    if args.neural_steps is not None and (not args.hardware_config or args.neural_steps < 1):
        parser.error('--neural-steps requires --hardware-config and a positive budget')
    from dataclasses import asdict
    from rl_risk_sac.envs.terminal_lqr import load_terminal_lqr_settings, LQR_INFO_KEYS

    lqr_settings = (
        load_terminal_lqr_settings(args.terminal_lqr_config)
        if args.terminal_lqr or args.terminal_lqr_config
        else None
    )
    if args.reset_prefetch_cpu_ids:
        if args.scene not in {"static", "hybrid"} or args.reset_prefetch_capacity < max(
            args.num_envs, len(args.reset_prefetch_cpu_ids)
        ):
            parser.error(
                "reset prefetch requires static/hybrid target scenes and capacity >= foreground/background worker counts"
            )
    if args.rl_gate_checkpoint:
        if args.base_only:
            parser.error("RL gate and --base-only are mutually exclusive")
    if args.episodes < 1 or args.num_envs < 1:
        parser.error("episodes and num-envs must be positive")
    if args.progress_every < 0:
        parser.error("progress-every must be non-negative")
    output = args.output.resolve()
    partial_output = output.with_suffix(".partial.csv")
    for existing in (output, output.with_suffix(".csv"), partial_output):
        if existing.exists():
            raise FileExistsError(existing)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    warn_checkpoint_engine(payload)
    if not isinstance(payload, dict) or "config" not in payload:
        raise ValueError("checkpoint must contain its training config")
    saved_config = deepcopy(payload["config"])
    checkpoint_stage = str(
        payload.get("stage", saved_config["thesis"].get("stage", ""))
    ).lower()
    stage = args.stage or checkpoint_stage
    if stage not in {"s0", "s1", "s2"}:
        raise ValueError(f"invalid checkpoint stage {stage!r}")
    if args.rl_gate_checkpoint and stage != "s1":
        parser.error("RL gate requires --stage s1")
    episode_seeds = list(range(args.seed, args.seed + args.episodes))
    config = load_evaluation_config(payload, stage, args.seed, args.device, args.config)
    if (
        args.rl_gate_checkpoint
        and args.scene != "static"
        and (not config["thesis"].get("target_dynamic", {}).get("enabled", False))
    ):
        parser.error(
            "dynamic RL gate evaluation requires the explicit target_dynamic configuration"
        )
    scheduled_scenes = scene_schedule(
        config, stage, args.scene, args.episodes, args.seed
    )
    if args.reset_prefetch_cpu_ids:
        if not config["thesis"].get("target_scenes", {}).get("enabled", False):
            parser.error("reset prefetch requires target_scenes")
        background_cpus = args.reset_prefetch_cpu_ids
        if len(set(background_cpus)) != len(background_cpus) or not set(
            background_cpus
        ) <= set(os.sched_getaffinity(0)):
            parser.error("background CPU IDs must be distinct and available")
    if stage == "s0" and any((scene != "none" for scene in scheduled_scenes)):
        raise ValueError("S0 evaluation supports only obstacle-free scenes")
    if any((scene in {"dynamic", "hybrid"} for scene in scheduled_scenes)):
        prediction = config["thesis"]["dynamic_prediction"]
        if not prediction["enabled"] or not prediction["checkpoint"]:
            raise ValueError("dynamic evaluation requires an enabled LSTM checkpoint")
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
        ThesisHomotopyEnv,
    )

    if args.rl_gate_checkpoint:
        config["thesis"]["terminate_on_collision"] = True
    template = ThesisHomotopyEnv(config)
    obs_dim = int(template.observation_space.shape[0])
    action_dim = int(template.action_space.shape[0])
    prediction_times = template.dynamic_prediction_times.tolist()
    rl_gate, rl_gate_settings = (
        load_gate_for_environment(args.rl_gate_checkpoint, template, checkpoint)
        if args.rl_gate_checkpoint
        else (None, None)
    )
    if args.hardware_config:
        from rl_risk_sac.hardware.config import load_hardware_config
        from rl_risk_sac.evaluation.hardware_parameters import apply_hardware_parameters
        hardware = load_hardware_config(args.hardware_config)
        lqr_settings = apply_hardware_parameters(config, hardware, lqr_settings,
                                                neural_steps=args.neural_steps)
        print('[eval] Simulation hardware limits: neural=5 deg/s,20 deg/s^2; '
              'LQR=1 deg/s,5 deg/s^2; mover=0.01 m/s; saved input scales retained', flush=True)
        print(f"[eval] Neural budget={config['thesis']['horizon']} steps "
              f"({config['thesis']['horizon']*hardware.policy_dt_s:g} s); "
              'scene reference and gate time encoding retain their original horizon', flush=True)
    task_horizon = int(config['thesis']['horizon'])
    template.close()
    agent = ThesisPPOAgent(obs_dim, action_dim, config)
    checkpoint_load_mode = load_evaluation_checkpoint(
        agent,
        payload["agent"] if "agent" in payload else payload,
        allow_stage_transfer=args.allow_stage_transfer,
    )
    checkpoint_step = int(payload.get("global_step", payload.get("step", 0)))
    del payload
    import gc

    gc.collect()
    if os.name == "posix":
        import ctypes

        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)
    cpu_ids = evaluation_cpu_ids(config, args.num_envs, args.cpu_ids)
    if args.reset_prefetch_cpu_ids and (
        cpu_ids is None or set(cpu_ids) & set(args.reset_prefetch_cpu_ids)
    ):
        parser.error(
            "prefetch needs explicit foreground CPUs disjoint from background CPUs"
        )
    worker_seeds = [args.seed + index * 9973 for index in range(args.num_envs)]
    info_keys = (
        "collision",
        "obstacle_collision",
        "self_collision",
        "environment_collision",
        "joint_limit",
        "success",
        "obstacle_count",
        "obstacle_layout",
        "reference_error",
        "target_scene_entry_crossed",
        "next_rho_position",
        "next_rho_orientation",
        "timeout",
        "termination_reason",
        "d_min",
        "swept_d_min",
        "swept_clearance_queries",
        "goal_error_norm",
        "orientation_error_norm",
        "executed_substeps",
        "process_envelope_minimum_m",
        "endpoint_envelope_minimum_m",
        "process_envelope_below_margin_duration_s",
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
    )
    rows: list[dict[str, object]] = []
    if lqr_settings is not None:
        info_keys += LQR_INFO_KEYS
    next_episode_id = 0
    active_episode_ids: dict[int, int] = {}
    observations = np.zeros((args.num_envs, obs_dim), dtype=np.float32)
    current_position_errors = np.full(args.num_envs, np.inf, dtype=np.float32)
    stats: dict[int, dict[str, object]] = {}
    tasks = {}
    reward_config = config["thesis"]["reward"]
    started = perf_counter()
    progress_writer = None
    print(f"[eval] completed episodes will be saved to {partial_output}", flush=True)
    prefetch_metrics = None
    with ExitStack() as stack:
        progress_stream = stack.enter_context(
            partial_output.open("x", newline="", encoding="utf-8")
        )
        pool = stack.enter_context(
            ParallelThesisEnvPool(
                config, worker_seeds, cpu_ids=cpu_ids, step_info_keys=info_keys
            )
        )
        if lqr_settings is not None:
            pool.configure_terminal_lqr(asdict(lqr_settings))
        reset_pool = pool
        if args.reset_prefetch_cpu_ids:
            from rl_risk_sac.envs.evaluation_scene_prefetch import (
                EvaluationScenePrefetch,
            )

            reset_pool = EvaluationScenePrefetch(
                pool,
                config,
                zip(scheduled_scenes, episode_seeds),
                cpu_ids=args.reset_prefetch_cpu_ids,
                capacity=args.reset_prefetch_capacity,
            )
            stack.callback(reset_pool.close)
        requests = {}
        reset_seeds = {}
        initial_workers = min(args.num_envs, args.episodes)
        for worker in range(initial_workers):
            active_episode_ids[worker] = next_episode_id
            requests[worker] = episode_contract(scheduled_scenes[next_episode_id])
            reset_seeds[worker] = episode_seeds[next_episode_id]
            next_episode_id += 1
        resets = reset_pool.reset_many(requests, seeds=reset_seeds)
        for worker, (observation, info) in resets.items():
            observations[worker] = observation
            current_position_errors[worker] = float(info["goal_error_norm"])
            stats[worker] = new_stats(info)
            tasks[worker] = DeploymentTask(
                observation,
                info,
                task_horizon,
                rl_gate_settings,
                lqr_enabled=lqr_settings is not None,
            )
        while len(rows) < args.episodes:
            all_workers = tuple(active_episode_ids)
            workers = tuple(
                (
                    w
                    for w in all_workers
                    if not stats[w].get("terminal_lqr_task_success", False)
                )
            )
            if workers:
                raw = observations[list(workers)]
                if args.base_only:
                    actions = agent.predict_base_actions(raw)
                    policy = {"residual_actions": np.zeros_like(actions)}
                    residual_authority = np.zeros(len(workers), dtype=np.float32)
                else:
                    base_actions, actions = deterministic_policy_candidates(
                        agent, raw, pool, worker_indices=workers
                    )
                    policy = {"residual_actions": actions - base_actions}
                    residual_authority = np.ones(len(workers), dtype=np.float32)
                residual_disabled = residual_authority <= 1e-07
                residual_partial = (residual_authority > 1e-07) & (
                    residual_authority < 1.0 - 1e-07
                )
                if rl_gate is not None:
                    actions, gate_modes, gate_probabilities = select_gate_actions(
                        rl_gate,
                        pool,
                        observations[list(workers)],
                        base_actions,
                        actions,
                        [tasks[w] for w in workers],
                        worker_indices=workers,
                    )
                    residual_authority = gate_modes.astype(np.float32)
                    residual_disabled = gate_modes == 0
                    residual_partial = np.zeros(len(workers), dtype=bool)
            if lqr_settings is not None:
                indices = [all_workers.index(w) for w in workers]
                count = len(all_workers)
                expanded_actions = np.zeros((count, 6), dtype=np.float32)
                expanded_residual = np.zeros_like(expanded_actions)
                expanded_authority = np.zeros(count, dtype=np.float32)
                expanded_partial = np.zeros(count, dtype=bool)
                if workers:
                    expanded_actions[indices] = actions
                    expanded_residual[indices] = policy["residual_actions"]
                    expanded_authority[indices] = residual_authority
                    expanded_partial[indices] = residual_partial
                actions = expanded_actions
                policy = dict(residual_actions=expanded_residual)
                residual_authority = expanded_authority
                residual_disabled = residual_authority <= 1e-07
                residual_partial = expanded_partial
                if rl_gate is not None:
                    expanded_modes = np.zeros(count, dtype=int)
                    expanded_probabilities = np.zeros(count)
                    if workers:
                        expanded_modes[indices] = gate_modes
                        expanded_probabilities[indices] = gate_probabilities
                    gate_modes, gate_probabilities = (
                        expanded_modes,
                        expanded_probabilities,
                    )
                workers = all_workers
            results = pool.step_many(
                {worker: actions[index] for index, worker in enumerate(workers)}
            )
            reset_requests = {}
            reset_seeds = {}
            for index, worker in enumerate(workers):
                observation, reward, _cost, terminated, truncated, info = results[
                    worker
                ]
                if lqr_settings is not None:
                    actions[index] = info["terminal_lqr_executed_action"]
                    if info["terminal_lqr_active"]:
                        residual_authority[index] = 0.0
                        residual_disabled[index] = True
                error_before_step = float(current_position_errors[worker])
                observations[worker] = observation
                current_position_errors[worker] = float(info["goal_error_norm"])
                residual_penalty, _ = residual_action_penalty(
                    policy["residual_actions"][index] * 1.0,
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
                        reward_config["reference_residual_penalty_clearance_start_m"]
                    ),
                    clearance_full_m=float(
                        reward_config["reference_residual_penalty_clearance_full_m"]
                    ),
                )
                composition_penalty, _ = composition_saturation_penalty(
                    actions[index],
                    float(config["thesis"]["joint_delta_limit_rad"]),
                    penalty_weight=float(
                        reward_config.get(
                            "reference_composition_saturation_weight", 0.0
                        )
                    ),
                )
                adjusted_reward = float(reward) - residual_penalty - composition_penalty
                stat = stats[worker]
                if lqr_settings is not None:
                    stat["terminal_lqr_steps"] = stat.get(
                        "terminal_lqr_steps", 0
                    ) + int(info["terminal_lqr_active"])
                    stat["terminal_lqr_total_seconds"] = (
                        stat.get("terminal_lqr_total_seconds", 0.0)
                        + info["terminal_lqr_seconds"]
                    )
                if stat.get("target_scene_family") is not None:
                    stat["target_scene_entry_crossed"] = bool(
                        info.get("target_scene_entry_crossed", False)
                    )
                tracker = tasks[worker]
                network_finished = bool(stat.get("terminal_lqr_task_success", False))
                task_reward, task_done, task = tracker.advance(
                    observation,
                    info,
                    int(gate_modes[index]) if rl_gate is not None else 1,
                    external_control=bool(info.get("terminal_lqr_active", False)),
                )
                terminated = bool(terminated or task_done)
                stat["task_success"] = task["success"]
                stat["task_success_criterion"] = tracker.criterion
                if rl_gate is not None:
                    adjusted_reward = task_reward
                    if task["failure"]:
                        info = {**info, "termination_reason": "rl_gate_failure"}
                    stat["rl_gate_task_success"] = task["success"]
                    stat["rl_gate_switches"] = tracker.switches
                    stat["rl_gate_final_hold"] = tracker.hold
                    if not network_finished:
                        stat["rl_gate_probability_sum"] = stat.get(
                            "rl_gate_probability_sum", 0.0
                        ) + float(gate_probabilities[index])
                if lqr_settings is not None:
                    stat["terminal_lqr_task_success"] = bool(
                        info["terminal_lqr_task_success"]
                    )
                position, orientation, reference = update_episode_statistics(
                    stat,
                    info,
                    action=actions[index],
                    adjusted_reward=adjusted_reward,
                    error_before_step=error_before_step,
                    residual_authority=residual_authority[index],
                    residual_disabled=residual_disabled[index],
                    residual_partial=residual_partial[index],
                    residual_penalty=residual_penalty,
                    composition_penalty=composition_penalty,
                    reward_config=reward_config,
                )
                if terminated or truncated:
                    episode_id = active_episode_ids.pop(worker)
                    finish_episode_statistics(
                        stat,
                        info,
                        control_dt=float(config["thesis"]["control_dt"]),
                        gate_steps=tasks[worker].steps if rl_gate is not None else None,
                        lqr_enabled=lqr_settings is not None,
                    )
                    rows.append(
                        {
                            "episode": episode_id + 1,
                            "seed": episode_seeds[episode_id],
                            "scene": scheduled_scenes[episode_id],
                            **stat,
                            "mean_abs_action": float(stat["action_abs_sum"])
                            / int(stat["length"]),
                            "final_position_m": position,
                            "final_orientation_rad": orientation,
                            "final_reference_error": reference,
                            "termination_reason": info["termination_reason"],
                            **{},
                        }
                    )
                    progress_writer = append_episode_progress(
                        progress_stream, rows[-1], progress_writer
                    )
                    if args.progress_every and (
                        len(rows) % args.progress_every == 0
                        or len(rows) == args.episodes
                    ):
                        safe_count = sum(
                            (
                                float(row["final_position_m"]) <= 0.005
                                and float(row["final_orientation_rad"]) <= 0.05
                                and (not bool(row["collision"]))
                                and (not bool(row["joint_limit"]))
                                for row in rows
                            )
                        )
                        print(
                            f"[eval] completed={len(rows)}/{args.episodes} safe_final={safe_count}/{len(rows)} elapsed_s={perf_counter() - started:.1f}",
                            flush=True,
                        )
                    if next_episode_id < args.episodes:
                        active_episode_ids[worker] = next_episode_id
                        reset_requests[worker] = episode_contract(
                            scheduled_scenes[next_episode_id]
                        )
                        reset_seeds[worker] = episode_seeds[next_episode_id]
                        next_episode_id += 1
            if reset_requests:
                resets = reset_pool.reset_many(reset_requests, seeds=reset_seeds)
                for worker, (observation, info) in resets.items():
                    observations[worker] = observation
                    current_position_errors[worker] = float(info["goal_error_norm"])
                    stats[worker] = new_stats(info)
                    tasks[worker] = DeploymentTask(
                        observation,
                        info,
                        task_horizon,
                        rl_gate_settings,
                        lqr_enabled=lqr_settings is not None,
                    )
        if args.reset_prefetch_cpu_ids:
            prefetch_metrics = reset_pool.metrics()
    report = build_evaluation_report(
        rows,
        config=config,
        args=args,
        stage=stage,
        elapsed_s=perf_counter() - started,
        cpu_ids=cpu_ids,
        prefetch_metrics=prefetch_metrics,
        agent=agent,
        episode_seeds=episode_seeds,
        checkpoint=checkpoint,
        checkpoint_step=checkpoint_step,
        checkpoint_load_mode=checkpoint_load_mode,
        prediction_times=prediction_times,
        rl_gate=rl_gate,
        lqr_settings=lqr_settings,
    )
    save_evaluation_report(output, report, rows, partial_output)


if __name__ == "__main__":
    main()
