"""Evaluation report schema and result file output."""

from __future__ import annotations

import csv
import json
import numpy as np
from rl_risk_sac.deployment import task_success_criterion
from rl_risk_sac.simulation import simulation_metadata
from dataclasses import asdict
from rl_risk_sac.evaluation.statistics import metric, rates, grouped_report


def build_evaluation_report(
    rows,
    *,
    config,
    args,
    stage,
    elapsed_s,
    cpu_ids,
    prefetch_metrics,
    agent,
    episode_seeds,
    checkpoint,
    checkpoint_step,
    checkpoint_load_mode,
    prediction_times,
    rl_gate,
    lqr_settings,
):
    """Build the evaluation schema from completed episodes and run metadata."""
    reward_config = config["thesis"]["reward"]
    rows.sort(key=lambda row: int(row["episode"]))
    numeric_columns = (
        "return",
        "initial_position_m",
        "initial_orientation_rad",
        "best_position_m",
        "best_orientation_rad",
        "best_reference_error",
        "position_at_best_reference_m",
        "orientation_at_best_reference_rad",
        "final_position_m",
        "final_orientation_rad",
        "final_reference_error",
        "mean_abs_action",
        "action_abs_max",
        "residual_penalty_sum",
        "composition_penalty_sum",
        "swept_d_min",
        "tcp_path_penalty_sum",
        "tcp_path_length_m",
        "joint_path_length_rad",
        "direct_tcp_distance_m",
        "tcp_path_efficiency_ratio",
        "route_lateral_min_m",
        "route_lateral_max_m",
        "route_vertical_deviation_min_m",
        "route_vertical_deviation_max_m",
        "executed_substeps_min",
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
        "residual_disabled_fraction",
        "residual_partial_fraction",
        "residual_authority_mean",
        "residual_reactivation_count",
    )
    if reward_config.get("reference_clearance_process_minimum", False):
        numeric_columns += (
            "process_envelope_minimum_m",
            "endpoint_envelope_minimum_m",
            "process_envelope_violating_decisions",
            "process_envelope_below_margin_duration_s",
        )
    if rl_gate is not None:
        numeric_columns += (
            "rl_gate_switches",
            "rl_gate_final_hold",
            "rl_gate_avoidance_probability_mean",
        )
    if lqr_settings is not None:
        numeric_columns += (
            "terminal_lqr_steps",
            "terminal_lqr_entries",
            "terminal_lqr_exits",
            "terminal_lqr_rejections",
            "terminal_lqr_total_seconds",
            "terminal_lqr_precision_hold",
            "terminal_lqr_pole_radius",
        )
    pose5_arrival_times = [
        float(row["first_pose5_time_s"])
        for row in rows
        if int(row["first_pose5_step"]) > 0
    ]
    report = {
        "kind": "deterministic_thesis_ppo_evaluation",
        "terminal_lqr": (
            dict(
                settings=asdict(lqr_settings),
                mode="first_safe_pose_then_local_lqr_with_causal_constant_velocity_preview",
                neural_inference_stops_after_success=True,
                precision_success_rate=float(
                    np.mean([r["terminal_lqr_precision_success"] for r in rows])
                ),
            )
            if lqr_settings is not None
            else None
        ),
        "simulation": simulation_metadata(config),
        "simulation_hardware_parameters": config.get('simulation_hardware_parameters'),
        "stage": stage,
        "scene_selection": args.scene,
        "episodes": args.episodes,
        "elapsed_s": elapsed_s,
        "evaluation_execution": dict(
            cpu_ids=cpu_ids,
            reset_prefetch_cpu_ids=args.reset_prefetch_cpu_ids,
            reset_prefetch=prefetch_metrics,
            deterministic_actor_only=not args.base_only
            and hasattr(agent, "deterministic_candidates"),
        ),
        "seed_base": args.seed,
        "episode_seeds": episode_seeds,
        "base_only": args.base_only,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step,
        "checkpoint_load_mode": checkpoint_load_mode,
        "dynamic_prediction": {
            "enabled": bool(config["thesis"]["dynamic_prediction"]["enabled"]),
            "checkpoint": config["thesis"]["dynamic_prediction"]["checkpoint"],
            "horizon_times_s": prediction_times,
            "margin_m": config["thesis"]["dynamic_prediction"]["margin_m"],
            "obstacle_speed_m_s": config["thesis"]["obstacle_speed"],
            "endpoint_clearance_scope": config["thesis"].get(
                "dynamic_endpoint_clearance_scope", "full_path"
            ),
        },
        "goal50_phase": {
            "entered_episodes": sum((bool(row["first_goal50_step"]) for row in rows)),
            "collision_after_entering_episodes": sum(
                (bool(row["collision_after_goal50"]) for row in rows)
            ),
            "residual_active_after_entering_episodes": sum(
                (bool(row["residual_active_after_goal50"]) for row in rows)
            ),
        },
        "network_type": type(agent).__name__,
        "environment_observation_dim": agent.environment_obs_dim,
        "actor_input_dim": agent.actor[0].in_features,
        "critic_input_dim": agent.value[0].in_features,
        "residual_handoff_mode": (
            "terminal_lqr_over_rl_gate"
            if lqr_settings is not None and rl_gate is not None
            else (
                "terminal_lqr_over_policy"
                if lqr_settings is not None
                else (
                    "rl_gate"
                    if rl_gate is not None
                    else "base_only" if args.base_only else "full"
                )
            )
        ),
        "rl_gate": (
            dict(
                checkpoint=str(args.rl_gate_checkpoint.resolve()),
                contract=rl_gate.payload["contract"],
                deterministic=True,
                preference_is_risk_probability=False,
                permanent_handoff=False,
                task_success_criterion=task_success_criterion(lqr_settings is not None),
                final_hold_success_rate=float(
                    np.mean([r["rl_gate_task_success"] for r in rows])
                ),
            )
            if rl_gate is not None
            else None
        ),
        "scene_mixture": config["thesis"]["scene_mixture"][stage],
        "obstacle_shape_probabilities": config["thesis"].get(
            "static_obstacle_shape_probabilities", {"box": 1.0}
        ),
        "obstacle_geometry_source": "native_convex_geometry",
        "polyhedron_catalogue": None,
        "metrics": {
            name: metric([float(row[name]) for row in rows]) for name in numeric_columns
        },
        "pose5_arrival": {
            "reached_episodes": len(pose5_arrival_times),
            "reached_rate": len(pose5_arrival_times) / len(rows),
            "time_s": metric(pose5_arrival_times) if pose5_arrival_times else None,
        },
        "rates": rates(rows),
        "by_scene": grouped_report(rows, "scene"),
        "by_obstacle_count": grouped_report(rows, "obstacle_count"),
        "by_dynamic_obstacle_count": grouped_report(rows, "dynamic_obstacle_count"),
        "by_static_obstacle_count": grouped_report(rows, "static_obstacle_count"),
        "by_static_blocker_count": grouped_report(rows, "static_blocker_count"),
        "by_dynamic_motion_type": grouped_report(rows, "dynamic_motion_type"),
        "by_dynamic_reference_route": grouped_report(rows, "dynamic_reference_route"),
        "by_grounded_obstacle_count": grouped_report(rows, "grounded_obstacle_count"),
        "by_suspended_obstacle_count": grouped_report(rows, "suspended_obstacle_count"),
        "by_path_relevant_obstacle_count": grouped_report(
            rows, "path_relevant_obstacle_count"
        ),
        "by_obstacle_layout": grouped_report(rows, "obstacle_layout"),
        "by_target_scene_family": grouped_report(rows, "target_scene_family"),
        "by_scene_object_count": grouped_report(rows, "scene_object_count"),
        "by_target_compartment": grouped_report(rows, "target_compartment_index"),
        "by_primary_obstacle_route_shape": grouped_report(
            rows, "primary_obstacle_route_shape"
        ),
        "by_selected_avoidance_route": grouped_report(rows, "selected_avoidance_route"),
    }
    report["task"] = dict(
        success_criterion=task_success_criterion(lqr_settings is not None),
        success_rate=float(np.mean([r["task_success"] for r in rows])),
        position_tolerance_m=0.005,
        orientation_tolerance_rad=0.05,
        required_pose_steps=1 if lqr_settings is not None else 5,
        evaluated_at=(
            "first_safe_pose" if lqr_settings is not None else "full_horizon_end"
        ),
    )
    if reward_config.get("reference_clearance_process_minimum", False):
        report["process_envelope_safety"] = {
            "margin_m": float(reward_config["reference_clearance_guard_distance_m"]),
            "violating_episodes": sum(
                (int(row["process_envelope_violating_decisions"]) > 0 for row in rows)
            ),
            "violation_rate": float(
                np.mean(
                    [
                        int(row["process_envelope_violating_decisions"]) > 0
                        for row in rows
                    ]
                )
            ),
            "distance_source": "envelope_process_minimum",
        }
    return report


def save_evaluation_report(output, report, rows, partial_output):
    """Save completed results, then remove the crash-recovery partial CSV."""
    if output.exists() or output.with_suffix(".csv").exists():
        raise FileExistsError(output)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial_output.unlink()
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"saved summary: {output}", flush=True)
    print(f"saved episodes: {output.with_suffix('.csv')}", flush=True)
