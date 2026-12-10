"""Training episode log initialization and CSV schema."""

from __future__ import annotations

import numpy as np
from rl_risk_sac.envs.scene_common import SCENE_INFO_FIELDS
from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS


def episode_stats(info):
    distances = np.asarray(info["reference_point_distances"])
    reference_error = float(
        0.5 * distances.sum() + 0.25 * info["orientation_error_norm"]
    )
    return {
        **{key: info.get(key) for key in SCENE_INFO_FIELDS},
        "return": 0.0,
        "length": 0,
        "collision": False,
        "sampling_source": str(info.get("sampling_source", "random")),
        "scene_seed": info.get("scene_seed"),
        "obstacle_count": int(info.get("obstacle_count", 0)),
        "dynamic_obstacle_count": int(info.get("dynamic_obstacle_count", 0)),
        "static_obstacle_count": int(info.get("static_obstacle_count", 0)),
        "obstacle_layout": str(info.get("obstacle_layout", "none")),
        "obstacle_shapes": "|".join(info.get("obstacle_shapes", ())),
        "shape_sampling_mode": str(
            info.get("shape_sampling_mode", "configured_shapes")
        ),
        **{
            f"{kind}_obstacle_count": sum(
                item == kind for item in info.get("obstacle_shapes", ())
            )
            for kind in OBSTACLE_KINDS
        },
        "grounded_obstacle_count": int(info.get("grounded_obstacle_count", 0)),
        "suspended_obstacle_count": int(info.get("suspended_obstacle_count", 0)),
        "path_relevant_obstacle_count": int(
            info.get("path_relevant_obstacle_count", 0)
        ),
        "primary_obstacle_route_shape": str(
            info.get("primary_obstacle_route_shape", "none")
        ),
        "obstacle_collision": False,
        "self_collision": False,
        "environment_collision": False,
        "joint_limit": False,
        "success": False,
        "best_position_m": float(info["goal_error_norm"]),
        "best_orientation_rad": float(info["orientation_error_norm"]),
        "best_reference_error": reference_error,
        "max_hold": 0,
        "action_abs_mean": 0.0,
        "action_abs_max": 0.0,
        "dense_reward_sum": 0.0,
        "terminal_reward_sum": 0.0,
        "self_collision_penalty_sum": 0.0,
        "residual_penalty_sum": 0.0,
        "composition_penalty_sum": 0.0,
        "clearance_progress_reward_sum": 0.0,
        "clearance_guard_penalty_sum": 0.0,
        "training_diagnostics_mode": info.get("training_diagnostics_mode", "full"),
        "swept_d_min": (
            None if info.get("training_diagnostics_mode") == "minimal" else float("inf")
        ),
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
        "episode",
        "step",
        "run_step",
        "scene",
        "sampling_source",
        "scene_seed",
        "obstacle_count",
        "dynamic_obstacle_count",
        "static_obstacle_count",
        "obstacle_layout",
        "obstacle_shapes",
        "shape_sampling_mode",
        *(f"{kind}_obstacle_count" for kind in OBSTACLE_KINDS),
        "grounded_obstacle_count",
        "suspended_obstacle_count",
        "path_relevant_obstacle_count",
        "primary_obstacle_route_shape",
        "selected_avoidance_route",
        "return",
        "length",
        "success",
        "collision",
        "obstacle_collision",
        "self_collision",
        "environment_collision",
        "terminal_collision",
        "timeout",
        "joint_limit",
        "termination_reason",
        "best_position_m",
        "best_orientation_rad",
        "best_reference_error",
        "final_position_m",
        "final_orientation_rad",
        "final_reference_error",
        "max_hold",
        "action_abs_mean",
        "action_abs_max",
        "dense_reward_sum",
        "terminal_reward_sum",
        "self_collision_penalty_sum",
        "residual_penalty_sum",
        "composition_penalty_sum",
        "clearance_progress_reward_sum",
        "clearance_guard_penalty_sum",
        "swept_d_min",
        "training_diagnostics_mode",
        "process_envelope_minimum_m",
        "endpoint_envelope_minimum_m",
        "process_envelope_below_margin_duration_s",
        "process_envelope_violating_decisions",
        "tcp_path_penalty_sum",
        "tcp_path_length_m",
        "joint_path_length_rad",
        "direct_tcp_distance_m",
        "tcp_path_efficiency_ratio",
        "route_lateral_min_m",
        "route_lateral_max_m",
        "route_vertical_deviation_min_m",
        "route_vertical_deviation_max_m",
        "joint_limit_violation_max_rad",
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
    )


def training_update_record(
    *,
    step,
    run_step,
    update,
    episodes,
    recent,
    config,
    rewards,
    rollout,
    gammas,
    batch,
    metrics,
    rollout_seconds,
    update_seconds,
    scene_metrics,
):
    """Summarize one PPO update without controlling sampling or optimization."""
    training_seconds = rollout_seconds + update_seconds

    def mean(key):
        measured = [r[key] for r in recent if r.get(key) is not None]
        return float(np.mean(measured)) if measured else None

    record = {
        "step": step,
        "run_step": run_step,
        "update": update,
        "episodes": episodes,
        "mean_return_last100": mean("return"),
        "success_rate_last100": mean("success"),
        "collision_rate_last100": mean("collision"),
        "obstacle_collision_rate_last100": mean("obstacle_collision"),
        "training_diagnostics_mode": config["train"].get(
            "environment_diagnostics", "full"
        ),
        "mean_swept_d_min_last100": (
            None
            if config["train"].get("environment_diagnostics") == "minimal"
            else mean("swept_d_min")
        ),
        "self_collision_rate_last100": mean("self_collision"),
        "environment_collision_rate_last100": mean("environment_collision"),
        "mean_length_last100": mean("length"),
        "mean_reward": float(rewards.mean()),
        "mean_residual_penalty": float(np.mean(rollout["residual_penalties"])),
        "mean_composition_penalty": float(np.mean(rollout["composition_penalties"])),
        "mean_clearance_progress_reward": float(
            np.mean(rollout["clearance_progress_rewards"])
        ),
        "mean_clearance_guard_penalty": float(
            np.mean(rollout["clearance_guard_penalties"])
        ),
        "mean_clearance_gate": float(np.mean(rollout["clearance_gate_means"])),
        "mean_proximity_cost": float(np.mean(rollout["proximity_costs"])),
        "mean_ungated_proximity_cost": float(
            np.mean(rollout["ungated_proximity_costs"])
        ),
        "gamma_mean": float(gammas.mean()),
        "action_abs_mean": float(np.mean(np.abs(batch["actions"]))),
        "action_abs_max": float(np.max(np.abs(batch["actions"]))),
        **metrics,
    }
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
        proximity_mode=str(
            config["thesis"]["reward"].get(
                "reference_proximity_mode", "legacy_base_gated"
            )
        ),
    )
    record.update(scene_metrics())
    process_samples = [
        episode
        for episode in recent
        if episode.get("process_envelope_minimum_m") is not None
    ]
    record.update(
        near_clearance_source=(
            "envelope_process_minimum"
            if config["thesis"]["reward"].get(
                "reference_clearance_process_minimum", False
            )
            else "historical"
        ),
        mean_process_envelope_minimum_last100=(
            float(np.mean([e["process_envelope_minimum_m"] for e in process_samples]))
            if process_samples
            else None
        ),
        process_margin_violation_rate_last100=(
            float(
                np.mean(
                    [
                        e["process_envelope_violating_decisions"] > 0
                        for e in process_samples
                    ]
                )
            )
            if process_samples
            else None
        ),
        mean_process_margin_violation_duration_last100=(
            float(
                np.mean(
                    [
                        e["process_envelope_below_margin_duration_s"]
                        for e in process_samples
                    ]
                )
            )
            if process_samples
            else None
        ),
    )
    return record
