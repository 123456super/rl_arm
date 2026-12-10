"""Per-episode accumulation, success rates and grouped metrics."""

from __future__ import annotations

import numpy as np
from rl_risk_sac.envs.scene_common import SCENE_INFO_FIELDS
from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS
from rl_risk_sac.envs.terminal_lqr import LQR_INFO_KEYS


def new_stats(info: dict) -> dict[str, object]:
    reference_error = float(
        0.5 * np.asarray(info["reference_point_distances"], dtype=np.float64).sum()
        + 0.25 * float(info["orientation_error_norm"])
    )
    return {
        "return": 0.0,
        **{key: info.get(key) for key in SCENE_INFO_FIELDS},
        "length": 0,
        "obstacle_count": int(info.get("obstacle_count", 0)),
        "dynamic_obstacle_count": int(info.get("dynamic_obstacle_count", 0)),
        "static_obstacle_count": int(info.get("static_obstacle_count", 0)),
        "obstacle_layout": str(info.get("obstacle_layout", "none")),
        "obstacle_shapes": "|".join(info.get("obstacle_shapes", ())),
        "scene_geometry_digest": str(info.get("scene_geometry_digest", "")),
        **{
            f"{kind}_obstacle_count": sum(
                (item == kind for item in info.get("obstacle_shapes", ()))
            )
            for kind in OBSTACLE_KINDS
        },
        "obstacle_sampling_time_s": float(info.get("obstacle_sampling_time_s", 0.0)),
        "obstacle_sampling_proposals": int(info.get("obstacle_sampling_proposals", 0)),
        "scene_sampling_attempts": int(info.get("scene_sampling_attempts", 0)),
        "first_goal50_step": 0,
        "collision_after_goal50": False,
        "residual_active_after_goal50": False,
        "grounded_obstacle_count": int(info.get("grounded_obstacle_count", 0)),
        "suspended_obstacle_count": int(info.get("suspended_obstacle_count", 0)),
        "path_relevant_obstacle_count": int(
            info.get("path_relevant_obstacle_count", 0)
        ),
        "primary_obstacle_route_shape": str(
            info.get("primary_obstacle_route_shape", "none")
        ),
        "success": False,
        "collision": False,
        "obstacle_collision": False,
        "self_collision": False,
        "environment_collision": False,
        "joint_limit": False,
        "initial_position_m": float(info["goal_error_norm"]),
        "initial_orientation_rad": float(info["orientation_error_norm"]),
        "best_position_m": float(info["goal_error_norm"]),
        "best_orientation_rad": float(info["orientation_error_norm"]),
        "best_reference_error": reference_error,
        "first_pose5_step": 0,
        "residual_reactivation_count": 0,
        "_previous_residual_disabled": False,
        "position_at_best_reference_m": float(info["goal_error_norm"]),
        "orientation_at_best_reference_rad": float(info["orientation_error_norm"]),
        "action_abs_sum": 0.0,
        "action_abs_max": 0.0,
        "residual_penalty_sum": 0.0,
        "composition_penalty_sum": 0.0,
        "swept_d_min": float("inf"),
        "process_envelope_minimum_m": None,
        "endpoint_envelope_minimum_m": None,
        "process_envelope_violating_decisions": 0,
        "process_envelope_below_margin_duration_s": 0.0,
        "executed_substeps_min": 10**9,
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
        "residual_disabled_steps": 0,
        "residual_partial_steps": 0,
        "residual_authority_sum": 0.0,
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
    }


def metric(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "percentiles": {
            str(q): float(np.percentile(array, q))
            for q in (0, 5, 10, 25, 50, 75, 90, 95, 100)
        },
    }


def rates(rows: list[dict[str, object]]) -> dict[str, float]:
    collision = np.asarray([bool(row["collision"]) for row in rows], dtype=bool)
    safe = ~collision & ~np.asarray([bool(row["joint_limit"]) for row in rows])
    pose10 = np.asarray(
        [
            float(row["position_at_best_reference_m"]) <= 0.01
            and float(row["orientation_at_best_reference_rad"]) <= 0.1
            for row in rows
        ]
    )
    pose5 = np.asarray(
        [
            float(row["position_at_best_reference_m"]) <= 0.005
            and float(row["orientation_at_best_reference_rad"]) <= 0.05
            for row in rows
        ]
    )
    final5 = np.asarray(
        [
            float(row["final_position_m"]) <= 0.005
            and float(row["final_orientation_rad"]) <= 0.05
            for row in rows
        ]
    )
    final10 = np.asarray(
        [
            float(row["final_position_m"]) <= 0.01
            and float(row["final_orientation_rad"]) <= 0.1
            for row in rows
        ]
    )
    return {
        "success": float(np.mean([bool(row["task_success"]) for row in rows])),
        "safe_complete_episode": float(safe.mean()),
        "collision": float(collision.mean()),
        "obstacle_collision": float(
            np.mean([bool(row["obstacle_collision"]) for row in rows])
        ),
        "self_collision": float(np.mean([bool(row["self_collision"]) for row in rows])),
        "environment_collision": float(
            np.mean([bool(row["environment_collision"]) for row in rows])
        ),
        "joint_limit": float(np.mean([bool(row["joint_limit"]) for row in rows])),
        "collision_free": float((~collision).mean()),
        "best_pose_10mm_0.1rad": float(pose10.mean()),
        "best_pose_5mm_0.05rad": float(pose5.mean()),
        "safe_pose_10mm_0.1rad": float((pose10 & safe).mean()),
        "safe_pose_5mm_0.05rad": float((pose5 & safe).mean()),
        "safe_final_pose_5mm_0.05rad": float((final5 & safe).mean()),
        "safe_final_pose_10mm_0.1rad": float((final10 & safe).mean()),
    }


def grouped_report(rows: list[dict[str, object]], key: str) -> dict[str, object]:
    result = {}
    for value in sorted({str(row[key]) for row in rows}):
        selected = [row for row in rows if str(row[key]) == value]
        result[value] = {
            "episodes": len(selected),
            "return": metric([float(row["return"]) for row in selected]),
            "best_position_m": metric(
                [float(row["best_position_m"]) for row in selected]
            ),
            "best_orientation_rad": metric(
                [float(row["best_orientation_rad"]) for row in selected]
            ),
            "tcp_path_efficiency_ratio": metric(
                [float(row["tcp_path_efficiency_ratio"]) for row in selected]
            ),
            "rates": rates(selected),
        }
    return result


def update_episode_statistics(
    stat,
    info,
    *,
    action,
    adjusted_reward,
    error_before_step,
    residual_authority,
    residual_disabled,
    residual_partial,
    residual_penalty,
    composition_penalty,
    reward_config,
):
    """Accumulate one executed decision without changing task tracking."""
    stat["return"] = float(stat["return"]) + adjusted_reward
    stat["length"] = int(stat["length"]) + 1
    if error_before_step <= 0.05 and (not stat["first_goal50_step"]):
        stat["first_goal50_step"] = int(stat["length"])
    if stat["first_goal50_step"]:
        stat["collision_after_goal50"] |= bool(info["collision"])
        stat["residual_active_after_goal50"] |= bool(residual_authority > 1e-07)
    if stat["_previous_residual_disabled"] and (not residual_disabled):
        stat["residual_reactivation_count"] += 1
    stat["_previous_residual_disabled"] = bool(residual_disabled)
    stat["residual_disabled_steps"] = int(stat["residual_disabled_steps"]) + int(
        residual_disabled
    )
    stat["residual_partial_steps"] = int(stat["residual_partial_steps"]) + int(
        residual_partial
    )
    stat["residual_authority_sum"] = float(stat["residual_authority_sum"]) + float(
        residual_authority
    )
    stat["residual_penalty_sum"] = (
        float(stat["residual_penalty_sum"]) + residual_penalty
    )
    stat["composition_penalty_sum"] = (
        float(stat["composition_penalty_sum"]) + composition_penalty
    )
    stat["swept_d_min"] = min(
        float(stat["swept_d_min"]), float(info.get("swept_d_min", np.inf))
    )
    for key in (
        "process_envelope_minimum_m",
        "endpoint_envelope_minimum_m",
    ):
        value = info.get(key)
        if value is not None:
            previous = stat[key]
            stat[key] = (
                float(value) if previous is None else min(float(previous), float(value))
            )
    process_gap = info.get("process_envelope_minimum_m")
    stat["process_envelope_violating_decisions"] = int(
        stat["process_envelope_violating_decisions"]
    ) + int(
        process_gap is not None
        and process_gap < float(reward_config["reference_clearance_guard_distance_m"])
    )
    stat["process_envelope_below_margin_duration_s"] = float(
        stat["process_envelope_below_margin_duration_s"]
    ) + float(info.get("process_envelope_below_margin_duration_s", 0.0))
    stat["tcp_path_penalty_sum"] = float(stat["tcp_path_penalty_sum"]) + float(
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
        info.get("selected_avoidance_route", stat["selected_avoidance_route"])
    )
    stat["executed_substeps_min"] = min(
        int(stat["executed_substeps_min"]), int(info["executed_substeps"])
    )
    for key in (
        "joint_speed_peak_rad_s",
        "joint_acceleration_peak_rad_s2",
        "joint_jerk_peak_rad_s3",
        "commanded_joint_jerk_peak_rad_s3",
        "tcp_linear_speed_peak_m_s",
        "tcp_angular_speed_peak_rad_s",
    ):
        stat[key] = max(float(stat[key]), float(info[key]))
    for key in ("joint_jerk_rms_rad_s3", "commanded_joint_jerk_rms_rad_s3"):
        stat[f"{key}_square_sum"] = (
            float(stat[f"{key}_square_sum"]) + float(info[key]) ** 2
        )
    for key in (
        "joint_velocity_limiter_fraction",
        "joint_acceleration_limiter_fraction",
        "tcp_velocity_limiter_fraction",
        "joint_position_clip_fraction",
    ):
        stat[f"{key}_sum"] = float(stat[f"{key}_sum"]) + float(info[key])
    stat["joint_position_clip_max_rad"] = max(
        float(stat["joint_position_clip_max_rad"]),
        float(info["joint_position_clip_max_rad"]),
    )
    for key in (
        "collision",
        "obstacle_collision",
        "self_collision",
        "environment_collision",
        "joint_limit",
        "success",
    ):
        stat[key] = bool(stat[key]) or bool(info[key])
    position = float(info["next_rho_position"])
    orientation = float(info["next_rho_orientation"])
    reference = float(info["reference_error"])
    if (
        int(stat["first_pose5_step"]) == 0
        and position <= 0.005
        and (orientation <= 0.05)
    ):
        stat["first_pose5_step"] = int(stat["length"])
    stat["best_position_m"] = min(float(stat["best_position_m"]), position)
    stat["best_orientation_rad"] = min(float(stat["best_orientation_rad"]), orientation)
    if reference < float(stat["best_reference_error"]):
        stat["best_reference_error"] = reference
        stat["position_at_best_reference_m"] = position
        stat["orientation_at_best_reference_rad"] = orientation
    stat["action_abs_sum"] = float(stat["action_abs_sum"]) + float(
        np.mean(np.abs(action))
    )
    stat["action_abs_max"] = max(
        float(stat["action_abs_max"]), float(np.max(np.abs(action)))
    )
    return position, orientation, reference


def finish_episode_statistics(stat, info, *, control_dt, gate_steps, lqr_enabled):
    """Finalize running sums using the same episode and LQR success fields."""
    for key in (
        "joint_jerk_rms_rad_s3",
        "commanded_joint_jerk_rms_rad_s3",
    ):
        stat[key] = float(
            np.sqrt(float(stat.pop(f"{key}_square_sum")) / int(stat["length"]))
        )
    first_pose5_step = int(stat["first_pose5_step"])
    stat["first_pose5_time_s"] = (
        first_pose5_step * control_dt if first_pose5_step > 0 else ""
    )
    for key in (
        "joint_velocity_limiter_fraction",
        "joint_acceleration_limiter_fraction",
        "tcp_velocity_limiter_fraction",
        "joint_position_clip_fraction",
    ):
        stat[key] = float(stat.pop(f"{key}_sum")) / int(stat["length"])
    stat["residual_disabled_fraction"] = int(stat.pop("residual_disabled_steps")) / int(
        stat["length"]
    )
    stat["residual_partial_fraction"] = int(stat.pop("residual_partial_steps")) / int(
        stat["length"]
    )
    stat["residual_authority_mean"] = float(stat.pop("residual_authority_sum")) / int(
        stat["length"]
    )
    if gate_steps is not None:
        stat["rl_gate_avoidance_probability_mean"] = (
            stat.pop("rl_gate_probability_sum") / gate_steps
        )
    if lqr_enabled:
        stat.update(
            {
                key: info[key]
                for key in LQR_INFO_KEYS
                if key != "terminal_lqr_executed_action"
            }
        )
        stat["terminal_lqr_precision_success"] = bool(
            info["terminal_lqr_precision_success"]
            and (not stat["collision"])
            and (not stat["joint_limit"])
        )
    stat["environment_success_seen"] = stat["success"]
    stat["success"] = stat["task_success"]
    stat.pop("_previous_residual_disabled")
