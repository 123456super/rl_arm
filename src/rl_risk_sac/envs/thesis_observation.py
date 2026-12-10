"""Policy observations and episode diagnostics."""

from __future__ import annotations

from typing import Any
import numpy as np
from rl_risk_sac.robots.ur5_envelopes import ENVELOPE_COUNT
from rl_risk_sac.tasks.reference_reaching import (
    OBSTACLE_CLEARANCE_SCALE_M,
    PLANE_CLEARANCE_SCALE_M,
    SelfCollisionGeometry,
    ThesisGeometry,
    build_reference_observation,
    compute_self_collision_geometry,
    pose_error,
    reference_point_errors,
)
from rl_risk_sac.tasks.s0_reaching import build_s0_observation


class ObservationMixin:
    """Policy observations and episode diagnostics."""

    def _observe(self, *, base_validation: bool = False):
        if np.any(self.obstacle_dynamic_mask):
            # Include the exact policy-decision timestamp even when it falls
            # between regular 30 Hz tracker samples.
            self._record_dynamic_history()
        q, qdot = self.robot.joint_state()
        ee_position, ee_quaternion, ee_linear_velocity, ee_angular_velocity = (
            self.robot.end_effector_kinematics()
        )
        position_error, orientation_error = pose_error(
            self.goal_position, self.goal_quaternion, ee_position, ee_quaternion
        )
        point_errors = reference_point_errors(
            self.goal_position,
            self.goal_quaternion,
            ee_position,
            ee_quaternion,
            offset_m=self.reference_point_offset_m,
        )
        point_distances = np.linalg.norm(point_errors, axis=1).astype(np.float32)
        if base_validation:
            # New Bases also read the mounting plane. Keep this cheap path
            # free of external-obstacle queries, but never erase plane input.
            plane_geometry = self._plane_geometry()
            plane_features = (
                None
                if plane_geometry is None
                else np.concatenate(
                    [
                        plane_geometry.distances / PLANE_CLEARANCE_SCALE_M,
                        plane_geometry.nearest_direction,
                    ]
                )
            )
            state_fields = dict(
                q=q,
                ee_position=ee_position,
                ee_quaternion=ee_quaternion,
                goal_position=self.goal_position,
                goal_quaternion=self.goal_quaternion,
                position_error=position_error,
                orientation_error=orientation_error,
                normalized_joint_velocity=qdot / self.qdot_observation_scale,
                reference_point_offset_m=self.reference_point_offset_m,
            )
            observation = (
                build_s0_observation(
                    plane_features=(
                        None
                        if plane_features is None
                        else plane_features[1:ENVELOPE_COUNT]
                    ),
                    **state_fields,
                )
                if self.simple_reaching_mode
                else build_reference_observation(
                    obstacle_features=(
                        None
                        if plane_features is None
                        else np.pad(
                            plane_features,
                            (0, self.obstacle_feature_dim - len(plane_features)),
                        )[None, :]
                    ),
                    max_obstacles=self.max_obstacles,
                    obstacle_feature_dim=self.obstacle_feature_dim,
                    **state_fields,
                )
            )
            return (
                observation,
                {
                    "goal_error_norm": float(np.linalg.norm(position_error)),
                    "reference_point_distances": point_distances,
                },
                None,
                None,
                position_error,
                orientation_error,
            )
        external_geometries = self._obstacle_geometries()
        external_geometry = self._aggregate_obstacle_geometries(external_geometries)
        plane_geometry = self._plane_geometry()
        obstacle_geometries = list(external_geometries)
        if plane_geometry is not None:
            obstacle_geometries.append(plane_geometry)
        geometry = self._aggregate_obstacle_geometries(obstacle_geometries)
        if geometry is not None:
            self._safety_clearance_cache = (
                self._safety_clearance_key(),
                geometry.distances.copy(),
            )
        self_geometry = (
            compute_self_collision_geometry(
                np.empty(0),
                np.empty(0),
                [],
                query_distance=self.self_query_distance,
                ttc_max=self.self_ttc_max,
            )
            if self.training_diagnostics_mode == "minimal"
            else self._self_geometry()
        )
        obstacle_features = None
        if obstacle_geometries and not self.simple_reaching_mode:
            if any(
                item.distances.shape != (ENVELOPE_COUNT,)
                for item in obstacle_geometries
            ):
                raise RuntimeError(
                    "obstacle encoding requires eight ordered UR5 envelope clearances"
                )
            rows = []
            for item in external_geometries:
                row = [
                    item.distances / OBSTACLE_CLEARANCE_SCALE_M,
                    item.nearest_direction,
                ]
                rows.append(np.concatenate(row))
            if plane_geometry is not None:
                plane_row = [
                    plane_geometry.distances / OBSTACLE_CLEARANCE_SCALE_M,
                    plane_geometry.nearest_direction,
                ]
                rows.append(np.concatenate(plane_row))
            obstacle_features = np.stack(rows).astype(np.float32)
        state_fields = dict(
            q=q,
            ee_position=ee_position,
            ee_quaternion=ee_quaternion,
            goal_position=self.goal_position,
            goal_quaternion=self.goal_quaternion,
            position_error=position_error,
            orientation_error=orientation_error,
            normalized_joint_velocity=qdot / self.qdot_observation_scale,
            reference_point_offset_m=self.reference_point_offset_m,
        )
        if self.simple_reaching_mode:
            plane_features = (
                None
                if plane_geometry is None
                else plane_geometry.distances[1:] / PLANE_CLEARANCE_SCALE_M
            )
            observation = build_s0_observation(
                plane_features=plane_features, **state_fields
            )
        else:
            observation = build_reference_observation(
                obstacle_features=obstacle_features,
                max_obstacles=self.max_obstacles,
                obstacle_feature_dim=self.obstacle_feature_dim,
                **state_fields,
            )
        info = {
            "goal_sampling_mode": (
                "fixed_orientation"
                if self.fixed_orientation_goal_enabled
                else "random_pose"
            ),
            "goal_position": self.goal_position.copy(),
            "goal_quaternion": self.goal_quaternion.copy(),
            "goal_joint_positions": self.goal_joint_positions.copy(),
            "goal_ik_validation": self.goal_ik_validation.copy(),
            "goal_sample_attempts": self.goal_sample_attempts_last,
            "ee_position": ee_position.copy(),
            "ee_quaternion": ee_quaternion.copy(),
            "ee_linear_velocity": ee_linear_velocity.copy(),
            "ee_angular_velocity": ee_angular_velocity.copy(),
            "goal_error_norm": float(np.linalg.norm(position_error)),
            "orientation_error_norm": float(np.linalg.norm(orientation_error)),
            "position_error_vector": position_error.copy(),
            "orientation_error_vector": orientation_error.copy(),
            "reference_point_errors": point_errors.copy(),
            "reference_point_distances": point_distances.copy(),
            "external_d_min": (
                0.80
                if external_geometry is None
                else float(external_geometry.distance_min)
            ),
            "external_mesh_d_min": (
                self._external_mesh_clearance()
                if self.mesh_clearance_diagnostics_enabled
                else (
                    0.80
                    if external_geometry is None
                    else float(external_geometry.distance_min)
                )
            ),
        }
        if np.any(self.obstacle_dynamic_mask):
            predicted_positions = []
            envelope_centers = []
            envelope_half_extents = []
            tracked_velocities = []
            for obstacle_index in np.flatnonzero(self.obstacle_dynamic_mask):
                center, half_extents, positions = self._predicted_obstacle_envelope(
                    obstacle_index
                )
                predicted_positions.append(positions)
                envelope_centers.append(center)
                envelope_half_extents.append(half_extents)
                tracked_velocities.append(
                    self._tracked_obstacle_velocity(obstacle_index)
                )
            info.update(
                {
                    "dynamic_prediction_mode": self.dynamic_prediction_mode,
                    "dynamic_prediction_enabled": self.dynamic_prediction_enabled,
                    "dynamic_prediction_times_s": self.dynamic_prediction_times.copy(),
                    "dynamic_prediction_window_start_s": self.dynamic_prediction_window_start_s,
                    "dynamic_envelope_times_s": (
                        np.r_[
                            self.dynamic_prediction_window_start_s,
                            self.dynamic_prediction_times[
                                self.dynamic_prediction_times
                                > self.dynamic_prediction_window_start_s
                            ],
                        ]
                        if self.dynamic_prediction_enabled
                        else np.array([0.0])
                    ),
                    "dynamic_tracked_velocities": np.asarray(
                        tracked_velocities, dtype=np.float32
                    ),
                    "dynamic_predicted_positions": np.asarray(
                        predicted_positions, dtype=np.float32
                    ),
                    "dynamic_envelope_centers": np.asarray(
                        envelope_centers, dtype=np.float32
                    ),
                    "dynamic_envelope_half_extents": np.asarray(
                        envelope_half_extents, dtype=np.float32
                    ),
                }
            )
        return (
            observation,
            info,
            geometry,
            self_geometry,
            position_error,
            orientation_error,
        )

    def _tcp_route_deviation(
        self,
        ee_position: np.ndarray,
    ) -> tuple[float, float]:
        """Return lateral and vertical deviation from the straight TCP route."""
        start = np.asarray(self.episode_start_ee_position, dtype=np.float64)
        goal = np.asarray(self.goal_position, dtype=np.float64)
        current = np.asarray(ee_position, dtype=np.float64)
        horizontal = goal[:2] - start[:2]
        horizontal_length = float(np.linalg.norm(horizontal))
        if horizontal_length <= 1.0e-8:
            along = np.asarray([1.0, 0.0], dtype=np.float64)
            progress = 0.0
        else:
            along = horizontal / horizontal_length
            progress = float(
                np.clip(
                    np.dot(current[:2] - start[:2], along) / horizontal_length,
                    0.0,
                    1.0,
                )
            )
        lateral_axis = np.asarray([-along[1], along[0]], dtype=np.float64)
        lateral = float(np.dot(current[:2] - start[:2], lateral_axis))
        direct_height = float(start[2] + progress * (goal[2] - start[2]))
        return lateral, float(current[2] - direct_height)

    def pose_crossing_diagnostics(self) -> dict[str, object]:
        """Return expensive kinematic diagnostics for the current state.

        This is intentionally an on-demand evaluation hook: computing SVDs and
        self geometry on every training transition would slow the normal PPO
        loop.  Crossing-state evaluators call it at most once per episode.
        """
        q, _ = self.robot.joint_state_exact()
        lower, upper = self.effective_joint_position_limits()
        margins = np.minimum(q - lower, upper - q)
        normalized_margins = margins / np.maximum(upper - lower, 1.0e-12)
        ee_position, ee_quaternion = self.robot.end_effector_pose()
        position_error, orientation_error = pose_error(
            self.goal_position,
            self.goal_quaternion,
            ee_position,
            ee_quaternion,
        )
        ee_jacobian = np.asarray(
            self.robot.end_effector_jacobian(),
            dtype=np.float64,
        )
        ee_singular_values = np.linalg.svd(
            ee_jacobian,
            compute_uv=False,
        )
        self_distance = float(self._self_geometry().distance_min)
        return {
            "step": int(self.step_count),
            "remaining_steps": int(max(0, self.horizon - self.step_count)),
            "remaining_time_fraction": float(
                max(
                    0.0,
                    (self.horizon - self.step_count) / self.horizon,
                )
            ),
            "rho_position": float(np.linalg.norm(position_error)),
            "rho_orientation": float(np.linalg.norm(orientation_error)),
            "joint_positions": q.tolist(),
            "joint_limit_margin_min_rad": float(np.min(margins)),
            "joint_limit_margin_mean_rad": float(np.mean(margins)),
            "joint_limit_margin_min_fraction": float(np.min(normalized_margins)),
            "ee_jacobian_sigma_min": float(np.min(ee_singular_values)),
            "ee_jacobian_sigma_max": float(np.max(ee_singular_values)),
            "ee_jacobian_condition_number": float(
                np.max(ee_singular_values)
                / max(float(np.min(ee_singular_values)), 1.0e-12)
            ),
            "ee_manipulability": float(np.prod(ee_singular_values)),
            "ee_log_manipulability": float(
                np.sum(np.log(np.maximum(ee_singular_values, 1.0e-12)))
            ),
            "self_distance": self_distance,
        }

    def _contract_info(self) -> dict[str, Any]:
        return {
            **self.generalization_scene_info,
            "target_scene_entry_crossed": bool(
                self.generalization_scene_info.get("target_scene_entry_crossed", False)
            ),
            "simulation_backend": "mujoco",
            "scene": self.contract.scene,
            "position_tolerance": self.position_tolerance,
            "orientation_tolerance": self.orientation_tolerance,
            "terminate_on_success": self.contract.terminate_on_success,
            "obstacle_enabled": self.obstacle_id is not None,
            "obstacle_count": int(len(self._obstacle_body_ids)),
            "dynamic_obstacle_count": int(np.count_nonzero(self.obstacle_dynamic_mask)),
            "static_obstacle_count": int(
                len(self._obstacle_body_ids)
                - np.count_nonzero(self.obstacle_dynamic_mask)
            ),
            "obstacle_layout": self.obstacle_layout,
            "obstacle_layouts": self.obstacle_layouts,
            "grounded_obstacle_count": int(
                sum(layout.startswith("grounded_") for layout in self.obstacle_layouts)
            ),
            "suspended_obstacle_count": int(
                sum(layout.startswith("suspended_") for layout in self.obstacle_layouts)
            ),
            "path_relevant_obstacle_count": int(
                sum(layout.endswith("_path") for layout in self.obstacle_layouts)
            ),
            "obstacle_shapes": tuple(
                self._obstacle_kind(i) for i in range(len(self.obstacle_positions))
            ),
            "shape_sampling_mode": getattr(
                self, "_episode_shape_sampling_mode", "configured_shapes"
            ),
            "obstacle_positions": self.obstacle_positions.copy(),
            "obstacle_half_extents": self.obstacle_half_extents_all.copy(),
            "obstacle_quaternions": self.obstacle_quaternions.copy(),
            "obstacle_sampling_proposals": self.obstacle_sampling_proposals,
            "obstacle_sampling_time_s": self.obstacle_sampling_time_s,
            "scene_sampling_attempts": self.scene_sampling_attempts,
        }

    @staticmethod
    def _geometry_info(geometry: ThesisGeometry | None) -> dict[str, Any]:
        if geometry is None:
            return {
                "risk_body": np.zeros(ENVELOPE_COUNT, dtype=np.float32),
                "d_min": 0.80,
                "risk_global": 0.0,
            }
        return {
            "risk_body": geometry.risk_per_link.copy(),
            "distance_body": geometry.distances.copy(),
            "ttc_body": geometry.ttc.copy(),
            "d_min": geometry.distance_min,
            "risk_global": geometry.risk_max,
        }

    @staticmethod
    def _self_geometry_info(geometry: SelfCollisionGeometry) -> dict[str, Any]:
        return {
            "self_distance_body": geometry.distances.copy(),
            "self_ttc_body": geometry.ttc.copy(),
            "self_approach_body": geometry.approach_velocities.copy(),
            "self_risk_body": geometry.risk_per_link.copy(),
            "self_d_min": geometry.distance_min,
            "self_risk_global": geometry.risk_max,
            "self_ttc_min": geometry.ttc_min,
            "self_approach_max": geometry.approach_max,
            "self_closest_pair": geometry.closest_pair,
        }

    def set_mesh_clearance_diagnostics(self, enabled: bool) -> None:
        """Enable exact mesh clearance only during Base scene validation."""
        self.mesh_clearance_diagnostics_enabled = bool(enabled)

    def set_training_diagnostics(self, mode: str) -> None:
        """Opt-in reward-only PPO path; default evaluation stays full.

        Minimal mode returns NaN for the unused handcrafted cost and None
        for unmeasured diagnostic fields. Policy inputs, reward-envelope
        substep distances and real obstacle/self/plane contacts remain live.
        """
        if mode not in {"full", "minimal"}:
            raise ValueError("training diagnostics must be full or minimal")
        if mode == "minimal" and (
            self.simple_reaching_mode
            or self.reference_proximity_mode != "clearance_margin_envelope"
            or not self.reward_parameters["reference_clearance_process_minimum"]
            or self.reward_parameters["reference_clearance_improvement_weight"] != 0
            or self.reward_parameters["reference_clearance_degradation_weight"] != 0
        ):
            raise ValueError(
                "minimal diagnostics requires process-envelope rewards without clearance progress"
            )
        self.training_diagnostics_mode = mode

    def _mark_training_diagnostics(self, info: dict) -> None:
        minimal = self.training_diagnostics_mode == "minimal"
        info["training_diagnostics_mode"] = self.training_diagnostics_mode
        info["risk_diagnostics_measured"] = not minimal
        info["mesh_sweep_diagnostics_measured"] = not minimal
        info["cost_measured"] = not minimal
        if minimal:
            for key in (
                "risk_body",
                "ttc_body",
                "risk_global",
                "self_distance_body",
                "self_ttc_body",
                "self_approach_body",
                "self_risk_body",
                "self_d_min",
                "self_risk_global",
                "self_ttc_min",
                "self_approach_max",
                "self_closest_pair",
                "control_max_risk",
                "control_self_max_risk",
                "control_self_min_distance",
                "control_self_min_ttc",
                "control_self_max_approach",
                "control_self_safety_violation",
                "swept_clearance_body",
                "swept_d_min",
                "swept_clearance_minimum_m",
                "cost",
            ):
                if key in info:
                    info[key] = None
            if (
                not self.mesh_clearance_diagnostics_enabled
                and "external_mesh_d_min" in info
            ):
                info["external_mesh_d_min"] = None
