"""Episode contracts, world reset and scene sampling lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.simulation.obstacle_primitives import (
    OBSTACLE_KINDS,
    draw_training_shape_plan,
)
from rl_risk_sac.envs.thesis_static_obstacles import (
    ObstacleSamplingError,
    _PHYSICAL_STATIC_LAYOUTS,
    _sample_physical_layout_plan,
)


@dataclass
class EpisodeContract:
    scene: str = "none"
    terminate_on_success: bool = True


class EpisodeLifecycleMixin:
    """Episode contracts, world reset and scene sampling lifecycle."""

    def configure_episode(
        self,
        scene: str,
        *,
        terminate_on_success: bool = True,
        forced_goal_position: np.ndarray | None = None,
        forced_goal_quaternion: np.ndarray | None = None,
        forced_goal_joint_positions: np.ndarray | None = None,
        obstacle_sampling_spec: dict[str, Any] | None = None,
    ) -> None:
        self._safety_clearance_cache = None
        if scene not in {"none", "static", "dynamic", "hybrid"}:
            raise ValueError("scene must be one of: none, static, dynamic, hybrid")
        self.contract = EpisodeContract(
            scene=scene,
            terminate_on_success=bool(terminate_on_success),
        )
        self._episode_obstacle_sampling_spec = None
        if self.target_scenes_enabled and scene not in (
            {"none", "static", "hybrid"}
            if self.target_dynamic_enabled
            else {"none", "static"}
        ):
            raise ValueError("target_scenes support static episodes only")
        if obstacle_sampling_spec is not None and self.target_scenes_enabled:
            from rl_risk_sac.envs.target_scenes import prepare_target_request

            self._episode_obstacle_sampling_spec = prepare_target_request(
                self, obstacle_sampling_spec
            )
            obstacle_sampling_spec = None
        if obstacle_sampling_spec is not None:
            if scene not in {"static", "hybrid"} or not self.blocking_obstacle_mode:
                raise ValueError(
                    "obstacle_sampling_spec requires a blocking static/hybrid scene"
                )
            layout = str(obstacle_sampling_spec["layout"])
            count = int(obstacle_sampling_spec["static_obstacle_count"])
            plan = tuple(obstacle_sampling_spec.get("physical_layout_plan", ()))
            if (
                layout not in self.static_obstacle_layouts
                or not 1 <= count <= self.max_obstacles
            ):
                raise ValueError("invalid obstacle_sampling_spec layout or count")
            if scene == "hybrid" and count not in self.hybrid_static_obstacle_counts:
                raise ValueError("retry cannot change hybrid obstacle count")
            if layout == "physical_mixed":
                if len(plan) != count or any(
                    label not in _PHYSICAL_STATIC_LAYOUTS for label in plan
                ):
                    raise ValueError(
                        "invalid obstacle_sampling_spec physical layout plan"
                    )
            elif plan:
                raise ValueError("only physical_mixed accepts a physical layout plan")
            self._episode_obstacle_sampling_spec = {
                "layout": layout,
                "static_obstacle_count": count,
                "physical_layout_plan": plan,
            }
            if "shape_plan" in obstacle_sampling_spec:
                shapes = tuple(obstacle_sampling_spec["shape_plan"])
                allowed = {
                    kind
                    for kind, weight in zip(
                        OBSTACLE_KINDS, self.static_obstacle_shape_probabilities
                    )
                    if weight > 0
                }
                if self.static_obstacle_box_episode_probability > 0:
                    allowed.add("box")
                mode = obstacle_sampling_spec.get("shape_sampling_mode", "mixed_shapes")
                expected_count = count + int(scene == "hybrid")
                if (
                    len(shapes) != expected_count
                    or not set(shapes) <= allowed
                    or mode not in {"box_rehearsal", "mixed_shapes"}
                    or (
                        scene == "hybrid"
                        and self.dynamic_obstacle_spacing != "synchronized"
                    )
                    or (mode == "box_rehearsal" and set(shapes) != {"box"})
                ):
                    raise ValueError("invalid obstacle_sampling_spec shape plan")
                self._episode_obstacle_sampling_spec.update(
                    shape_plan=shapes, shape_sampling_mode=mode
                )
        goal_values = (
            forced_goal_position,
            forced_goal_quaternion,
            forced_goal_joint_positions,
        )
        if any(value is not None for value in goal_values) and not all(
            value is not None for value in goal_values
        ):
            raise ValueError("forced goal requires position, quaternion, and joints")
        self._evaluation_forced_goal = None
        if forced_goal_position is not None:
            position = np.asarray(forced_goal_position, dtype=np.float32)
            quaternion = np.asarray(forced_goal_quaternion, dtype=np.float32)
            joints = np.asarray(forced_goal_joint_positions, dtype=np.float32)
            if (
                position.shape != (3,)
                or quaternion.shape != (4,)
                or joints.shape != (6,)
            ):
                raise ValueError("invalid forced goal dimensions")
            if not all(
                np.isfinite(value).all() for value in (position, quaternion, joints)
            ):
                raise ValueError("forced goal must be finite")
            self._evaluation_forced_goal = (
                position.copy(),
                quaternion.copy(),
                joints.copy(),
            )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        p.resetDynamics(physicsClientId=self.client_id)
        self._safety_clearance_cache = None
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        total_obstacle_proposals = 0
        total_obstacle_sampling_time = 0.0
        last_sampling_error: ObstacleSamplingError | None = None
        self._requested_obstacle_layout = None
        self._requested_static_obstacle_count = None
        self._requested_physical_layout_plan = ()
        self._requested_shape_plan = None
        self._episode_shape_sampling_mode = "configured_shapes"
        self.generalization_scene_info = {}
        self._target_scene_request = None
        self._target_scene_opening = None
        self._target_scene_previous_tcp = None
        if (
            self.contract.scene in {"static", "hybrid"}
            and self.blocking_obstacle_mode
            and not self.target_scenes_enabled
        ):
            spec = self._episode_obstacle_sampling_spec
            self._requested_obstacle_layout = (
                str(
                    self.rng.choice(
                        self.static_obstacle_layouts,
                        p=self.static_obstacle_layout_probabilities,
                    )
                )
                if spec is None
                else spec["layout"]
            )
            self._requested_static_obstacle_count = (
                (
                    int(
                        self.rng.choice(
                            self.static_obstacle_counts,
                            p=self.static_obstacle_count_probabilities,
                        )
                    )
                    if self.contract.scene == "static"
                    else self._sample_hybrid_static_count()
                )
                if spec is None
                else spec["static_obstacle_count"]
            )
            if self._requested_obstacle_layout == "physical_mixed":
                self._requested_physical_layout_plan = (
                    _sample_physical_layout_plan(
                        self._requested_static_obstacle_count,
                        challenging_probability=(
                            self.physical_challenging_episode_probability
                        ),
                        grounded_probability=self.physical_grounded_probability,
                        extra_path_probability=self.physical_extra_path_probability,
                        max_path_obstacles=self.physical_max_path_obstacles,
                        rng=self.rng,
                    )
                    if spec is None
                    else tuple(spec["physical_layout_plan"])
                )
            if self.static_obstacle_box_episode_probability > 0 or (
                spec is not None and "shape_plan" in spec
            ):
                if self.contract.scene != "static":
                    raise ValueError(
                        "box episode rehearsal supports static scenes only"
                    )
                if spec is not None and "shape_plan" in spec:
                    self._requested_shape_plan = tuple(spec["shape_plan"])
                    self._episode_shape_sampling_mode = spec["shape_sampling_mode"]
                else:
                    self._requested_shape_plan, self._episode_shape_sampling_mode = (
                        draw_training_shape_plan(
                            self._requested_static_obstacle_count,
                            self.static_obstacle_shape_probabilities,
                            self.rng,
                            self.static_obstacle_box_episode_probability,
                        )
                    )
        if (
            not self.target_scenes_enabled
            and self.dynamic_obstacle_spacing == "synchronized"
            and self.contract.scene in {"dynamic", "hybrid"}
        ):
            # Fix shape labels before goal rejection so difficult shapes cannot
            # disappear from mixed cohorts when an initial scene is infeasible.
            spec = self._episode_obstacle_sampling_spec
            count = (
                self.dynamic_obstacle_count
                if self.contract.scene == "dynamic"
                else self._requested_static_obstacle_count + 1
            )
            active = np.flatnonzero(self.static_obstacle_shape_probabilities)
            self._requested_shape_plan = (
                tuple(spec["shape_plan"])
                if spec is not None and "shape_plan" in spec
                else tuple(
                    OBSTACLE_KINDS[
                        (
                            int(active[0])
                            if len(active) == 1
                            else int(
                                self.rng.choice(
                                    len(OBSTACLE_KINDS),
                                    p=self.static_obstacle_shape_probabilities,
                                )
                            )
                        )
                    ]
                    for _ in range(count)
                )
            )
            self._episode_shape_sampling_mode = "mixed_shapes"
        sampling_spec = (
            None
            if self._requested_obstacle_layout is None
            else {
                "layout": self._requested_obstacle_layout,
                "static_obstacle_count": self._requested_static_obstacle_count,
                "physical_layout_plan": self._requested_physical_layout_plan,
            }
        )
        if sampling_spec is not None and self._requested_shape_plan is not None:
            sampling_spec.update(
                shape_plan=self._requested_shape_plan,
                shape_sampling_mode=self._episode_shape_sampling_mode,
            )
        if self.target_scenes_enabled and self.contract.scene != "none":
            from rl_risk_sac.envs.target_scenes import prepare_target_request

            sampling_spec = prepare_target_request(
                self, self._episode_obstacle_sampling_spec
            )
            self._target_scene_request = sampling_spec
            self._episode_shape_sampling_mode = sampling_spec["shape_sampling_mode"]
        scene_attempt_limit = (
            1
            if self._evaluation_forced_goal is not None
            else self.scene_sample_max_attempts
        )
        for scene_sample_attempt in range(1, scene_attempt_limit + 1):
            self._disable_obstacle()
            self._reset_fixed_initial_state()
            self.episode_start_ee_position = np.asarray(
                self.robot.end_effector_pose()[0], dtype=np.float32
            )
            # A real controller starts a new episode from the measured, static
            # initial state.  Carrying the previous episode's final velocity
            # into the acceleration limiter would create a command that cannot
            # occur after the robot has been reset.
            if self.motion_controller is not None:
                _, initial_velocity = self.robot.joint_state()
                self.motion_controller.reset(initial_velocity)
            if self._evaluation_forced_goal is None:
                self._sample_fixed_orientation_goal_pose()
            else:
                position, quaternion, joints = self._evaluation_forced_goal
                self.goal_position = position.copy()
                self.goal_quaternion = quaternion.copy()
                self.goal_joint_positions = joints.copy()
                self.goal_ik_validation = {
                    "q_ik": joints.astype(np.float64),
                    "reachable": True,
                    "finite": True,
                    "within_limits": True,
                    "collision_free": True,
                    "position_error_m": 0.0,
                    "orientation_error_rad": 0.0,
                }
                self.goal_sample_attempts_last = 0
            try:
                self._create_obstacle()
            except ObstacleSamplingError as error:
                total_obstacle_proposals += self.obstacle_sampling_proposals
                total_obstacle_sampling_time += self.obstacle_sampling_time_s
                last_sampling_error = error
                continue
            total_obstacle_proposals += self.obstacle_sampling_proposals
            total_obstacle_sampling_time += self.obstacle_sampling_time_s
            self.obstacle_sampling_proposals = total_obstacle_proposals
            self.obstacle_sampling_time_s = total_obstacle_sampling_time
            self.scene_sampling_attempts = scene_sample_attempt
            break
        else:
            self._requested_obstacle_layout = None
            self._requested_static_obstacle_count = None
            self._requested_physical_layout_plan = ()
            self._requested_shape_plan = None
            raise ObstacleSamplingError(
                "failed to sample a feasible goal and obstacle scene after "
                f"{scene_attempt_limit} goal attempts; "
                f"layout={None if sampling_spec is None else sampling_spec['layout']}; "
                f"last error: {last_sampling_error}",
                retry_contract=(
                    {}
                    if sampling_spec is None
                    else {
                        "obstacle_sampling_spec": sampling_spec,
                    }
                ),
            ) from last_sampling_error
        self._requested_obstacle_layout = None
        self._requested_static_obstacle_count = None
        self._requested_physical_layout_plan = ()
        self.step_count = 0
        self._requested_shape_plan = None
        self.success_hold_count = 0
        self.obstacle_contact_seen = False
        self.environment_contact_seen = False
        self.tcp_path_length_m = 0.0
        self.joint_path_length_rad = 0.0
        self.direct_tcp_distance_m = float(
            np.linalg.norm(self.goal_position - self.episode_start_ee_position)
        )
        self.route_lateral_min_m = 0.0
        self.route_lateral_max_m = 0.0
        self.route_vertical_deviation_min_m = 0.0
        self.route_vertical_deviation_max_m = 0.0
        (
            observation,
            info,
            geometry,
            self_geometry,
            position_error,
            orientation_error,
        ) = self._observe()
        self.previous_rho_position = float(np.linalg.norm(position_error))
        self.previous_rho_orientation = float(np.linalg.norm(orientation_error))
        # Cache all eight envelope clearances at the actual episode state.
        # The next step compares these with the endpoint reached by the full
        # Base+Residual command after the bounded, smoothed controller.
        self.previous_safety_clearances = (
            np.empty(0, dtype=np.float32)
            if geometry is None or self.simple_reaching_mode
            else np.asarray(geometry.distances, dtype=np.float32).copy()
        )
        info.update(self._contract_info())
        if sampling_spec is not None:
            info["obstacle_sampling_spec"] = sampling_spec
        info.update(self._geometry_info(geometry))
        info.update(self._self_geometry_info(self_geometry))
        self._mark_training_diagnostics(info)
        if self.dynamic_composition_pairing and self.contract.scene == "dynamic":
            import hashlib

            digest = hashlib.sha256("|".join(self.obstacle_kinds).encode())
            for value in (
                self.goal_position,
                self.goal_quaternion,
                self.goal_joint_positions,
                self.obstacle_positions,
                self.obstacle_half_extents_all,
                self.obstacle_quaternions,
                self.dynamic_motion_centers,
                self.dynamic_motion_directions,
                self.dynamic_motion_amplitudes,
                self.dynamic_motion_angular_frequencies,
                self.dynamic_motion_phases,
            ):
                digest.update(np.asarray(value, dtype="<f8").tobytes())
            info["scene_geometry_digest"] = digest.hexdigest()
        return observation, info

    def _initialize_world(self) -> None:
        p.resetSimulation(physicsClientId=self.client_id)
        p.setTimeStep(self.physics_dt, physicsClientId=self.client_id)
        p.setGravity(*self.gravity.tolist(), physicsClientId=self.client_id)
        # Robot.load currently initializes its joints. A private generator
        # prevents that one-time initialization from consuming episode RNG.
        self.robot_id = self.robot.load(
            np.random.default_rng(0),
            enable_self_collision=True,
        )
        self._resolve_collision_links()
        if self.mounting_plane_enabled:
            plane_shape = p.createCollisionShape(
                p.GEOM_PLANE,
                planeNormal=[0.0, 0.0, 1.0],
                physicsClientId=self.client_id,
            )
            self.mounting_plane_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=plane_shape,
                basePosition=[0.0, 0.0, self.mounting_plane_height],
                physicsClientId=self.client_id,
            )
        self._disable_obstacle()

    def _advance_success_hold(self, strict_pose_reached: bool) -> bool:
        """Advance the consecutive strict-pose counter and report success."""
        self.success_hold_count = (
            self.success_hold_count + 1 if strict_pose_reached else 0
        )
        return bool(
            strict_pose_reached and self.success_hold_count >= self.success_hold_steps
        )

    def _set_joint_state(self, q: np.ndarray, qdot: np.ndarray | None = None) -> None:
        self._safety_clearance_cache = None
        velocity = (
            np.zeros(6, dtype=np.float64)
            if qdot is None
            else np.asarray(qdot, dtype=np.float64)
        )
        for joint_id, position, speed in zip(self.robot.joint_ids, q, velocity):
            p.resetJointState(
                self.robot_id,
                joint_id,
                float(position),
                targetVelocity=float(speed),
                physicsClientId=self.client_id,
            )
