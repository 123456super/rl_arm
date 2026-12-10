"""Main reaching environment and physical decision/substep execution."""

from __future__ import annotations

import time
from typing import Any, Callable
import gymnasium as gym
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.envs.thesis_goal_sampling import GoalSamplingMixin
from rl_risk_sac.envs.thesis_dynamic_obstacles import DynamicObstacleMixin
from rl_risk_sac.envs.thesis_static_obstacles import StaticObstacleMixin
from rl_risk_sac.envs.thesis_reward import compute_step_reward
from rl_risk_sac.robots.ur5_envelopes import ENVELOPE_COUNT
from rl_risk_sac.tasks.reference_reaching import (
    BASE_CLEARANCE_DELTA_FEATURE_DIM,
    OBSTACLE_CLEARANCE_SCALE_M,
)
from rl_risk_sac.envs.thesis_setup import EnvironmentSetupMixin
from rl_risk_sac.envs.thesis_episode import EpisodeContract, EpisodeLifecycleMixin
from rl_risk_sac.envs.thesis_geometry import GeometryMixin
from rl_risk_sac.envs.thesis_observation import ObservationMixin


class ThesisHomotopyEnv(
    EnvironmentSetupMixin,
    EpisodeLifecycleMixin,
    GeometryMixin,
    ObservationMixin,
    GoalSamplingMixin,
    StaticObstacleMixin,
    DynamicObstacleMixin,
    gym.Env,
):
    """Reference-PPO environment; this module owns physical execution.

    Setup, episode lifecycle, geometry and observations live in dedicated
    mixins. All operate on this single environment and its MuJoCo world.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: dict[str, Any], render_mode: str | None = None) -> None:
        super().__init__()
        self._configure_environment(config, render_mode)

    def configure_human_playback(
        self,
        playback_speed: float,
        *,
        input_callback: Callable[[], None] | None = None,
    ) -> None:
        """Pace GUI physics substeps without changing simulated time."""
        if self.render_mode != "human":
            raise RuntimeError("human playback requires render_mode='human'")
        speed = float(playback_speed)
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("playback_speed must be finite and positive")
        self._visualization_substep_delay_s = self.physics_dt / speed
        self._visualization_input_callback = input_callback

    def step_base_validation(self, action: np.ndarray):
        """Execute identical physics, returning only Base/screening information.

        Used solely by the trainer's counterfactual scene filter. The scene is
        always reset before PPO sees it. No rewards or avoidance observations
        from this path may enter a training rollout.
        """
        return self.step(action, _base_validation=True)

    def step_reference_validation(self, action: np.ndarray):
        """Frozen static-route execution with full policy observations.

        All servo ticks and physical contact checks remain active. Training
        reward shaping and substep diagnostics are unused by scene generation.
        This route must never supply PPO transitions or evaluation metrics.
        """
        if self.contract.scene != "static" or np.any(self.obstacle_dynamic_mask):
            raise ValueError("reference validation requires a static scene")
        return self.step(action, _reference_validation=True)

    def step(
        self,
        action: np.ndarray,
        *,
        base_clearance_changes: np.ndarray | None = None,
        _base_validation: bool = False,
        _reference_validation: bool = False,
    ):
        screening = _base_validation or _reference_validation
        self._safety_clearance_cache = None
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("action must contain six finite joint-angle increments")
        clearance_gates = None
        if base_clearance_changes is not None:
            changes = np.asarray(base_clearance_changes, dtype=np.float64)
            if (
                changes.shape != (BASE_CLEARANCE_DELTA_FEATURE_DIM,)
                or not np.isfinite(changes).all()
            ):
                raise ValueError(
                    "base_clearance_changes must contain eight finite values"
                )
            if self.reference_proximity_mode == "legacy_base_gated":
                gate_config = self.reward_parameters
                decrease_start = gate_config["reference_base_clearance_decrease_start"]
                decrease_full = gate_config["reference_base_clearance_decrease_full"]
                # Base context remains an Actor input in every mode. Only
                # historical rewards use it to gate proximity penalties.
                decrease_m = np.maximum(-changes * OBSTACLE_CLEARANCE_SCALE_M, 0.0)
                phase = np.clip(
                    (decrease_m - decrease_start)
                    / max(decrease_full - decrease_start, 1.0e-12),
                    0.0,
                    1.0,
                )
                clearance_gates = phase * phase * (3.0 - 2.0 * phase)
        q_before, qdot_before = self.robot.joint_state()
        ee_position_before = np.asarray(
            self.robot.end_effector_pose()[0], dtype=np.float32
        )
        command_lower, command_upper = self.effective_joint_position_limits()
        lower, upper = command_lower, command_upper
        requested_target_positions = q_before + action
        target_positions = np.clip(
            requested_target_positions, command_lower, command_upper
        )
        joint_position_clip = np.abs(requested_target_positions - target_positions)
        projection_info = {
            "projection_applied": False,
            "projection_iterations": 0,
            "projection_max_violation_before": 0.0,
            "projection_max_violation_after": 0.0,
        }
        contact_seen_before = self.obstacle_contact_seen
        environment_contact_seen_before = self.environment_contact_seen
        obstacle_collision = False
        self_collision = False
        environment_collision = False
        joint_limit = False
        max_risk = 0.0
        min_distance = float("inf")
        self_max_risk = 0.0
        self_min_distance = self.self_query_distance
        self_min_ttc = self.self_ttc_max
        self_max_approach = 0.0
        swept_safety_clearances = np.full(
            ENVELOPE_COUNT, OBSTACLE_CLEARANCE_SCALE_M, dtype=np.float32
        )
        swept_clearance_queries = 0
        measure_process_envelopes = bool(
            self.reward_parameters["reference_clearance_process_minimum"]
            and not screening
        )
        # Include the action's initial state, then every physical substep.
        # Do not substitute MuJoCo mesh distances for observation envelopes.
        process_envelope_clearances = (
            self._distance_only_safety_clearances()
            if measure_process_envelopes
            else None
        )
        process_envelope_queries = int(measure_process_envelopes)
        process_envelope_below_margin_substeps = 0
        executed_substeps = 0
        max_joint_limit_violation = 0.0

        peak_joint_speed = 0.0
        peak_joint_acceleration = 0.0
        peak_joint_jerk = 0.0
        peak_commanded_joint_jerk = 0.0
        joint_jerk_square_sum = 0.0
        joint_jerk_sample_count = 0
        commanded_joint_jerk_square_sum = 0.0
        commanded_joint_jerk_sample_count = 0
        peak_tcp_linear_speed = 0.0
        peak_tcp_angular_speed = 0.0
        velocity_limited_substeps = 0
        acceleration_limited_substeps = 0
        tcp_limited_substeps = 0
        controller_updates = 0
        last_measured_velocity = qdot_before.astype(np.float64)
        last_measured_acceleration = np.zeros(6, dtype=np.float64)
        last_commanded_velocity = np.zeros(6, dtype=np.float32)
        # No joint state changes between a substep's final read and the next
        # servo tick. Keep this local; never cache across step()/state restores.
        q_current = q_before
        # Match the old list-to-NumPy float64 conversion once per action,
        # instead of recreating the identical force array at each servo tick.
        servo_forces = np.asarray(self.motor_forces.tolist())
        if self.bounded_joint_motion_enabled:
            if self.motion_controller is None:
                raise RuntimeError("bounded joint controller was not initialized")
            self.motion_controller.begin_policy_step(
                q_before, target_positions, self.control_dt
            )
        if not self.bounded_joint_motion_enabled:
            # Exact execution route used by the archived S0/S1 reference-PPO
            # experiments: a joint-position target persists for all physics
            # substeps in one policy period.
            p.setJointMotorControlArray(
                self.robot_id,
                self.robot.joint_ids,
                p.POSITION_CONTROL,
                targetPositions=target_positions.tolist(),
                targetVelocities=[0.0] * 6,
                positionGains=[0.05] * 6,
                forces=self.motor_forces.tolist(),
                physicsClientId=self.client_id,
            )
        with self._prepared_process_envelopes(measure_process_envelopes):
            for substep_index in range(self.substeps):
                if self.bounded_joint_motion_enabled:
                    if self.motion_controller is None:
                        raise RuntimeError(
                            "bounded joint controller was not initialized"
                        )
                    # MuJoCo integrates at 240 Hz, whereas CB3.1 accepts commands
                    # at 125 Hz.  Update at the first physics instant at or after
                    # each real-controller tick, then hold the command until the
                    # next tick.  For a 0.4 s policy period this produces exactly
                    # 50 controller updates across 96 physics substeps.
                    physics_time = substep_index * self.physics_dt
                    next_control_time = controller_updates * self.real_control_dt
                    if physics_time + 1.0e-12 >= next_control_time:
                        q_control = q_current
                        if self._visualization_input_callback is not None:
                            q_control, _ = self.robot.joint_state()
                        motion_command = self.motion_controller.command(
                            q_control,
                            target_positions,
                            self.real_control_dt,
                        )
                        last_commanded_velocity = motion_command.velocity
                        if not screening:
                            peak_commanded_joint_jerk = max(
                                peak_commanded_joint_jerk,
                                float(np.max(np.abs(motion_command.jerk))),
                            )
                            commanded_joint_jerk_square_sum += float(
                                np.sum(np.square(motion_command.jerk, dtype=np.float64))
                            )
                            commanded_joint_jerk_sample_count += int(
                                motion_command.jerk.size
                            )
                        controller_updates += 1
                        velocity_limited_substeps += int(
                            motion_command.joint_velocity_limited
                        )
                        acceleration_limited_substeps += int(
                            motion_command.joint_acceleration_limited
                        )
                        tcp_limited_substeps += int(motion_command.tcp_velocity_limited)
                        p.setJointMotorControlArray(
                            self.robot_id,
                            self.robot.joint_ids,
                            p.VELOCITY_CONTROL,
                            targetVelocities=motion_command.velocity,
                            forces=servo_forces,
                            physicsClientId=self.client_id,
                        )
                # Move kinematic obstacles to the same physical timestamp before
                # MuJoCo resolves robot contacts for this substep. Moving them
                # afterwards would leave contact queries one 240 Hz step behind.
                self._advance_obstacle()
                p.stepSimulation(physicsClientId=self.client_id)
                if (
                    self.target_scenes_enabled
                    and self._target_scene_opening is not None
                ):
                    from rl_risk_sac.envs.target_scenes import update_target_entry

                    update_target_entry(self)
                if self._scene_reference_callback is not None:
                    self._scene_reference_callback(
                        self.step_count * self.control_dt
                        + (substep_index + 1) * self.physics_dt
                    )
                if measure_process_envelopes:
                    substep_clearances = self._distance_only_safety_clearances()
                    process_envelope_clearances = np.minimum(
                        process_envelope_clearances,
                        substep_clearances,
                    )
                    process_envelope_queries += 1
                    process_envelope_below_margin_substeps += int(
                        np.min(substep_clearances)
                        < self.reward_parameters["reference_clearance_guard_distance"]
                    )
                if (
                    not self.simple_reaching_mode
                    and not screening
                    and self.training_diagnostics_mode == "full"
                ):
                    swept_safety_clearances = np.minimum(
                        swept_safety_clearances,
                        self._mesh_link_clearances(
                            query_distance=OBSTACLE_CLEARANCE_SCALE_M,
                            include_mounting_plane=True,
                        ),
                    )
                    swept_clearance_queries += 1
                if self._visualization_input_callback is not None:
                    self._visualization_input_callback()
                if self._visualization_substep_delay_s > 0.0:
                    time.sleep(self._visualization_substep_delay_s)
                executed_substeps += 1
                # One read supplies velocity diagnostics, joint-limit checks and
                # the next servo tick, all at the same physical timestamp.
                q_current, measured_velocity = self.robot.joint_state()
                if not screening:
                    measured_acceleration = (
                        measured_velocity.astype(np.float64) - last_measured_velocity
                    ) / self.physics_dt
                    measured_jerk = (
                        measured_acceleration - last_measured_acceleration
                    ) / self.physics_dt
                    last_measured_velocity = measured_velocity.astype(np.float64)
                    last_measured_acceleration = measured_acceleration
                    tcp_linear_velocity, tcp_angular_velocity = (
                        self.robot.end_effector_velocity()
                    )
                    peak_joint_speed = max(
                        peak_joint_speed, float(np.max(np.abs(measured_velocity)))
                    )
                    peak_joint_acceleration = max(
                        peak_joint_acceleration,
                        float(np.max(np.abs(measured_acceleration))),
                    )
                    peak_joint_jerk = max(
                        peak_joint_jerk, float(np.max(np.abs(measured_jerk)))
                    )
                    joint_jerk_square_sum += float(np.sum(np.square(measured_jerk)))
                    joint_jerk_sample_count += int(measured_jerk.size)
                    peak_tcp_linear_speed = max(
                        peak_tcp_linear_speed,
                        float(np.linalg.norm(tcp_linear_velocity)),
                    )
                    peak_tcp_angular_speed = max(
                        peak_tcp_angular_speed,
                        float(np.linalg.norm(tcp_angular_velocity)),
                    )
                if self.simple_reaching_mode:
                    events = self._collision_events()
                    self_collision = self_collision or events["self_collision"]
                    # A transient plane contact must survive until policy-step
                    # accounting, just like self contact. Keep S0 nonterminal.
                    environment_collision = (
                        environment_collision or events["environment_collision"]
                    )
                    q_now = q_current
                    joint_limit = joint_limit or bool(
                        np.any(q_now < lower - self.joint_limit_tolerance)
                        or np.any(q_now > upper + self.joint_limit_tolerance)
                    )
                    max_joint_limit_violation = max(
                        max_joint_limit_violation,
                        float(np.max(lower - q_now)),
                        float(np.max(q_now - upper)),
                    )
                    continue
                # Physics/contact detection remains at 240 Hz. Predictive envelope
                # geometry is diagnostic shaping, so sample obstacle clearance at
                # 48 Hz and compute the exact endpoint again in _observe(). The
                # expensive 15-pair self geometry is endpoint-only; real self
                # contacts are still checked on every physics step below.
                should_sample_obstacle_geometry = (
                    not screening
                    and self.obstacle_id is not None
                    and self.training_diagnostics_mode == "full"
                    and (substep_index + 1) < self.substeps
                    and (substep_index + 1) % self.obstacle_geometry_check_interval == 0
                )
                if should_sample_obstacle_geometry:
                    geometry = self._geometry()
                    if geometry is not None:
                        max_risk = max(max_risk, geometry.risk_max)
                        min_distance = min(min_distance, geometry.distance_min)
                events = self._collision_events()
                obstacle_collision = obstacle_collision or events["obstacle_collision"]
                self_collision = self_collision or events["self_collision"]
                environment_collision = (
                    environment_collision or events["environment_collision"]
                )
                q_now = q_current
                max_joint_limit_violation = max(
                    max_joint_limit_violation,
                    float(np.max(lower - q_now)),
                    float(np.max(q_now - upper)),
                )
                joint_limit = (
                    joint_limit
                    or max_joint_limit_violation > self.joint_limit_tolerance
                )
                terminal_contact = bool(
                    self.terminate_on_collision
                    and not self.simple_reaching_mode
                    and (obstacle_collision or self_collision)
                )
                # A nonterminal collision must not silently shorten the physical
                # duration of a policy action. Only an explicitly terminal contact
                # may interrupt the 100-substep control period.
                if terminal_contact:
                    break

        self.obstacle_contact_seen = self.obstacle_contact_seen or obstacle_collision
        self.environment_contact_seen = (
            self.environment_contact_seen or environment_collision
        )
        self.step_count += 1
        (
            observation,
            info,
            endpoint_geometry,
            endpoint_self_geometry,
            position_error,
            orientation_error,
        ) = (
            self._observe(base_validation=True) if _base_validation else self._observe()
        )
        next_rho_position = float(np.linalg.norm(position_error))
        next_rho_orientation = float(np.linalg.norm(orientation_error))
        next_reference_point_distances = np.asarray(
            info["reference_point_distances"], dtype=np.float32
        )
        raw_obstacle_collision = bool(obstacle_collision)
        raw_self_collision = bool(self_collision)
        raw_environment_collision = bool(environment_collision)
        terminal_obstacle_collision = bool(
            self.terminate_on_collision
            and not self.simple_reaching_mode
            and raw_obstacle_collision
        )
        terminal_self_collision = bool(
            self.terminate_on_collision
            and not self.simple_reaching_mode
            and raw_self_collision
        )
        # S0 preserves the FTP4RM nonterminal contact behavior.  In obstacle
        # stages, configured robot/obstacle or self contact is terminal.
        any_collision = bool(
            raw_obstacle_collision or raw_self_collision or raw_environment_collision
        )
        hard_failure = bool(terminal_obstacle_collision or terminal_self_collision)
        reference_error = float(
            0.5 * np.sum(next_reference_point_distances) + 0.25 * next_rho_orientation
        )
        strict_pose_reached = bool(reference_error < self.reference_success_threshold)
        position_reached = strict_pose_reached
        task_reached = self._advance_success_hold(strict_pose_reached)
        terminated = bool(
            terminal_obstacle_collision
            or terminal_self_collision
            or (task_reached and self.contract.terminate_on_success)
        )
        timeout = bool(self.step_count >= self.horizon and not terminated)
        truncated = bool(timeout)
        if screening:
            # Match reset-time reference validation predicates. Physical
            # obstacle/self/plane contacts were still checked at every substep.
            info.update(
                {
                    "obstacle_collision": raw_obstacle_collision,
                    "self_collision": raw_self_collision,
                    "environment_collision": raw_environment_collision,
                    "joint_limit": joint_limit,
                    "success": bool(
                        task_reached
                        and not self.obstacle_contact_seen
                        and not raw_self_collision
                        and not raw_environment_collision
                        and not joint_limit
                    ),
                    "timeout": timeout,
                    "executed_substeps": executed_substeps,
                    "controller_updates": controller_updates,
                    "success_hold_count": self.success_hold_count,
                }
            )
            if _base_validation:
                info["external_mesh_d_min"] = self._external_mesh_clearance()
            else:
                info.update(self._contract_info())
                info["collision"] = any_collision
                self.previous_safety_clearances = (
                    np.empty(0, dtype=np.float32)
                    if endpoint_geometry is None
                    else endpoint_geometry.distances.astype(np.float32, copy=True)
                )
            self.previous_rho_position = next_rho_position
            self.previous_rho_orientation = next_rho_orientation
            return observation, 0.0, 0.0, terminated, truncated, info
        q_after, qdot_after = self.robot.joint_state()
        ee_position_after = np.asarray(info["ee_position"], dtype=np.float32)
        tcp_path_increment_m = float(
            np.linalg.norm(ee_position_after - ee_position_before)
        )
        joint_path_increment_rad = float(np.linalg.norm(q_after - q_before))
        self.tcp_path_length_m += tcp_path_increment_m
        self.joint_path_length_rad += joint_path_increment_rad
        tcp_path_efficiency_ratio = self.tcp_path_length_m / max(
            self.direct_tcp_distance_m, 1.0e-6
        )
        route_lateral_m, route_vertical_deviation_m = self._tcp_route_deviation(
            ee_position_after
        )
        self.route_lateral_min_m = min(self.route_lateral_min_m, route_lateral_m)
        self.route_lateral_max_m = max(self.route_lateral_max_m, route_lateral_m)
        self.route_vertical_deviation_min_m = min(
            self.route_vertical_deviation_min_m, route_vertical_deviation_m
        )
        self.route_vertical_deviation_max_m = max(
            self.route_vertical_deviation_max_m, route_vertical_deviation_m
        )
        route_candidates = {
            "left": self.route_lateral_max_m,
            "right": -self.route_lateral_min_m,
            "over": self.route_vertical_deviation_max_m,
            "under": -self.route_vertical_deviation_min_m,
        }
        selected_route = max(route_candidates, key=route_candidates.get)
        # Average across joints before the bounded reward mapping. Summing six
        # normalized squared changes made the smoothness term saturate on
        # nearly every transition.
        smooth_velocity = float(
            np.mean(np.square((qdot_after - qdot_before) / self.qdot_observation_scale))
        )
        velocity_magnitude = float(
            np.mean(np.square(qdot_after / self.qdot_observation_scale))
        )
        if endpoint_geometry is None:
            min_distance = 0.80
            max_risk = 0.0
        else:
            min_distance = min(min_distance, endpoint_geometry.distance_min)
            max_risk = max(max_risk, endpoint_geometry.risk_max)
        self_min_distance = min(self_min_distance, endpoint_self_geometry.distance_min)
        self_max_risk = max(self_max_risk, endpoint_self_geometry.risk_max)
        self_min_ttc = min(self_min_ttc, endpoint_self_geometry.ttc_min)
        self_max_approach = max(self_max_approach, endpoint_self_geometry.approach_max)
        if self.simple_reaching_mode:
            max_risk = 0.0
            min_distance = 0.80
            self_max_risk = 0.0
            self_min_distance = self.self_query_distance
            self_min_ttc = self.self_ttc_max
            self_max_approach = 0.0
        reward_result = compute_step_reward(
            reference_error=reference_error,
            obstacle_collision=raw_obstacle_collision,
            obstacle_first_contact=bool(
                raw_obstacle_collision and not contact_seen_before
            ),
            self_collision=raw_self_collision,
            environment_collision=raw_environment_collision,
            environment_first_contact=bool(
                raw_environment_collision and not environment_contact_seen_before
            ),
            obstacle_clearances=(
                ()
                if endpoint_geometry is None
                or (
                    self.simple_reaching_mode
                    and self.reference_proximity_mode == "clearance_margin_envelope"
                )
                else tuple(
                    float(value)
                    for value in endpoint_geometry.distances[
                        (
                            np.ones_like(endpoint_geometry.distances, dtype=bool)
                            if self.reference_proximity_mode == "legacy_base_gated"
                            or endpoint_geometry.clearance_mask is None
                            else endpoint_geometry.clearance_mask
                        )
                    ]
                )
            ),
            swept_obstacle_clearances=(
                ()
                if endpoint_geometry is None or self.simple_reaching_mode
                else tuple(float(value) for value in swept_safety_clearances)
            ),
            process_envelope_clearances=(
                ()
                if process_envelope_clearances is None
                else tuple(float(value) for value in process_envelope_clearances)
            ),
            obstacle_clearance_gates=(
                None
                if endpoint_geometry is None or clearance_gates is None
                else tuple(float(value) for value in clearance_gates)
            ),
            clearance_progress_before=tuple(
                float(value) for value in self.previous_safety_clearances
            ),
            clearance_progress_after=(
                ()
                if endpoint_geometry is None or self.simple_reaching_mode
                else tuple(float(value) for value in endpoint_geometry.distances)
            ),
            parameters=self.reward_parameters,
            obstacle_risk=max_risk,
            self_risk=self_max_risk,
            obstacle_distance=min_distance,
            self_distance=self_min_distance,
            obstacle_safe_distance=self.d_safe,
            self_safe_distance=self.d_self_safe,
            tcp_path_increment_m=tcp_path_increment_m,
            proximity_mode=self.reference_proximity_mode,
        )
        reward = reward_result.reward
        reward_fields = reward_result.fields
        self_collision_step_penalty = reward_result.self_collision_step_penalty
        collision_assisted_reach = bool(task_reached and self.obstacle_contact_seen)
        safe_success = bool(
            task_reached
            and not self.obstacle_contact_seen
            and not raw_self_collision
            and not raw_environment_collision
            and not joint_limit
        )
        cost = reward_result.cost
        info.update(
            {
                **self._contract_info(),
                **self._geometry_info(endpoint_geometry),
                **self._self_geometry_info(endpoint_self_geometry),
                **reward_fields,
                "reference_proximity_mode": self.reference_proximity_mode,
                "near_clearance_source": (
                    "envelope_process_minimum"
                    if measure_process_envelopes
                    else (
                        "envelope_endpoint"
                        if self.reference_proximity_mode == "clearance_margin_envelope"
                        or self.simple_reaching_mode
                        else "bullet_swept"
                    )
                ),
                "endpoint_envelope_minimum_m": (
                    None
                    if endpoint_geometry is None
                    else float(
                        np.min(
                            endpoint_geometry.distances[
                                (
                                    np.ones_like(
                                        endpoint_geometry.distances, dtype=bool
                                    )
                                    if endpoint_geometry.clearance_mask is None
                                    else endpoint_geometry.clearance_mask
                                )
                            ]
                        )
                    )
                ),
                "process_envelope_minimum_m": (
                    None
                    if process_envelope_clearances is None
                    else float(np.min(process_envelope_clearances))
                ),
                "process_envelope_queries": process_envelope_queries,
                "process_envelope_below_margin_substeps": process_envelope_below_margin_substeps,
                "process_envelope_below_margin_duration_s": (
                    process_envelope_below_margin_substeps * self.physics_dt
                ),
                "reward": reward,
                "self_collision_step_penalty": self_collision_step_penalty,
                "hard_penalty": reward_fields["hard_penalty"],
                "safety_penalty": reward_fields["safety_penalty"],
                "terminal_guard_penalty": reward_fields["terminal_guard_penalty"],
                "cost": cost,
                "policy_joint_delta": action.copy(),
                "policy_joint_target": target_positions.copy(),
                "requested_joint_target": requested_target_positions.copy(),
                "policy_joint_velocity": last_commanded_velocity.copy(),
                "commanded_joint_delta": (q_after - q_before).copy(),
                "target_joint_positions": target_positions.copy(),
                "scaled_policy_joint_velocity": last_commanded_velocity.copy(),
                "commanded_joint_velocity": last_commanded_velocity.copy(),
                "joint_velocity": qdot_after.copy(),
                "joint_speed_peak_rad_s": peak_joint_speed,
                "joint_acceleration_peak_rad_s2": peak_joint_acceleration,
                "joint_jerk_peak_rad_s3": peak_joint_jerk,
                "commanded_joint_jerk_peak_rad_s3": peak_commanded_joint_jerk,
                "joint_jerk_rms_rad_s3": float(
                    np.sqrt(joint_jerk_square_sum / max(1, joint_jerk_sample_count))
                ),
                "commanded_joint_jerk_rms_rad_s3": float(
                    np.sqrt(
                        commanded_joint_jerk_square_sum
                        / max(1, commanded_joint_jerk_sample_count)
                    )
                ),
                "tcp_linear_speed_peak_m_s": peak_tcp_linear_speed,
                "tcp_angular_speed_peak_rad_s": peak_tcp_angular_speed,
                "controller_updates": controller_updates,
                "controller_updates_expected": self.controller_updates_per_policy_step,
                "real_control_frequency_hz": self.real_control_frequency_hz,
                "physics_frequency_hz": 1.0 / self.physics_dt,
                "joint_velocity_limiter_fraction": (
                    velocity_limited_substeps / max(1, controller_updates)
                ),
                "joint_acceleration_limiter_fraction": (
                    acceleration_limited_substeps / max(1, controller_updates)
                ),
                "tcp_velocity_limiter_fraction": (
                    tcp_limited_substeps / max(1, controller_updates)
                ),
                "joint_position_clip_fraction": float(
                    np.mean(joint_position_clip > 1.0e-12)
                ),
                "joint_position_clip_max_rad": float(np.max(joint_position_clip)),
                **projection_info,
                "task_reached": task_reached,
                "strict_pose_reached": strict_pose_reached,
                "success_hold_count": self.success_hold_count,
                "success_hold_steps_required": self.success_hold_steps,
                "position_reached": position_reached,
                "timeout": timeout,
                "termination_reason": (
                    "obstacle_collision"
                    if terminal_obstacle_collision
                    else (
                        "self_collision"
                        if terminal_self_collision
                        else (
                            "success"
                            if task_reached and terminated
                            else "timeout" if timeout else "running"
                        )
                    )
                ),
                "collision_assisted_reach": collision_assisted_reach,
                "safe_success": safe_success,
                "success": safe_success,
                "collision": any_collision,
                "obstacle_collision": raw_obstacle_collision,
                "self_collision": raw_self_collision,
                "environment_collision": raw_environment_collision,
                "joint_limit": joint_limit,
                "joint_limit_violation_max_rad": max_joint_limit_violation,
                "hard_failure": bool(
                    terminal_obstacle_collision or terminal_self_collision
                ),
                "obstacle_contact_seen_before": contact_seen_before,
                "obstacle_contact_seen": self.obstacle_contact_seen,
                "control_max_risk": max_risk,
                "control_min_distance": min_distance,
                "control_safety_violation": bool(min_distance < self.d_safe),
                "swept_clearance_body": swept_safety_clearances.copy(),
                "swept_d_min": float(np.min(swept_safety_clearances)),
                "swept_clearance_queries": swept_clearance_queries,
                "control_self_max_risk": self_max_risk,
                "control_self_min_distance": self_min_distance,
                "control_self_min_ttc": self_min_ttc,
                "control_self_max_approach": self_max_approach,
                "control_self_safety_violation": bool(
                    self_min_distance < self.d_self_safe
                ),
                "executed_substeps": executed_substeps,
                "qdot_cmd": last_commanded_velocity.copy(),
                "qdot_measured": qdot_after.copy(),
                "smooth_velocity": smooth_velocity,
                "velocity_magnitude": velocity_magnitude,
                "tcp_path_increment_m": tcp_path_increment_m,
                "tcp_path_length_m": self.tcp_path_length_m,
                "joint_path_increment_rad": joint_path_increment_rad,
                "joint_path_length_rad": self.joint_path_length_rad,
                "direct_tcp_distance_m": self.direct_tcp_distance_m,
                "tcp_path_efficiency_ratio": tcp_path_efficiency_ratio,
                "route_lateral_min_m": self.route_lateral_min_m,
                "route_lateral_max_m": self.route_lateral_max_m,
                "route_vertical_deviation_min_m": (self.route_vertical_deviation_min_m),
                "route_vertical_deviation_max_m": (self.route_vertical_deviation_max_m),
                "selected_avoidance_route": selected_route,
                "rho_position": self.previous_rho_position,
                "next_rho_position": next_rho_position,
                "rho_orientation": self.previous_rho_orientation,
                "next_rho_orientation": next_rho_orientation,
            }
        )
        self.previous_rho_position = next_rho_position
        self.previous_rho_orientation = next_rho_orientation
        self.previous_safety_clearances = (
            np.empty(0, dtype=np.float32)
            if endpoint_geometry is None or self.simple_reaching_mode
            else np.asarray(endpoint_geometry.distances, dtype=np.float32).copy()
        )
        self._mark_training_diagnostics(info)
        if self.training_diagnostics_mode == "minimal":
            cost = float("nan")  # Explicitly unmeasured; this PPO uses reward only.
        return observation, reward, cost, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return p.renderFrame(physicsClientId=self.client_id)
        if self.render_mode == "human":
            p.isConnected(self.client_id)
        return None

    def close(self) -> None:
        if self._target_dynamic_generator is not None:
            self._target_dynamic_generator.close()
            self._target_dynamic_generator = None
        self.robot.envelope_model.close()
        p.disconnect(self.client_id)
