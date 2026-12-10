"""Environment configuration, controller setup and spaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from gymnasium import spaces
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.simulation.obstacle_primitives import (
    shape_probabilities,
    box_rehearsal_probability,
)
from rl_risk_sac.envs.joint_motion_controller import BoundedJointMotionController
from rl_risk_sac.prediction import LSTMObstaclePredictor, load_lstm_predictor
from rl_risk_sac.robots.mujoco_robot import MuJoCoRobot
from rl_risk_sac.tasks.reference_reaching import (
    obstacle_feature_dim,
    reference_ppo_observation_dim,
)
from rl_risk_sac.utils.runtime_config import RuntimeConfig
from rl_risk_sac.utils.obstacle_counts import (
    hybrid_static_count_distribution,
    dynamic_obstacle_count,
    dynamic_active_count,
)
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.envs.thesis_episode import EpisodeContract


class EnvironmentSetupMixin:
    """Configure the environment once; episodes reuse the loaded world."""

    def _configure_environment(
        self, config: dict[str, Any], render_mode: str | None = None
    ) -> None:
        if render_mode not in {None, "human", "rgb_array"}:
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")
        self.render_mode = render_mode
        # Visualization-only wall-clock pacing.  Normal training/evaluation
        # leaves this at zero, so it cannot change simulation semantics or
        # throughput.  Human replay may set it to physics_dt / playback_speed
        # to make all 240 Hz substeps visible in the MuJoCo viewer.
        self._visualization_substep_delay_s = 0.0
        self._visualization_input_callback: Callable[[], None] | None = None
        self._episode_obstacle_sampling_spec: dict[str, Any] | None = None
        self._evaluation_forced_goal: (
            tuple[np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        # Only observation-time, current-state distances are cached. The key
        # also checks exact joints/OBBs so an external state restore cannot
        # accidentally reuse distances from another configuration.
        self._safety_clearance_cache: tuple[tuple, np.ndarray] | None = None
        from rl_risk_sac.utils.checkpoint_config import normalize_config

        config = normalize_config(config)
        self.config = config
        self._target_dynamic_generator = None
        self.generalization_scene_info = {}
        from rl_risk_sac.envs.target_scenes import validate_target_scenes

        validate_target_scenes(config)
        self.target_scenes_enabled = bool(
            config["thesis"].get("target_scenes", {}).get("enabled", False)
        )
        from rl_risk_sac.envs.target_dynamic_scenes import (
            validate_target_dynamic_scenes,
        )

        validate_target_dynamic_scenes(config)
        self.target_dynamic_enabled = bool(
            config["thesis"].get("target_dynamic", {}).get("enabled", False)
        )
        self._target_scene_request = None
        self._target_scene_opening = None
        self._target_scene_previous_tcp = None
        self._scene_reference_callback = None
        self.runtime = RuntimeConfig.from_mapping(config)
        self._plane_clearance_enabled = np.asarray(
            [spec.plane_clearance_enabled for spec in self.runtime.robot.envelopes],
            dtype=bool,
        )
        thesis = config["thesis"]
        self.static_obstacle_shape_probabilities = shape_probabilities(
            thesis.get("static_obstacle_shape_probabilities")
        )
        self.static_obstacle_box_episode_probability = box_rehearsal_probability(thesis)
        self.shape_generalization_enabled = bool(
            np.any(self.static_obstacle_shape_probabilities[1:] > 0)
        )
        self.dynamic_endpoint_clearance_scope = str(
            thesis.get("dynamic_endpoint_clearance_scope", "full_path")
        )
        self.dynamic_obstacle_count = dynamic_obstacle_count(thesis)
        self.dynamic_active_count = dynamic_active_count(thesis)
        self.dynamic_composition_pairing = bool(
            thesis.get("dynamic_composition_pairing", False)
        )
        self.dynamic_obstacle_spacing = str(
            thesis.get("dynamic_obstacle_spacing", "legacy")
        )
        if self.dynamic_obstacle_spacing not in {"legacy", "synchronized"}:
            raise ValueError("dynamic_obstacle_spacing must be legacy or synchronized")
        if self.dynamic_endpoint_clearance_scope not in {"full_path", "current"}:
            raise ValueError(
                "dynamic_endpoint_clearance_scope must be full_path or current"
            )
        if thesis.get("simulation_backend", "mujoco") != "mujoco":
            raise ValueError("only the MuJoCo simulation backend is supported")
        self.simulation_backend = "mujoco"
        self.simple_reaching_mode = bool(thesis["simple_reaching_mode"])
        self.terminate_on_collision = bool(thesis["terminate_on_collision"])
        observation = thesis["observation"]
        reward = thesis["reward"]
        configured_reward_mode = str(reward["reward_mode"])
        if configured_reward_mode != "reference_ppo":
            raise ValueError("only reward.reward_mode=reference_ppo is supported")
        self.reward_mode = "reference_ppo"
        self.reference_dynamics_contract = True
        self.physics_dt = float(thesis["physics_dt"])
        self.control_dt = float(thesis["control_dt"])
        self.substeps = int(round(self.control_dt / self.physics_dt))
        if not np.isclose(self.substeps * self.physics_dt, self.control_dt):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        self.obstacle_geometry_check_interval = int(
            thesis["obstacle_geometry_check_interval_substeps"]
        )
        if not 1 <= self.obstacle_geometry_check_interval <= self.substeps:
            raise ValueError(
                "obstacle_geometry_check_interval_substeps must be in [1, substeps]"
            )
        self.horizon = int(thesis["horizon"])
        self.action_mode = str(thesis["action_mode"])
        if self.action_mode != "joint_delta":
            raise ValueError("reference PPO requires action_mode=joint_delta")
        # Explicit absolute joint-position bounds.  These are intentionally
        # independent from the Actor's per-decision joint-delta range.
        self.configured_joint_lower_limits = np.asarray(
            thesis.get("joint_position_lower_limits_rad", [-2.0 * np.pi] * 6),
            dtype=np.float64,
        )
        self.configured_joint_upper_limits = np.asarray(
            thesis.get("joint_position_upper_limits_rad", [2.0 * np.pi] * 6),
            dtype=np.float64,
        )
        if (
            self.configured_joint_lower_limits.shape != (6,)
            or self.configured_joint_upper_limits.shape != (6,)
            or not np.isfinite(self.configured_joint_lower_limits).all()
            or not np.isfinite(self.configured_joint_upper_limits).all()
            or np.any(
                self.configured_joint_upper_limits <= self.configured_joint_lower_limits
            )
        ):
            raise ValueError("invalid configured joint-position limits")
        self.joint_target_margin = float(thesis["joint_target_margin_rad"])
        self.joint_limit_tolerance = float(thesis["joint_limit_tolerance_rad"])
        if self.joint_target_margin < 0.0 or self.joint_limit_tolerance <= 0.0:
            raise ValueError("invalid joint target margin or limit tolerance")
        self.qdot_observation_scale = np.full(
            6,
            float(thesis["qdot_observation_scale"]),
            dtype=np.float32,
        )
        if np.any(self.qdot_observation_scale <= 0.0):
            raise ValueError("qdot observation scales must be positive")
        self.success_hold_steps = int(thesis["success_hold_steps"])
        if self.success_hold_steps < 1:
            raise ValueError("success_hold_steps must be positive")
        self.ee_linear_velocity_scale = float(thesis["ee_linear_velocity_scale"])
        self.ee_angular_velocity_scale = float(thesis["ee_angular_velocity_scale"])
        if (
            self.ee_linear_velocity_scale <= 0.0
            or self.ee_angular_velocity_scale <= 0.0
        ):
            raise ValueError("end-effector velocity scales must be positive")
        reference_settings = thesis["reference_ppo"]
        self.reference_success_threshold = float(
            reference_settings["success_threshold"]
        )
        if self.reference_success_threshold <= 0.0:
            raise ValueError("reference_ppo.success_threshold must be positive")
        reference_gravity = reference_settings["gravity"]
        self.gravity = np.asarray(reference_gravity, dtype=np.float64)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all():
            raise ValueError("reference_ppo.gravity must contain three finite values")
        configured_motor_forces = reference_settings["motor_forces"]
        self.motor_forces = np.asarray(configured_motor_forces, dtype=np.float64)
        if self.motor_forces.shape != (6,) or np.any(self.motor_forces <= 0.0):
            raise ValueError(
                "reference_ppo.motor_forces must contain six positive values"
            )
        motion = thesis["joint_motion_controller"]
        self.bounded_joint_motion_enabled = bool(motion.get("enabled", True))
        self.real_control_frequency_hz = float(motion["real_control_frequency_hz"])
        self.real_control_dt = 1.0 / self.real_control_frequency_hz
        self.controller_updates_per_policy_step = int(
            round(self.control_dt * self.real_control_frequency_hz)
        )
        smoothing = motion["trajectory_smoothing"]
        self.motion_controller = (
            BoundedJointMotionController(
                joint_velocity_limits=np.asarray(
                    motion["joint_velocity_limits_rad_s"], dtype=np.float64
                ),
                joint_acceleration_limits=np.asarray(
                    motion["joint_acceleration_limits_rad_s2"], dtype=np.float64
                ),
                position_gain=float(motion["position_gain_s_inv"]),
                position_tolerance=float(motion["position_tolerance_rad"]),
                trajectory_smoothing_enabled=bool(smoothing["enabled"]),
                butterworth_cutoff_hz=float(smoothing["butterworth_cutoff_hz"]),
                quintic_blend_duration_s=float(smoothing["quintic_blend_duration_s"]),
            )
            if self.bounded_joint_motion_enabled
            else None
        )
        plane_settings = reference_settings["mounting_plane"]
        self.mounting_plane_enabled = bool(plane_settings["enabled"])
        self.mounting_plane_height = float(plane_settings["height_m"])
        if not np.isfinite(self.mounting_plane_height):
            raise ValueError("reference_ppo.mounting_plane.height_m must be finite")
        ignored_plane_links = plane_settings["ignored_link_names"]
        if not isinstance(ignored_plane_links, list) or not all(
            isinstance(name, str) for name in ignored_plane_links
        ):
            raise ValueError(
                "reference_ppo.mounting_plane.ignored_link_names must be a string list"
            )
        self.mounting_plane_ignored_link_names = set(ignored_plane_links)
        self.mounting_plane_id: int | None = None
        self._mounting_plane_ignored_link_ids: set[int] = set()
        self.obstacle_half_extents_min = np.asarray(
            thesis["obstacle_half_extents_min_m"],
            dtype=np.float32,
        )
        self.obstacle_half_extents_max = np.asarray(
            thesis["obstacle_half_extents_max_m"],
            dtype=np.float32,
        )
        if (
            self.obstacle_half_extents_min.shape != (3,)
            or self.obstacle_half_extents_max.shape != (3,)
            or not np.isfinite(self.obstacle_half_extents_min).all()
            or not np.isfinite(self.obstacle_half_extents_max).all()
            or np.any(self.obstacle_half_extents_min <= 0.0)
            or np.any(self.obstacle_half_extents_max < self.obstacle_half_extents_min)
        ):
            raise ValueError(
                "obstacle OBB half-extents bounds must be finite positive 3-vectors "
                "with min <= max"
            )
        self.obstacle_speed = float(thesis["obstacle_speed"])
        if not np.isfinite(self.obstacle_speed) or self.obstacle_speed <= 0.0:
            raise ValueError("obstacle_speed must be finite and positive")
        dynamic_motion = thesis["dynamic_motion"]
        self.dynamic_obstacle_randomize_size = bool(
            dynamic_motion.get("randomize_size", False)
        )
        self.dynamic_motion_mode = str(dynamic_motion["mode"])
        if self.dynamic_motion_mode not in {
            "smooth_linear_oscillation",
            "one_way_linear",
        }:
            raise ValueError("unsupported dynamic_motion.mode")
        dynamic_half_extents = dynamic_motion["half_extents_m"]
        self.dynamic_obstacle_half_extents = np.asarray(
            dynamic_half_extents, dtype=np.float32
        )
        if (
            self.dynamic_obstacle_half_extents.shape != (3,)
            or not np.isfinite(self.dynamic_obstacle_half_extents).all()
            or np.any(self.dynamic_obstacle_half_extents <= 0.0)
        ):
            raise ValueError(
                "dynamic_motion.half_extents_m must contain three finite "
                "positive values"
            )
        dynamic_prediction = thesis["dynamic_prediction"]
        self.dynamic_prediction_enabled = bool(dynamic_prediction["enabled"])
        self.dynamic_prediction_mode = str(dynamic_prediction["mode"])
        if self.dynamic_prediction_enabled and self.dynamic_prediction_mode != "lstm":
            raise ValueError("dynamic_prediction.mode must be lstm")
        self.dynamic_prediction_margin = float(dynamic_prediction["margin_m"])
        if (
            not np.isfinite(self.dynamic_prediction_margin)
            or self.dynamic_prediction_margin < 0.0
        ):
            raise ValueError(
                "dynamic_prediction.margin_m must be finite and non-negative"
            )
        self.dynamic_history_sample_hz = float(dynamic_prediction["history_sample_hz"])
        self.dynamic_history_length = int(dynamic_prediction["history_length"])
        if (
            not np.isfinite(self.dynamic_history_sample_hz)
            or self.dynamic_history_sample_hz <= 0.0
        ):
            raise ValueError(
                "dynamic_prediction.history_sample_hz must be finite and positive"
            )
        if self.dynamic_history_length < 2:
            raise ValueError("dynamic_prediction.history_length must be at least 2")
        history_interval = 1.0 / self.dynamic_history_sample_hz
        self.dynamic_history_interval_substeps = int(
            round(history_interval / self.physics_dt)
        )
        if self.dynamic_history_interval_substeps < 1 or not np.isclose(
            self.dynamic_history_interval_substeps * self.physics_dt,
            history_interval,
            rtol=0.0,
            atol=1.0e-9,
        ):
            raise ValueError(
                "dynamic prediction history frequency must be an integer "
                "multiple of the physics step"
            )
        horizon_fractions = np.asarray(
            dynamic_prediction["horizon_fractions"],
            dtype=np.float32,
        )
        if (
            horizon_fractions.shape != (3,)
            or not np.isfinite(horizon_fractions).all()
            or np.any(horizon_fractions <= 0.0)
            or np.any(np.diff(horizon_fractions) <= 0.0)
            or not np.isclose(float(horizon_fractions[-1]), 1.0)
        ):
            raise ValueError(
                "dynamic_prediction.horizon_fractions must contain three "
                "strictly increasing positive values ending at 1"
            )
        self.dynamic_prediction_times = (horizon_fractions * self.control_dt).astype(
            np.float32
        )
        self.dynamic_predictor: LSTMObstaclePredictor | None = None
        if self.dynamic_prediction_enabled:
            checkpoint = dynamic_prediction["checkpoint"]
            if not checkpoint:
                raise ValueError(
                    "dynamic_prediction.checkpoint is required when LSTM prediction is enabled"
                )
            self.dynamic_predictor = load_lstm_predictor(
                checkpoint,
                expected_history_length=self.dynamic_history_length,
                expected_history_hz=self.dynamic_history_sample_hz,
                expected_horizon_times=self.dynamic_prediction_times,
                device=str(dynamic_prediction["device"]),
            )
            # Use the checkpoint's exact timestamps in the swept-volume
            # metadata.  A legacy horizon may extend at most 5% beyond the
            # 0.4 s action period and is therefore conservative.
            self.dynamic_prediction_times = self.dynamic_predictor.horizon_times.copy()
        self.dynamic_prediction_window_start_s = float(
            dynamic_prediction.get("window_start_s", 0.0)
        )
        if (
            not np.isfinite(self.dynamic_prediction_window_start_s)
            or not 0
            <= self.dynamic_prediction_window_start_s
            < self.dynamic_prediction_times[-1]
            or (
                self.dynamic_prediction_window_start_s > 0
                and not self.dynamic_prediction_enabled
            )
        ):
            raise ValueError(
                "dynamic prediction window start must precede the enabled prediction horizon"
            )
        self.blocking_obstacle_mode = bool(thesis["blocking_obstacle_mode"])
        self.mesh_clearance_diagnostics_enabled = False
        self.training_diagnostics_mode = "full"
        self.d_safe = float(thesis["d_safe"])
        self_collision_config = thesis["self_collision"]
        self.d_self_safe = float(self_collision_config["safe_distance_m"])
        self.self_query_distance = float(self_collision_config["query_distance_m"])
        self.self_ttc_max = float(self_collision_config["ttc_max_s"])
        self.self_approach_velocity_scale = float(
            self_collision_config["approach_velocity_scale"]
        )
        self.self_ttc_tau = float(self_collision_config["ttc_tau_s"])
        if not 0.0 < self.d_self_safe < self.self_query_distance:
            raise ValueError("self collision distances must satisfy 0 < safe < query")
        self.position_tolerance = float(thesis["position_tolerance"])
        self.orientation_tolerance = float(thesis["orientation_tolerance"])
        if not 0.0 < self.position_tolerance <= 0.20:
            raise ValueError("position_tolerance must be in (0, 0.20]")
        if not 0.0 < self.orientation_tolerance <= np.pi:
            raise ValueError("orientation_tolerance must be in (0, pi]")
        # Missing in archived checkpoints: retain their reward semantics for
        # deterministic replay rather than silently applying a new objective.
        self.reference_proximity_mode = str(
            reward.get("reference_proximity_mode", "legacy_base_gated")
        )
        if self.reference_proximity_mode not in {
            "legacy_base_gated",
            "clearance_margin_envelope",
        }:
            raise ValueError("unknown reference proximity mode")
        self.reward_parameters = {
            # Archived checkpoint configurations retain their original scale.
            "reference_goal_reward_scale": float(
                reward.get("reference_goal_reward_scale", 1.0)
            ),
            "reference_obstacle_threshold": float(
                reward["reference_obstacle_threshold_m"]
            ),
            "reference_obstacle_clearance_weight": float(
                reward["reference_obstacle_clearance_weight"]
            ),
            "reference_obstacle_clearance_power": float(
                reward["reference_obstacle_clearance_power"]
            ),
            "reference_obstacle_collision_penalty": float(
                reward["reference_obstacle_collision_penalty"]
            ),
            # Old checkpoint-embedded configurations predate the separate
            # first-contact cost. Falling back to the per-step value preserves
            # their historical evaluation semantics.
            "reference_obstacle_collision_entry_penalty": float(
                reward.get(
                    "reference_obstacle_collision_entry_penalty",
                    reward["reference_obstacle_collision_penalty"],
                )
            ),
            "reference_self_collision_penalty": float(
                reward["reference_self_collision_penalty"]
            ),
            "reference_environment_collision_penalty": float(
                reward["reference_environment_collision_penalty"]
            ),
            "reference_environment_collision_entry_penalty": float(
                reward.get(
                    "reference_environment_collision_entry_penalty",
                    reward["reference_environment_collision_penalty"],
                )
            ),
            "reference_tcp_path_length_weight": float(
                reward.get("reference_tcp_path_length_weight", 0.0)
            ),
            "reference_base_clearance_decrease_start": float(
                reward.get("reference_base_clearance_decrease_start_m", 0.001)
            ),
            "reference_base_clearance_decrease_full": float(
                reward.get("reference_base_clearance_decrease_full_m", 0.010)
            ),
            "reference_clearance_improvement_weight": float(
                reward.get("reference_clearance_improvement_weight", 0.0)
            ),
            "reference_clearance_degradation_weight": float(
                reward.get("reference_clearance_degradation_weight", 0.0)
            ),
            "reference_clearance_risk_cap": float(
                reward.get("reference_clearance_risk_cap", 2.0)
            ),
            "reference_clearance_guard_distance": float(
                reward.get("reference_clearance_guard_distance_m", 0.01)
            ),
            "reference_clearance_guard_weight": float(
                reward.get("reference_clearance_guard_weight", 0.0)
            ),
            # Missing in archived checkpoints: preserve the outer warning ramp.
            "reference_clearance_margin_only": reward.get(
                "reference_clearance_margin_only", False
            ),
            # Experiment A is opt-in; archived checkpoints remain endpoint-only.
            "reference_clearance_process_minimum": reward.get(
                "reference_clearance_process_minimum", False
            ),
        }
        if not isinstance(
            self.reward_parameters["reference_clearance_process_minimum"], bool
        ):
            raise ValueError("reference_clearance_process_minimum must be a boolean")
        if self.reward_parameters["reference_clearance_process_minimum"] and (
            self.reference_proximity_mode != "clearance_margin_envelope"
            or self.simple_reaching_mode
        ):
            raise ValueError(
                "process envelope penalty requires a non-S0 clearance-margin environment"
            )
        if not isinstance(
            self.reward_parameters["reference_clearance_margin_only"], bool
        ):
            raise ValueError("reference_clearance_margin_only must be a boolean")
        if (
            self.reward_parameters["reference_clearance_margin_only"]
            and self.reference_proximity_mode != "clearance_margin_envelope"
        ):
            raise ValueError(
                "margin-only penalty requires clearance_margin_envelope mode"
            )
        for name, value in self.reward_parameters.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.reward_parameters["reference_goal_reward_scale"] <= 0.0:
            raise ValueError("reference_goal_reward_scale must be positive")
        if self.reward_parameters["reference_obstacle_clearance_power"] <= 0.0:
            raise ValueError("reference_obstacle_clearance_power must be positive")
        if not (
            self.reward_parameters["reference_base_clearance_decrease_start"]
            < self.reward_parameters["reference_base_clearance_decrease_full"]
        ):
            raise ValueError("Base clearance-decrease gate must satisfy start < full")
        progress_enabled = (
            self.reward_parameters["reference_clearance_improvement_weight"] > 0.0
            or self.reward_parameters["reference_clearance_degradation_weight"] > 0.0
        )
        if (
            progress_enabled
            and self.reward_parameters["reference_obstacle_clearance_weight"] > 0.0
        ):
            raise ValueError(
                "executed clearance progress must replace, not duplicate, "
                "the legacy absolute proximity penalty"
            )
        if self.reward_parameters["reference_clearance_risk_cap"] < 1.0:
            raise ValueError("reference clearance risk cap must be at least one")
        if self.reward_parameters["reference_clearance_guard_distance"] <= 0.0:
            raise ValueError("reference clearance guard distance must be positive")
        if self.reference_proximity_mode == "clearance_margin_envelope":
            if not (
                0.0
                < self.reward_parameters["reference_clearance_guard_distance"]
                < self.reward_parameters["reference_obstacle_threshold"]
            ):
                raise ValueError("dual-zone distances must satisfy 0 < guard < warning")
            if self.reward_parameters["reference_obstacle_clearance_power"] <= 1.0:
                raise ValueError(
                    "clearance-margin proximity requires power greater than one"
                )
            if progress_enabled:
                raise ValueError(
                    "dual-zone proximity replaces clearance-progress shaping"
                )
        self.goal_sample_max_attempts = int(thesis["goal_sample_max_attempts"])
        if self.goal_sample_max_attempts < 1:
            raise ValueError("goal_sample_max_attempts must be positive")
        self.scene_sample_max_attempts = int(thesis["scene_sample_max_attempts"])
        self.obstacle_shape_sample_max_attempts = int(
            thesis.get("obstacle_shape_sample_max_attempts", 8)
        )
        if self.obstacle_shape_sample_max_attempts < 1:
            raise ValueError("obstacle_shape_sample_max_attempts must be positive")
        if self.scene_sample_max_attempts < 1:
            raise ValueError("scene_sample_max_attempts must be positive")
        fixed_goal = thesis["fixed_orientation_goal"]
        self.fixed_orientation_goal_enabled = bool(fixed_goal["enabled"])
        if not self.fixed_orientation_goal_enabled:
            raise ValueError(
                "the active S0/S1/S2 pipeline requires fixed_orientation_goal.enabled=true"
            )
        self.fixed_goal_euler = np.asarray(fixed_goal["euler_rad"], dtype=np.float64)
        self.fixed_initial_joint_positions = np.asarray(
            fixed_goal["initial_joint_positions_rad"],
            dtype=np.float64,
        )
        if (
            self.fixed_goal_euler.shape != (3,)
            or not np.isfinite(self.fixed_goal_euler).all()
        ):
            raise ValueError(
                "fixed_orientation_goal.euler_rad must contain 3 finite angles"
            )
        if (
            self.fixed_initial_joint_positions.shape != (6,)
            or not np.isfinite(self.fixed_initial_joint_positions).all()
        ):
            raise ValueError(
                "fixed_orientation_goal.initial_joint_positions_rad must contain 6 finite angles"
            )
        self.fixed_goal_quaternion = np.asarray(
            p.getQuaternionFromEuler(self.fixed_goal_euler.tolist()), dtype=np.float32
        )
        self.contract = EpisodeContract()
        self.rng = np.random.default_rng(int(config["seed"]))

        self.client_id = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.configureWorld(physicsClientId=self.client_id, **thesis.get("mujoco", {}))
        if self.client_id < 0:
            raise RuntimeError(
                "failed to connect to MuJoCo; human rendering requires an available display"
            )
        self.robot = MuJoCoRobot(
            self.runtime.robot,
            Path(config["robot"]["urdf"]),
            self.client_id,
        )
        self.robot_id = -1
        self.obstacle_id: int | None = None
        self._obstacle_body_id: int | None = None
        self._obstacle_body_ids: list[int] = []
        self.obstacle_positions = np.empty((0, 3), dtype=np.float32)
        self.obstacle_velocities = np.empty((0, 3), dtype=np.float32)
        self.obstacle_half_extents_all = np.empty((0, 3), dtype=np.float32)
        self.obstacle_quaternions = np.empty((0, 4), dtype=np.float32)
        self.obstacle_dynamic_mask = np.empty(0, dtype=bool)
        self.dynamic_motion_centers = np.empty((0, 3), dtype=np.float32)
        self.dynamic_motion_directions = np.empty((0, 3), dtype=np.float32)
        self.dynamic_motion_amplitudes = np.empty(0, dtype=np.float32)
        self.dynamic_motion_angular_frequencies = np.empty(0, dtype=np.float32)
        self.dynamic_motion_phases = np.empty(0, dtype=np.float32)
        self.dynamic_motion_time = 0.0
        self.dynamic_history_substeps = 0
        self.dynamic_position_history: list[list[tuple[float, np.ndarray]]] = []
        self._dynamic_prediction_cache: dict[int, tuple[float, np.ndarray]] = {}
        self._dynamic_envelope_cache: dict[int, tuple] = {}
        self.obstacle_position = np.zeros(3, dtype=np.float32)
        self.obstacle_velocity = np.zeros(3, dtype=np.float32)
        self.obstacle_half_extents = self.obstacle_half_extents_min.copy()
        self.obstacle_quaternion = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.goal_position = np.zeros(3, dtype=np.float32)
        self.goal_quaternion = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.goal_joint_positions = np.zeros(6, dtype=np.float32)
        self.goal_ik_validation: dict[str, Any] = {}
        self.goal_sample_attempts_last = 0
        self.step_count = 0
        self.success_hold_count = 0
        self.obstacle_contact_seen = False
        self.environment_contact_seen = False
        if self.motion_controller is not None:
            self.motion_controller.reset()
        self.previous_rho_position = 0.0
        self.previous_rho_orientation = 0.0
        self.previous_safety_clearances = np.empty(0, dtype=np.float32)
        observation_config = thesis["observation"]
        self.reference_point_offset_m = float(
            observation_config["reference_point_offset_m"]
        )
        obstacle_set_config = observation_config["obstacle_set"]
        self.max_obstacles = int(obstacle_set_config["max_obstacles"])
        self.obstacle_feature_mode = str(
            obstacle_set_config.get("feature_mode", "clearance_direction")
        )
        self.obstacle_feature_dim = obstacle_feature_dim(self.obstacle_feature_mode)
        if self.max_obstacles < 1:
            raise ValueError("observation.obstacle_set.max_obstacles must be positive")
        raw_count_probabilities = thesis["static_obstacle_count_probabilities"]
        if not isinstance(raw_count_probabilities, dict) or not raw_count_probabilities:
            raise ValueError(
                "static_obstacle_count_probabilities must be a non-empty mapping"
            )
        count_probabilities: list[tuple[int, float]] = []
        for raw_count, raw_probability in raw_count_probabilities.items():
            count = int(raw_count)
            probability = float(raw_probability)
            if count < 1 or count > self.max_obstacles:
                raise ValueError(
                    f"static obstacle counts must be in [1, {self.max_obstacles}]"
                )
            if not np.isfinite(probability) or probability < 0.0:
                raise ValueError(
                    "static obstacle count probabilities must be finite and non-negative"
                )
            count_probabilities.append((count, probability))
        count_probabilities.sort()
        probability_sum = sum(probability for _, probability in count_probabilities)
        if probability_sum <= 0.0:
            raise ValueError(
                "static obstacle count probabilities must contain positive mass"
            )
        self.static_obstacle_counts = np.asarray(
            [count for count, _ in count_probabilities], dtype=np.int64
        )
        self.static_obstacle_count_probabilities = np.asarray(
            [probability / probability_sum for _, probability in count_probabilities],
            dtype=np.float64,
        )
        self.hybrid_static_obstacle_count = int(thesis["hybrid_static_obstacle_count"])
        (
            self.hybrid_static_obstacle_counts,
            self.hybrid_static_obstacle_count_probabilities,
        ) = hybrid_static_count_distribution(thesis)
        if (
            self.hybrid_static_obstacle_count < 1
            or self.hybrid_static_obstacle_count + 1 > self.max_obstacles
        ):
            raise ValueError(
                "hybrid_static_obstacle_count must leave room for one "
                "dynamic obstacle"
            )
        allowed_layouts = {
            "legacy_blocking",
            "workspace_random",
            "path_offset",
            "mixed",
            "structured",
            "grounded_path",
            "grounded_random",
            "suspended_path",
            "suspended_random",
            "physical_mixed",
        }
        raw_layout_probabilities = thesis["static_obstacle_layout_probabilities"]
        if (
            not isinstance(raw_layout_probabilities, dict)
            or not raw_layout_probabilities
        ):
            raise ValueError(
                "static_obstacle_layout_probabilities must be a non-empty mapping"
            )
        layout_probabilities: list[tuple[str, float]] = []
        for raw_layout, raw_probability in raw_layout_probabilities.items():
            layout = str(raw_layout)
            probability = float(raw_probability)
            if layout not in allowed_layouts:
                raise ValueError(
                    f"unknown static obstacle layout {layout!r}; expected one of "
                    f"{sorted(allowed_layouts)}"
                )
            if not np.isfinite(probability) or probability < 0.0:
                raise ValueError(
                    "static obstacle layout probabilities must be finite and non-negative"
                )
            layout_probabilities.append((layout, probability))
        layout_probability_sum = sum(
            probability for _, probability in layout_probabilities
        )
        if layout_probability_sum <= 0.0:
            raise ValueError(
                "static obstacle layout probabilities must contain positive mass"
            )
        self.static_obstacle_layouts = tuple(
            layout for layout, _ in layout_probabilities
        )
        self.static_obstacle_layout_probabilities = np.asarray(
            [
                probability / layout_probability_sum
                for _, probability in layout_probabilities
            ],
            dtype=np.float64,
        )
        physical_mixture = thesis["physical_obstacle_mixture"]
        self.physical_challenging_episode_probability = float(
            physical_mixture["challenging_episode_probability"]
        )
        self.physical_grounded_probability = float(
            physical_mixture["grounded_probability"]
        )
        self.physical_extra_path_probability = float(
            physical_mixture["extra_path_probability"]
        )
        self.physical_max_path_obstacles = int(physical_mixture["max_path_obstacles"])
        self.physical_suspended_bottom_min = float(
            physical_mixture["suspended_bottom_min_m"]
        )
        self.physical_obstacle_top_max = float(physical_mixture["obstacle_top_max_m"])
        self.physical_path_clearance_max = float(
            physical_mixture["path_clearance_max_m"]
        )
        self.path_offset_min = float(thesis["path_offset_min_m"])
        self.path_offset_max = float(thesis["path_offset_max_m"])
        self.obstacle_surface_clearance_min = float(
            thesis["obstacle_surface_clearance_min_m"]
        )
        self.obstacle_endpoint_clearance_min = float(
            thesis.get("obstacle_endpoint_clearance_min_m", 0.05)
        )
        self.structured_offset_min = float(thesis["structured_offset_min_m"])
        self.structured_offset_max = float(thesis["structured_offset_max_m"])
        if not (
            0.0 <= self.path_offset_min <= self.path_offset_max
            and self.obstacle_surface_clearance_min >= 0.0
            and np.isfinite(self.obstacle_endpoint_clearance_min)
            and self.obstacle_endpoint_clearance_min > 0.0
            and 0.0 <= self.structured_offset_min <= self.structured_offset_max
        ):
            raise ValueError("invalid static obstacle layout distance settings")
        self.obstacle_layout = "none"
        self.obstacle_layouts: tuple[str, ...] = ()
        # Reset selects one requested layout per episode. It remains fixed
        # while infeasible goals are rejected, so accepted episodes preserve
        # the configured layout mixture instead of biasing toward layouts
        # that are easier to sample.
        self._requested_obstacle_layout: str | None = None
        self._requested_static_obstacle_count: int | None = None
        self._requested_physical_layout_plan: tuple[str, ...] = ()
        if self.reference_point_offset_m <= 0.0:
            raise ValueError("observation.reference_point_offset_m must be positive")
        self._link_name_to_id: dict[str, int] = {}
        self._collision_link_ids: set[int] = set()
        self._self_link_order: list[int] = []
        self._self_link_rank: dict[int, int] = {}
        self._self_pair_link_ids: list[tuple[int, int]] = []
        self._self_pair_slots: list[tuple[int, int]] = []

        # Loading the URDF dominates short curriculum episodes. Keep one world
        # alive for the lifetime of the environment and reset only its state.
        self._initialize_world()

        observation_dim = (
            S0_OBSERVATION_DIM
            if self.simple_reaching_mode
            else reference_ppo_observation_dim(
                self.max_obstacles, self.obstacle_feature_dim
            )
        )
        low = np.full(observation_dim, -np.inf, dtype=np.float32)
        high = np.full(observation_dim, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(
            low,
            high,
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            shape=(6,),
            low=-np.inf,
            high=np.inf,
            dtype=np.float32,
        )
