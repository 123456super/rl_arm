"""Single loader and validator for the active thesis PPO configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rl_risk_sac.utils.runtime_config import RuntimeConfig
from rl_risk_sac.utils.obstacle_counts import hybrid_static_count_distribution, dynamic_obstacle_count, dynamic_active_count
from rl_risk_sac.envs.scene_prefetch import validate_scene_prefetch
from rl_risk_sac.simulation.obstacle_primitives import shape_probabilities, box_rehearsal_probability
from rl_risk_sac.envs.generalization_scenes import validate_generalization_scenes
from rl_risk_sac.envs.target_scenes import validate_target_scenes
from rl_risk_sac.envs.target_dynamic_scenes import validate_target_dynamic_scenes
from rl_risk_sac.envs.target_scene_prefetch import validate_target_scene_prefetch


def load_config(path: str | Path) -> dict[str, Any]:
    config = _load_config_with_includes(Path(path))
    validate_config(config)
    return config


def _load_config_with_includes(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        current = yaml.safe_load(file) or {}
    merged: dict[str, Any] = {}
    for include in current.pop("includes", []) or []:
        include_path = Path(include)
        if not include_path.is_absolute():
            include_path = path.parent / include_path
        deep_update(merged, _load_config_with_includes(include_path))
    deep_update(merged, current)
    return merged


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _require(config: dict[str, Any], *paths: tuple[str, ...]) -> None:
    for path in paths:
        current: Any = config
        for key in path:
            if not isinstance(current, dict) or key not in current:
                raise KeyError(f"Missing required config key: {'.'.join(path)}")
            current = current[key]


def _positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
    number = float(value)
    valid = np.isfinite(number) and (number >= 0.0 if allow_zero else number > 0.0)
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return number


def validate_config(config: dict[str, Any]) -> None:
    """Validate only fields that affect the current S0/S1/S2 pipeline."""
    allowed = {"seed", "device", "device_selection", "robot", "thesis", "ppo", "train"}
    unknown = set(config) - allowed
    if unknown:
        raise KeyError(f"obsolete or unknown top-level config sections: {sorted(unknown)}")
    simulation = config.get("thesis", {})
    validate_generalization_scenes(config)
    validate_target_scenes(config)
    validate_target_dynamic_scenes(config)
    validate_target_scene_prefetch(config)
    shape_probabilities(simulation.get("static_obstacle_shape_probabilities"))
    if simulation.get('dynamic_endpoint_clearance_scope', 'full_path') not in {'full_path', 'current'}:
        raise ValueError('dynamic_endpoint_clearance_scope must be full_path or current')
    box_rehearsal_probability(simulation)
    if simulation.get("simulation_backend", "mujoco") != "mujoco":
        raise ValueError("thesis.simulation_backend must be mujoco")
    settings = simulation.get("mujoco", {})
    unexpected = set(settings) - {"velocity_gain", "position_gain", "gravity_compensation", "solver_iterations"}
    if unexpected:
        raise ValueError(f"unknown MuJoCo settings: {sorted(unexpected)}")
    for key in ("velocity_gain", "position_gain", "solver_iterations"):
        if key in settings:
            _positive(settings[key], f"thesis.mujoco.{key}")
    if "solver_iterations" in settings and int(settings["solver_iterations"]) != settings["solver_iterations"]:
        raise ValueError("thesis.mujoco.solver_iterations must be an integer")
    if "gravity_compensation" in settings and not isinstance(settings["gravity_compensation"], bool):
        raise ValueError("thesis.mujoco.gravity_compensation must be a boolean")
    _require(
        config,
        ("seed",), ("device",), ("device_selection",), ("robot",),
        ("thesis",), ("ppo",), ("train",),
        ("robot", "urdf"), ("robot", "base_position"),
        ("robot", "joint_names"), ("robot", "tool_link_name"),
        ("robot", "reset", "default_joint_positions"), ("robot", "envelopes"),
        ("thesis", "physics_dt"), ("thesis", "control_dt"),
        ("thesis", "horizon"), ("thesis", "action_mode"),
        ("thesis", "joint_position_lower_limits_rad"),
        ("thesis", "joint_position_upper_limits_rad"),
        ("thesis", "joint_delta_limit_rad"),
        ("thesis", "reference_ppo"), ("thesis", "reward"),
        ("thesis", "joint_motion_controller"),
        ("thesis", "observation", "obstacle_set"), ("thesis", "scene_mixture"),
        ("thesis", "simple_reaching_mode"), ("thesis", "blocking_obstacle_mode"),
        ("thesis", "stage"), ("thesis", "terminate_on_collision"),
        ("thesis", "obstacle_geometry_check_interval_substeps"),
        ("thesis", "joint_target_margin_rad"),
        ("thesis", "joint_limit_tolerance_rad"),
        ("thesis", "qdot_observation_scale"), ("thesis", "success_hold_steps"),
        ("thesis", "ee_linear_velocity_scale"),
        ("thesis", "ee_angular_velocity_scale"),
        ("thesis", "obstacle_half_extents_min_m"),
        ("thesis", "obstacle_half_extents_max_m"),
        ("thesis", "obstacle_speed"), ("thesis", "d_safe"),
        ("thesis", "position_tolerance"), ("thesis", "orientation_tolerance"),
        ("thesis", "goal_sample_max_attempts"),
        ("thesis", "scene_sample_max_attempts"),
        ("thesis", "dynamic_motion"), ("thesis", "dynamic_prediction"),
        ("thesis", "self_collision"),
        ("thesis", "fixed_orientation_goal"),
        ("thesis", "static_obstacle_count_probabilities"),
        ("thesis", "hybrid_static_obstacle_count"),
        ("thesis", "static_obstacle_layout_probabilities"),
        ("thesis", "physical_obstacle_mixture"),
        ("thesis", "path_offset_min_m"), ("thesis", "path_offset_max_m"),
        ("thesis", "obstacle_surface_clearance_min_m"),
        ("thesis", "structured_offset_min_m"),
        ("thesis", "structured_offset_max_m"),
        ("ppo", "gamma"), ("ppo", "gae_lambda"), ("ppo", "clip_ratio"),
        ("ppo", "epochs"), ("ppo", "minibatch_size"),
        ("ppo", "actor_lr"), ("ppo", "critic_lr"), ("ppo", "hidden_dims"),
        ("ppo", "entropy_coef"), ("ppo", "value_coef"),
        ("ppo", "normalize_advantage"), ("ppo", "advantage_clip"),
        ("ppo", "max_grad_norm"), ("ppo", "target_kl"),
        ("ppo", "max_abs_log_ratio"), ("ppo", "action_std_init"),
        ("ppo", "lr_decay"), ("ppo", "actor_lr_final"),
        ("ppo", "critic_lr_final"), ("ppo", "adaptive_kl_lr"),
        ("ppo", "actor_std_lr_adaptation"),
        ("ppo", "actor_std_lr_ema_decay"), ("ppo", "actor_lr_min"),
        ("train", "num_envs"), ("train", "rollout_length"),
        ("train", "save_interval"), ("train", "update_log_interval"),
        ("train", "stage_transfer_action_std"),
        ("train", "output_dir"),
    )
    residual_limit = config["thesis"].get("residual_joint_delta_limit_rad")
    if residual_limit is not None:
        if isinstance(residual_limit, bool):
            raise ValueError("thesis.residual_joint_delta_limit_rad must be null or positive")
        _positive(residual_limit, "thesis.residual_joint_delta_limit_rad")
    runtime = RuntimeConfig.from_mapping(config)
    if len(runtime.robot.joint_names) != len(runtime.robot.reset.default_joint_positions):
        raise ValueError("robot reset positions must match robot joint count")
    if "capsules" in config["robot"]:
        raise ValueError("robot.capsules has been removed; use the eight calibrated envelopes")
    if tuple(e.name for e in runtime.robot.envelopes) != tuple(map(str, range(1, 9))):
        raise ValueError("robot.envelopes must be ordered and named 1 through 8")
    for envelope in runtime.robot.envelopes:
        if not isinstance(envelope.plane_clearance_enabled, bool):
            raise ValueError("envelope plane_clearance_enabled must be a boolean")
        _positive(envelope.radius, f"envelope {envelope.name} radius")
        if envelope.shape not in {"sphere", "capsule", "cylinder"}:
            raise ValueError(f"unknown envelope shape {envelope.shape!r}")
        start, end = np.asarray(envelope.start), np.asarray(envelope.end)
        if not np.isfinite(start).all() or not np.isfinite(end).all():
            raise ValueError("envelope endpoints must be finite")
        if envelope.shape == "sphere":
            if not np.array_equal(start, end):
                raise ValueError("sphere envelope endpoints must coincide")
        elif np.linalg.norm(end - start) <= 1e-9:
            raise ValueError("cylinder/capsule envelope must have positive length")
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in envelope.color):
            raise ValueError("envelope colors must be finite RGB values in [0, 1]")
    selection = runtime.device_selection
    _positive(selection.min_free_memory_gb, "device_selection.min_free_memory_gb", allow_zero=True)
    _positive(selection.memory_weight, "device_selection.memory_weight", allow_zero=True)
    _positive(selection.compute_weight, "device_selection.compute_weight", allow_zero=True)
    if selection.memory_weight == 0.0 and selection.compute_weight == 0.0:
        raise ValueError("device selection weights cannot both be zero")

    thesis = config["thesis"]
    s0_scaling = thesis["s0_observation_scaling"]
    if set(s0_scaling) != {"position_error_scale_m"}:
        raise KeyError("S0 observation scaling accepts only position_error_scale_m")
    _positive(s0_scaling["position_error_scale_m"], "thesis.s0_observation_scaling.position_error_scale_m")
    if not isinstance(thesis["observation"].get("base_clearance_prediction", False), bool):
        raise ValueError("thesis.observation.base_clearance_prediction must be a boolean")
    physical_mixture = thesis["physical_obstacle_mixture"]
    required_physical_fields = {
        "challenging_episode_probability", "grounded_probability",
        "extra_path_probability", "max_path_obstacles",
        "suspended_bottom_min_m", "obstacle_top_max_m",
        "path_clearance_max_m",
    }
    missing_physical_fields = required_physical_fields - set(physical_mixture)
    if missing_physical_fields:
        raise KeyError(
            "missing thesis.physical_obstacle_mixture fields: "
            f"{sorted(missing_physical_fields)}"
        )
    for field in (
        "challenging_episode_probability", "grounded_probability",
        "extra_path_probability",
    ):
        probability = float(physical_mixture[field])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"thesis.physical_obstacle_mixture.{field} must be in [0, 1]"
            )
    max_path_obstacles = int(physical_mixture["max_path_obstacles"])
    if max_path_obstacles < 1:
        raise ValueError(
            "thesis.physical_obstacle_mixture.max_path_obstacles must be positive"
        )
    suspended_bottom = _positive(
        physical_mixture["suspended_bottom_min_m"],
        "thesis.physical_obstacle_mixture.suspended_bottom_min_m",
    )
    obstacle_top = _positive(
        physical_mixture["obstacle_top_max_m"],
        "thesis.physical_obstacle_mixture.obstacle_top_max_m",
    )
    if obstacle_top <= suspended_bottom:
        raise ValueError("physical obstacle top must exceed suspended bottom")
    _positive(
        physical_mixture["path_clearance_max_m"],
        "thesis.physical_obstacle_mixture.path_clearance_max_m",
        allow_zero=True,
    )
    reward = thesis["reward"]
    _positive(
        reward.get("reference_goal_reward_scale", 1.0),
        "thesis.reward.reference_goal_reward_scale",
    )
    proximity_mode = str(reward.get("reference_proximity_mode", "legacy_base_gated"))
    if proximity_mode not in {"legacy_base_gated", "clearance_margin_envelope"}:
        raise ValueError("unknown reference proximity mode")
    margin_only = reward.get("reference_clearance_margin_only", False)
    if not isinstance(margin_only, bool):
        raise ValueError("reference_clearance_margin_only must be a boolean")
    if margin_only and proximity_mode != "clearance_margin_envelope":
        raise ValueError("margin-only penalty requires clearance_margin_envelope mode")
    process_minimum = reward.get("reference_clearance_process_minimum", False)
    if not isinstance(process_minimum, bool):
        raise ValueError("reference_clearance_process_minimum must be a boolean")
    if process_minimum and (
        proximity_mode != "clearance_margin_envelope" or thesis["simple_reaching_mode"]
    ):
        raise ValueError("process envelope penalty requires a non-S0 clearance-margin environment")
    if proximity_mode == "clearance_margin_envelope":
        warning_distance = _positive(
            reward["reference_obstacle_threshold_m"],
            "thesis.reward.reference_obstacle_threshold_m",
        )
        guard_distance = _positive(
            reward["reference_clearance_guard_distance_m"],
            "thesis.reward.reference_clearance_guard_distance_m",
        )
        if guard_distance >= warning_distance:
            raise ValueError("dual-zone distances must satisfy 0 < guard < warning")
        power = _positive(reward["reference_obstacle_clearance_power"],
                          "thesis.reward.reference_obstacle_clearance_power")
        if power <= 1.0:
            raise ValueError("clearance-margin proximity requires power greater than one")
        for key in ("reference_obstacle_clearance_weight", "reference_clearance_guard_weight"):
            _positive(reward[key], f"thesis.reward.{key}", allow_zero=True)
        if any(float(reward.get(key, 0.0)) != 0.0 for key in (
            "reference_clearance_improvement_weight", "reference_clearance_degradation_weight",
        )):
            raise ValueError("dual-zone proximity replaces clearance-progress shaping")
    _positive(
        reward.get("reference_tcp_path_length_weight", 0.0),
        "thesis.reward.reference_tcp_path_length_weight",
        allow_zero=True,
    )
    entry_collision_penalty = _positive(
        reward["reference_obstacle_collision_entry_penalty"],
        "thesis.reward.reference_obstacle_collision_entry_penalty",
        allow_zero=True,
    )
    continuation_collision_penalty = _positive(
        reward["reference_obstacle_collision_penalty"],
        "thesis.reward.reference_obstacle_collision_penalty",
        allow_zero=True,
    )
    if entry_collision_penalty < continuation_collision_penalty:
        raise ValueError(
            "obstacle first-contact penalty must not be smaller than the "
            "continuation penalty"
        )
    environment_entry_penalty = _positive(
        reward["reference_environment_collision_entry_penalty"],
        "thesis.reward.reference_environment_collision_entry_penalty",
        allow_zero=True,
    )
    environment_continuation_penalty = _positive(
        reward["reference_environment_collision_penalty"],
        "thesis.reward.reference_environment_collision_penalty",
        allow_zero=True,
    )
    if environment_entry_penalty < environment_continuation_penalty:
        raise ValueError(
            "environment first-contact penalty must not be smaller than the "
            "continuation penalty"
        )
    obsolete_thesis = {
        "protocol", "self_safety_projection", "joint_pose_curriculum",
        "action_limit_rad",
    } & set(thesis)
    if obsolete_thesis:
        raise KeyError(
            f"obsolete thesis config fields: {sorted(obsolete_thesis)}"
        )
    stage = str(thesis["stage"])
    if stage not in {"s0", "s1", "s2"}:
        raise ValueError("thesis.stage must be one of s0, s1, s2")
    if not bool(thesis["fixed_orientation_goal"]["enabled"]):
        raise ValueError(
            "the active S0/S1/S2 pipeline requires fixed_orientation_goal.enabled=true"
        )
    if bool(thesis["simple_reaching_mode"]) != (stage == "s0"):
        raise ValueError(
            "simple_reaching_mode must be true only for the S0 configuration"
        )
    physics_dt = _positive(thesis["physics_dt"], "thesis.physics_dt")
    control_dt = _positive(thesis["control_dt"], "thesis.control_dt")
    ratio = control_dt / physics_dt
    if not np.isclose(ratio, round(ratio), rtol=0.0, atol=1.0e-6):
        raise ValueError("thesis.control_dt must be an integer multiple of physics_dt")
    motion = thesis["joint_motion_controller"]
    required_motion_fields = {
        "robot_generation", "real_control_frequency_hz",
        "joint_velocity_limits_rad_s", "joint_acceleration_limits_rad_s2",
        "position_gain_s_inv", "position_tolerance_rad",
    }
    missing_motion_fields = required_motion_fields - set(motion)
    if missing_motion_fields:
        raise KeyError(
            "missing thesis.joint_motion_controller fields: "
            f"{sorted(missing_motion_fields)}"
        )
    bounded_motion_enabled = bool(motion.get("enabled", True))
    if str(motion["robot_generation"]) != "ur5_cb3_1":
        raise ValueError("joint motion controller must target ur5_cb3_1")
    real_frequency = _positive(
        motion["real_control_frequency_hz"],
        "joint_motion_controller.real_control_frequency_hz",
    )
    if bounded_motion_enabled:
        if not np.isclose(real_frequency, 125.0, rtol=0.0, atol=1.0e-9):
            raise ValueError("UR5 CB3.1 real control frequency must be 125 Hz")
        physics_frequency = 1.0 / physics_dt
        if real_frequency > physics_frequency + 1.0e-9:
            raise ValueError(
                "real controller frequency cannot exceed the physics frequency"
            )
        real_ticks = control_dt * real_frequency
        if not np.isclose(real_ticks, round(real_ticks), rtol=0.0, atol=1.0e-9):
            raise ValueError("each policy period must contain an integer CB3.1 control tick count")
    for field in ("joint_velocity_limits_rad_s", "joint_acceleration_limits_rad_s2"):
        values = np.asarray(motion[field], dtype=np.float64)
        if values.shape != (6,) or not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError(f"joint_motion_controller.{field} must contain six positive values")
    joint_velocity_limits = np.asarray(
        motion["joint_velocity_limits_rad_s"], dtype=np.float64
    )
    if bounded_motion_enabled and np.any(
        joint_velocity_limits > np.deg2rad(30.0) + 1.0e-9
    ):
        raise ValueError("UR5 training joint speed must not exceed 30 deg/s")
    for field in (
        "position_gain_s_inv", "position_tolerance_rad",
    ):
        _positive(motion[field], f"joint_motion_controller.{field}")
    smoothing = motion.get("trajectory_smoothing")
    if not isinstance(smoothing, dict):
        raise KeyError(
            "joint_motion_controller.trajectory_smoothing must be configured"
        )
    required_smoothing_fields = {
        "enabled", "butterworth_cutoff_hz", "quintic_blend_duration_s",
    }
    missing_smoothing_fields = required_smoothing_fields - set(smoothing)
    if missing_smoothing_fields:
        raise KeyError(
            "missing joint_motion_controller.trajectory_smoothing fields: "
            f"{sorted(missing_smoothing_fields)}"
        )
    cutoff_hz = _positive(
        smoothing["butterworth_cutoff_hz"],
        "joint_motion_controller.trajectory_smoothing.butterworth_cutoff_hz",
    )
    _positive(
        smoothing["quintic_blend_duration_s"],
        "joint_motion_controller.trajectory_smoothing.quintic_blend_duration_s",
    )
    policy_frequency_hz = 1.0 / control_dt
    if cutoff_hz >= 0.5 * policy_frequency_hz:
        raise ValueError(
            "Butterworth cutoff must be below the policy-rate Nyquist frequency"
        )
    if bounded_motion_enabled:
        maximum_executable_delta = float(np.min(joint_velocity_limits)) * control_dt
        if float(thesis["joint_delta_limit_rad"]) > maximum_executable_delta + 1.0e-9:
            raise ValueError(
                "joint_delta_limit_rad must fit within one policy period at the "
                "configured joint speed"
            )
        if not np.isclose(
            float(thesis["qdot_observation_scale"]),
            float(np.max(joint_velocity_limits)),
            rtol=0.0,
            atol=1.0e-9,
        ):
            raise ValueError(
                "qdot_observation_scale must equal the configured joint speed limit"
            )
    if str(thesis["action_mode"]) != "joint_delta":
        raise ValueError("only thesis.action_mode=joint_delta is supported")
    lower = np.asarray(thesis["joint_position_lower_limits_rad"], dtype=np.float64)
    upper = np.asarray(thesis["joint_position_upper_limits_rad"], dtype=np.float64)
    if (
        lower.shape != (6,) or upper.shape != (6,)
        or not np.isfinite(lower).all() or not np.isfinite(upper).all()
        or np.any(upper <= lower)
    ):
        raise ValueError(
            "joint position limits must contain six finite lower/upper pairs"
        )
    if np.any(lower < -2.0 * np.pi - 1.0e-9) or np.any(
        upper > 2.0 * np.pi + 1.0e-9
    ):
        raise ValueError("UR5 CB3.1 joint position limits must stay within +/-360 deg")
    for name in ("joint_delta_limit_rad", "horizon"):
        _positive(thesis[name], f"thesis.{name}")
    for stage in ("s0", "s1", "s2"):
        values = thesis["scene_mixture"].get(stage)
        if not isinstance(values, dict) or not values:
            raise ValueError(f"thesis.scene_mixture.{stage} must be non-empty")
        if set(values) - {"none", "static", "dynamic", "hybrid"}:
            raise ValueError(f"invalid scene in thesis.scene_mixture.{stage}")
        probabilities = np.asarray(list(values.values()), dtype=np.float64)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0.0) or probabilities.sum() <= 0.0:
            raise ValueError(f"invalid probabilities in thesis.scene_mixture.{stage}")
    if int(thesis["scene_sample_max_attempts"]) < 1:
        raise ValueError("thesis.scene_sample_max_attempts must be positive")
    if int(thesis.get("obstacle_shape_sample_max_attempts", 8)) < 1:
        raise ValueError("thesis.obstacle_shape_sample_max_attempts must be positive")
    max_obstacles = int(thesis["observation"]["obstacle_set"]["max_obstacles"])
    _positive(
        thesis.get("obstacle_endpoint_clearance_min_m", 0.05),
        "thesis.obstacle_endpoint_clearance_min_m",
    )
    obstacle_set = thesis["observation"]["obstacle_set"]
    feature_mode = str(obstacle_set.get("feature_mode", "clearance_direction"))
    if feature_mode != "clearance_direction":
        raise ValueError(
            "thesis.observation.obstacle_set.feature_mode must be "
            "clearance_direction"
        )
    hybrid_static_count = int(thesis["hybrid_static_obstacle_count"])
    hybrid_static_count_distribution(thesis)
    dynamic_obstacle_count(thesis)
    dynamic_active_count(thesis)
    paired_motion = thesis.get("dynamic_composition_pairing", False)
    if not isinstance(paired_motion, bool):
        raise ValueError("dynamic_composition_pairing must be boolean")
    if paired_motion and thesis.get("dynamic_obstacle_spacing") != "synchronized":
        raise ValueError("dynamic_composition_pairing requires synchronized spacing")
    if thesis.get("dynamic_obstacle_spacing", "legacy") not in {"legacy", "synchronized"}:
        raise ValueError("dynamic_obstacle_spacing must be legacy or synchronized")
    if not isinstance(thesis["dynamic_motion"].get("randomize_size", False), bool):
        raise ValueError("dynamic_motion.randomize_size must be boolean")
    if hybrid_static_count < 1 or hybrid_static_count + 1 > max_obstacles:
        raise ValueError(
            "thesis.hybrid_static_obstacle_count must leave room for one "
            "dynamic obstacle"
        )

    ppo = config["ppo"]
    if not 0.0 < float(ppo["gamma"]) <= 1.0 or not 0.0 < float(ppo["gae_lambda"]) <= 1.0:
        raise ValueError("ppo.gamma and ppo.gae_lambda must be in (0, 1]")
    for name in ("clip_ratio", "actor_lr", "critic_lr"):
        _positive(ppo[name], f"ppo.{name}")
    if int(ppo["epochs"]) < 1 or int(ppo["minibatch_size"]) < 1:
        raise ValueError("PPO epochs and minibatch size must be positive")
    if len(ppo["hidden_dims"]) != 2 or any(int(value) < 1 for value in ppo["hidden_dims"]):
        raise ValueError("ppo.hidden_dims must contain two positive widths")

    train = config["train"]
    diagnostics = train.get('environment_diagnostics', 'full')
    if diagnostics not in {'full', 'minimal'}:
        raise ValueError('train.environment_diagnostics must be full or minimal')
    if diagnostics == 'minimal' and (
            thesis['simple_reaching_mode'] or proximity_mode != 'clearance_margin_envelope'
            or not process_minimum
            or reward.get('reference_clearance_improvement_weight', 0.) != 0
            or reward.get('reference_clearance_degradation_weight', 0.) != 0):
        raise ValueError('minimal diagnostics requires process-envelope rewards without clearance progress')
    validate_scene_prefetch(config)
    if int(train.get("scene_reset_max_attempts", 16)) < 1:
        raise ValueError("train.scene_reset_max_attempts must be positive")
    for name in ("num_envs", "rollout_length", "save_interval", "update_log_interval"):
        if int(train[name]) < 1:
            raise ValueError(f"train.{name} must be positive")
    _positive(train["stage_transfer_action_std"], "train.stage_transfer_action_std")

    dynamic = thesis.get("dynamic_prediction", {})
    start = float(dynamic.get('window_start_s', 0.))
    if (not np.isfinite(start) or start < 0
            or (start > 0 and (not dynamic.get('enabled', False)
                              or start >= float(thesis['control_dt']) * 1.05))):
        raise ValueError('dynamic prediction window start must precede the enabled prediction horizon')
    if dynamic.get("enabled", False):
        _require(
            config,
            ("thesis", "dynamic_prediction", "mode"),
            ("thesis", "dynamic_prediction", "checkpoint"),
            ("thesis", "dynamic_prediction", "history_sample_hz"),
            ("thesis", "dynamic_prediction", "history_length"),
            ("thesis", "dynamic_prediction", "horizon_fractions"),
        )
        if dynamic["mode"] != "lstm":
            raise ValueError("only LSTM dynamic prediction is supported")
        _positive(dynamic["history_sample_hz"], "dynamic history frequency")
        if int(dynamic["history_length"]) < 2:
            raise ValueError("dynamic history length must be at least two")
        # Frozen inference needs no training recipe. Validate one only when supplied.
        training = dynamic.get("training")
        if training is None:
            return
        for name in ("train_samples", "validation_samples", "test_samples", "epochs", "batch_size", "hidden_size", "num_layers"):
            if int(training[name]) < 1:
                raise ValueError(f"dynamic_prediction.training.{name} must be positive")
        _positive(training["learning_rate"], "dynamic LSTM learning rate")
        checkpoint_parent = Path(str(dynamic["checkpoint"])).parent
        if Path(str(training["output_dir"])) != checkpoint_parent:
            raise ValueError(
                "dynamic LSTM training.output_dir must equal the checkpoint parent"
            )
