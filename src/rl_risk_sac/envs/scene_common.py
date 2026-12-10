"""Shared scene objects, motion laws and independent frozen reference execution."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as sim

SCENE_INFO_FIELDS = (
    "scene_generation_version",
    "static_blocker_count",
    "static_blocker_times_s",
    "scene_reference_success",
    "dynamic_motion_type",
    "dynamic_conflict_time_s",
    "dynamic_counterfactual_collision",
    "dynamic_reference_route",
    "dynamic_counterfactual_contact_s",
    "dynamic_generation_replays",
    "dynamic_generation_rejections",
    "target_scene_family",
    "scene_object_count",
    "scene_primitive_count",
    "target_compartment_index",
    "target_depth_m",
    "opening_width_m",
    "opening_height_m",
    "opening_origin",
    "opening_inward_normal",
    "nominal_approach_blocked",
    "target_scene_entry_crossed",
    "target_scene_rejections",
)


def crossing_motion(anchor, direction, conflict_time, amplitude, speed):
    """Cross anchor at conflict_time with instantaneous speed == peak speed."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if not norm > 1.0e-8:
        raise ValueError("motion direction must be nonzero")
    direction /= norm
    omega = float(speed / amplitude)
    phase = float(-np.pi / 2 - omega * conflict_time)
    return (
        np.asarray(anchor, dtype=np.float64),
        direction,
        float(amplitude),
        omega,
        phase,
    )


def motion_position(motion, time):
    center, direction, amplitude, omega, phase = motion
    # Positive rate + zero angular frequency encodes single-pass translation.
    # Legacy oscillations have omega > 0; static pieces have a zero rate.
    if omega == 0:
        return center + direction * amplitude * np.asarray(time)[..., None]
    return center + direction * amplitude * np.cos(phase + omega * time)


def linear_crossing_motion(anchor, direction, conflict_time, speed):
    """Reach anchor once, at conflict_time, without reversing or wrapping."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if (
        not np.isfinite(direction).all()
        or norm <= 1.0e-8
        or not np.isfinite([conflict_time, speed]).all()
        or speed <= 0
    ):
        raise ValueError(
            "linear motion requires a finite direction/time and positive speed"
        )
    direction = direction / norm
    start = np.asarray(anchor, dtype=np.float64) - direction * speed * conflict_time
    return start, direction, float(speed), 0.0, 0.0


def motion_velocity(motion, time):
    _, direction, amplitude, omega, phase = motion
    if omega == 0:
        return direction * amplitude
    return -direction * amplitude * omega * np.sin(phase + omega * time)


@dataclass
class SceneObject:
    kind: str
    half: np.ndarray
    quaternion: np.ndarray
    position: np.ndarray
    layout: str
    motion: tuple | None = None


class FrozenSceneReference:
    def __init__(self, owner):
        import torch
        from rl_risk_sac.algorithms.thesis_ppo import (
            ThesisPPOAgent,
            load_policy_for_evaluation,
        )
        from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
            ThesisHomotopyEnv,
        )

        path = Path(owner.config["thesis"]["scene_reference_checkpoint"])
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        payload = torch.load(path, map_location="cpu", weights_only=False)
        reference_config = payload["config"]
        hardware_parameter_test = owner.config.get('simulation_hardware_parameters') is not None
        # A reference trajectory must use the same arm and servo.
        for key in (
            "joint_motion_controller",
            "physics_dt",
            "control_dt",
            "joint_delta_limit_rad",
            "fixed_orientation_goal",
        ):
            if hardware_parameter_test and key == 'joint_motion_controller':
                continue  # Keep scene certification on its archived reference servo.
            if reference_config["thesis"][key] != owner.config["thesis"][key]:
                raise ValueError(f"scene reference checkpoint has different {key}")
        if reference_config["robot"] != owner.config["robot"]:
            raise ValueError("scene reference checkpoint has different robot geometry")
        config = deepcopy(owner.config)
        if hardware_parameter_test:
            config['thesis']['joint_motion_controller'] = deepcopy(reference_config['thesis']['joint_motion_controller'])
            config['thesis']['horizon'] = reference_config['thesis']['horizon']
            config['thesis'].pop('gate_input_motion_normalization', None)
            config['thesis'].pop('gate_input_horizon_steps', None)
            config.pop('simulation_hardware_parameters', None)
        config["device"] = "cpu"
        config["device_selection"]["print_summary"] = False
        if "target_dynamic" in config["thesis"]:
            config["thesis"]["target_dynamic"]["enabled"] = False
            config["thesis"]["dynamic_motion"]["mode"] = "smooth_linear_oscillation"
        config["thesis"]["stage"] = payload["agent"]["stage"]
        if config["thesis"]["stage"] not in {"s1", "s2"}:
            raise ValueError(
                "scene reference requires an S1/S2 checkpoint including Base and Residual"
            )
        # Use the reference network's exact input contract, with current scene physics.
        for key in (
            "observation",
            "s0_observation_scaling",
            "residual_joint_delta_limit_rad",
        ):
            config["thesis"][key] = deepcopy(reference_config["thesis"][key])
        config["ppo"]["hidden_dims"] = reference_config["ppo"]["hidden_dims"]
        config["thesis"]["terminate_on_collision"] = False
        config["thesis"]["dynamic_prediction"]["enabled"] = False
        config["thesis"]["dynamic_prediction"]["window_start_s"] = 0.0
        config["thesis"]["static_obstacle_box_episode_probability"] = 0.0
        config["thesis"]["hybrid_static_obstacle_count_probabilities"] = {1: 1.0}
        config["train"]["target_scene_prefetch"] = {"enabled": False}
        self.env = ThesisHomotopyEnv(config)
        self.env.dynamic_prediction_enabled = owner.dynamic_prediction_enabled
        self.env.dynamic_predictor = owner.dynamic_predictor
        self.env.dynamic_prediction_times = owner.dynamic_prediction_times.copy()
        self.env.dynamic_prediction_window_start_s = (
            owner.dynamic_prediction_window_start_s
        )
        try:
            self.agent = ThesisPPOAgent(self.env.observation_space.shape[0], 6, config)
            # Optimizer momentum is irrelevant for the frozen scene reference.
            load_policy_for_evaluation(
                self.agent,
                {
                    k: v
                    for k, v in payload["agent"].items()
                    if not k.endswith("_optimizer")
                },
            )
        except BaseException:
            self.env.close()
            raise
        self.owner = owner

    def close(self):
        self.env.close()

    def reset_reference(self, objects, *, base_validation=False):
        e, owner = self.env, self.owner
        e.configure_episode(
            "none",
            terminate_on_success=False,
            forced_goal_position=owner.goal_position,
            forced_goal_quaternion=owner.goal_quaternion,
            forced_goal_joint_positions=owner.goal_joint_positions,
        )
        e.reset(seed=0)
        self.install(e, objects)
        return e._observe(base_validation=base_validation)[0]

    @staticmethod
    def install(env, objects):
        env._disable_obstacle()
        count = len(objects)
        env.obstacle_positions = np.asarray(
            [o.position for o in objects], dtype=np.float32
        ).reshape(count, 3)
        env.obstacle_velocities = np.zeros((count, 3), dtype=np.float32)
        env.obstacle_half_extents_all = np.asarray(
            [o.half for o in objects], dtype=np.float32
        ).reshape(count, 3)
        env.obstacle_quaternions = np.asarray(
            [o.quaternion for o in objects], dtype=np.float32
        ).reshape(count, 4)
        env.obstacle_dynamic_mask = np.asarray(
            [o.motion is not None for o in objects], dtype=bool
        )
        env.obstacle_layouts = tuple(o.layout for o in objects)
        env.obstacle_kinds = tuple(o.kind for o in objects)
        motions = [
            (
                o.motion
                if o.motion is not None
                else (o.position, np.zeros(3), 0.0, 0.0, 0.0)
            )
            for o in objects
        ]
        env.dynamic_motion_centers = np.asarray(
            [m[0] for m in motions], dtype=np.float32
        ).reshape(count, 3)
        env.dynamic_motion_directions = np.asarray(
            [m[1] for m in motions], dtype=np.float32
        ).reshape(count, 3)
        env.dynamic_motion_amplitudes = np.asarray(
            [m[2] for m in motions], dtype=np.float32
        )
        env.dynamic_motion_angular_frequencies = np.asarray(
            [m[3] for m in motions], dtype=np.float32
        )
        env.dynamic_motion_phases = np.asarray(
            [m[4] for m in motions], dtype=np.float32
        )
        env.dynamic_position_history = [[] for _ in objects]
        for i, obj in enumerate(objects):
            if obj.motion is None:
                continue
            center, direction, amplitude, omega, phase = obj.motion
            env.obstacle_velocities[i] = motion_velocity(obj.motion, 0.0)
            env.dynamic_position_history[i] = [
                (float(t), motion_position(obj.motion, t).astype(np.float32))
                for t in -np.arange(env.dynamic_history_length - 1, -1, -1)
                / env.dynamic_history_sample_hz
            ]
        env._sync_primary_obstacle()
        env._create_obstacle_bodies()
        env._safety_clearance_cache = None
