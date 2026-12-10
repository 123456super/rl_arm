"""Observable gate features and exact execution contracts shared by deployment.

This module contains no supervised model, risk oracle or rollout classifier.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.tasks.reference_reaching import REFERENCE_BASE_OBSERVATION_DIM

STATE_DIM = 56




def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def execution_contract(env, policy_sha256: str) -> dict:
    """Bind the RL gate to its policy, feature scales, geometry and controller."""
    t = env.config["thesis"]
    keys = (
        "simulation_backend",
        "physics_dt",
        "control_dt",
        "mujoco",
        "joint_motion_controller",
        "joint_delta_limit_rad",
        "residual_joint_delta_limit_rad",
        "joint_position_lower_limits_rad",
        "joint_position_upper_limits_rad",
        "joint_limit_tolerance_rad",
        "reference_ppo",
        "observation",
        "ur5_envelopes",
    )
    # The exact compiled geometry captures the URDF/envelope configuration too.
    world = sim._world(env.client_id)
    robot_geoms = world.geom_ids(env.robot_id)
    return json.loads(
        json.dumps(
            dict(
                policy_sha256=policy_sha256,
                mujoco_version=mujoco.__version__,
                control_dt=env.control_dt,
                physics_dt=env.physics_dt,
                state_dim=STATE_DIM,
                robot=env.config["robot"],
                execution={k: t.get(k) for k in keys},
                robot_geom_types=world.model.geom_type[robot_geoms].tolist(),
                robot_geom_sizes=world.model.geom_size[robot_geoms].tolist(),
                robot_geom_positions=world.model.geom_pos[robot_geoms].tolist(),
                robot_geom_quaternions=world.model.geom_quat[robot_geoms].tolist(),
                mesh_vertices_sha256=hashlib.sha256(
                    world.model.mesh_vert.tobytes()
                ).hexdigest(),
                body_mass=world.model.body_mass.tolist(),
                body_inertia=world.model.body_inertia.tolist(),
                max_obstacles=env.max_obstacles,
                feature_dim=env.obstacle_feature_dim,
            ),
            sort_keys=True,
        )
    )


def require_static(env) -> None:
    if env.contract.scene != "static" or np.any(env.obstacle_dynamic_mask):
        raise ValueError("risk gate v1 supports static scenes only")


def risk_features(
    env, observation: np.ndarray, action: np.ndarray
) -> dict[str, np.ndarray]:
    require_static(env)
    return candidate_features(env, observation, action)


def candidate_features(
    env, observation: np.ndarray, action: np.ndarray
) -> dict[str, np.ndarray]:
    """Observable candidate inputs; no static forecast or future labels.

    Static risk labels retain their guard in risk_features. A separately
    checked swept-volume transfer adapter may reuse these observable inputs.
    """
    raw = np.asarray(observation, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if raw.shape != env.observation_space.shape or not np.isfinite(raw).all():
        raise ValueError(
            "risk features require the current raw environment observation"
        )
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError("risk candidate must contain six finite joint increments")
    controller = env.motion_controller
    if not env.bounded_joint_motion_enabled or controller is None:
        raise ValueError("risk gate v1 requires the bounded joint controller")
    q, velocity = env.robot.joint_state_exact()
    lower, upper = env.effective_joint_position_limits()
    cs = controller._state_snapshot()
    normalization = env.config['thesis'].get('gate_input_motion_normalization')
    velocity_scale = (controller.velocity_limits if normalization is None else
                      np.asarray(normalization['joint_velocity_limits_rad_s']))
    acceleration_scale = (controller.acceleration_limits if normalization is None else
                          np.asarray(normalization['joint_acceleration_limits_rad_s2']))
    scales = [
        velocity_scale,
        acceleration_scale,
        velocity_scale,
        velocity_scale,
        velocity_scale,
        velocity_scale,
    ]
    state = np.concatenate(
        [
            2 * (q - lower) / (upper - lower) - 1,
            velocity / velocity_scale,
            raw[22:25],
            raw[25:28] / np.pi,
            *[v / scale for v, scale in zip(cs[:6], scales, strict=True)],
            [cs[6] / controller.quintic_blend_duration_s, float(cs[7])],
        ]
    ).astype(np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError("invalid static risk state")
    start = REFERENCE_BASE_OBSERVATION_DIM
    end = start + env.max_obstacles * env.obstacle_feature_dim
    return dict(
        state=state,
        obstacles=raw[start:end]
        .reshape(env.max_obstacles, env.obstacle_feature_dim)
        .copy(),
        mask=raw[end : end + env.max_obstacles].copy(),
        action=action / float(env.config["thesis"]["joint_delta_limit_rad"]),
    )
