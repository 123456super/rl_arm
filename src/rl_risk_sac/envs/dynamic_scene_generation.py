"""Private reset-time reference routes and single-pass blocking movers."""

from dataclasses import dataclass
import numpy as np
from rl_risk_sac.envs.scene_common import (
    SceneObject,
    motion_position,
    linear_crossing_motion,
)
from rl_risk_sac.envs.thesis_obstacles import _swept_obb_envelope
from rl_risk_sac.risk.rl_gate import (
    GateEpisode,
    frozen_candidates,
    gate_features,
    stack_gate_features,
    compose_gate_actions,
)
from rl_risk_sac.simulation import mujoco_backend as sim


@dataclass(frozen=True)
class DynamicSceneSettings:
    speed_m_s: float = 0.05
    half_extents_m: tuple = (0.04, 0.04, 0.08)
    amplitude_range_m: tuple = (0.12, 0.18)
    surface_gap_m: float = 0.02
    initial_clearance_m: float = 0.05
    earliest_contact_s: float = 1.2
    max_candidates: int = 48
    max_counterfactual_replays: int = 3

    def __post_init__(self):
        values = [
            self.speed_m_s,
            self.surface_gap_m,
            self.initial_clearance_m,
            self.earliest_contact_s,
            *self.half_extents_m,
            *self.amplitude_range_m,
        ]
        if (
            not np.isfinite(values).all()
            or min(values) <= 0
            or len(self.half_extents_m) != 3
            or len(self.amplitude_range_m) != 2
            or self.amplitude_range_m[0] > self.amplitude_range_m[1]
            or self.max_candidates < 1
            or self.max_counterfactual_replays < 1
        ):
            raise ValueError("invalid one-mover probe settings")


def existing_objects(env):
    return [
        SceneObject(kind, half.copy(), quat.copy(), pos.copy(), layout)
        for kind, half, quat, pos, layout in zip(
            env.obstacle_kinds,
            env.obstacle_half_extents_all,
            env.obstacle_quaternions,
            env.obstacle_positions,
            env.obstacle_layouts,
            strict=True,
        )
    ]


def counterfactual_contact(env, actions):
    moving = [
        body
        for body, active in zip(env._obstacle_body_ids, env.obstacle_dynamic_mask)
        if active
    ]
    contacts = sim.prepareCollisionFlags(
        env.robot_id,
        moving,
        env._collision_link_ids,
        env._self_link_rank,
        env.mounting_plane_id,
        env._mounting_plane_ignored_link_ids,
        physicsClientId=env.client_id,
    )
    first = None

    def capture(timestamp):
        nonlocal first
        if first is None:
            flags = sim.getCollisionFlags(
                env.robot_id,
                moving,
                env._collision_link_ids,
                env._self_link_rank,
                env.mounting_plane_id,
                env._mounting_plane_ignored_link_ids,
                physicsClientId=env.client_id,
                prepared=contacts,
            )
            if flags & 1:
                first = float(timestamp)

    env._scene_reference_callback = capture
    try:
        for action in actions:
            _, _, _, terminated, truncated, _ = env.step_base_validation(action)
            if first is not None or terminated or truncated:
                break
    finally:
        env._scene_reference_callback = None
    return first


def opening_channel_indices(tcp, candidates, opening, half, gap):
    """Prefer crossings outside the aperture, away from its enclosing panels.

    This is a proposal bias only. Full-trajectory static/goal clearance and
    substep counterfactual contact remain the acceptance criteria. If the
    route has no exterior segment, retain the original candidate set.
    """
    if opening is None:
        return candidates
    normal = np.asarray(opening["inward"])
    # Maximum support over horizontal box yaw, plus proposal anchor jitter.
    support = (
        np.linalg.norm(normal[:2]) * np.linalg.norm(half[:2]) + abs(normal[2]) * half[2]
    )
    signed = (tcp[candidates] - opening["origin"]) @ normal
    exterior = candidates[signed <= -(support + gap + 0.015)]
    return exterior if len(exterior) else candidates


def candidate_mover(
    env,
    statics,
    trace,
    rng,
    settings,
    *,
    motion_mode="one_way_linear",
    initial_envelopes=None,
    goal_envelopes=None,
    prefer_opening_channel=False
):
    times, tcp = trace["times"], trace["tcp"]
    goal_distance = np.linalg.norm(tcp - env.goal_position, axis=1)
    candidates = np.flatnonzero(
        (times >= settings.earliest_contact_s + 0.4)
        & (goal_distance >= 0.12)
        & (goal_distance <= 0.65)
    )
    if not len(candidates):
        return None, "no_near_goal_reference_segment"
    if prefer_opening_channel:
        candidates = opening_channel_indices(
            tcp,
            candidates,
            env._target_scene_opening,
            np.asarray(settings.half_extents_m),
            settings.surface_gap_m,
        )
    idx = int(rng.choice(candidates))
    anchor = tcp[idx].copy()
    opening = env._target_scene_opening
    if opening is not None and abs(opening["inward"][2]) < 0.5:
        direction = opening["tangents"][0].copy()
    else:
        before, after = max(0, idx - 1), min(len(tcp) - 1, idx + 1)
        tangent = tcp[after] - tcp[before]
        direction = np.array([-tangent[1], tangent[0], 0.0])
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([1.0, 0.0, 0.0])
    angle = (
        rng.uniform(-0.08, 0.08) if opening is not None else rng.uniform(-0.25, 0.25)
    )
    c, s = np.cos(angle), np.sin(angle)
    direction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ direction
    if rng.random() < 0.5:
        direction *= -1
    anchor += rng.uniform(-0.015, 0.015, 3)
    amplitude = float(rng.uniform(*settings.amplitude_range_m))
    if motion_mode == "one_way_linear":
        motion = linear_crossing_motion(
            anchor, direction, times[idx], settings.speed_m_s
        )
        duration = env.horizon * env.control_dt + float(
            env.dynamic_prediction_times[-1]
        )
        endpoints = np.stack(
            [motion_position(motion, 0.0), motion_position(motion, duration)]
        )
    else:
        raise ValueError("unsupported target mover motion mode")
    half = np.asarray(settings.half_extents_m)
    # Align the box's sweep axis to its translation. A world-aligned enclosing
    # OBB can otherwise overlap side panels even when a yawed aperture fits it.
    yaw = np.arctan2(direction[1], direction[0])
    quat = np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])
    center, swept_half = _swept_obb_envelope(endpoints, half, quat)
    if center[2] - swept_half[2] < env.mounting_plane_height + settings.surface_gap_m:
        return None, "plane"
    query = env.robot.envelope_model.distance_query
    if any(
        query.obstacle_distance(
            center, swept_half, quat, "box", o.position, o.half, o.quaternion, o.kind
        )
        < settings.surface_gap_m
        for o in statics
    ):
        return None, "static_spacing"
    initial = motion_position(motion, 0.0)
    if (
        env._minimum_obstacle_clearance_for(
            env.robot.envelopes() if initial_envelopes is None else initial_envelopes,
            initial,
            half,
            quat,
            obstacle_kind="box",
        )
        < settings.initial_clearance_m
    ):
        return None, "initial_robot"
    # Keep the completed goal pose safe over the full periodic motion. This
    # first probe studies access interference rather than an occupied goal.
    if goal_envelopes is None:
        q, v = env.robot.joint_state_exact()
        try:
            env._set_joint_state(env.goal_joint_positions)
            goal_envelopes = env.robot.envelopes()
        finally:
            env._set_joint_state(q, v)
    if (
        env._minimum_obstacle_clearance_for(
            goal_envelopes, center, swept_half, quat, obstacle_kind="box"
        )
        < settings.surface_gap_m
    ):
        return None, "goal_motion"
    return (
        SceneObject("box", half, quat, initial, "target_dynamic_crossing", motion),
        idx,
    ), None


def execute_static_reference(env, policy, gate, settings, observation, info):
    """Capture an unchanged static approach; five pose holds suffice for generation.

    This private reset-time acceptance is not a deployment success statistic.
    It never contributes PPO samples and never reads dynamic oracle futures.
    """
    if np.any(env.obstacle_dynamic_mask):
        raise ValueError("reference route must contain static obstacles only")
    task = GateEpisode(observation, info, env.horizon, settings)
    actions, times, joints, tcp = [], [], [], []
    env._scene_reference_callback = None
    try:
        for _ in range(env.horizon):
            times.append(env.step_count * env.control_dt)
            joints.append(env.robot.joint_state_exact()[0])
            tcp.append(env.robot.end_effector_pose()[0])
            base, full, _ = frozen_candidates(policy, observation[None], env)
            inputs = gate_features(
                env,
                observation,
                base[0],
                full[0],
                task.previous_mode,
                task.hold,
                settings.final_hold_steps,
            )
            modes, _ = gate.select(stack_gate_features([inputs]))
            action = compose_gate_actions(base, full, modes)[0]
            actions.append(action.copy())
            observation, _, _, terminated, truncated, info = (
                env.step_reference_validation(action)
            )
            _, done, outcome = task.advance(observation, info, int(modes[0]))
            if task.hold >= settings.final_hold_steps and not outcome["failure"]:
                outcome["success"] = True
                break
            if done or terminated or truncated:
                break
    finally:
        env._scene_reference_callback = None
    return dict(success=bool(outcome["success"])), dict(
        actions=actions,
        times=np.asarray(times),
        joints=np.asarray(joints),
        tcp=np.asarray(tcp),
    )
