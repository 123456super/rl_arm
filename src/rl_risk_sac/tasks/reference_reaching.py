from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_risk_sac.robots.ur5_envelopes import ENVELOPE_COUNT, EnvelopeState


REFERENCE_LEGACY_BASE_OBSERVATION_DIM = 28
REFERENCE_BASE_OBSERVATION_DIM = 34
RESIDUAL_BASE_OBSERVATION_DIM = 12
OBSTACLE_FEATURE_DIM = ENVELOPE_COUNT + 3
ROUTE_GEOMETRY_OBSTACLE_FEATURE_DIM = OBSTACLE_FEATURE_DIM + 6
DEFAULT_MAX_OBSTACLES = 8
OBSTACLE_CLEARANCE_SCALE_M = 0.20
BASE_CLEARANCE_DELTA_FEATURE_DIM = ENVELOPE_COUNT
PLANE_CLEARANCE_SCALE_M = 0.20

# Evaluation/deployment handoff defaults.  The Residual keeps full authority
# outside the near-goal region or whenever any arm envelope remains close to an
# obstacle.  It relinquishes control to the frozen Base only when both the
# target is near and the whole arm is clear.
RESIDUAL_HANDOFF_GOAL_BASE_M = 0.025
RESIDUAL_HANDOFF_GOAL_FULL_M = 0.035
RESIDUAL_HANDOFF_CLEARANCE_FULL_M = 0.080
RESIDUAL_HANDOFF_CLEARANCE_BASE_M = 0.100


def reference_ppo_observation_dim(
    max_obstacles: int = DEFAULT_MAX_OBSTACLES,
    obstacle_feature_dim: int = OBSTACLE_FEATURE_DIM,
) -> int:
    """Flat transport size for base state, padded obstacle set, and mask."""
    if max_obstacles < 1:
        raise ValueError("max_obstacles must be positive")
    if obstacle_feature_dim < 1:
        raise ValueError("obstacle_feature_dim must be positive")
    return REFERENCE_BASE_OBSERVATION_DIM + max_obstacles * (
        obstacle_feature_dim + 1
    )


def obstacle_feature_dim(feature_mode: str) -> int:
    """Return the per-obstacle width for a named observation contract."""
    dimensions = {
        "clearance_direction": OBSTACLE_FEATURE_DIM,
        "route_geometry": ROUTE_GEOMETRY_OBSTACLE_FEATURE_DIM,
    }
    try:
        return dimensions[str(feature_mode)]
    except KeyError as error:
        raise ValueError(
            "obstacle feature_mode must be clearance_direction or route_geometry"
        ) from error


REFERENCE_PPO_OBSERVATION_DIM = reference_ppo_observation_dim()
SELF_DISTANCE_UPPER = 0.25


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert a PyBullet ``[x, y, z, w]`` quaternion to a rotation matrix."""
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1.0e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def so3_log(rotation: np.ndarray) -> np.ndarray:
    """Principal SO(3) logarithm as a three-vector."""
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    skew = np.asarray(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]],
        dtype=np.float64,
    )
    if angle < 1.0e-7:
        return (0.5 * skew).astype(np.float32)
    if np.pi - angle < 1.0e-5:
        diagonal = np.maximum((np.diag(matrix) + 1.0) * 0.5, 0.0)
        axis = np.sqrt(diagonal)
        largest = int(np.argmax(axis))
        if axis[largest] <= 1.0e-8:
            axis = np.asarray([1.0, 0.0, 0.0])
        else:
            if largest == 0:
                axis[1] = np.copysign(axis[1], matrix[0, 1] + matrix[1, 0])
                axis[2] = np.copysign(axis[2], matrix[0, 2] + matrix[2, 0])
            elif largest == 1:
                axis[0] = np.copysign(axis[0], matrix[0, 1] + matrix[1, 0])
                axis[2] = np.copysign(axis[2], matrix[1, 2] + matrix[2, 1])
            else:
                axis[0] = np.copysign(axis[0], matrix[0, 2] + matrix[2, 0])
                axis[1] = np.copysign(axis[1], matrix[1, 2] + matrix[2, 1])
            axis /= np.linalg.norm(axis)
        return (angle * axis).astype(np.float32)
    return (angle / (2.0 * np.sin(angle)) * skew).astype(np.float32)


def pose_error(
    goal_position: np.ndarray,
    goal_quaternion: np.ndarray,
    ee_position: np.ndarray,
    ee_quaternion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(goal_position, dtype=np.float32) - np.asarray(ee_position, dtype=np.float32)
    goal_rotation = quaternion_to_matrix(goal_quaternion)
    ee_rotation = quaternion_to_matrix(ee_quaternion)
    orientation = so3_log(goal_rotation @ ee_rotation.T)
    return position.astype(np.float32), orientation.astype(np.float32)


def reference_point_errors(
    goal_position: np.ndarray,
    goal_quaternion: np.ndarray,
    ee_position: np.ndarray,
    ee_quaternion: np.ndarray,
    *,
    offset_m: float = 0.001,
) -> np.ndarray:
    """Return the three 1 mm reference-point errors used by FTP4RM."""
    if offset_m <= 0.0:
        raise ValueError("reference point offset must be positive")
    goal_position = np.asarray(goal_position, dtype=np.float64)
    ee_position = np.asarray(ee_position, dtype=np.float64)
    if goal_position.shape != (3,) or ee_position.shape != (3,):
        raise ValueError("reference point positions must have shape (3,)")
    if np.asarray(goal_quaternion).shape != (4,) or np.asarray(ee_quaternion).shape != (4,):
        raise ValueError("reference point quaternions must have shape (4,)")
    offsets = float(offset_m) * np.eye(3, dtype=np.float64)
    return (
        goal_position[None, :] + offsets - ee_position[None, :] - offsets
    ).astype(np.float32)


def build_reference_state(
    *, q: np.ndarray, ee_position: np.ndarray, ee_quaternion: np.ndarray,
    goal_position: np.ndarray, goal_quaternion: np.ndarray,
    position_error: np.ndarray, orientation_error: np.ndarray,
    normalized_joint_velocity: np.ndarray | None = None,
    reference_point_offset_m: float = 0.001,
) -> np.ndarray:
    """Robot/goal state shared by the independent reaching and avoidance models."""
    point_errors = reference_point_errors(
        goal_position,
        goal_quaternion,
        ee_position,
        ee_quaternion,
        offset_m=reference_point_offset_m,
    )
    scalar_errors = np.asarray(
        [
            float(np.sum(np.linalg.norm(point_errors, axis=1))),
            float(np.linalg.norm(orientation_error)),
        ],
        dtype=np.float32,
    )
    normalized_joint_velocity = (
        np.zeros(6, dtype=np.float32)
        if normalized_joint_velocity is None
        else np.asarray(normalized_joint_velocity, dtype=np.float32)
    )
    if normalized_joint_velocity.shape != (6,):
        raise ValueError("normalized_joint_velocity must have shape (6,)")
    base_observation = np.concatenate(
        [
            np.asarray(q, dtype=np.float32),
            np.asarray(ee_position, dtype=np.float32),
            np.asarray(ee_quaternion, dtype=np.float32),
            np.asarray(goal_position, dtype=np.float32),
            np.asarray(goal_quaternion, dtype=np.float32),
            scalar_errors,
            np.asarray(position_error, dtype=np.float32),
            np.asarray(orientation_error, dtype=np.float32),
            normalized_joint_velocity,
        ]
    ).astype(np.float32)
    if base_observation.shape != (REFERENCE_BASE_OBSERVATION_DIM,):
        raise RuntimeError(
            f"reference PPO base observation must have shape "
            f"({REFERENCE_BASE_OBSERVATION_DIM},), got {base_observation.shape}"
        )
    if not np.isfinite(base_observation).all():
        raise ValueError("non-finite reaching state")
    return base_observation


def build_reference_observation(
    *,
    q: np.ndarray,
    ee_position: np.ndarray,
    ee_quaternion: np.ndarray,
    goal_position: np.ndarray,
    goal_quaternion: np.ndarray,
    position_error: np.ndarray,
    orientation_error: np.ndarray,
    normalized_joint_velocity: np.ndarray | None = None,
    reference_point_offset_m: float = 0.001,
    obstacle_features: np.ndarray | None = None,
    obstacle_mask: np.ndarray | None = None,
    max_obstacles: int = DEFAULT_MAX_OBSTACLES,
    obstacle_feature_dim: int = OBSTACLE_FEATURE_DIM,
) -> np.ndarray:
    """Build base state plus a padded, masked obstacle-set transport tensor.

    Each active row is ``[eight envelope clearances, nearest direction]``.
    Route-aware experiments append three projected OBB half-sizes and three
    obstacle-centre coordinates in the episode's nominal path frame.
    The direction is the unit vector from the closest robot-envelope surface
    point towards the closest point on that obstacle's OBB.  OBB pose and size
    remain in the geometry layer and are not exposed to the policy.  Padding is
    only a batching representation; the PPO network consumes rows through a
    permutation-invariant set encoder and uses the mask for presence.
    """
    base_observation = build_reference_state(
        q=q, ee_position=ee_position, ee_quaternion=ee_quaternion,
        goal_position=goal_position, goal_quaternion=goal_quaternion,
        position_error=position_error, orientation_error=orientation_error,
        normalized_joint_velocity=normalized_joint_velocity,
        reference_point_offset_m=reference_point_offset_m,
    )
    features = np.zeros(
        (max_obstacles, obstacle_feature_dim), dtype=np.float32
    )
    mask = np.zeros(max_obstacles, dtype=np.float32)
    if obstacle_features is not None:
        supplied = np.asarray(obstacle_features, dtype=np.float32)
        if supplied.ndim != 2 or supplied.shape[1] != obstacle_feature_dim:
            raise ValueError(
                f"obstacle_features must have shape (N, {obstacle_feature_dim})"
            )
        if supplied.shape[0] > max_obstacles:
            raise ValueError(
                f"received {supplied.shape[0]} obstacles, maximum is {max_obstacles}"
            )
        features[: supplied.shape[0]] = supplied
        if obstacle_mask is None:
            mask[: supplied.shape[0]] = 1.0
        else:
            supplied_mask = np.asarray(obstacle_mask, dtype=np.float32)
            if supplied_mask.shape != (supplied.shape[0],):
                raise ValueError("obstacle_mask must have shape (N,)")
            if not np.logical_or(supplied_mask == 0.0, supplied_mask == 1.0).all():
                raise ValueError("obstacle_mask values must be 0 or 1")
            mask[: supplied.shape[0]] = supplied_mask
    elif obstacle_mask is not None:
        raise ValueError("obstacle_mask requires obstacle_features")
    observation = np.concatenate(
        [base_observation, features.reshape(-1), mask]
    ).astype(np.float32)
    expected_dim = reference_ppo_observation_dim(
        max_obstacles, obstacle_feature_dim
    )
    if observation.shape != (expected_dim,):
        raise RuntimeError(
            f"reference PPO observation must have shape ({expected_dim},), "
            f"got {observation.shape}"
        )
    if not np.isfinite(observation).all():
        raise ValueError("non-finite reference PPO observation")
    return observation


def reference_ppo_reward(
    *,
    reference_error: float,
    goal_reward_scale: float = 1.0,
    obstacle_collision: bool = False,
    self_collision: bool = False,
    environment_collision: bool = False,
    obstacle_clearances: tuple[float, ...] = (),
    obstacle_clearance_gates: tuple[float, ...] | None = None,
    obstacle_threshold: float = 0.08,
    obstacle_clearance_weight: float = 1.0,
    obstacle_clearance_power: float = 1.0,
    obstacle_collision_penalty: float = 20.0,
    self_collision_penalty: float = 10.0,
    environment_collision_penalty: float = 10.0,
) -> tuple[float, dict[str, float]]:
    """Reference reaching reward plus unified safety-geometry penalties.

    ``obstacle_clearances`` contains each ordered robot link's minimum
    clearance over external obstacles and the mounting plane.  Signed
    penetrations are clamped to zero in the proximity term because physical
    contact is penalized separately.
    """
    errors = max(float(reference_error), 0.0)
    scale = float(goal_reward_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("goal reward scale must be finite and positive")
    threshold = float(obstacle_threshold)
    if threshold <= 0.0:
        raise ValueError("reference obstacle threshold must be positive")
    penalties = (
        obstacle_clearance_weight,
        obstacle_collision_penalty,
        self_collision_penalty,
        environment_collision_penalty,
    )
    if not all(np.isfinite(value) and value >= 0.0 for value in penalties):
        raise ValueError("reward penalty weights must be finite and non-negative")
    if not np.isfinite(obstacle_clearance_power) or obstacle_clearance_power <= 0.0:
        raise ValueError("obstacle clearance power must be finite and positive")
    # The archived 8M S1 policy used the original linear normalized clearance
    # deficit.  Keep the exponent configurable for explicit ablations, while
    # retaining 1.0 as the reference-PPO default.
    if obstacle_clearance_gates is None:
        clearance_gates = (1.0,) * len(obstacle_clearances)
    else:
        clearance_gates = tuple(float(value) for value in obstacle_clearance_gates)
        if len(clearance_gates) != len(obstacle_clearances):
            raise ValueError(
                "obstacle clearance gates must match ordered link clearances"
            )
        if not all(
            np.isfinite(value) and 0.0 <= value <= 1.0
            for value in clearance_gates
        ):
            raise ValueError("obstacle clearance gates must be finite in [0, 1]")
    raw_proximity = tuple(
        max(0.0, 1.0 - max(0.0, float(distance)) / threshold)
        ** obstacle_clearance_power
        for distance in obstacle_clearances
    )
    proximity = sum(
        gate * value
        for gate, value in zip(clearance_gates, raw_proximity, strict=True)
    )
    ungated_proximity = float(sum(raw_proximity))
    goal_reward_unscaled = -0.001 * errors**2 - float(np.log(errors**2 + 1.0e-4))
    goal_reward = scale * goal_reward_unscaled
    clearance_cost = float(obstacle_clearance_weight) * proximity
    obstacle_collision_cost = float(obstacle_collision_penalty) * float(obstacle_collision)
    self_collision_cost = float(self_collision_penalty) * float(self_collision)
    environment_collision_cost = float(environment_collision_penalty) * float(environment_collision)
    collision_cost = (
        obstacle_collision_cost + self_collision_cost + environment_collision_cost
    )
    reward = goal_reward - clearance_cost - collision_cost
    return float(reward), {
        "r_goal": float(goal_reward),
        "r_goal_unscaled": float(goal_reward_unscaled),
        "reference_goal_reward_scale": scale,
        "c_proximity": float(proximity),
        "c_proximity_ungated": ungated_proximity,
        "clearance_gate_mean": float(
            np.mean(clearance_gates) if clearance_gates else 0.0
        ),
        "reference_error": float(errors),
        "reference_obstacle_penalty": float(clearance_cost),
        "reference_safety_clearance_penalty": float(clearance_cost),
        "reference_obstacle_collision_penalty": obstacle_collision_cost,
        "reference_self_collision_penalty": self_collision_cost,
        "reference_environment_collision_penalty": environment_collision_cost,
        "reference_collision_penalty": collision_cost,
        "hard_penalty": 0.0,
        "safety_penalty": 0.0,
        "terminal_guard_penalty": 0.0,
        "timeout_guard": 0.0,
        "state_cost": 0.0,
        "position_state_cost": 0.0,
        "orientation_state_cost": 0.0,
        "velocity_cost": 0.0,
    }


def clearance_progress_reward(
    previous_clearances: tuple[float, ...],
    current_clearances: tuple[float, ...],
    *,
    safety_distance: float,
    improvement_weight: float,
    degradation_weight: float,
    normalized_risk_cap: float = 2.0,
) -> tuple[float, dict[str, float]]:
    """Reward executed clearance improvement without rewarding action size.

    Each clearance is converted to a squared normalized safety deficit. A
    reduction in that deficit is rewarded, while an increase is penalized per
    link before summation so one improving link cannot hide another worsening
    link. Signed clearances are retained so deeper penetration costs more.
    """
    before = np.asarray(previous_clearances, dtype=np.float64)
    after = np.asarray(current_clearances, dtype=np.float64)
    if before.ndim != 1 or before.shape != after.shape:
        raise ValueError("clearance progress vectors must have matching 1-D shapes")
    parameters = (
        safety_distance,
        improvement_weight,
        degradation_weight,
        normalized_risk_cap,
    )
    if not all(np.isfinite(value) for value in parameters):
        raise ValueError("clearance progress parameters must be finite")
    if safety_distance <= 0.0:
        raise ValueError("clearance progress safety distance must be positive")
    if improvement_weight < 0.0 or degradation_weight < 0.0:
        raise ValueError("clearance progress weights must be non-negative")
    if normalized_risk_cap < 1.0:
        raise ValueError("normalized clearance risk cap must be at least one")
    if before.size == 0:
        improvement = degradation = 0.0
    else:
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("clearance progress vectors must be finite")
        before_deficit = np.clip(
            (safety_distance - before) / safety_distance,
            0.0,
            normalized_risk_cap,
        )
        after_deficit = np.clip(
            (safety_distance - after) / safety_distance,
            0.0,
            normalized_risk_cap,
        )
        risk_change = np.square(before_deficit) - np.square(after_deficit)
        improvement = float(np.maximum(risk_change, 0.0).sum())
        degradation = float(np.maximum(-risk_change, 0.0).sum())
    improvement_reward = float(improvement_weight) * improvement
    degradation_penalty = float(degradation_weight) * degradation
    reward = improvement_reward - degradation_penalty
    return float(reward), {
        "clearance_improvement_potential": improvement,
        "clearance_degradation_potential": degradation,
        "reference_clearance_improvement_reward": improvement_reward,
        "reference_clearance_degradation_penalty": degradation_penalty,
        "reference_clearance_progress_reward": float(reward),
    }


def clearance_guard_penalty(
    clearances: tuple[float, ...],
    *,
    guard_distance: float,
    penalty_weight: float,
) -> tuple[float, dict[str, float]]:
    """Return a persistent narrow-band penalty for the least-safe link.

    The quadratic barrier is zero outside ``guard_distance`` and saturates at
    ``penalty_weight`` at contact. Physical contact retains its separate entry
    and continuation penalties. Using only the worst moving-link clearance
    keeps the per-step reward scale independent of how many links happen to be
    near the same obstacle.
    """
    values = np.asarray(clearances, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("clearance guard values must be a finite 1-D vector")
    if not np.isfinite(guard_distance) or guard_distance <= 0.0:
        raise ValueError("clearance guard distance must be finite and positive")
    if not np.isfinite(penalty_weight) or penalty_weight < 0.0:
        raise ValueError("clearance guard weight must be finite and non-negative")
    if values.size == 0:
        minimum = float("inf")
        activation = 0.0
    else:
        minimum = float(np.min(values))
        normalized_deficit = np.clip(
            (guard_distance - minimum) / guard_distance,
            0.0,
            1.0,
        )
        activation = float(normalized_deficit**2)
    penalty = float(penalty_weight) * activation
    return penalty, {
        "clearance_guard_minimum_m": minimum,
        "clearance_guard_activation": activation,
        "reference_clearance_guard_penalty": penalty,
    }


def dual_zone_clearance_penalty(
    clearances: tuple[float, ...],
    *,
    warning_distance: float,
    warning_weight: float,
    guard_distance: float,
    guard_weight: float,
) -> tuple[float, dict[str, float]]:
    """Persistent, ungated cost of the worst valid endpoint-envelope gap.

    Callers supply only valid, observation-consistent envelope clearances;
    excluded plane pairs must be masked before aggregation. The broad warning
    and narrow guard are both bounded quadratic hinges, using the same minimum
    gap. Replicating or reordering obstacles/slots cannot multiply this cost.
    This is an endpoint state penalty, not a swept-path safety guarantee.
    """
    if not 0.0 < guard_distance < warning_distance:
        raise ValueError("dual-zone distances must satisfy 0 < guard < warning")
    warning, warning_fields = clearance_guard_penalty(
        clearances, guard_distance=warning_distance, penalty_weight=warning_weight,
    )
    guard, guard_fields = clearance_guard_penalty(
        clearances, guard_distance=guard_distance, penalty_weight=guard_weight,
    )
    total = warning + guard
    return total, {
        "near_clearance_minimum_m": warning_fields["clearance_guard_minimum_m"],
        "c_proximity": warning_fields["clearance_guard_activation"],
        "c_proximity_ungated": warning_fields["clearance_guard_activation"],
        "clearance_gate_mean": float(bool(clearances)),
        # Keep the broad cost and narrow guard separately auditable. The
        # combined safety/near fields are totals, not additional deductions.
        "reference_obstacle_penalty": warning,
        "reference_clearance_warning_penalty": warning,
        **guard_fields,
        "reference_safety_clearance_penalty": total,
        "reference_near_penalty": total,
    }


def clearance_margin_penalty(
    clearances: tuple[float, ...],
    *,
    warning_distance: float,
    warning_weight: float,
    guard_distance: float,
    guard_weight: float,
    warning_power: float,
    margin_only: bool = False,
) -> tuple[float, dict[str, float]]:
    """Margin cost, optionally zero everywhere outside the forbidden zone.

    Above the margin, normalize the warning ramp over [guard, warning].
    Below it, continue the boundary slope and add a quadratic violation cost;
    neither term saturates at contact. Distances remain supplied by the caller
    (endpoint envelopes today), so this is not a hard safety constraint.
    ``margin_only`` removes the outer ramp and charges ``warning_weight``
    immediately below the margin, plus the unchanged inner linear/quadratic
    terms. At or above the margin the cost is zero. This deliberately creates
    a jump at the boundary. Missing flags in archived configurations retain
    the original C1 curve; dual-zone semantics are unchanged.
    """
    values = np.asarray(clearances, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("margin clearances must be a finite 1-D vector")
    parameters = (warning_distance, guard_distance, warning_weight, guard_weight, warning_power)
    if not all(np.isfinite(value) for value in parameters):
        raise ValueError("clearance-margin parameters must be finite")
    if not 0.0 < guard_distance < warning_distance:
        raise ValueError("margin distances must satisfy 0 < guard < warning")
    if warning_weight < 0.0 or guard_weight < 0.0 or warning_power <= 1.0:
        raise ValueError("margin weights must be non-negative and power greater than one")
    if not isinstance(margin_only, bool):
        raise ValueError("margin_only must be a boolean")
    minimum = float(np.min(values)) if values.size else float("inf")
    span = warning_distance - guard_distance
    activation = (
        float(minimum < guard_distance) if margin_only
        else float(np.clip((warning_distance - minimum) / span, 0.0, 1.0))
    )
    violation = max(0.0, guard_distance - minimum)
    warning = float(warning_weight * activation**warning_power)
    continuation = float(warning_power * warning_weight / span * violation)
    quadratic = float(guard_weight * (violation / guard_distance)**2)
    guard = continuation + quadratic
    total = warning + guard
    return total, {
        "near_clearance_minimum_m": minimum,
        "c_proximity": activation**warning_power,
        "c_proximity_ungated": activation**warning_power,
        "clearance_gate_mean": float(bool(values.size)),
        "reference_obstacle_penalty": warning,
        "reference_clearance_warning_penalty": warning,
        "clearance_guard_minimum_m": minimum,
        "clearance_guard_activation": (violation / guard_distance)**2,
        "reference_clearance_guard_penalty": guard,
        "reference_clearance_guard_linear_penalty": continuation,
        "reference_clearance_guard_quadratic_penalty": quadratic,
        "reference_safety_clearance_penalty": total,
        "reference_near_penalty": total,
    }


def residual_action_penalty(
    residual_action: np.ndarray,
    goal_distance: float,
    obstacle_clearance: float,
    *,
    penalty_weight: float = 50.0,
    goal_start_m: float = 0.03,
    goal_full_m: float = 0.02,
    clearance_start_m: float = 0.08,
    clearance_full_m: float = 0.12,
) -> tuple[float, float]:
    """Penalize residual action only near a safely reachable goal.

    The goal weight rises smoothly from zero at ``goal_start_m`` to one at
    ``goal_full_m``.  The clearance weight independently rises from zero to
    one between ``clearance_start_m`` and ``clearance_full_m``.  Their product
    preserves full residual authority while the robot is still detouring or
    while any link remains inside the obstacle-avoidance working distance.
    """
    action = np.asarray(residual_action, dtype=np.float64)
    values = (
        float(goal_distance), float(obstacle_clearance), float(penalty_weight),
        float(goal_start_m), float(goal_full_m),
        float(clearance_start_m), float(clearance_full_m),
    )
    if action.ndim != 1 or not np.isfinite(action).all():
        raise ValueError("residual_action must be a finite vector")
    if not all(np.isfinite(value) for value in values):
        raise ValueError("residual penalty parameters must be finite")
    if penalty_weight < 0.0:
        raise ValueError("residual penalty weight must be non-negative")
    if goal_full_m < 0.0 or goal_start_m <= goal_full_m:
        raise ValueError(
            "goal residual penalty distances must satisfy 0 <= full < start"
        )
    if clearance_start_m < 0.0 or clearance_full_m <= clearance_start_m:
        raise ValueError(
            "clearance residual penalty distances must satisfy 0 <= start < full"
        )

    goal_phase = float(np.clip(
        (goal_start_m - goal_distance) / (goal_start_m - goal_full_m),
        0.0,
        1.0,
    ))
    clearance_phase = float(np.clip(
        (obstacle_clearance - clearance_start_m)
        / (clearance_full_m - clearance_start_m),
        0.0,
        1.0,
    ))
    goal_weight = goal_phase * goal_phase * (3.0 - 2.0 * goal_phase)
    clearance_weight = (
        clearance_phase * clearance_phase * (3.0 - 2.0 * clearance_phase)
    )
    combined_weight = float(goal_weight * clearance_weight)
    penalty = float(penalty_weight * combined_weight * np.dot(action, action))
    return penalty, combined_weight


def composition_saturation_penalty(
    composed_action: np.ndarray,
    action_limit: float,
    *,
    penalty_weight: float = 0.0,
) -> tuple[float, float]:
    """Penalize only policy increments outside the Base action envelope.

    Directly adding an unrestricted Residual can exceed the Base envelope and
    make the physical velocity/acceleration controller clip different joints
    by different amounts. This supplies a smooth learning signal without
    clipping the PPO action or invalidating its stored log probability.
    """
    action = np.asarray(composed_action, dtype=np.float64)
    limit = float(action_limit)
    weight = float(penalty_weight)
    if action.shape[-1:] != (6,) or not np.isfinite(action).all():
        raise ValueError("composed action must end with six finite values")
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("action limit must be finite and positive")
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("composition penalty weight must be non-negative")
    overflow = np.maximum(np.abs(action) - limit, 0.0) / limit
    overflow_square_mean = float(np.mean(np.square(overflow)))
    return weight * overflow_square_mean, overflow_square_mean


def residual_handoff_authority(
    goal_distance: float,
    obstacle_clearance: float,
    *,
    goal_base_m: float = RESIDUAL_HANDOFF_GOAL_BASE_M,
    goal_full_m: float = RESIDUAL_HANDOFF_GOAL_FULL_M,
    clearance_full_m: float = RESIDUAL_HANDOFF_CLEARANCE_FULL_M,
    clearance_base_m: float = RESIDUAL_HANDOFF_CLEARANCE_BASE_M,
) -> float:
    """Return the Residual action authority in ``[0, 1]``.

    Authority is zero only in the near-goal, obstacle-clear region.  Either a
    distant goal or a nearby obstacle restores Residual authority.  Smoothstep
    transitions avoid a discontinuous action command at either boundary.
    """
    values = (
        float(goal_distance), float(obstacle_clearance), float(goal_base_m),
        float(goal_full_m), float(clearance_full_m), float(clearance_base_m),
    )
    if not all(np.isfinite(value) for value in values):
        raise ValueError("residual handoff inputs and thresholds must be finite")
    if goal_base_m < 0.0 or goal_full_m <= goal_base_m:
        raise ValueError("goal handoff distances must satisfy 0 <= base < full")
    if clearance_full_m < 0.0 or clearance_base_m <= clearance_full_m:
        raise ValueError(
            "clearance handoff distances must satisfy 0 <= full < base"
        )

    goal_phase = float(np.clip(
        (goal_distance - goal_base_m) / (goal_full_m - goal_base_m),
        0.0,
        1.0,
    ))
    clearance_phase = float(np.clip(
        (obstacle_clearance - clearance_full_m)
        / (clearance_base_m - clearance_full_m),
        0.0,
        1.0,
    ))
    goal_authority = goal_phase * goal_phase * (3.0 - 2.0 * goal_phase)
    risk_authority = 1.0 - (
        clearance_phase * clearance_phase * (3.0 - 2.0 * clearance_phase)
    )
    return float(max(goal_authority, risk_authority))


def base_predicted_envelope_clearances(
    prepared_observations: np.ndarray,
    *,
    max_obstacles: int,
    feature_dim: int,
    plane_clearance_enabled: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Current and Base-endpoint gaps per envelope, in metres.

    The last active obstacle token is the plane when a plane mask is supplied.
    Excluded plane/envelope pairs and padded tokens never affect the minimum.
    This endpoint estimate is NOT a swept-path collision guarantee.
    """
    obs = np.asarray(prepared_observations)
    raw_dim = reference_ppo_observation_dim(max_obstacles, feature_dim)
    if (obs.ndim != 2 or obs.shape[1] != raw_dim + ENVELOPE_COUNT
            or feature_dim < ENVELOPE_COUNT or not np.isfinite(obs).all()):
        raise ValueError("effective clearance requires finite prepared eight-envelope observations")
    end = REFERENCE_BASE_OBSERVATION_DIM + max_obstacles * feature_dim
    tokens = obs[:, REFERENCE_BASE_OBSERVATION_DIM:end].reshape(
        len(obs), max_obstacles, feature_dim)
    active = obs[:, end:end + max_obstacles] > 0
    valid = np.broadcast_to(active[..., None], (*active.shape, ENVELOPE_COUNT)).copy()
    if plane_clearance_enabled is not None:
        plane_valid = np.asarray(plane_clearance_enabled)
        if plane_valid.dtype != np.bool_ or plane_valid.shape != (ENVELOPE_COUNT,):
            raise ValueError("plane clearance mask must have eight boolean entries")
        if np.any(~active.any(axis=1)):
            raise ValueError("enabled mounting plane must have an active token")
        plane_index = np.max(np.where(active, np.arange(max_obstacles), -1), axis=1)
        valid[np.arange(len(obs)), plane_index] &= plane_valid
    gaps = tokens[..., :ENVELOPE_COUNT] * OBSTACLE_CLEARANCE_SCALE_M
    current = np.min(np.where(valid, gaps, np.inf), axis=1)
    # Match the predictor's fallback for an envelope with no valid safety pair.
    current = np.where(np.isfinite(current), current, PLANE_CLEARANCE_SCALE_M)
    predicted = current + obs[:, raw_dim:] * OBSTACLE_CLEARANCE_SCALE_M
    return current, predicted


def base_predicted_effective_clearance(
    prepared_observations: np.ndarray,
    *,
    max_obstacles: int,
    feature_dim: int,
    plane_clearance_enabled: np.ndarray | None = None,
) -> np.ndarray:
    """Minimum current/Base-endpoint gap; not a swept-path safety guarantee."""
    current, predicted = base_predicted_envelope_clearances(
        prepared_observations, max_obstacles=max_obstacles,
        feature_dim=feature_dim, plane_clearance_enabled=plane_clearance_enabled,
    )
    return np.min(np.minimum(current, predicted), axis=-1)


def clearance_limited_residual_scale(
    base_action: np.ndarray,
    residual_action: np.ndarray,
    effective_clearance_m: np.ndarray,
    *,
    full_m: float = 0.05,
    limited_m: float = 0.08,
    safe_base_ratio: float = 0.25,
    goal_distance_m: np.ndarray | None = None,
    goal_start_m: float = 0.10,
    goal_full_m: float = 0.075,
) -> np.ndarray:
    """Uniform vector attenuation: full near risk, Base-relative cap far away.

    Does not modify Base, rewards, controller limits, or the goal-handoff latch.
    A zero Base permits zero Residual in the fully limited region; the returned
    zero must therefore NOT be interpreted as a goal-handoff event.

    When goal distances are supplied, attenuation is confined to convergence:
    unchanged at/above ``goal_start_m``, smooth transition, full clearance-based
    attenuation at/below ``goal_full_m``. Omitting goal distances reproduces the
    historical whole-trajectory ablation. This gate is reversible; only the
    independent 25 mm goal handoff latches until episode reset.
    """
    base, residual = np.asarray(base_action), np.asarray(residual_action)
    gap = np.asarray(effective_clearance_m)
    if (base.shape != residual.shape or base.ndim != 2 or base.shape[-1] != 6
            or gap.shape != base.shape[:-1]
            or not all(np.isfinite(v).all() for v in (base, residual, gap))):
        raise ValueError("clearance limiter requires finite batched six-joint actions and gaps")
    if (not np.isfinite([full_m, limited_m, safe_base_ratio]).all()
            or not 0 <= full_m < limited_m or not 0 <= safe_base_ratio < 1):
        raise ValueError("limiter requires 0 <= full < limited and 0 <= Base ratio < 1")
    phase = np.clip((gap - full_m) / (limited_m - full_m), 0., 1.)
    weight = phase * phase * (3. - 2. * phase)
    if goal_distance_m is not None:
        goal = np.asarray(goal_distance_m)
        if (goal.shape != gap.shape or not np.isfinite(goal).all() or np.any(goal < 0.)
                or not np.isfinite([goal_full_m, goal_start_m]).all()
                or not 0 <= goal_full_m < goal_start_m):
            raise ValueError("goal gate requires finite nonnegative batched distances and 0 <= full < start")
        goal_phase = np.clip((goal_start_m - goal) / (goal_start_m - goal_full_m), 0., 1.)
        weight = weight * goal_phase * goal_phase * (3. - 2. * goal_phase)
    residual_norm = np.linalg.norm(residual, axis=-1)
    ratio = np.ones_like(residual_norm)
    np.divide(safe_base_ratio * np.linalg.norm(base, axis=-1), residual_norm,
              out=ratio, where=residual_norm > 0.)
    safe_scale = np.minimum(1., ratio)
    return (1. - weight * (1. - safe_scale)).astype(np.float32)


def bidirectional_action_weights(
    base_action: np.ndarray,
    residual_action: np.ndarray,
    current_clearances_m: np.ndarray,
    predicted_clearances_m: np.ndarray,
    goal_distance_m: np.ndarray,
    *,
    base_full_m: float = 0.08,
    base_risk_m: float = 0.03,
    base_min_weight: float = 0.25,
    base_closing_full_m: float = 0.005,
    residual_full_m: float = 0.05,
    residual_limited_m: float = 0.08,
    residual_base_ratio: float = 0.25,
    goal_start_m: float = 0.10,
    goal_full_m: float = 0.075,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluation-only reversible Base/Residual weights; no terminal latch.

    Base is attenuated only when the SAME envelope's predicted gap is both
    small and worsening. Small fixed/increasing gaps cannot suppress Base.
    Closing and proximity gates use smoothstep, and retain a nonzero Base.
    Residual reuses the established near-goal, obstacle-clear attenuation.
    The prediction describes the original Base endpoint, not the weighted or
    composed action's swept trajectory; these weights do not certify safety.
    """
    base, residual = np.asarray(base_action), np.asarray(residual_action)
    current = np.asarray(current_clearances_m, dtype=np.float64)
    predicted = np.asarray(predicted_clearances_m, dtype=np.float64)
    if (base.ndim != 2 or base.shape[-1] != 6 or base.shape != residual.shape
            or current.shape != (len(base), ENVELOPE_COUNT)
            or predicted.shape != current.shape
            or not all(np.isfinite(v).all() for v in (base, residual, current, predicted))):
        raise ValueError('bidirectional weights require finite batched actions and eight envelope gaps')
    settings = [base_full_m, base_risk_m, base_min_weight, base_closing_full_m]
    if (not np.isfinite(settings).all() or not 0 <= base_risk_m < base_full_m
            or not 0 < base_min_weight <= 1 or base_closing_full_m <= 0):
        raise ValueError('invalid bidirectional Base thresholds, minimum weight or closing distance')
    proximity = np.clip((base_full_m - predicted) / (base_full_m - base_risk_m), 0., 1.)
    closing = np.clip((current - predicted) / base_closing_full_m, 0., 1.)
    risk = np.max((proximity * proximity * (3. - 2. * proximity))
                  * (closing * closing * (3. - 2. * closing)), axis=-1)
    base_weight = (1. - (1. - base_min_weight) * risk).astype(np.float32)
    effective_gap = np.min(np.minimum(current, predicted), axis=-1)
    residual_weight = clearance_limited_residual_scale(
        base, residual, effective_gap, full_m=residual_full_m,
        limited_m=residual_limited_m, safe_base_ratio=residual_base_ratio,
        goal_distance_m=goal_distance_m, goal_start_m=goal_start_m,
        goal_full_m=goal_full_m,
    )
    return base_weight, residual_weight


def compose_base_residual_action(
    base_action: np.ndarray,
    residual_action: np.ndarray,
    goal_distance: float | np.ndarray,
    *,
    residual_cutoff_position_m: float | None = RESIDUAL_HANDOFF_GOAL_BASE_M,
    base_handoff_latched: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose the final inference action with the 25 mm Base handoff.

    This is the authoritative action-composition rule for evaluation,
    visualization, and robot deployment.  Training deliberately continues to
    optimize the original full ``Base + Residual`` policy.  Passing ``None``
    is reserved for the full-Residual ablation.

    A boolean ``base_handoff_latched`` mask enables one-way handoff. The caller
    owns this episode-local state, updates it from ``authority == 0``, and
    clears only the slots whose environments reset. Omitting it preserves the
    historical reversible cutoff for controlled comparisons.
    """
    base = np.asarray(base_action)
    residual = np.asarray(residual_action)
    distance = np.asarray(goal_distance, dtype=np.float64)
    if base.ndim < 1 or base.shape != residual.shape:
        raise ValueError("base_action and residual_action must have equal shapes")
    if not np.isfinite(base).all() or not np.isfinite(residual).all():
        raise ValueError("base and residual actions must be finite")
    try:
        distance = np.broadcast_to(distance, base.shape[:-1])
    except ValueError as error:
        raise ValueError(
            "goal_distance must broadcast to the action batch shape"
        ) from error
    if not np.isfinite(distance).all() or np.any(distance < 0.0):
        raise ValueError("goal_distance must be finite and non-negative")
    if residual_cutoff_position_m is None:
        authority = np.ones(base.shape[:-1], dtype=np.float32)
    else:
        cutoff = float(residual_cutoff_position_m)
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError("residual cutoff must be finite and positive")
        authority = (distance > cutoff).astype(np.float32)
        if base_handoff_latched is not None:
            latched = np.asarray(base_handoff_latched)
            if latched.dtype != np.bool_:
                raise ValueError("base_handoff_latched must be a boolean mask")
            try:
                latched = np.broadcast_to(latched, base.shape[:-1])
            except ValueError as error:
                raise ValueError("base_handoff_latched must match the action batch shape") from error
            authority = np.where(latched, 0.0, authority).astype(np.float32)
    composed = base + authority[..., None] * residual
    return composed.astype(base.dtype, copy=False), authority


def compose_bidirectional_action(
    base_action: np.ndarray,
    residual_action: np.ndarray,
    current_clearances_m: np.ndarray,
    predicted_clearances_m: np.ndarray,
    goal_distance_m: np.ndarray,
    *,
    residual_cutoff_position_m: float | None = None,
    base_handoff_latched: np.ndarray | None = None,
    **weight_settings: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optional one-way pure-Base handoff takes priority over BOTH weights.

    Without a cutoff this exactly reproduces reversible bidirectional weights.
    With a cutoff, the caller owns the returned episode-local latch and resets
    only workers starting a new episode. Attenuating Residual to zero by itself
    never latches: only goal distance or a previous goal latch can do so.
    After handoff even a worsening predicted gap cannot reduce the Base.
    """
    base, residual = np.asarray(base_action), np.asarray(residual_action)
    base_weight, residual_weight = bidirectional_action_weights(
        base, residual, current_clearances_m, predicted_clearances_m,
        goal_distance_m, **weight_settings,
    )
    latched = np.zeros(base.shape[:-1], dtype=bool)
    if residual_cutoff_position_m is not None:
        _, authority = compose_base_residual_action(
            base, residual, goal_distance_m,
            residual_cutoff_position_m=residual_cutoff_position_m,
            base_handoff_latched=base_handoff_latched,
        )
        latched = authority == 0.
        base_weight = np.where(latched, 1., base_weight).astype(np.float32)
        residual_weight = np.where(latched, 0., residual_weight).astype(np.float32)
    action = base_weight[:, None] * base + residual_weight[:, None] * residual
    return action.astype(base.dtype, copy=False), base_weight, residual_weight, latched


@dataclass(frozen=True)
class ThesisGeometry:
    relative_vectors: np.ndarray
    distances: np.ndarray
    nearest_direction: np.ndarray
    ttc: np.ndarray
    approach_velocities: np.ndarray
    risk_per_link: np.ndarray
    risk_max: float
    distance_min: float
    # Excluded object/envelope pairs retain finite observation padding, but
    # must not participate in per-envelope minima across the safety set.
    clearance_mask: np.ndarray | None = None


@dataclass(frozen=True)
class SelfCollisionGeometry:
    distances: np.ndarray
    ttc: np.ndarray
    approach_velocities: np.ndarray
    risk_per_link: np.ndarray
    risk_max: float
    distance_min: float
    ttc_min: float
    approach_max: float
    closest_pair: tuple[int, int]


def compute_self_collision_geometry(
    pair_distances: np.ndarray,
    pair_approaches: np.ndarray,
    pair_links: list[tuple[int, int]],
    *,
    link_count: int = 6,
    d_safe: float = 0.005,
    query_distance: float = SELF_DISTANCE_UPPER,
    ttc_max: float = 3.0,
    approach_velocity_scale: float = 0.7,
    ttc_tau: float = 1.0,
    eps_v: float = 1.0e-4,
) -> SelfCollisionGeometry:
    distances_in = np.asarray(pair_distances, dtype=np.float32)
    approaches_in = np.asarray(pair_approaches, dtype=np.float32)
    if distances_in.shape != approaches_in.shape or distances_in.ndim != 1:
        raise ValueError("self pair distances and approaches must be equal one-dimensional arrays")
    if len(pair_links) != len(distances_in):
        raise ValueError("self pair link mapping must match the pair arrays")
    if d_safe <= 0.0 or query_distance <= d_safe:
        raise ValueError("self distances must satisfy 0 < d_safe < query_distance")
    if ttc_max <= 0.0 or approach_velocity_scale <= 0.0 or ttc_tau <= 0.0:
        raise ValueError("self risk scales must be positive")

    per_link_distance = np.full(link_count, query_distance, dtype=np.float32)
    per_link_ttc = np.full(link_count, ttc_max, dtype=np.float32)
    per_link_approach = np.zeros(link_count, dtype=np.float32)
    per_link_risk = np.zeros(link_count, dtype=np.float32)
    pair_ttc = np.full(len(distances_in), ttc_max, dtype=np.float32)
    pair_risk = np.zeros(len(distances_in), dtype=np.float32)
    for index, (distance_value, approach_value, links) in enumerate(
        zip(distances_in, approaches_in, pair_links)
    ):
        distance = float(min(distance_value, query_distance))
        approach = float(max(approach_value, 0.0))
        if distance <= d_safe:
            ttc = 0.0
        elif approach > eps_v:
            ttc = min((distance - d_safe) / approach, ttc_max)
        else:
            ttc = ttc_max
        clearance_risk = float(np.clip((d_safe - distance) / d_safe, 0.0, 1.0))
        predictive_risk = float(
            np.clip(approach / approach_velocity_scale, 0.0, 1.0)
            * np.exp(-ttc / ttc_tau)
        )
        risk = max(clearance_risk, predictive_risk)
        pair_ttc[index] = ttc
        pair_risk[index] = risk
        for link in links:
            if link < 0:
                continue
            if link >= link_count:
                raise ValueError(f"self pair link index {link} is outside [0, {link_count})")
            per_link_distance[link] = min(per_link_distance[link], distance)
            per_link_ttc[link] = min(per_link_ttc[link], ttc)
            per_link_approach[link] = max(per_link_approach[link], approach)
            per_link_risk[link] = max(per_link_risk[link], risk)
    if len(distances_in):
        closest_index = int(np.argmin(distances_in))
        closest_pair = tuple(int(value) for value in pair_links[closest_index])
        distance_min = float(distances_in[closest_index])
        risk_max = float(np.max(pair_risk))
        ttc_min = float(np.min(pair_ttc))
        approach_max = float(np.max(approaches_in))
    else:
        closest_pair = (-1, -1)
        distance_min = float(query_distance)
        risk_max = 0.0
        ttc_min = float(ttc_max)
        approach_max = 0.0
    return SelfCollisionGeometry(
        distances=per_link_distance,
        ttc=per_link_ttc,
        approach_velocities=per_link_approach,
        risk_per_link=per_link_risk,
        risk_max=risk_max,
        distance_min=distance_min,
        ttc_min=ttc_min,
        approach_max=approach_max,
        closest_pair=closest_pair,
    )




def compute_thesis_geometry(
    envelopes: list[EnvelopeState],
    obstacle_position: np.ndarray,
    obstacle_velocity: np.ndarray,
    closest_point_velocities: np.ndarray,
    *,
    closest_points: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    d_safe: float = 0.05,
    ttc_max: float = 3.0,
    eps_v: float = 1.0e-4,
) -> ThesisGeometry:
    relative, directions, distances = [], [], []
    ttc_values, approaches, risks = [], [], []
    obstacle_velocity = np.asarray(obstacle_velocity, dtype=np.float32)
    if len(closest_points) != len(envelopes):
        raise ValueError("closest-point query count must match the envelope count")
    for index, (closest, obstacle_closest, normal, distance) in enumerate(closest_points):
        vector = obstacle_closest - closest
        distance_rate = float(
            np.dot(normal, obstacle_velocity - closest_point_velocities[index])
        )
        approach = max(-distance_rate, 0.0)
        if distance <= d_safe:
            ttc = 0.0
        elif approach > eps_v:
            ttc = (distance - d_safe) / approach
        else:
            ttc = ttc_max
        ttc_clipped = float(np.clip(ttc, 0.0, ttc_max))
        risk_distance = float(
            np.clip(np.exp(-(distance - d_safe) / 0.12), 0.0, 1.0)
        )
        risk_velocity = float(np.clip(approach / 0.7, 0.0, 1.0))
        risk_ttc = float(np.exp(-ttc_clipped))
        risk = float(
            np.clip(
                0.5 * risk_distance + 0.2 * risk_velocity + 0.3 * risk_ttc,
                0.0,
                1.0,
            )
        )
        relative.append(vector)
        directions.append(normal)
        distances.append(distance)
        ttc_values.append(ttc_clipped)
        approaches.append(approach)
        risks.append(risk)
    raw_relative = np.asarray(relative, dtype=np.float32)
    raw_distances = np.asarray(distances, dtype=np.float32)
    raw_directions = np.asarray(directions, dtype=np.float32)
    raw_ttc = np.asarray(ttc_values, dtype=np.float32)
    raw_approaches = np.asarray(approaches, dtype=np.float32)
    raw_risks = np.asarray(risks, dtype=np.float32)
    closest_envelope = int(np.argmin(raw_distances))
    return ThesisGeometry(
        relative_vectors=raw_relative,
        distances=raw_distances,
        nearest_direction=raw_directions[closest_envelope].copy(),
        ttc=raw_ttc,
        approach_velocities=raw_approaches,
        risk_per_link=raw_risks,
        risk_max=float(np.max(raw_risks)),
        distance_min=float(np.min(raw_distances)),
    )
