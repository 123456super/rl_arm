"""Shared obstacle sampling contracts and separation geometry."""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p


class ObstacleSamplingError(RuntimeError):
    """Raised when no valid obstacle set exists for the sampled goal."""

    def __init__(self, message: str, *, retry_contract: dict[str, Any] | None = None):
        super().__init__(message)
        self.retry_contract = {} if retry_contract is None else retry_contract


_PHYSICAL_STATIC_LAYOUTS = {
    "grounded_path",
    "grounded_random",
    "suspended_path",
    "suspended_random",
}


def _sample_physical_layout_plan(
    obstacle_count: int,
    *,
    challenging_probability: float,
    grounded_probability: float,
    extra_path_probability: float,
    max_path_obstacles: int,
    rng: np.random.Generator,
) -> tuple[str, ...]:
    """Sample independent support and placement labels for one obstacle set.

    A challenging episode always starts with one path-relevant object. Extra
    objects may add at most one further path constraint under the formal
    configuration; all remaining objects provide random scene context.
    """
    if obstacle_count < 0:
        raise ValueError("obstacle_count must be non-negative")
    if obstacle_count == 0:
        return ()
    path_flags = np.zeros(obstacle_count, dtype=bool)
    if rng.random() < challenging_probability:
        path_flags[0] = True
        path_count = 1
        for index in range(1, obstacle_count):
            if (
                path_count < max_path_obstacles
                and rng.random() < extra_path_probability
            ):
                path_flags[index] = True
                path_count += 1
    grounded_flags = rng.random(obstacle_count) < grounded_probability
    return tuple(
        f"{'grounded' if grounded else 'suspended'}_"
        f"{'path' if path_relevant else 'random'}"
        for grounded, path_relevant in zip(grounded_flags, path_flags, strict=True)
    )


def _obb_vertical_half_extent(
    half_extents: np.ndarray, quaternion: np.ndarray
) -> float:
    """Return the world-Z half extent of an arbitrarily oriented OBB."""
    rotation = np.asarray(
        p.getMatrixFromQuaternion(np.asarray(quaternion, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(3, 3)
    return float(np.abs(rotation[2]) @ np.asarray(half_extents, dtype=np.float64))


@lru_cache(maxsize=128)
def _obb_pair_projections(half_a, quat_a, half_b, quat_b):
    # Dimensions/orientations stay fixed across hundreds of position proposals.
    # Cache only immutable geometry, never a trajectory or acceptance decision.
    rotation_a = np.asarray(p.getMatrixFromQuaternion(quat_a)).reshape(3, 3)
    rotation_b = np.asarray(p.getMatrixFromQuaternion(quat_b)).reshape(3, 3)
    axes = np.concatenate(
        [
            rotation_a.T,
            rotation_b.T,
            np.cross(rotation_a.T[:, None, :], rotation_b.T[None, :, :]).reshape(-1, 3),
        ]
    )
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1.0e-8] / lengths[lengths > 1.0e-8, None]
    radii = np.abs(axes @ rotation_a) @ half_a + np.abs(axes @ rotation_b) @ half_b
    axes.setflags(write=False)
    radii.setflags(write=False)
    return axes, radii


def _synchronized_obb_separated(
    motion_a,
    half_a,
    quat_a,
    motion_b,
    half_b,
    quat_b,
    *,
    duration,
    clearance,
    initial_clearance=None,
    sample_dt=0.1,
):
    """Conservatively separate translated OBBs throughout a finite episode.

    SAT projection gaps lower-bound Euclidean clearance. A Lipschitz margin
    covers the interval between samples using both analytical speed bounds.
    This uses generator trajectories only for scene validity, never inference.
    """
    axes, radii = _obb_pair_projections(
        tuple(half_a), tuple(quat_a), tuple(half_b), tuple(quat_b)
    )
    center_a, direction_a, amplitude_a, frequency_a, phase_a = motion_a
    center_b, direction_b, amplitude_b, frequency_b, phase_b = motion_b

    def delta(times):
        return (
            np.asarray(center_a)
            - center_b
            + np.cos(times[:, None] * frequency_a + phase_a)
            * amplitude_a
            * np.asarray(direction_a)
            - np.cos(times[:, None] * frequency_b + phase_b)
            * amplitude_b
            * np.asarray(direction_b)
        )

    if initial_clearance is None:
        initial_clearance = clearance
    if np.max(np.abs(delta(np.array([0.0])) @ axes.T) - radii) < initial_clearance:
        return False
    intervals = max(1, int(np.ceil(duration / sample_dt)))
    times = np.linspace(0.0, duration, intervals + 1)
    speed_bound = abs(amplitude_a * frequency_a) * np.linalg.norm(direction_a) + abs(
        amplitude_b * frequency_b
    ) * np.linalg.norm(direction_b)
    margin = speed_bound * duration / intervals / 2 + 1.0e-6
    gaps = np.max(np.abs(delta(times) @ axes.T) - radii, axis=1)
    return bool(np.all(gaps >= clearance + margin))
