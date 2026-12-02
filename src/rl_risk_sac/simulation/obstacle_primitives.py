"""Shared dimensions for native convex obstacles (local Z is the long axis).

Half extents always describe the tight local bounding box, including capsule
end caps. These dimensions are shared by rendering, distance queries and reset
validation; they are not an alternative box used for collision detection.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

ORIGINAL_KINDS = ("box", "cylinder", "sphere", "capsule")
POLYHEDRON_KINDS = ("polyhedron_octahedron", "polyhedron_prism", "polyhedron_beveled")
OBSTACLE_KINDS = (*ORIGINAL_KINDS, "ellipsoid", *POLYHEDRON_KINDS)
POLYHEDRON_SCALES = np.asarray([.06, .10, .14], dtype=np.float32)
EVALUATION_GROUPS = (*ORIGINAL_KINDS, "mixed", "ellipsoid", "polyhedron")


def evaluation_shape_probabilities(group):
    if group not in EVALUATION_GROUPS:
        raise ValueError(f"unknown shape evaluation group {group!r}")
    selected = ORIGINAL_KINDS if group == "mixed" else POLYHEDRON_KINDS if group == "polyhedron" else (group,)
    return {kind: (1. / len(selected) if kind in selected else 0.) for kind in OBSTACLE_KINDS}


def apply_evaluation_shape(thesis, group):
    """An explicit evaluation cohort must override training-only rehearsal."""
    thesis["static_obstacle_shape_probabilities"] = evaluation_shape_probabilities(group)
    thesis["static_obstacle_box_episode_probability"] = 0.


def polyhedron_mesh_name(kind, half_extents):
    indices = np.argmin(np.abs(np.asarray(half_extents)[:, None] - POLYHEDRON_SCALES), axis=1)
    return kind + "_" + "".join(map(str, indices))


@lru_cache(maxsize=None)
def _polyhedron_unit_vertices(kind):
    if kind == "polyhedron_octahedron":
        return np.vstack((np.eye(3), -np.eye(3)))
    if kind == "polyhedron_prism":
        angles = np.arange(6) * np.pi / 3.
        xy = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        xy /= np.max(np.abs(xy), axis=0)
        return np.asarray([[x, y, z] for x, y in xy for z in (-1., 1.)])
    if kind == "polyhedron_beveled":
        return np.asarray([[sign[i] * (.65 if i == cut else 1.) for i in range(3)]
                           for cut in range(3) for sign in product((-1., 1.), repeat=3)])
    raise ValueError(f"unknown polyhedron family {kind!r}")


def polyhedron_vertices(kind, half_extents):
    return _polyhedron_unit_vertices(kind) * np.asarray(half_extents, dtype=float)


@lru_cache(maxsize=1)
def polyhedron_asset_xml():
    """81 precompiled convex meshes: three families, 27 metric sizes each.

    Precompiled assets avoid changing compiled mesh vertices/BVHs at runtime.
    Positive anisotropic sizes preserve convexity. Poses remain continuous.
    """
    meshes = []
    for kind in POLYHEDRON_KINDS:
        for indices in product(range(3), repeat=3):
            h = POLYHEDRON_SCALES[list(indices)]
            vertices = polyhedron_vertices(kind, h)
            coordinates = " ".join(format(float(x), ".17g") for x in vertices.ravel())
            meshes.append(f'<mesh name="{polyhedron_mesh_name(kind, h)}" vertex="{coordinates}"/>')
    return "".join(meshes)


def shape_probabilities(raw=None):
    raw = {"box": 1.0} if raw is None else raw
    if not isinstance(raw, dict) or not raw or set(raw) - set(OBSTACLE_KINDS):
        raise ValueError(f"static_obstacle_shape_probabilities must map supported kinds: {OBSTACLE_KINDS}")
    weights = np.asarray([raw.get(kind, 0.0) for kind in OBSTACLE_KINDS], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("obstacle shape weights must be finite, non-negative, with positive sum")
    return weights / weights.sum()


def box_rehearsal_probability(thesis):
    value = thesis.get("static_obstacle_box_episode_probability", 0.)
    if isinstance(value, bool) or not np.isfinite(float(value)) or not 0. <= float(value) <= 1.:
        raise ValueError("static_obstacle_box_episode_probability must be in [0, 1]")
    return float(value)


def draw_training_shape_plan(count, probabilities, rng, box_probability):
    """Draw one episode's shape assignment before goal/Base rejection sampling."""
    if rng.random() < box_probability:
        return ("box",) * count, "box_rehearsal"
    active = np.flatnonzero(probabilities)
    plan = tuple(OBSTACLE_KINDS[int(active[0]) if len(active) == 1 else int(
        rng.choice(len(OBSTACLE_KINDS), p=probabilities))] for _ in range(count))
    return plan, "mixed_shapes"


def sample_half_extents(kind, sampled):
    h = np.array(sampled, dtype=np.float32, copy=True)
    if kind == "sphere":
        h[:] = float(np.mean(h))
    elif kind in {"cylinder", "capsule"}:
        h[:2] = float(np.mean(h[:2]))
        if kind == "capsule":
            # Preserve positive axial segment length while staying within the
            # sampled size range: sort the radial/axial scales if necessary.
            radius, axial = sorted((float(h[0]), float(h[2])))
            h[:] = (radius, radius, axial)
    elif kind in POLYHEDRON_KINDS:
        h = POLYHEDRON_SCALES[np.argmin(np.abs(h[:, None] - POLYHEDRON_SCALES), axis=1)].copy()
    elif kind not in {"box", "ellipsoid"}:
        raise ValueError(f"unsupported obstacle kind {kind!r}")
    return h


def native_size(kind, half_extents):
    h = np.asarray(half_extents, dtype=float)
    if h.shape != (3,) or not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("obstacle half extents must be a finite positive 3-vector")
    if kind in {"box", "ellipsoid"} or kind in POLYHEDRON_KINDS:
        if kind in POLYHEDRON_KINDS and not np.allclose(
                h, sample_half_extents(kind, h), rtol=0., atol=1e-8):
            raise ValueError("polyhedron half extents must use the precompiled size catalogue")
        return h
    if kind not in OBSTACLE_KINDS or not np.isclose(h[0], h[1]):
        raise ValueError("round obstacles require equal local X/Y half extents")
    if kind == "sphere":
        if not np.isclose(h[0], h[2]):
            raise ValueError("sphere half extents must be equal")
        return np.array([h[0], 0., 0.])
    if kind == "capsule":
        if h[2] < h[0]:
            raise ValueError("capsule axial half extent must include its radius")
        return np.array([h[0], h[2] - h[0], 0.])
    return np.array([h[0], h[2], 0.])


def vertical_support(kind, half_extents, rotation):
    h = np.asarray(half_extents, dtype=float)
    z = np.asarray(rotation, dtype=float).reshape(3, 3)[2]
    if kind == "box":
        return float(np.abs(z) @ h)
    if kind == "sphere":
        return float(h[0])
    if kind == "ellipsoid":
        return float(np.linalg.norm(z * h))
    if kind in POLYHEDRON_KINDS:
        return float(np.max(polyhedron_vertices(kind, h) @ z))
    axial = abs(float(z[2]))
    if kind == "capsule":
        return float(h[0] + (h[2] - h[0]) * axial)
    if kind == "cylinder":
        return float(h[0] * np.sqrt(max(0., 1. - axial * axial)) + h[2] * axial)
    raise ValueError(f"unsupported obstacle kind {kind!r}")
