"""The eight calibrated, rigidly link-attached UR5 safety envelopes."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p

from rl_risk_sac.utils.runtime_config import EnvelopeSpec

ENVELOPE_COUNT = 8
COLLISION_LINK_NAMES = (
    "shoulder_link", "upper_arm_link", "forearm_link",
    "wrist_1_link", "wrist_2_link", "wrist_3_link",
)


def segment_quaternion(start: np.ndarray, end: np.ndarray) -> tuple[float, ...]:
    axis = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    axis /= length
    dot = min(1.0, max(-1.0, float(axis[2])))
    if dot <= -1.0 + 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    # cross([0, 0, 1], axis) == [-axis_y, axis_x, 0]. Avoid the
    # general-purpose NumPy axis machinery in this per-physics-step hot path.
    quat = np.array([-axis[1], axis[0], 0.0, 1.0 + dot], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return tuple(float(x) for x in quat)


@dataclass
class EnvelopeState:
    start: np.ndarray
    end: np.ndarray
    radius: float
    name: str
    link_name: str
    shape: str
    color: tuple[float, float, float]

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.start + self.end)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    def lowest_z(self) -> float:
        if self.shape in ("sphere", "capsule"):
            return float(min(self.start[2], self.end[2]) - self.radius)
        axis_z = float((self.end[2] - self.start[2]) / self.length)
        radial_z = self.radius * np.sqrt(max(0.0, 1.0 - axis_z * axis_z))
        return float(min(self.start[2], self.end[2]) - radial_z)

    def point_signed_distances(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if self.shape == "sphere":
            return np.linalg.norm(points - self.center, axis=-1) - self.radius
        axis = (self.end - self.start) / self.length
        relative = points - self.center
        axial = relative @ axis
        radial = np.linalg.norm(relative - axial[..., None] * axis, axis=-1)
        if self.shape == "capsule":
            axial_outside = np.maximum(np.abs(axial) - 0.5 * self.length, 0.0)
            return np.hypot(radial, axial_outside) - self.radius
        q = np.stack((radial - self.radius, np.abs(axial) - 0.5 * self.length), axis=-1)
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)


class EnvelopeDistanceQuery:
    """MuJoCo convex distance queries, isolated from the physical world.

    Only collision shapes are used: no query bodies or contacts enter the
    training simulation. A bounded cache is reset before shape accumulation
    can grow with randomized OBB sizes or dynamic swept volumes.
    """

    def __init__(self, max_cached_shapes: int = 256) -> None:
        self.client_id: int | None = None
        self.shapes: dict[tuple, int] = {}
        self.max_cached_shapes = max_cached_shapes
        # Initial/goal/path envelope poses are queried against hundreds of
        # candidate OBBs during one reset. Cache pure geometry, never simulator
        # shape IDs or query results. Exact endpoint keys also handle callers
        # mutating an EnvelopeState or its arrays in place.
        self._geometry_cache: dict[tuple, tuple[tuple, list[float], tuple]] = {}
        self._minimum_geometry_cache: dict[tuple, tuple] = {}

    def minimum_distance(self, envelopes: Sequence[EnvelopeState], position: np.ndarray,
                         half_extents: np.ndarray, quaternion: Sequence[float], *, obstacle_kind: str = "box") -> float:
        """Exact float64 minimum with bounded preparation caches for reset IK paths."""
        key = tuple((e.shape, e.radius, e.start.dtype.str, e.start.tobytes(),
                     e.end.dtype.str, e.end.tobytes()) for e in envelopes)
        geometry = self._minimum_geometry_cache.get(key)
        if geometry is None:
            geometry = tuple(self._envelope_geometry(e) for e in envelopes)
            if len(self._minimum_geometry_cache) >= 32:
                self._minimum_geometry_cache.clear()
            self._minimum_geometry_cache[key] = geometry
        client = self._prepare(len(envelopes))
        shapes = [self._shape(item[0]) for item in geometry]
        return p.convexShapeMinimumDistance(
            geometry, shapes, key, position, half_extents, quaternion,
            physicsClientId=client, obstacle_kind=obstacle_kind)

    def _envelope_geometry(self, envelope: EnvelopeState) -> tuple:
        start, end = np.asarray(envelope.start), np.asarray(envelope.end)
        key = (
            envelope.shape, envelope.radius,
            start.dtype.str, start.tobytes(), end.dtype.str, end.tobytes(),
        )
        cached = self._geometry_cache.get(key)
        if cached is None:
            cached = self._distance_geometry(envelope)
            if len(self._geometry_cache) >= 1024:
                self._geometry_cache.clear()
            self._geometry_cache[key] = cached
        return cached

    @staticmethod
    def _distance_geometry(envelope: EnvelopeState) -> tuple:
        """Pure shape/pose data; never store query-client shape IDs here."""
        shape_key = (envelope.shape, envelope.radius)
        if envelope.shape != "sphere":
            shape_key += (round(envelope.length, 10),)
        return (
            shape_key, envelope.center.tolist(),
            segment_quaternion(envelope.start, envelope.end),
        )

    def prepare_distance_geometry(self, envelopes: Sequence[EnvelopeState]) -> tuple:
        """Prepare once for all OBBs at one physical state, not across frames.

        Process queries see changing poses, so fingerprinting/caching their
        endpoints costs more than reuse saves. Full closest-point queries keep
        their existing cache for reset sampling at repeated fixed poses.
        """
        return tuple(self._distance_geometry(envelope) for envelope in envelopes)

    def closest_distances(
        self, envelopes: Sequence[EnvelopeState], position: np.ndarray,
        half_extents: np.ndarray, quaternion: Sequence[float], *,
        prepared_geometry: tuple | None = None, obstacle_kind: str = "box",
    ) -> np.ndarray:
        """Identical convex distances without unused nearest-point/normal arrays.

        Optional prepared geometry belongs only to the supplied current
        envelopes. It contains no simulator IDs, so bounded shape-cache resets
        between OBBs cannot invalidate it.
        """
        geometry = (self.prepare_distance_geometry(envelopes)
                    if prepared_geometry is None else prepared_geometry)
        if len(geometry) != len(envelopes):
            raise ValueError("prepared distance geometry must match envelope count")
        client = self._prepare(len(envelopes) + 1)
        box = self._obstacle_shape(obstacle_kind, half_extents)
        return p.convexShapeDistances(
            geometry, [self._shape(item[0]) for item in geometry], box,
            position, quaternion, physicsClientId=client,
        )

    def _prepare(self, needed: int = 10) -> int:
        if self.client_id is None:
            self.client_id = p.connect(p.DIRECT)
        if len(self.shapes) + needed > self.max_cached_shapes:
            p.resetSimulation(physicsClientId=self.client_id)
            self.shapes.clear()
        return self.client_id

    def closest_distances_many(
        self, envelopes: Sequence[EnvelopeState], obbs: Sequence[tuple], *,
        prepared_geometry: tuple | None = None,
    ) -> np.ndarray:
        """Exact OBB-by-envelope matrix; share envelope poses across OBBs.

        Reserve all shape IDs before each batch, so cache resets cannot leave
        stale IDs. Small user-specified caches split the batch, not the shape
        contract or distance calculation. Single-OBB queries keep their cheap
        two-geometry scratch path.
        """
        geometry = (self.prepare_distance_geometry(envelopes)
                    if prepared_geometry is None else prepared_geometry)
        if len(geometry) != len(envelopes):
            raise ValueError("prepared distance geometry must match envelope count")
        if not obbs:
            return np.empty((0, len(envelopes)), dtype=np.float32)
        batch_size = max(1, self.max_cached_shapes - len(envelopes))
        rows = []
        for start in range(0, len(obbs), batch_size):
            chunk = obbs[start:start + batch_size]
            if len(chunk) == 1:
                rows.append(self.closest_distances(
                    envelopes, *chunk[0], prepared_geometry=geometry)[None, :])
                continue
            client = self._prepare(len(envelopes) + len(chunk))
            shapes = [self._shape(item[0]) for item in geometry]
            boxes = [(self._shape(("box", *map(float, half_extents))), position, quaternion)
                     for position, half_extents, quaternion in chunk]
            rows.append(p.convexShapeDistancesMany(
                geometry, shapes, boxes, physicsClientId=client))
        return rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)

    def _obstacle_shape(self, kind, half_extents):
        if kind == "box":
            return self._shape(("box", *map(float, half_extents)))
        key = ("obstacle", kind, *map(float, half_extents))
        if key not in self.shapes:
            self.shapes[key] = p.createObstacleShape(kind, half_extents, physicsClientId=self.client_id)
        return self.shapes[key]

    def obstacle_distance(self, position, half_extents, quaternion, kind,
                          other_position, other_half_extents, other_quaternion, other_kind):
        client = self._prepare(2)
        a = self._obstacle_shape(kind, half_extents)
        b = self._obstacle_shape(other_kind, other_half_extents)
        points = p.getClosestPoints(
            -1, -1, 100., collisionShapeA=a, collisionShapeB=b,
            collisionShapePositionA=position, collisionShapeOrientationA=quaternion,
            collisionShapePositionB=other_position, collisionShapeOrientationB=other_quaternion,
            physicsClientId=client)
        if not points:
            raise RuntimeError("native obstacle pair query returned no distance")
        return float(points[0][8])

    def _shape(self, key: tuple) -> int:
        if key not in self.shapes:
            kind = key[0]
            if kind == "box":
                args = {"shapeType": p.GEOM_BOX, "halfExtents": key[1:]}
            elif kind == "sphere":
                args = {"shapeType": p.GEOM_SPHERE, "radius": key[1]}
            else:
                args = {
                    "shapeType": p.GEOM_CYLINDER if kind == "cylinder" else p.GEOM_CAPSULE,
                    "radius": key[1], "height": key[2],
                }
            self.shapes[key] = p.createCollisionShape(**args, physicsClientId=self.client_id)
        return self.shapes[key]

    def closest_points(
        self, envelopes: Sequence[EnvelopeState], position: np.ndarray,
        half_extents: np.ndarray, quaternion: Sequence[float], *, obstacle_kind: str = "box",
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        client = self._prepare(len(envelopes) + 1)
        box = self._obstacle_shape(obstacle_kind, half_extents)
        box_position = np.asarray(position).tolist()
        box_quaternion = list(quaternion)
        results = []
        for envelope in envelopes:
            key, center, orientation = self._envelope_geometry(envelope)
            shape = self._shape(key)
            points = p.getClosestPoints(
                -1, -1, 100.0, collisionShapeA=shape, collisionShapeB=box,
                collisionShapePositionA=center,
                collisionShapeOrientationA=orientation,
                collisionShapePositionB=box_position,
                collisionShapeOrientationB=box_quaternion, physicsClientId=client,
            )
            if not points:
                raise RuntimeError("convex envelope/OBB query returned no closest points")
            contact = min(points, key=lambda point: float(point[8]))
            results.append((
                np.asarray(contact[5], dtype=np.float64),
                np.asarray(contact[6], dtype=np.float64),
                -np.asarray(contact[7], dtype=np.float64), float(contact[8]),
            ))
        return results

    def closest_points_many(self, envelopes: Sequence[EnvelopeState], obstacles) -> list:
        """All obstacle rows share one envelope preparation and native call."""
        if not obstacles:
            return []
        batch_size = max(1, self.max_cached_shapes - len(envelopes))
        if len(obstacles) > batch_size:
            return [row for start in range(0, len(obstacles), batch_size)
                    for row in self.closest_points_many(envelopes, obstacles[start:start + batch_size])]
        # Reserve all shape IDs before creating them; a cache reset must not
        # invalidate IDs already passed to the native batch.
        client = self._prepare(len(envelopes) + len(obstacles))
        geometry = tuple(self._envelope_geometry(e) for e in envelopes)
        shapes = [self._shape(item[0]) for item in geometry]
        boxes = [(self._obstacle_shape(kind, half), position, quaternion)
                 for position, half, quaternion, kind in obstacles]
        distances, points = p.convexShapeClosestPointsMany(
            geometry, shapes, boxes, physicsClientId=client)
        rows = []
        for row_distances, row_points in zip(distances, points, strict=True):
            contacts = []
            for distance, fromto in zip(row_distances, row_points, strict=True):
                if distance >= 100.:
                    raise RuntimeError('convex envelope/OBB query returned no closest points')
                # Match the scalar interface's normal normalization, including
                # zero distance and penetration. Avoid its unused point tuple.
                vector = fromto[3:] - fromto[:3]
                normal = -vector / distance if abs(distance) > 1.e-12 else np.array([0., 0., 1.])
                normal /= max(np.linalg.norm(normal), 1.e-12)
                contacts.append((fromto[:3].copy(), fromto[3:].copy(), -normal, float(distance)))
            rows.append(contacts)
        return rows

    def close(self) -> None:
        if self.client_id is not None and p.isConnected(self.client_id):
            p.disconnect(self.client_id)
        self.client_id = None
        self.shapes.clear()
        self._geometry_cache.clear()
        self._minimum_geometry_cache.clear()


class UR5EnvelopeModel:
    def __init__(self, specs: Sequence[EnvelopeSpec]) -> None:
        self.specs = tuple(specs)
        self.link_name_to_id: dict[str, int] = {}
        self._frame_links: tuple[int, ...] = ()
        self._frame_slots: tuple[int, ...] = ()
        self.distance_query = EnvelopeDistanceQuery()
        if tuple(spec.name for spec in self.specs) != tuple(map(str, range(1, 9))):
            raise ValueError("UR5 envelopes must be ordered and named 1 through 8")

    @property
    def count(self) -> int:
        return len(self.specs)

    def resolve_link_names(self, mapping: dict[str, int]) -> None:
        self.link_name_to_id = dict(mapping)
        for spec in self.specs:
            if spec.link_name not in mapping:
                raise ValueError(f"unknown envelope anchor link {spec.link_name!r}")
        self._frame_links = tuple(dict.fromkeys(
            mapping[spec.link_name] for spec in self.specs
        ))
        self._frame_slots = tuple(
            self._frame_links.index(mapping[spec.link_name]) for spec in self.specs
        )

    def states(self, robot_id: int, physics_client_id: int) -> list[EnvelopeState]:
        positions, rotations = p.getLinkFrameMatrices(
            robot_id, self._frame_links, physicsClientId=physics_client_id,
        )
        states = []
        for spec, slot in zip(self.specs, self._frame_slots, strict=True):
            position, rotation = positions[slot], rotations[slot]
            states.append(EnvelopeState(
                position + rotation @ spec.start, position + rotation @ spec.end,
                spec.radius, spec.name, spec.link_name, spec.shape, spec.color,
            ))
        return states

    def close(self) -> None:
        self.distance_query.close()
