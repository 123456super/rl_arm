"""Native distances, batched query plans and contact classification."""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np
from rl_risk_sac.simulation.distance_pairs import DistancePairs
from rl_risk_sac.simulation.mujoco_primitives import (
    PreparedEnvelopeObbs,
    _obstacle_query_key,
    obstacleShape,
    _query_model,
    _query_pose,
    _set_geom,
)
from rl_risk_sac.simulation.mujoco_world import _world


def _point_tuple(bodyA, bodyB, linkA, linkB, distance, fromto):
    vector = fromto[3:] - fromto[:3]
    normal = (
        -vector / distance if abs(distance) > 1.0e-12 else np.array([0.0, 0.0, 1.0])
    )
    normal /= max(np.linalg.norm(normal), 1.0e-12)
    return (
        0,
        bodyA,
        bodyB,
        linkA,
        linkB,
        tuple(fromto[:3]),
        tuple(fromto[3:]),
        tuple(normal),
        distance,
        0.0,
    )


def getClosestPoints(
    bodyA,
    bodyB,
    distance,
    linkIndexA=None,
    linkIndexB=None,
    *,
    physicsClientId,
    collisionShapeA=None,
    collisionShapeB=None,
    collisionShapePositionA=(0.0, 0.0, 0.0),
    collisionShapePositionB=(0.0, 0.0, 0.0),
    collisionShapeOrientationA=(0.0, 0.0, 0.0, 1.0),
    collisionShapeOrientationB=(0.0, 0.0, 0.0, 1.0),
):
    w = _world(physicsClientId)
    result = []
    if collisionShapeA is not None:
        model, data = w.query_model, w.query_data
        for geom, sid, position, quaternion in (
            (0, collisionShapeA, collisionShapePositionA, collisionShapeOrientationA),
            (1, collisionShapeB, collisionShapePositionB, collisionShapeOrientationB),
        ):
            _set_geom(model, geom, w.shapes[sid])
            _query_pose(model, data, geom, position, quaternion)
        fromto = np.zeros(6)
        value = float(mujoco.mj_geomDistance(model, data, 0, 1, distance, fromto))
        if value < distance:
            result.append(_point_tuple(bodyA, bodyB, -1, -1, value, fromto))
        return result
    w.forward()
    for ga in w.geom_ids(bodyA, linkIndexA):
        for gb in w.geom_ids(bodyB, linkIndexB):
            if ga == gb:
                continue
            fromto = np.zeros(6)
            value = float(
                mujoco.mj_geomDistance(w.model, w.data, ga, gb, distance, fromto)
            )
            if value < distance:
                _, la = w.body_and_link(ga)
                _, lb = w.body_and_link(gb)
                result.append(_point_tuple(bodyA, bodyB, la, lb, value, fromto))
    return result


def convexShapeDistances(
    geometry, shape_ids, box_shape, box_position, box_quaternion, *, physicsClientId
):
    """Distance-only native batch: do not allocate unused contacts/normals.

    Uses exactly the same native convex kernel as getClosestPoints, with an
    isolated scratch model. Prepare the shared OBB only once per batch.
    """
    w = _world(physicsClientId)
    model, data = w.query_model, w.query_data
    _set_geom(model, 1, w.shapes[box_shape])
    _query_pose(model, data, 1, box_position, box_quaternion)
    values = np.empty(len(shape_ids), dtype=np.float32)
    for index, (shape, (_, position, quaternion)) in enumerate(
        zip(shape_ids, geometry, strict=True)
    ):
        _set_geom(model, 0, w.shapes[shape])
        _query_pose(model, data, 0, position, quaternion)
        values[index] = mujoco.mj_geomDistance(model, data, 0, 1, 100.0, None)
    return values


def convexShapeDistancesMany(geometry, shape_ids, boxes, *, physicsClientId):
    """Exact (OBB, envelope) distances with each shape pose prepared once.

    The reusable scratch model is isolated from physical simulation. Its
    capacity grows geometrically, not per frame; no contacts/solver calls or
    approximation replace the existing native convex distance kernel.
    """
    w = _world(physicsClientId)
    count = len(shape_ids)
    required = count + len(boxes)
    values = np.empty((len(boxes), count), dtype=np.float32)
    if not required or not len(boxes) or not count:
        return values
    if w.batch_query_model is None or w.batch_query_model.ngeom < required:
        capacity = max(16, 1 << (required - 1).bit_length())
        geoms = '<geom type="box" size=".1 .1 .1"/>' * capacity
        w.batch_query_model = _query_model(geoms)
        w.batch_query_data = mujoco.MjData(w.batch_query_model)
    model, data = w.batch_query_model, w.batch_query_data
    for index, (shape, (_, position, quaternion)) in enumerate(
        zip(shape_ids, geometry, strict=True)
    ):
        _set_geom(model, index, w.shapes[shape])
        _query_pose(model, data, index, position, quaternion)
    for row, (shape, position, quaternion) in enumerate(boxes):
        other = count + row
        _set_geom(model, other, w.shapes[shape])
        _query_pose(model, data, other, position, quaternion)
        for column in range(count):
            values[row, column] = mujoco.mj_geomDistance(
                model, data, column, other, 100.0, None
            )
    return values


def convexShapeClosestPointsMany(geometry, shape_ids, boxes, *, physicsClientId):
    """Prepare each envelope/obstacle once, then batch exact nearest points."""
    w = _world(physicsClientId)
    count, rows = len(shape_ids), len(boxes)
    if not count or not rows:
        return np.empty((rows, count)), np.empty((rows, count, 6))
    required = count + rows
    if (
        getattr(w, "closest_query_model", None) is None
        or w.closest_query_model.ngeom < required
    ):
        capacity = max(16, 1 << (required - 1).bit_length())
        w.closest_query_model = _query_model(
            '<geom type="box" size=".1 .1 .1"/>' * capacity
        )
        w.closest_query_data = mujoco.MjData(w.closest_query_model)
        w.closest_pair_plans = {}
    model, data = w.closest_query_model, w.closest_query_data
    for i, (shape, (_, position, quaternion)) in enumerate(
        zip(shape_ids, geometry, strict=True)
    ):
        _set_geom(model, i, w.shapes[shape])
        _query_pose(model, data, i, position, quaternion)
    for row, (shape, position, quaternion) in enumerate(boxes):
        _set_geom(model, count + row, w.shapes[shape])
        _query_pose(model, data, count + row, position, quaternion)
    key = (count, rows)
    if key not in w.closest_pair_plans:
        w.closest_pair_plans[key] = DistancePairs(
            np.tile(np.arange(count), rows),
            np.repeat(np.arange(count, count + rows), count),
            model.ngeom,
        )
    distances, points = w.closest_pair_plans[key].evaluate_contacts(model, data, 100.0)
    return distances.reshape(rows, count), points.reshape(rows, count, 6)


def convexShapeMinimumDistance(
    geometry,
    shape_ids,
    geometry_key,
    position,
    half_extents,
    quaternion,
    *,
    physicsClientId,
    obstacle_kind="box",
):
    """Float64 minimum for repeated fixed poses during scene construction.

    Cache only shape/pose preparation in an isolated, bounded scratch model.
    Each candidate still runs the same native convex-distance kernel; no
    contact points, normals, physical bodies or float32 distances are needed.
    """
    if not shape_ids:
        raise ValueError("minimum distance requires at least one envelope")
    w = _world(physicsClientId)
    count = len(shape_ids)
    capacity = max(256, count)
    if (
        getattr(w, "minimum_query_model", None) is None
        or w.minimum_query_model.ngeom < count + 1
    ):
        w.minimum_query_model = _query_model(
            '<geom type="box" size=".1 .1 .1"/>' * (capacity + 1)
        )
        w.minimum_query_data = mujoco.MjData(w.minimum_query_model)
        w.minimum_query_groups = {}
        w.minimum_query_used = 0
    model, data = w.minimum_query_model, w.minimum_query_data
    first = w.minimum_query_groups.get(geometry_key)
    if first is None:
        if w.minimum_query_used + count >= model.ngeom:
            w.minimum_query_groups.clear()
            w.minimum_query_used = 0
        first = w.minimum_query_used
        for offset, (shape, (_, center, orientation)) in enumerate(
            zip(shape_ids, geometry, strict=True)
        ):
            geom = first + offset
            _set_geom(model, geom, w.shapes[shape])
            _query_pose(model, data, geom, center, orientation)
        w.minimum_query_groups[geometry_key] = first
        w.minimum_query_used += count
    box = model.ngeom - 1
    if obstacle_kind == "box":
        model.geom_type[box] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[box] = half_extents
        model.geom_rbound[box] = np.linalg.norm(
            np.asarray(half_extents, dtype=np.float64)
        )
    else:
        _set_geom(model, box, obstacleShape(obstacle_kind, half_extents))
    _query_pose(model, data, box, position, quaternion)
    return min(
        float(mujoco.mj_geomDistance(model, data, first + i, box, 100.0, None))
        for i in range(count)
    )


def nativeEnvelopeDistances(
    obbs, *, jointPositions=None, jointIndices=(), minimumOnly=False, physicsClientId
):
    """OBB distances and lowest Z for the fixed, link-attached safety sites.

    Sites are updated by native forward kinematics. Counterfactual positions
    use a persistent independent MjData and kinematics only, never modifying
    live integration data, actuator parameters or solver warm starts.
    """
    w = _world(physicsClientId)
    if not len(w.envelope_site_ids):
        raise RuntimeError("native safety-envelope sites were not configured")
    if jointPositions is None:
        w.forward()
        source = w.data
    else:
        if w.envelope_prediction_data is None:
            w.envelope_prediction_data = mujoco.MjData(w.model)
        source = w.envelope_prediction_data
        source.qpos[:] = w.data.qpos
        source.mocap_pos[:] = w.data.mocap_pos
        source.mocap_quat[:] = w.data.mocap_quat
        for link, position in zip(jointIndices, jointPositions, strict=True):
            source.qpos[w.joint_addresses[link][0]] = position
        mujoco.mj_kinematics(w.model, source)
    positions = source.site_xpos[w.envelope_site_ids]
    rotations = source.site_xmat[w.envelope_site_ids]
    count = len(w.envelope_site_ids)
    # Plane support is analytic, matching the original sphere/capsule/cylinder
    # formulas. Keep unrounded lengths for plane support; convex shape sizes
    # retain the existing round(length, 10) convention.
    axis_z = rotations[:, 8]
    radii = w.envelope_radii
    radial_z = np.where(
        w.envelope_cylinders,
        radii * np.sqrt(np.maximum(0.0, 1.0 - axis_z * axis_z)),
        radii,
    )
    lowest_z = positions[:, 2] - 0.5 * w.envelope_lengths * np.abs(axis_z) - radial_z
    if not obbs:
        return (
            np.full(count, np.inf, dtype=np.float32)
            if minimumOnly
            else np.empty((0, count), dtype=np.float32)
        ), lowest_z
    required = count + len(obbs)
    if w.envelope_query_model is None or w.envelope_query_model.ngeom < required:
        capacity = max(16, 1 << (required - 1).bit_length())
        w.envelope_query_model = _query_model(
            '<geom type="box" size=".1 .1 .1"/>' * capacity
        )
        w.envelope_query_data = mujoco.MjData(w.envelope_query_model)
        w.envelope_query_obbs = [None] * (capacity - count)
        w.envelope_query_prepared = None
        w.envelope_pair_plans.clear()
        for index, shape in enumerate(w.envelope_shapes):
            _set_geom(w.envelope_query_model, index, shape)
    model, data = w.envelope_query_model, w.envelope_query_data
    data.geom_xpos[:count] = positions
    data.geom_xmat[:count] = rotations
    prepared = isinstance(obbs, PreparedEnvelopeObbs)
    if not prepared or w.envelope_query_prepared is not obbs:
        for row, box in enumerate(obbs.boxes if prepared else obbs):
            geom = count + row
            # Mutable/dynamic callers keep per-query content checks. A static
            # action context owns read-only snapshots and may skip rechecking.
            if prepared:
                key = obbs.keys[row]
            else:
                box = tuple(
                    np.asarray(value, dtype=np.float64) for value in box[:3]
                ) + tuple(box[3:])
                key = _obstacle_query_key(box)
            if w.envelope_query_obbs[row] != key:
                kind = box[3] if len(box) == 4 else "box"
                if kind == "box":
                    model.geom_type[geom] = mujoco.mjtGeom.mjGEOM_BOX
                    model.geom_size[geom] = box[1]
                    model.geom_rbound[geom] = np.linalg.norm(box[1])
                else:
                    _set_geom(model, geom, obstacleShape(kind, box[1]))
                _query_pose(model, data, geom, box[0], box[2])
                w.envelope_query_obbs[row] = key
        w.envelope_query_prepared = obbs if prepared else None
    key = (len(obbs), count)
    if key not in w.envelope_pair_plans:
        w.envelope_pair_plans[key] = DistancePairs(
            np.tile(np.arange(count), len(obbs)),
            np.repeat(np.arange(count, count + len(obbs)), count),
            model.ngeom,
            dtype=np.float32,
        )
    plan = w.envelope_pair_plans[key]
    values = (
        plan.minimum_columns(model, data, 100.0, count)
        if minimumOnly
        else plan.evaluate(model, data, 100.0).reshape(len(obbs), count)
    )
    return values, lowest_z


def _distance_plan_cache(w):
    if w.distance_plan_revision != w.geom_revision:
        w.link_distance_plans.clear()
        w.mapped_distance_plans.clear()
        w.distance_plan_revision = w.geom_revision


@dataclass(frozen=True)
class PreparedMappedDistances:
    model: object
    revision: int
    plan: DistancePairs
    pair_slots: np.ndarray
    output_slots: np.ndarray
    count: int


def prepareMappedLinkDistances(
    bodyA,
    obstacleBodies,
    linkSlots,
    *,
    planeBody=None,
    planeIgnoredLinks=(),
    planeEnabled=(),
    physicsClientId,
):
    """Prepare immutable per-action pairing; no pose or distance is cached."""
    w = _world(physicsClientId)
    _distance_plan_cache(w)
    mapping = tuple((link, tuple(slots)) for link, slots in linkSlots.items())
    key = (
        bodyA,
        tuple(obstacleBodies),
        mapping,
        planeBody,
        tuple(sorted(planeIgnoredLinks)),
        tuple(bool(v) for v in planeEnabled),
    )
    if key not in w.mapped_distance_plans:
        first, second, pair_slots, output_slots = [], [], [], []
        bodies = [(body, False) for body in obstacleBodies]
        if planeBody is not None:
            bodies.append((planeBody, True))
        for body, is_plane in bodies:
            for link, slots in mapping:
                if is_plane and link in planeIgnoredLinks:
                    continue
                for ga in w.geom_ids(bodyA, link):
                    for gb in w.geom_ids(body):
                        if ga == gb:
                            continue
                        pair = len(first)
                        first.append(ga)
                        second.append(gb)
                        for slot in slots:
                            if not is_plane or planeEnabled[slot]:
                                pair_slots.append(pair)
                                output_slots.append(slot)
        w.mapped_distance_plans[key] = (
            DistancePairs(first, second, w.model.ngeom),
            np.asarray(pair_slots, dtype=np.intp),
            np.asarray(output_slots, dtype=np.intp),
        )
    plan, pair_slots, output_slots = w.mapped_distance_plans[key]
    return PreparedMappedDistances(
        w.model, w.geom_revision, plan, pair_slots, output_slots, len(planeEnabled)
    )


def getMappedLinkDistances(
    bodyA,
    obstacleBodies,
    linkSlots,
    distance,
    *,
    planeBody=None,
    planeIgnoredLinks=(),
    planeEnabled=(),
    physicsClientId,
    prepared=None,
):
    """Exact link-mesh distances; scoped plans avoid rebuilding mapping keys."""
    w = _world(physicsClientId)
    w.forward()
    if (
        prepared is None
        or prepared.model is not w.model
        or prepared.revision != w.geom_revision
    ):
        prepared = prepareMappedLinkDistances(
            bodyA,
            obstacleBodies,
            linkSlots,
            planeBody=planeBody,
            planeIgnoredLinks=planeIgnoredLinks,
            planeEnabled=planeEnabled,
            physicsClientId=physicsClientId,
        )
    values = prepared.plan.evaluate(w.model, w.data, distance)
    distances = np.full(prepared.count, distance, dtype=np.float32)
    np.fmin.at(distances, prepared.output_slots, values[prepared.pair_slots])
    return distances


@dataclass(frozen=True)
class PreparedCollisionFlags:
    model: object
    revision: int
    labels: np.ndarray


def prepareCollisionFlags(
    bodyA,
    obstacleBodies,
    collisionLinks,
    selfLinkRanks,
    planeBody,
    planeIgnoredLinks,
    *,
    physicsClientId,
):
    """Prepare geometry labels once for an immutable per-action contract."""
    w = _world(physicsClientId)
    key = (
        w.geom_revision,
        bodyA,
        tuple(sorted(obstacleBodies)),
        tuple(sorted(collisionLinks)),
        tuple(sorted(selfLinkRanks.items())),
        planeBody,
        tuple(sorted(planeIgnoredLinks)),
    )
    if w.contact_flags_cache is None or w.contact_flags_cache[0] != key:
        labels = np.zeros((w.model.ngeom, w.model.ngeom), dtype=np.uint8)
        for ga, (ba, la) in w.geom_owners.items():
            if ba != bodyA:
                continue
            for gb, (bb, lb) in w.geom_owners.items():
                flag = 0
                if bb in obstacleBodies and la in collisionLinks:
                    flag = 1
                elif bb == bodyA:
                    if (
                        la in selfLinkRanks
                        and lb in selfLinkRanks
                        and abs(selfLinkRanks[la] - selfLinkRanks[lb]) > 1
                    ):
                        flag = 2
                elif (
                    bb == planeBody
                    and la in collisionLinks
                    and la not in planeIgnoredLinks
                ):
                    flag = 4
                labels[ga, gb] |= flag
                labels[gb, ga] |= flag
        w.contact_flags_cache = key, labels
    return PreparedCollisionFlags(w.model, w.geom_revision, w.contact_flags_cache[1])


def getCollisionFlags(
    bodyA,
    obstacleBodies,
    collisionLinks,
    selfLinkRanks,
    planeBody,
    planeIgnoredLinks,
    *,
    physicsClientId,
    prepared=None,
):
    """Read fresh contacts; geometry lifecycle changes invalidate scoped plans.

    Bits 1/2/4 mean external obstacle/self/mounting plane. Unscoped callers
    retain per-query content checks, including mutations of classification.
    """
    w = _world(physicsClientId)
    w.forward()
    if (
        prepared is None
        or prepared.model is not w.model
        or prepared.revision != w.geom_revision
    ):
        prepared = prepareCollisionFlags(
            bodyA,
            obstacleBodies,
            collisionLinks,
            selfLinkRanks,
            planeBody,
            planeIgnoredLinks,
            physicsClientId=physicsClientId,
        )
    contacts = w.data.contact
    pairs = contacts.geom[contacts.dist <= 0.0]
    return int(
        np.bitwise_or.reduce(
            prepared.labels[pairs[:, 0], pairs[:, 1]], initial=np.uint8(0)
        )
    )


def getContactLinkPairs(bodyA, *, maxDistance=0.0, physicsClientId):
    """Robot-relative (other body, link A, link B, distance) contact records.

    Collision predicates never consume contact positions or normals. Filter
    before allocating records, including object/plane contacts unrelated to
    the robot. The original getContactPoints API remains available to callers
    that need full contact geometry.
    """
    w = _world(physicsClientId)
    w.forward()
    result = []
    for contact in w.data.contact:
        value = float(contact.dist)
        if value > maxDistance:
            continue
        ga, gb = map(int, contact.geom)
        ba, la = w.body_and_link(ga)
        bb, lb = w.body_and_link(gb)
        if ba != bodyA:
            if bb != bodyA:
                continue
            ba, bb, la, lb = bb, ba, lb, la
        result.append((bb, la, lb, value))
    return result


def getContactPoints(bodyA=None, bodyB=None, *, physicsClientId):
    w = _world(physicsClientId)
    w.forward()
    result = []
    for contact in w.data.contact:
        ga, gb = map(int, contact.geom)
        ba, la = w.body_and_link(ga)
        bb, lb = w.body_and_link(gb)
        normal = np.asarray(contact.frame[:3])
        point = np.asarray(contact.pos)
        fromto = np.r_[
            point - 0.5 * contact.dist * normal, point + 0.5 * contact.dist * normal
        ]
        if bodyA is not None and ba != bodyA:
            if bb != bodyA:
                continue
            ba, bb, la, lb = bb, ba, lb, la
            fromto = np.r_[fromto[3:], fromto[:3]]
        if bodyB is not None and bb != bodyB:
            continue
        result.append(_point_tuple(ba, bb, la, lb, float(contact.dist), fromto))
    return result
