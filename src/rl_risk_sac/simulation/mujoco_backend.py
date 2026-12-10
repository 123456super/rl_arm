"""Public simulator interface for physics, control and runtime objects.

Shapes/transforms, world ownership and native queries are separate modules.
Re-exports preserve existing callers and historical serialized class paths.
All modules share the same world registry; there is no extra simulator state.
"""

from __future__ import annotations

from copy import copy
from pathlib import Path
import os
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from rl_risk_sac.simulation.distance_pairs import DistancePairs
from rl_risk_sac.simulation.mujoco_primitives import (
    _wxyz,
    _xyzw,
    _frame_quaternion,
    getQuaternionFromEuler,
    getMatrixFromQuaternion,
    multiplyTransforms,
    invertTransform,
    Shape,
    PreparedEnvelopeObbs,
    _obstacle_query_key,
    prepareEnvelopeObbs,
    PreparedMovingEnvelopeObbs,
    prepareMovingEnvelopeObbs,
    obstacleShape,
    _query_model,
    _add_polyhedron_assets,
    _query_pose,
    _make_shape,
    _set_geom,
    GUI,
    DIRECT,
    GEOM_SPHERE,
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_MESH,
    GEOM_PLANE,
    GEOM_CAPSULE,
    GEOM_ELLIPSOID,
    POSITION_CONTROL,
    VELOCITY_CONTROL,
    URDF_USE_SELF_COLLISION,
    JOINT_REVOLUTE,
    JOINT_FIXED,
    COV_ENABLE_GUI,
    KEY_IS_DOWN,
    KEY_WAS_TRIGGERED,
    KEY_WAS_RELEASED,
    B3G_RETURN,
    B3G_LEFT_ARROW,
    B3G_RIGHT_ARROW,
    B3G_UP_ARROW,
    B3G_DOWN_ARROW,
    error,
    ENGINE,
    _types,
)
from rl_risk_sac.simulation.mujoco_world import World, _world, _worlds, _ids, _AUX_COUNT
from rl_risk_sac.simulation.mujoco_queries import (
    _point_tuple,
    getClosestPoints,
    convexShapeDistances,
    convexShapeDistancesMany,
    convexShapeClosestPointsMany,
    convexShapeMinimumDistance,
    nativeEnvelopeDistances,
    _distance_plan_cache,
    PreparedMappedDistances,
    prepareMappedLinkDistances,
    getMappedLinkDistances,
    PreparedCollisionFlags,
    prepareCollisionFlags,
    getCollisionFlags,
    getContactLinkPairs,
    getContactPoints,
)


def createObstacleShape(kind, half_extents, *, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_shape
    w.next_shape += 1
    w.shapes[index] = obstacleShape(kind, half_extents)
    return index


def connect(mode=DIRECT):
    if mode == GUI and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "MuJoCo human rendering requires a display; use headless evaluation otherwise"
        )
    index = next(_ids)
    _worlds[index] = World(gui=mode == GUI)
    return index


def configureWorld(*, physicsClientId, **settings):
    world = _world(physicsClientId)
    if world.robot_loaded:
        raise RuntimeError("configure MuJoCo before robot loading")
    unknown = set(settings) - set(world.parameters)
    if unknown:
        raise ValueError(f"unknown MuJoCo parameters: {sorted(unknown)}")
    for key in ("velocity_gain", "position_gain", "solver_iterations"):
        if key in settings and (not np.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f"MuJoCo {key} must be positive and finite")
    if "solver_iterations" in settings:
        if int(settings["solver_iterations"]) != settings["solver_iterations"]:
            raise ValueError("MuJoCo solver_iterations must be an integer")
        settings["solver_iterations"] = int(settings["solver_iterations"])
    if "gravity_compensation" in settings and not isinstance(
        settings["gravity_compensation"], bool
    ):
        raise ValueError("MuJoCo gravity_compensation must be a boolean")
    world.parameters.update(settings)


def resetSimulation(*, physicsClientId):
    old = _world(physicsClientId)
    old.close_viewer()
    if old.renderer is not None:
        old.renderer.close()
    new = World(old.gui)
    new.parameters.update(old.parameters)
    new.timestep, new.gravity = old.timestep, old.gravity.copy()
    _worlds[physicsClientId] = new


def disconnect(physicsClientId):
    world = _worlds.pop(physicsClientId, None)
    if world is not None:
        world.close_viewer()
    if world is not None and world.renderer is not None:
        world.renderer.close()


def isConnected(physicsClientId):
    world = _worlds.get(physicsClientId)
    if world is None:
        return False
    world.render()
    return world.viewer is None or world.viewer.is_running()


def setTimeStep(value, *, physicsClientId):
    world = _world(physicsClientId)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("physics timestep must be positive")
    world.timestep = float(value)
    if world.model is not None:
        world.model.opt.timestep = value


def setGravity(x, y, z, *, physicsClientId):
    world = _world(physicsClientId)
    world.gravity = np.array([x, y, z], dtype=float)
    if world.model is not None:
        world.model.opt.gravity[:] = world.gravity


def loadURDF(
    filename,
    basePosition=(0, 0, 0),
    useFixedBase=True,
    flags=0,
    *,
    physicsClientId,
    queryEnvelopes=(),
):
    if not useFixedBase:
        raise ValueError("the manipulator must have a fixed base")
    world = _world(physicsClientId)
    world.load(
        filename,
        basePosition,
        self_collision=bool(flags & URDF_USE_SELF_COLLISION),
        query_envelopes=queryEnvelopes,
    )
    return 0


def getNumJoints(bodyUniqueId, *, physicsClientId):
    return len(_world(physicsClientId).joint_defs)


def getNumBodies(*, physicsClientId):
    w = _world(physicsClientId)
    return int(w.robot_loaded) + len(w.bodies)


def getJointInfo(bodyUniqueId, jointIndex, *, physicsClientId):
    w = _world(physicsClientId)
    joint = w.joint_defs[jointIndex]
    native = w.joint_native.get(jointIndex)
    qadr = -1 if native is None else int(w.model.jnt_qposadr[native])
    limit = joint.find("limit")
    lower = 0.0 if limit is None else float(limit.get("lower", "0"))
    upper = -1.0 if limit is None else float(limit.get("upper", "-1"))
    return (
        jointIndex,
        joint.get("name").encode(),
        JOINT_FIXED if native is None else JOINT_REVOLUTE,
        qadr,
        qadr,
        0,
        0.0,
        0.0,
        lower,
        upper,
        0.0 if limit is None else float(limit.get("effort", "0")),
        0.0 if limit is None else float(limit.get("velocity", "0")),
        joint.find("child").get("link").encode(),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        -1,
    )


def getJointStates(bodyUniqueId, jointIndices, *, physicsClientId):
    w = _world(physicsClientId)
    return [
        (
            float(w.data.qpos[w.model.jnt_qposadr[w.joint_native[j]]]),
            float(w.data.qvel[w.model.jnt_dofadr[w.joint_native[j]]]),
            (0.0,) * 6,
            0.0,
        )
        for j in jointIndices
    ]


def getJointStateArrays(
    bodyUniqueId, jointIndices, *, dtype=np.float64, physicsClientId
):
    """Owned state arrays, preserving caller order and requested rounding."""
    w = _world(physicsClientId)
    qpos, qvel, _ = _joint_array_indices(w, jointIndices)
    return w.data.qpos[qpos].astype(dtype, copy=False), w.data.qvel[qvel].astype(
        dtype, copy=False
    )


def _joint_array_indices(w, joints):
    key = tuple(joints)
    if key not in w.joint_array_indices:
        w.joint_array_indices[key] = tuple(
            np.asarray(values, dtype=np.int32)
            for values in (
                [w.joint_addresses[j][0] for j in key],
                [w.joint_addresses[j][1] for j in key],
                [w.actuator_ids[j] for j in key],
            )
        )
    return w.joint_array_indices[key]


def getLinkVelocity(bodyUniqueId, linkIndex, *, physicsClientId):
    """The same world-frame twist as getLinkState, without unused pose work."""
    w = _world(physicsClientId)
    w.forward()
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(
        w.model, w.data, mujoco.mjtObj.mjOBJ_BODY, w.link_bodies[linkIndex], velocity, 0
    )
    return velocity[3:].copy(), velocity[:3].copy()


def resetJointState(
    bodyUniqueId, jointIndex, targetValue, targetVelocity=0.0, *, physicsClientId
):
    w = _world(physicsClientId)
    j = w.joint_native[jointIndex]
    w.data.qpos[w.model.jnt_qposadr[j]] = targetValue
    w.data.qvel[w.model.jnt_dofadr[j]] = targetVelocity
    w.dirty = True


def getLinkState(
    bodyUniqueId,
    linkIndex,
    computeLinkVelocity=False,
    computeForwardKinematics=False,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    w.forward()
    body = w.link_bodies[linkIndex]
    velocity = np.zeros(6)
    if computeLinkVelocity:
        mujoco.mj_objectVelocity(
            w.model, w.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0
        )
    inertial_q = np.empty(4)
    mujoco.mju_mat2Quat(inertial_q, w.data.ximat[body])
    return (
        tuple(w.data.xipos[body]),
        tuple(_xyzw(inertial_q)),
        tuple(w.model.body_ipos[body]),
        tuple(_xyzw(w.model.body_iquat[body])),
        tuple(w.data.xpos[body]),
        tuple(_frame_quaternion(w.data.xmat[body])),
        tuple(velocity[3:]),
        tuple(velocity[:3]),
    )


def getLinkFrameMatrices(bodyUniqueId, linkIndices, *, physicsClientId):
    """Copy live link-frame positions/matrices without COM or quaternion work.

    Used for rigid safety envelopes, not quaternion-valued policy fields.
    Copies must outlive temporary IK queries and subsequent physics steps.
    """
    w = _world(physicsClientId)
    if bodyUniqueId != w.robot_id or not w.robot_loaded:
        raise ValueError("link frames require the loaded robot")
    w.forward()
    bodies = [w.link_bodies[link] for link in linkIndices]
    return (w.data.xpos[bodies].copy(), w.data.xmat[bodies].reshape(-1, 3, 3).copy())


def getLinkFramePosition(bodyUniqueId, linkIndex, *, physicsClientId):
    """Live link origin without allocating velocities or converting rotations."""
    w = _world(physicsClientId)
    if bodyUniqueId != w.robot_id or not w.robot_loaded:
        raise ValueError("link position requires the loaded robot")
    w.forward()
    return w.data.xpos[w.link_bodies[linkIndex]].copy()


def calculateJacobian(
    bodyUniqueId,
    linkIndex,
    localPosition,
    objPositions,
    objVelocities,
    objAccelerations,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    w.forward()
    body = w.link_bodies[linkIndex]
    point = w.data.xpos[body] + w.data.xmat[body].reshape(3, 3) @ np.asarray(
        localPosition
    )
    jp, jr = np.zeros((3, w.model.nv)), np.zeros((3, w.model.nv))
    mujoco.mj_jac(w.model, w.data, jp, jr, point, body)
    return jp, jr


def calculateInverseKinematics(
    bodyUniqueId,
    endEffectorLinkIndex,
    targetPosition,
    targetOrientation=None,
    lowerLimits=None,
    upperLimits=None,
    jointRanges=None,
    restPoses=None,
    maxNumIterations=200,
    residualThreshold=1.0e-6,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    model, data = w.model, mujoco.MjData(w.model)
    data.qpos[:] = w.data.qpos
    q = np.asarray(
        restPoses if restPoses is not None else data.qpos, dtype=np.float64
    ).copy()
    lower = np.asarray(
        lowerLimits if lowerLimits is not None else model.jnt_range[:, 0]
    )
    upper = np.asarray(
        upperLimits if upperLimits is not None else model.jnt_range[:, 1]
    )
    q = np.clip(q, lower, upper)
    body = w.link_bodies[endEffectorLinkIndex]
    position = np.asarray(targetPosition)
    target_rotation = (
        None if targetOrientation is None else Rotation.from_quat(targetOrientation)
    )
    best_q, best_error = q.copy(), np.inf
    for _ in range(maxNumIterations):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        error_position = position - data.xpos[body]
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jp, jr, body)
        if target_rotation is None:
            error_vector, jac = error_position, jp
        else:
            orientation = Rotation.from_quat(_xyzw(data.xquat[body]))
            error_rotation = (target_rotation * orientation.inv()).as_rotvec()
            error_vector, jac = np.r_[error_position, error_rotation], np.vstack(
                (jp, jr)
            )
        norm = float(np.linalg.norm(error_vector))
        if norm < best_error:
            best_error, best_q = norm, q.copy()
        if norm < residualThreshold:
            break
        damping = 1.0e-4 if norm < 0.1 else 0.01
        delta = jac.T @ np.linalg.solve(
            jac @ jac.T + damping * np.eye(len(error_vector)), error_vector
        )
        delta *= min(1.0, 0.25 / max(np.max(np.abs(delta)), 1.0e-12))
        q = np.clip(q + delta, lower, upper)
    return tuple(best_q)


def setJointMotorControlArray(
    bodyUniqueId,
    jointIndices,
    controlMode,
    targetPositions=None,
    targetVelocities=None,
    positionGains=None,
    forces=None,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    joints = tuple(jointIndices)
    _, _, actuators = _joint_array_indices(w, joints)
    if controlMode == VELOCITY_CONTROL:
        gain = float(w.parameters["velocity_gain"])
        target = targetVelocities
    elif controlMode == POSITION_CONTROL:
        gain = float(w.parameters["position_gain"])
        target = targetPositions
    else:
        raise ValueError("only position and velocity servos are supported")
    force = None if forces is None else np.asarray(forces)
    force_key = (
        None if force is None else (force.shape, force.dtype.str, force.tobytes())
    )
    configuration = (joints, controlMode, gain, force_key)
    # Only the immediately preceding group is cached. A call for overlapping
    # joints therefore invalidates the fast path too, without per-joint state.
    # Reset/restore invalidate this token whenever they write model parameters.
    if w.servo_configuration != configuration:
        w.model.actuator_gainprm[actuators] = 0.0
        w.model.actuator_biasprm[actuators] = 0.0
        w.model.actuator_gainprm[actuators, 0] = gain
        if controlMode == VELOCITY_CONTROL:
            w.model.actuator_biasprm[actuators, 2] = -gain
        else:
            w.model.actuator_biasprm[actuators, 1] = -gain
            w.model.actuator_biasprm[actuators, 2] = -2.0 * np.sqrt(gain)
        if force is not None:
            w.model.actuator_forcerange[actuators] = np.column_stack((-force, force))
        # Commit only after every write succeeded.
        w.servo_configuration = configuration
    w.data.ctrl[actuators] = target


def stepSimulation(*, physicsClientId):
    w = _world(physicsClientId)
    previous_time = float(w.data.time)
    mujoco.mj_step(w.model, w.data)
    # Scalar absolute comparison, equivalent to isclose(rtol=0, atol=1e-10)
    # for finite time. The negated comparison rejects NaN as well as resets.
    if not abs(float(w.data.time) - (previous_time + w.timestep)) <= 1.0e-10:
        raise FloatingPointError(
            "MuJoCo restarted integration after a physics instability"
        )
    if (
        not np.isfinite(w.data.qpos).all()
        or not np.isfinite(w.data.qvel).all()
        or not np.isfinite(w.data.qacc).all()
    ):
        raise FloatingPointError("MuJoCo produced nonfinite joint state")
    w.dirty = True
    w.render()


def performCollisionDetection(*, physicsClientId):
    w = _world(physicsClientId)
    w.dirty = True
    w.forward()


def resetDynamics(*, physicsClientId):
    """Start an episode without stale solver warm starts or servo commands.

    Runtime geometry/mocap poses belong to the scene, not integration state.
    Keep those until the environment deliberately replaces/moves the objects.
    """
    w = _world(physicsClientId)
    positions, quaternions = w.data.mocap_pos.copy(), w.data.mocap_quat.copy()
    mujoco.mj_resetData(w.model, w.data)
    w.data.mocap_pos[:], w.data.mocap_quat[:] = positions, quaternions
    gain = float(w.parameters["velocity_gain"])
    w.model.actuator_gainprm[:] = 0.0
    w.model.actuator_gainprm[:, 0] = gain
    w.model.actuator_biasprm[:] = 0.0
    w.model.actuator_biasprm[:, 2] = -gain
    w.servo_configuration = None
    w.dirty = True


def createCollisionShape(shapeType, *, physicsClientId, **kwargs):
    w = _world(physicsClientId)
    index = w.next_shape
    w.next_shape += 1
    w.shapes[index] = _make_shape(shapeType, **kwargs)
    return index


def createVisualShape(shapeType, *, physicsClientId, **kwargs):
    return createCollisionShape(shapeType, physicsClientId=physicsClientId, **kwargs)


def createMultiBody(
    baseMass=0.0,
    baseCollisionShapeIndex=-1,
    baseVisualShapeIndex=-1,
    basePosition=(0.0, 0.0, 0.0),
    baseOrientation=(0.0, 0.0, 0.0, 1.0),
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    if baseMass != 0.0:
        raise ValueError("runtime scene objects must be static/kinematic")
    if w.model is None:
        w.empty_model()
    used = {item["slot"] for item in w.bodies.values()}
    slot = next((i for i in range(_AUX_COUNT) if i not in used), None)
    if slot is None:
        raise RuntimeError("MuJoCo runtime-geometry capacity exhausted")
    shape_id = (
        baseCollisionShapeIndex
        if baseCollisionShapeIndex >= 0
        else baseVisualShapeIndex
    )
    if shape_id < 0:
        # A transform-only anchor for wireframe labels, never a collider.
        shape_id = createVisualShape(
            GEOM_BOX,
            halfExtents=[0.001] * 3,
            rgbaColor=[0.0, 0.0, 0.0, 0.0],
            physicsClientId=physicsClientId,
        )
    shape = w.shapes[shape_id]
    native = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, f"runtime_{slot}")
    geom = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_GEOM, f"runtime_geom_{slot}")
    _set_geom(w.model, geom, shape)
    if shape.kind == GEOM_MESH and not shape.filename.startswith("polyhedron_"):
        matching = [
            i
            for i, f in w.mesh_files.items()
            if Path(f).resolve() == Path(shape.filename).resolve()
        ]
        if not matching:
            raise ValueError("visual mesh must belong to the loaded robot model")
        w.model.geom_dataid[geom] = matching[0]
    w.model.geom_contype[geom] = int(baseCollisionShapeIndex >= 0)
    w.model.geom_conaffinity[geom] = int(baseCollisionShapeIndex >= 0)
    w.model.geom_rgba[geom] = shape.rgba
    index = w.next_body
    w.next_body += 1
    w.bodies[index] = dict(
        slot=slot,
        native=native,
        geom=geom,
        collision=baseCollisionShapeIndex,
        visual=baseVisualShapeIndex,
        shape=shape_id,
        velocity=np.zeros(3),
    )
    w.geom_owners[geom] = (index, -1)
    w.geom_revision += 1
    resetBasePositionAndOrientation(
        index, basePosition, baseOrientation, physicsClientId=physicsClientId
    )
    # Recompute bounding volumes when a preallocated geom changes type/size.
    # mj_setConst resets its MjData to qpos0 while computing constants.
    # NEVER pass the live simulation data or scene creation teleports the arm.
    mujoco.mj_setConst(w.model, w.constant_data)
    w.dirty = True
    return index


def removeBody(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    item = w.bodies.pop(bodyUniqueId)
    geom = item["geom"]
    w.geom_owners.pop(geom, None)
    w.geom_revision += 1
    w.model.geom_contype[geom] = w.model.geom_conaffinity[geom] = 0
    w.model.geom_rgba[geom, 3] = 0.0
    w.data.mocap_pos[w.model.body_mocapid[item["native"]]] = [
        1000.0 + item["slot"],
        0.0,
        0.0,
    ]
    w.dirty = True


def resetBasePositionAndOrientation(bodyUniqueId, posObj, ornObj, *, physicsClientId):
    w = _world(physicsClientId)
    native = w.bodies[bodyUniqueId]["native"]
    mocap = w.model.body_mocapid[native]
    w.data.mocap_pos[mocap] = posObj
    w.data.mocap_quat[mocap] = _wxyz(ornObj)
    w.dirty = True


def resetBaseVelocity(
    bodyUniqueId,
    linearVelocity=(0.0, 0.0, 0.0),
    angularVelocity=(0.0, 0.0, 0.0),
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    w.bodies[bodyUniqueId]["velocity"] = np.asarray(linearVelocity).copy()


def getBasePositionAndOrientation(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    if bodyUniqueId == 0:
        w.forward()
        body = w.link_bodies[-1]
        return tuple(w.data.xpos[body]), tuple(_frame_quaternion(w.data.xmat[body]))
    item = w.bodies[bodyUniqueId]
    mocap = w.model.body_mocapid[item["native"]]
    return tuple(w.data.mocap_pos[mocap]), tuple(_xyzw(w.data.mocap_quat[mocap]))


def saveState(*, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_snapshot
    w.next_snapshot += 1
    # Include derived solver state as well as integration arrays, so temporary
    # IK/Base queries cannot perturb the next physical transition even by a
    # different warm start or an extra forward solve.
    w.snapshots[index] = (
        copy(w.data),
        w.model.actuator_gainprm.copy(),
        w.model.actuator_biasprm.copy(),
        w.model.actuator_forcerange.copy(),
        w.dirty,
    )
    return index


def restoreState(stateId, *, physicsClientId):
    w = _world(physicsClientId)
    state, gain, bias, force, dirty = w.snapshots[stateId]
    mujoco.mj_copyData(w.data, w.model, state)
    w.model.actuator_gainprm[:] = gain
    w.model.actuator_biasprm[:] = bias
    w.model.actuator_forcerange[:] = force
    w.servo_configuration = None
    w.dirty = dirty


def removeState(stateUniqueId, *, physicsClientId):
    _world(physicsClientId).snapshots.pop(stateUniqueId, None)


def getCollisionShapeData(bodyUniqueId, linkIndex=-1, *, physicsClientId):
    w = _world(physicsClientId)
    if bodyUniqueId != 0:
        shape = w.shapes[w.bodies[bodyUniqueId]["shape"]]
        return [
            (
                bodyUniqueId,
                -1,
                shape.kind,
                tuple(shape.size * 2.0),
                shape.filename.encode(),
                shape.local_position,
                shape.local_quaternion,
            )
        ]
    result = []
    for g in w.geom_ids(0, linkIndex):
        mesh = int(w.model.geom_dataid[g])
        result.append(
            (
                0,
                linkIndex,
                GEOM_MESH,
                (1.0, 1.0, 1.0),
                w.mesh_files[mesh].encode(),
                tuple(w.model.geom_pos[g]),
                tuple(_xyzw(w.model.geom_quat[g])),
            )
        )
    return result


def getVisualShapeData(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    if bodyUniqueId != 0:
        item = w.bodies[bodyUniqueId]
        shape = w.shapes[item["shape"]]
        return [
            (
                bodyUniqueId,
                -1,
                shape.kind,
                tuple(shape.size),
                shape.filename.encode(),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
                tuple(w.model.geom_rgba[item["geom"]]),
            )
        ]
    return [
        (
            0,
            w.body_links[int(w.model.geom_bodyid[g])],
            GEOM_MESH,
            (1.0, 1.0, 1.0),
            w.mesh_files[int(w.model.geom_dataid[g])].encode(),
            tuple(w.model.geom_pos[g]),
            tuple(_xyzw(w.model.geom_quat[g])),
            tuple(w.model.geom_rgba[g]),
        )
        for g in w.geom_ids(0)
    ]


def changeVisualShape(objectUniqueId, linkIndex, rgbaColor, *, physicsClientId):
    w = _world(physicsClientId)
    for geom in w.geom_ids(objectUniqueId, None if linkIndex == -1 else linkIndex):
        w.model.geom_rgba[geom] = rgbaColor


def addUserDebugLine(
    lineFromXYZ,
    lineToXYZ,
    lineColorRGB=(1.0, 0.0, 0.0),
    lineWidth=1.0,
    lifeTime=0.0,
    replaceItemUniqueId=-1,
    parentObjectUniqueId=-1,
    parentLinkIndex=-1,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    index = w.next_debug if replaceItemUniqueId < 0 else replaceItemUniqueId
    w.next_debug = max(w.next_debug, index + 1)
    w.debug[index] = (
        "line",
        tuple(lineFromXYZ),
        tuple(lineToXYZ),
        tuple(lineColorRGB),
        lineWidth,
        parentObjectUniqueId,
        parentLinkIndex,
    )
    return index


def addUserDebugText(
    text,
    textPosition,
    textColorRGB=(1.0, 1.0, 1.0),
    textSize=1.0,
    lifeTime=0.0,
    replaceItemUniqueId=-1,
    parentObjectUniqueId=-1,
    parentLinkIndex=-1,
    *,
    physicsClientId,
):
    w = _world(physicsClientId)
    index = w.next_debug if replaceItemUniqueId < 0 else replaceItemUniqueId
    w.next_debug = max(w.next_debug, index + 1)
    w.debug[index] = (
        "text",
        text,
        tuple(textPosition),
        tuple(textColorRGB),
        parentObjectUniqueId,
        parentLinkIndex,
    )
    return index


def configureDebugVisualizer(flag, value, *, physicsClientId):
    _world(physicsClientId).render()


def resetDebugVisualizerCamera(
    cameraDistance, cameraYaw, cameraPitch, cameraTargetPosition, *, physicsClientId
):
    w = _world(physicsClientId)
    w.camera = (
        cameraDistance,
        cameraYaw,
        cameraPitch,
        np.asarray(cameraTargetPosition),
    )
    w._camera_update()


def getDebugVisualizerCamera(*, physicsClientId):
    w = _world(physicsClientId)
    w.render()
    if w.viewer is not None:
        c = w.viewer.cam
        distance, yaw, pitch, target = (
            c.distance,
            c.azimuth,
            c.elevation,
            c.lookat.copy(),
        )
    else:
        distance, yaw, pitch, target = w.camera
    return (
        0,
        0,
        (),
        (),
        (),
        (),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        yaw,
        pitch,
        distance,
        tuple(target),
    )


def getKeyboardEvents(*, physicsClientId):
    w = _world(physicsClientId)
    w.render()
    events, w.key_events = w.key_events, {}
    return events


def getMouseEvents(*, physicsClientId):
    # The native MuJoCo viewer owns mouse orbit/pan/zoom independently of the
    # policy loop, including while replay is paused or has finished.
    _world(physicsClientId).render()
    return []


def renderFrame(*, physicsClientId):
    """Return an RGB frame using MuJoCo's offscreen renderer (EGL/GLFW)."""
    w = _world(physicsClientId)
    w.forward()
    if w.renderer is None:
        w.renderer = mujoco.Renderer(w.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation, target = w.camera
    camera.lookat[:] = target
    w.renderer.update_scene(w.data, camera=camera)
    return w.renderer.render().copy()
