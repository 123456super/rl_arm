"""Simulator constants, shape definitions and scratch-geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from rl_risk_sac.simulation.obstacle_primitives import (
    native_size,
    POLYHEDRON_KINDS,
    polyhedron_mesh_name,
    polyhedron_asset_xml,
)

GUI, DIRECT = 1, 2

(
    GEOM_SPHERE,
    GEOM_BOX,
    GEOM_CYLINDER,
    GEOM_MESH,
    GEOM_PLANE,
    GEOM_CAPSULE,
    GEOM_ELLIPSOID,
) = (2, 3, 4, 5, 6, 7, 8)

POSITION_CONTROL, VELOCITY_CONTROL = 2, 0

URDF_USE_SELF_COLLISION = 8

JOINT_REVOLUTE, JOINT_FIXED = 0, 4

COV_ENABLE_GUI = 1

KEY_IS_DOWN, KEY_WAS_TRIGGERED, KEY_WAS_RELEASED = 1, 2, 4

B3G_RETURN, B3G_LEFT_ARROW, B3G_RIGHT_ARROW, B3G_UP_ARROW, B3G_DOWN_ARROW = (
    257,
    263,
    262,
    265,
    264,
)

error = RuntimeError

ENGINE = "mujoco"

_types = {
    GEOM_ELLIPSOID: mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    GEOM_SPHERE: mujoco.mjtGeom.mjGEOM_SPHERE,
    GEOM_BOX: mujoco.mjtGeom.mjGEOM_BOX,
    GEOM_CYLINDER: mujoco.mjtGeom.mjGEOM_CYLINDER,
    GEOM_CAPSULE: mujoco.mjtGeom.mjGEOM_CAPSULE,
    GEOM_PLANE: mujoco.mjtGeom.mjGEOM_PLANE,
    GEOM_MESH: mujoco.mjtGeom.mjGEOM_MESH,
}


def _wxyz(q):
    return np.asarray(q, dtype=np.float64)[[3, 0, 1, 2]]


def _xyzw(q):
    return np.asarray(q, dtype=np.float64)[[1, 2, 3, 0]]


def _frame_quaternion(matrix):
    """Deterministic matrix-to-xyzw sign convention for policy observations.

    q and -q encode the same rotation but are different network inputs.
    Do not expose MuJoCo's accumulated joint-quaternion signs to frozen
    Actors. Use positive w when trace>0, otherwise a positive dominant axis,
    matching the previous link-frame observation convention.
    """
    matrix = np.asarray(matrix).reshape(3, 3)
    trace = float(np.trace(matrix))
    q = np.empty(4)
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        q[:] = [
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ]
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = 2.0 * np.sqrt(
            max(0.0, 1.0 + matrix[i, i] - matrix[j, j] - matrix[k, k])
        )
        q[i], q[j], q[k] = (
            0.25 * scale,
            (matrix[i, j] + matrix[j, i]) / scale,
            (matrix[i, k] + matrix[k, i]) / scale,
        )
        q[3] = (matrix[k, j] - matrix[j, k]) / scale
    return q / np.linalg.norm(q)


def getQuaternionFromEuler(euler):
    return tuple(Rotation.from_euler("xyz", euler).as_quat())


def getMatrixFromQuaternion(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, _wxyz(quaternion))
    return tuple(result)


def multiplyTransforms(positionA, orientationA, positionB, orientationB):
    first, second = Rotation.from_quat(orientationA), Rotation.from_quat(orientationB)
    return tuple(np.asarray(positionA) + first.apply(positionB)), tuple(
        (first * second).as_quat()
    )


def invertTransform(position, orientation):
    rotation = Rotation.from_quat(orientation).inv()
    return tuple(rotation.apply(-np.asarray(position))), tuple(rotation.as_quat())


@dataclass
class Shape:
    kind: int
    size: np.ndarray
    rgba: np.ndarray
    filename: str = ""
    mesh_scale: tuple = (1.0, 1.0, 1.0)
    local_position: tuple = (0.0, 0.0, 0.0)
    local_quaternion: tuple = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self):
        self.rbound = (
            float(self.size[0] + self.size[1])
            if self.kind == GEOM_CAPSULE
            else float(np.linalg.norm(self.size))
        )


@dataclass(frozen=True)
class PreparedEnvelopeObbs:
    """Owned immutable OBB values for one static physical action."""

    boxes: tuple
    keys: tuple

    def __len__(self):
        return len(self.boxes)


def _obstacle_query_key(box):
    return tuple((value.shape, value.tobytes()) for value in box[:3]) + tuple(box[3:])


def prepareEnvelopeObbs(obbs):
    boxes = tuple(
        tuple(np.array(value, dtype=np.float64, copy=True) for value in box[:3])
        + tuple(box[3:])
        for box in obbs
    )
    for box in boxes:
        for value in box[:3]:
            value.flags.writeable = False
    return PreparedEnvelopeObbs(boxes, tuple(_obstacle_query_key(box) for box in boxes))


@dataclass
class PreparedMovingEnvelopeObbs:
    """Static action data plus versioned snapshots of just the moving rows."""

    snapshot: PreparedEnvelopeObbs
    dynamic_indices: tuple

    def update(self, moving_boxes):
        boxes = keys = None
        for index, box in zip(self.dynamic_indices, moving_boxes, strict=True):
            prepared = prepareEnvelopeObbs([box])
            if prepared.keys[0] != self.snapshot.keys[index]:
                if boxes is None:
                    boxes, keys = list(self.snapshot.boxes), list(self.snapshot.keys)
                boxes[index], keys[index] = prepared.boxes[0], prepared.keys[0]
        if boxes is not None:
            self.snapshot = PreparedEnvelopeObbs(tuple(boxes), tuple(keys))
        return self.snapshot


def prepareMovingEnvelopeObbs(obbs, dynamic_indices):
    prepared = prepareEnvelopeObbs(obbs)
    indices = tuple(int(i) for i in dynamic_indices)
    if len(set(indices)) != len(indices) or any(
        i < 0 or i >= len(prepared) for i in indices
    ):
        raise ValueError("moving OBB indices must be distinct valid rows")
    return PreparedMovingEnvelopeObbs(prepared, indices)


def obstacleShape(kind, half_extents):
    """One native shape definition shared by physical and scratch geoms."""
    types = {
        "box": GEOM_BOX,
        "sphere": GEOM_SPHERE,
        "cylinder": GEOM_CYLINDER,
        "capsule": GEOM_CAPSULE,
        "ellipsoid": GEOM_ELLIPSOID,
        **dict.fromkeys(POLYHEDRON_KINDS, GEOM_MESH),
    }
    return Shape(
        types[kind],
        native_size(kind, half_extents),
        np.array([0.75, 0.75, 0.75, 1.0]),
        filename=(
            polyhedron_mesh_name(kind, half_extents) if kind in POLYHEDRON_KINDS else ""
        ),
    )


def _query_model(geoms):
    return mujoco.MjModel.from_xml_string(
        '<mujoco><option><flag nativeccd="enable"/></option><asset>'
        + polyhedron_asset_xml()
        + "</asset><worldbody>"
        + geoms
        + "</worldbody></mujoco>"
    )


def _add_polyhedron_assets(xml):
    asset = xml.find("asset")
    if asset is None:
        asset = ET.SubElement(xml, "asset")
    for mesh in ET.fromstring("<asset>" + polyhedron_asset_xml() + "</asset>"):
        asset.append(mesh)


def _query_pose(model, data, geom, position, quaternion):
    rotation = np.asarray(getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        # Mesh vertices are compiled in their principal-inertia frame. Apply
        # the compiler's translation/rotation exactly as physical geoms do.
        data.geom_xpos[geom] = np.asarray(position) + rotation @ model.geom_pos[geom]
        data.geom_xmat[geom] = (
            rotation
            @ np.asarray(getMatrixFromQuaternion(_xyzw(model.geom_quat[geom]))).reshape(
                3, 3
            )
        ).ravel()
    else:
        data.geom_xpos[geom] = position
        data.geom_xmat[geom] = rotation.ravel()


def _make_shape(
    shapeType,
    halfExtents=None,
    radius=None,
    height=None,
    length=None,
    rgbaColor=(0.75, 0.75, 0.75, 1.0),
    fileName="",
    meshScale=(1.0, 1.0, 1.0),
    collisionFramePosition=(0.0, 0.0, 0.0),
    collisionFrameOrientation=(0.0, 0.0, 0.0, 1.0),
    **kwargs,
):
    if shapeType == GEOM_BOX:
        size = np.asarray(halfExtents, dtype=float)
    elif shapeType == GEOM_PLANE:
        size = np.array([2.0, 2.0, 0.01])
    elif shapeType == GEOM_MESH:
        size = np.ones(3)
    else:
        size = np.array(
            [radius, 0.5 * (height if height is not None else length or 0.0), 0.0]
        )
    return Shape(
        shapeType,
        size,
        np.asarray(rgbaColor, dtype=np.float32),
        str(fileName),
        tuple(meshScale),
        tuple(collisionFramePosition),
        tuple(collisionFrameOrientation),
    )


def _set_geom(model, geom, shape):
    model.geom_type[geom] = _types[shape.kind]
    model.geom_size[geom] = shape.size
    model.geom_rbound[geom] = shape.rbound
    model.geom_dataid[geom] = -1
    model.geom_pos[geom] = 0.0
    model.geom_quat[geom] = [1.0, 0.0, 0.0, 0.0]
    if shape.kind == GEOM_MESH and shape.filename.startswith("polyhedron_"):
        mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, shape.filename)
        if mesh < 0:
            raise RuntimeError(
                f"missing compiled convex obstacle mesh {shape.filename}"
            )
        model.geom_dataid[geom] = mesh
        model.geom_pos[geom] = model.mesh_pos[mesh]
        model.geom_quat[geom] = model.mesh_quat[mesh]
