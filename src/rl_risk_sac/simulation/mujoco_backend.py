"""MuJoCo implementation of the project's small simulator interface.

The existing call names and xyzw quaternion convention are retained at this
boundary to avoid changing observations/checkpoints during engine migration.
No Bullet library is imported. Physics, FK/Jacobians, contacts, convex distance
queries and saved simulation states are all implemented by MuJoCo.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
import itertools
import os
import threading
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from rl_risk_sac.simulation.distance_pairs import DistancePairs
from rl_risk_sac.simulation.obstacle_primitives import (
    native_size, POLYHEDRON_KINDS, polyhedron_mesh_name, polyhedron_asset_xml,
)

GUI, DIRECT = 1, 2
GEOM_SPHERE, GEOM_BOX, GEOM_CYLINDER, GEOM_MESH, GEOM_PLANE, GEOM_CAPSULE, GEOM_ELLIPSOID = 2, 3, 4, 5, 6, 7, 8
POSITION_CONTROL, VELOCITY_CONTROL = 2, 0
URDF_USE_SELF_COLLISION = 8
JOINT_REVOLUTE, JOINT_FIXED = 0, 4
COV_ENABLE_GUI = 1
KEY_IS_DOWN, KEY_WAS_TRIGGERED, KEY_WAS_RELEASED = 1, 2, 4
B3G_RETURN, B3G_LEFT_ARROW, B3G_RIGHT_ARROW, B3G_UP_ARROW, B3G_DOWN_ARROW = 257, 263, 262, 265, 264
error = RuntimeError
ENGINE = 'mujoco'
_worlds: dict[int, 'World'] = {}
_ids = itertools.count()
_AUX_COUNT = 64
_types = {GEOM_ELLIPSOID: mujoco.mjtGeom.mjGEOM_ELLIPSOID, GEOM_SPHERE: mujoco.mjtGeom.mjGEOM_SPHERE, GEOM_BOX: mujoco.mjtGeom.mjGEOM_BOX,
          GEOM_CYLINDER: mujoco.mjtGeom.mjGEOM_CYLINDER, GEOM_CAPSULE: mujoco.mjtGeom.mjGEOM_CAPSULE,
          GEOM_PLANE: mujoco.mjtGeom.mjGEOM_PLANE, GEOM_MESH: mujoco.mjtGeom.mjGEOM_MESH}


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
    if trace > 0.:
        scale = 2. * np.sqrt(trace + 1.)
        q[:] = [(matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale, .25 * scale]
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = 2. * np.sqrt(max(0., 1. + matrix[i, i] - matrix[j, j] - matrix[k, k]))
        q[i], q[j], q[k] = .25 * scale, (matrix[i, j] + matrix[j, i]) / scale, (matrix[i, k] + matrix[k, i]) / scale
        q[3] = (matrix[k, j] - matrix[j, k]) / scale
    return q / np.linalg.norm(q)


def getQuaternionFromEuler(euler):
    return tuple(Rotation.from_euler('xyz', euler).as_quat())


def getMatrixFromQuaternion(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, _wxyz(quaternion))
    return tuple(result)


def multiplyTransforms(positionA, orientationA, positionB, orientationB):
    first, second = Rotation.from_quat(orientationA), Rotation.from_quat(orientationB)
    return tuple(np.asarray(positionA) + first.apply(positionB)), tuple((first * second).as_quat())


def invertTransform(position, orientation):
    rotation = Rotation.from_quat(orientation).inv()
    return tuple(rotation.apply(-np.asarray(position))), tuple(rotation.as_quat())


@dataclass
class Shape:
    kind: int
    size: np.ndarray
    rgba: np.ndarray
    filename: str = ''
    mesh_scale: tuple = (1., 1., 1.)
    local_position: tuple = (0., 0., 0.)
    local_quaternion: tuple = (0., 0., 0., 1.)

    def __post_init__(self):
        self.rbound = (float(self.size[0] + self.size[1]) if self.kind == GEOM_CAPSULE
                       else float(np.linalg.norm(self.size)))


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
    boxes = tuple(tuple(np.array(value, dtype=np.float64, copy=True)
                        for value in box[:3]) + tuple(box[3:]) for box in obbs)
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
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(prepared) for i in indices):
        raise ValueError('moving OBB indices must be distinct valid rows')
    return PreparedMovingEnvelopeObbs(prepared, indices)


def obstacleShape(kind, half_extents):
    """One native shape definition shared by physical and scratch geoms."""
    types = {'box': GEOM_BOX, 'sphere': GEOM_SPHERE,
             'cylinder': GEOM_CYLINDER, 'capsule': GEOM_CAPSULE, 'ellipsoid': GEOM_ELLIPSOID,
             **dict.fromkeys(POLYHEDRON_KINDS, GEOM_MESH)}
    return Shape(types[kind], native_size(kind, half_extents), np.array([.75, .75, .75, 1.]),
                 filename=polyhedron_mesh_name(kind, half_extents) if kind in POLYHEDRON_KINDS else '')


def createObstacleShape(kind, half_extents, *, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_shape
    w.next_shape += 1
    w.shapes[index] = obstacleShape(kind, half_extents)
    return index


def _query_model(geoms):
    return mujoco.MjModel.from_xml_string(
        '<mujoco><option><flag nativeccd="enable"/></option><asset>'
        + polyhedron_asset_xml() + '</asset><worldbody>' + geoms + '</worldbody></mujoco>')


def _add_polyhedron_assets(xml):
    asset = xml.find('asset')
    if asset is None:
        asset = ET.SubElement(xml, 'asset')
    for mesh in ET.fromstring('<asset>' + polyhedron_asset_xml() + '</asset>'):
        asset.append(mesh)


def _query_pose(model, data, geom, position, quaternion):
    rotation = np.asarray(getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        # Mesh vertices are compiled in their principal-inertia frame. Apply
        # the compiler's translation/rotation exactly as physical geoms do.
        data.geom_xpos[geom] = np.asarray(position) + rotation @ model.geom_pos[geom]
        data.geom_xmat[geom] = (rotation @ np.asarray(
            getMatrixFromQuaternion(_xyzw(model.geom_quat[geom]))).reshape(3, 3)).ravel()
    else:
        data.geom_xpos[geom] = position
        data.geom_xmat[geom] = rotation.ravel()


class World:
    def __init__(self, gui=False):
        self.gui = gui
        self.viewer = None
        self.viewer_threads = []
        self.renderer = None
        self.last_render = 0.
        self.key_events = {}
        self.camera = (1.6, 45., -30., np.array([0., .3, .3]))
        self.parameters = dict(velocity_gain=200., position_gain=2000.,
                               gravity_compensation=True, solver_iterations=50)
        self.timestep = 1. / 240.
        self.gravity = np.array([0., 0., -9.81])
        self.model = self.data = None
        self.constant_data = None
        self.robot_loaded = False
        self.robot_id = 0
        self.joint_defs = []
        self.link_bodies = {}
        self.body_links = {}
        self.movable = []
        self.joint_native = {}
        self.joint_addresses = {}
        self.actuator_ids = {}
        self.joint_array_indices = {}
        self.servo_configuration = None
        self.mesh_files = {}
        self.robot_geoms = []
        self.link_geoms = {}
        self.geom_owners = {}
        self.geom_revision = 0
        self.contact_flags_cache = None
        self.bodies = {}
        self.shapes = {}
        self.next_body = 1
        self.next_shape = 0
        self.snapshots = {}
        self.next_snapshot = 0
        self.dirty = True
        self.debug = {}
        self.next_debug = 0
        # Two isolated geoms support arbitrary convex proxy queries without
        # adding physical objects or compiling per obstacle/physics substep.
        self.query_model = _query_model(
            '<geom name="first" type="box" size=".1 .1 .1"/>'
            '<geom name="second" type="box" size=".1 .1 .1" pos="1 0 0"/>')
        self.query_data = mujoco.MjData(self.query_model)
        self.batch_query_model = self.batch_query_data = None
        self.minimum_query_model = self.minimum_query_data = None
        self.minimum_query_groups = {}
        self.minimum_query_used = 0
        self.envelope_site_ids = np.empty(0, dtype=np.int32)
        self.envelope_shapes = ()
        self.envelope_lengths = np.empty(0)
        self.envelope_radii = np.empty(0)
        self.envelope_cylinders = np.empty(0, dtype=bool)
        self.envelope_query_model = self.envelope_query_data = None
        self.envelope_query_obbs = []
        self.envelope_prediction_data = None
        self.envelope_query_prepared = None
        self.envelope_pair_plans = {}
        self.distance_plan_revision = -1
        self.link_distance_plans = {}
        self.mapped_distance_plans = {}

    def __getstate__(self):
        state = dict(vars(self))
        for name in ('envelope_query_prepared', 'envelope_pair_plans',
                     'link_distance_plans', 'mapped_distance_plans', 'distance_plan_revision'):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        # Old snapshots have no query plans. Rebuild process-local plans using
        # restored model IDs; never serialize native addresses or libraries.
        self.envelope_query_prepared = None
        self.envelope_pair_plans = {}
        self.distance_plan_revision = -1
        self.link_distance_plans = {}
        self.mapped_distance_plans = {}

    def forward(self):
        if self.model is not None and self.dirty:
            mujoco.mj_forward(self.model, self.data)
            self.dirty = False

    def empty_model(self):
        """Compile a primitive-only world for geometry diagnostics/tests."""
        xml = ET.Element('mujoco')
        option = ET.SubElement(xml, 'option', timestep=str(self.timestep),
                               gravity=' '.join(map(str, self.gravity)), integrator='implicitfast')
        ET.SubElement(option, 'flag', nativeccd='enable')
        ET.SubElement(xml, 'statistic', center='0 .3 .3', extent='1.5')
        self._add_runtime_slots(ET.SubElement(xml, 'worldbody'))
        _add_polyhedron_assets(xml)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.constant_data = mujoco.MjData(self.model)

    @staticmethod
    def _add_runtime_slots(worldbody):
        for index in range(_AUX_COUNT):
            body = ET.SubElement(worldbody, 'body', name=f'runtime_{index}', mocap='true', pos=f'{1000+index} 0 0')
            ET.SubElement(body, 'geom', name=f'runtime_geom_{index}', type='box',
                          size='.001 .001 .001', contype='0', conaffinity='0', rgba='0 0 0 0')

    def load(self, path, base_position, self_collision=True, query_envelopes=()):
        if self.robot_loaded:
            raise ValueError('one articulated robot per environment is supported')
        path = Path(path).resolve()
        tree = ET.parse(path).getroot()
        self.joint_defs = tree.findall('joint')
        for mesh in tree.findall('.//mesh'):
            filename = mesh.get('filename')
            if filename.startswith('package://'):
                raise ValueError('resolve package:// mesh paths before loading the robot')
            mesh.set('filename', str((path.parent / filename).resolve()))
        extension = tree.find('mujoco')
        if extension is None:
            extension = ET.SubElement(tree, 'mujoco')
        compiler = extension.find('compiler')
        if compiler is None:
            compiler = ET.SubElement(extension, 'compiler')
        compiler.attrib.update(fusestatic='false', discardvisual='true', balanceinertia='true')
        spec = mujoco.MjSpec.from_string(ET.tostring(tree, encoding='unicode'))
        spec.compile()
        xml = ET.fromstring(spec.to_xml())
        # Unused runtime slots are parked far away. Exclude them from camera
        # scale/near clipping rather than letting model.stat.extent grow to
        # kilometres and making the real robot disappear from the viewer.
        ET.SubElement(xml, 'statistic', center='0 .3 .3', extent='1.5')
        option = ET.SubElement(xml, 'option', timestep=str(self.timestep),
                               gravity=' '.join(map(str, self.gravity)), integrator='implicitfast',
                               iterations=str(self.parameters['solver_iterations']))
        ET.SubElement(option, 'flag', nativeccd='enable')
        worldbody = xml.find('worldbody')
        root_body = worldbody.find('body')
        ET.SubElement(worldbody, 'light', pos='0 -1 2', dir='0 .4 -1',
                      directional='true', diffuse='.7 .7 .7', castshadow='false')
        root_body.set('pos', ' '.join(map(str, base_position)))
        for body in worldbody.iter('body'):
            body.set('gravcomp', '1' if self.parameters['gravity_compensation'] else '0')
        # Sites have no mass, inertia or contact participation. Their native
        # frames carry the rigid safety proxies without adding proxy geoms to
        # the physical mesh/contact lists. Distances still use native convex
        # geoms, in a separate reusable query model.
        envelope_shapes, envelope_lengths = [], []
        native_bodies = {body.get('name'): body for body in worldbody.iter('body')}
        for item in query_envelopes:
            start, end = np.asarray(item.start), np.asarray(item.end)
            length = float(np.linalg.norm(end - start))
            quaternion = np.array([1., 0., 0., 0.])
            if length > 1.e-12:
                mujoco.mju_quatZ2Vec(quaternion, (end - start) / length)
            size = [item.radius] if item.shape == 'sphere' else [item.radius, .5 * length]
            ET.SubElement(native_bodies[item.link_name], 'site',
                          name='safety_envelope_' + item.name, type=item.shape,
                          pos=' '.join(map(str, .5 * (start + end))),
                          quat=' '.join(map(str, quaternion)), size=' '.join(map(str, size)),
                          group='5', rgba='0 0 0 0')
            shape_size = np.array([item.radius, 0., 0.])
            if item.shape != 'sphere':
                shape_size[1] = .5 * round(length, 10)
            envelope_shapes.append(Shape(
                {'sphere': GEOM_SPHERE, 'cylinder': GEOM_CYLINDER, 'capsule': GEOM_CAPSULE}[item.shape],
                shape_size, np.zeros(4)))
            envelope_lengths.append(length)
        # MuJoCo does not automatically filter a world-welded base against
        # its first moving child. URDF meshes overlap at that joint seam;
        # treating it as a real contact locks shoulder rotation. Explicitly
        # exclude adjacent collision links, including across fixed frames.
        collision_links = {link.get('name') for link in tree.findall('link') if link.find('collision') is not None}
        parents = {joint.find('child').get('link'): joint.find('parent').get('link') for joint in self.joint_defs}
        contact = ET.SubElement(xml, 'contact')
        if self_collision:
            exclusions = []
            for child in sorted(collision_links):
                ancestor = parents.get(child)
                while ancestor is not None and ancestor not in collision_links:
                    ancestor = parents.get(ancestor)
                if ancestor is not None:
                    exclusions.append((child, ancestor))
        else:
            exclusions = list(itertools.combinations(sorted(collision_links), 2))
        for first, second in exclusions:
            ET.SubElement(contact, 'exclude', body1=first, body2=second)
        # Keep the full original per-joint URDF limits. No +/-pi folding.
        actuator = ET.SubElement(xml, 'actuator')
        for joint in self.joint_defs:
            if joint.get('type') != 'fixed':
                self.movable.append(joint.get('name'))
                limit = joint.find('limit')
                force = float(limit.get('effort'))
                ET.SubElement(actuator, 'velocity', name='servo_' + joint.get('name'),
                              joint=joint.get('name'), kv=str(self.parameters['velocity_gain']),
                              forcelimited='true', forcerange=f'{-force} {force}')
        self._add_runtime_slots(worldbody)
        _add_polyhedron_assets(xml)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.constant_data = mujoco.MjData(self.model)
        self.robot_loaded = True
        root_native = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, root_body.get('name'))
        self.link_bodies = {-1: root_native}
        self.body_links[root_native] = -1
        for index, joint in enumerate(self.joint_defs):
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, joint.find('child').get('link'))
            self.link_bodies[index] = body
            self.body_links[body] = index
            if joint.get('type') != 'fixed':
                native = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint.get('name'))
                self.joint_native[index] = native
                self.joint_addresses[index] = (
                    int(self.model.jnt_qposadr[native]), int(self.model.jnt_dofadr[native]))
                self.actuator_ids[index] = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'servo_' + joint.get('name'))
                limit = joint.find('limit')
                self.model.jnt_range[native] = [float(limit.get('lower')), float(limit.get('upper'))]
        # URDF collision geoms import into group 3, hidden by the default
        # renderer. They are our sole robot meshes after discardvisual=true.
        self.model.geom_group[:] = 0
        self.robot_geoms = [g for g in range(self.model.ngeom)
                            if int(self.model.geom_bodyid[g]) in self.body_links]
        self.link_geoms = {link: [g for g in self.robot_geoms if int(self.model.geom_bodyid[g]) == body]
                           for link, body in self.link_bodies.items()}
        self.geom_owners = {
            geom: (self.robot_id, self.body_links[int(self.model.geom_bodyid[geom])])
            for geom in self.robot_geoms
        }
        self.geom_revision += 1
        self.envelope_site_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'safety_envelope_' + item.name)
            for item in query_envelopes], dtype=np.int32)
        self.envelope_shapes = tuple(envelope_shapes)
        self.envelope_query_prepared = None
        self.envelope_pair_plans.clear()
        self.envelope_lengths = np.asarray(envelope_lengths)
        self.envelope_radii = np.asarray([shape.size[0] for shape in envelope_shapes])
        self.envelope_cylinders = np.asarray(
            [shape.kind == GEOM_CYLINDER for shape in envelope_shapes], dtype=bool)
        for mesh in xml.findall('./asset/mesh'):
            if mesh.get('file') is None:
                continue
            self.mesh_files[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MESH, mesh.get('name'))] = mesh.get('file')
        self.dirty = True
        self.forward()

    def geom_ids(self, body, link=None):
        if body == 0:
            return self.robot_geoms if link is None else self.link_geoms[link]
        return [self.bodies[body]['geom']]

    def body_and_link(self, geom):
        try:
            return self.geom_owners[int(geom)]
        except KeyError as exc:
            raise RuntimeError('contact with an inactive runtime object') from exc

    def render(self, force=False):
        if not self.gui or self.model is None:
            return
        self.forward()
        if self.viewer is None:
            from mujoco import viewer as native_viewer
            previous_threads = set(threading.enumerate())
            self.viewer = native_viewer.launch_passive(
                self.model, self.data, key_callback=self._key_callback)
            self.viewer_threads = [t for t in threading.enumerate()
                                   if t not in previous_threads and '_launch_internal' in t.name]
            self._camera_update()
        if force or time.monotonic() - self.last_render > 1./30.:
            with self.viewer.lock():
                scene = self.viewer.user_scn
                scene.ngeom = 0
                for item in self.debug.values():
                    if scene.ngeom >= scene.maxgeom:
                        break
                    geom = scene.geoms[scene.ngeom]
                    if item[0] == 'line':
                        _, start, end, color, width, parent, link = item
                        start, end = self.debug_position(start, parent, link), self.debug_position(end, parent, link)
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE,
                            np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([*color, 1.], dtype=np.float32))
                        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(start), np.asarray(end))
                    else:
                        _, text, position, color, parent, link = item
                        position = self.debug_position(position, parent, link)
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LABEL,
                            np.zeros(3), np.asarray(position), np.eye(3).ravel(), np.array([*color, 1.], dtype=np.float32))
                        geom.label = text.encode('utf-8')[:99].decode('utf-8', errors='ignore')
                    scene.ngeom += 1
            self.viewer.sync()
            self.last_render = time.monotonic()

    def close_viewer(self):
        if self.viewer is not None:
            self.viewer.close()
            # launch_passive uses a daemon rendering thread. close() only
            # requests exit; await destruction before Python's GLFW atexit
            # handler or model replacement, otherwise shutdown can segfault.
            for thread in self.viewer_threads:
                thread.join(timeout=5.)
                if thread.is_alive():
                    raise RuntimeError('MuJoCo viewer did not finish shutting down')
            self.viewer = None
            self.viewer_threads = []

    def debug_position(self, point, parent, link):
        if parent < 0:
            return np.asarray(point)
        native = self.link_bodies[link] if parent == 0 else self.bodies[parent]['native']
        return self.data.xpos[native] + self.data.xmat[native].reshape(3, 3) @ np.asarray(point)

    def _key_callback(self, key):
        # MuJoCo/GLFW uses uppercase letter key codes; callers use ord('x').
        if 65 <= key <= 90:
            key += 32
        self.key_events[key] = KEY_IS_DOWN | KEY_WAS_TRIGGERED

    def _camera_update(self):
        if self.viewer is not None:
            distance, yaw, pitch, target = self.camera
            with self.viewer.lock():
                self.viewer.cam.distance = distance
                self.viewer.cam.azimuth = yaw
                self.viewer.cam.elevation = pitch
                self.viewer.cam.lookat[:] = target


def _world(physicsClientId):
    if physicsClientId not in _worlds:
        raise RuntimeError('MuJoCo world is closed')
    return _worlds[physicsClientId]


def connect(mode=DIRECT):
    if mode == GUI and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('MuJoCo human rendering requires a display; use headless evaluation otherwise')
    index = next(_ids)
    _worlds[index] = World(gui=mode == GUI)
    return index


def configureWorld(*, physicsClientId, **settings):
    world = _world(physicsClientId)
    if world.robot_loaded:
        raise RuntimeError('configure MuJoCo before robot loading')
    unknown = set(settings) - set(world.parameters)
    if unknown:
        raise ValueError(f'unknown MuJoCo parameters: {sorted(unknown)}')
    for key in ('velocity_gain', 'position_gain', 'solver_iterations'):
        if key in settings and (not np.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f'MuJoCo {key} must be positive and finite')
    if 'solver_iterations' in settings:
        if int(settings['solver_iterations']) != settings['solver_iterations']:
            raise ValueError('MuJoCo solver_iterations must be an integer')
        settings['solver_iterations'] = int(settings['solver_iterations'])
    if 'gravity_compensation' in settings and not isinstance(settings['gravity_compensation'], bool):
        raise ValueError('MuJoCo gravity_compensation must be a boolean')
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
        raise ValueError('physics timestep must be positive')
    world.timestep = float(value)
    if world.model is not None:
        world.model.opt.timestep = value


def setGravity(x, y, z, *, physicsClientId):
    world = _world(physicsClientId)
    world.gravity = np.array([x, y, z], dtype=float)
    if world.model is not None:
        world.model.opt.gravity[:] = world.gravity


def loadURDF(filename, basePosition=(0, 0, 0), useFixedBase=True, flags=0, *,
             physicsClientId, queryEnvelopes=()):
    if not useFixedBase:
        raise ValueError('the manipulator must have a fixed base')
    world = _world(physicsClientId)
    world.load(filename, basePosition, self_collision=bool(flags & URDF_USE_SELF_COLLISION),
               query_envelopes=queryEnvelopes)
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
    limit = joint.find('limit')
    lower = 0. if limit is None else float(limit.get('lower', '0'))
    upper = -1. if limit is None else float(limit.get('upper', '-1'))
    return (jointIndex, joint.get('name').encode(), JOINT_FIXED if native is None else JOINT_REVOLUTE,
            qadr, qadr, 0, 0., 0., lower, upper,
            0. if limit is None else float(limit.get('effort', '0')),
            0. if limit is None else float(limit.get('velocity', '0')),
            joint.find('child').get('link').encode(), (0., 0., 1.), (0., 0., 0.), (0., 0., 0., 1.), -1)


def getJointStates(bodyUniqueId, jointIndices, *, physicsClientId):
    w = _world(physicsClientId)
    return [(float(w.data.qpos[w.model.jnt_qposadr[w.joint_native[j]]]),
             float(w.data.qvel[w.model.jnt_dofadr[w.joint_native[j]]]), (0.,)*6, 0.) for j in jointIndices]


def getJointStateArrays(bodyUniqueId, jointIndices, *, dtype=np.float64, physicsClientId):
    """Owned state arrays, preserving caller order and requested rounding."""
    w = _world(physicsClientId)
    qpos, qvel, _ = _joint_array_indices(w, jointIndices)
    return w.data.qpos[qpos].astype(dtype, copy=False), w.data.qvel[qvel].astype(dtype, copy=False)


def _joint_array_indices(w, joints):
    key = tuple(joints)
    if key not in w.joint_array_indices:
        w.joint_array_indices[key] = tuple(np.asarray(values, dtype=np.int32) for values in (
            [w.joint_addresses[j][0] for j in key],
            [w.joint_addresses[j][1] for j in key],
            [w.actuator_ids[j] for j in key]))
    return w.joint_array_indices[key]


def getLinkVelocity(bodyUniqueId, linkIndex, *, physicsClientId):
    """The same world-frame twist as getLinkState, without unused pose work."""
    w = _world(physicsClientId)
    w.forward()
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(w.model, w.data, mujoco.mjtObj.mjOBJ_BODY,
                            w.link_bodies[linkIndex], velocity, 0)
    return velocity[3:].copy(), velocity[:3].copy()


def resetJointState(bodyUniqueId, jointIndex, targetValue, targetVelocity=0., *, physicsClientId):
    w = _world(physicsClientId)
    j = w.joint_native[jointIndex]
    w.data.qpos[w.model.jnt_qposadr[j]] = targetValue
    w.data.qvel[w.model.jnt_dofadr[j]] = targetVelocity
    w.dirty = True


def getLinkState(bodyUniqueId, linkIndex, computeLinkVelocity=False, computeForwardKinematics=False, *, physicsClientId):
    w = _world(physicsClientId)
    w.forward()
    body = w.link_bodies[linkIndex]
    velocity = np.zeros(6)
    if computeLinkVelocity:
        mujoco.mj_objectVelocity(w.model, w.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    inertial_q = np.empty(4)
    mujoco.mju_mat2Quat(inertial_q, w.data.ximat[body])
    return (tuple(w.data.xipos[body]), tuple(_xyzw(inertial_q)), tuple(w.model.body_ipos[body]),
            tuple(_xyzw(w.model.body_iquat[body])), tuple(w.data.xpos[body]), tuple(_frame_quaternion(w.data.xmat[body])),
            tuple(velocity[3:]), tuple(velocity[:3]))


def getLinkFrameMatrices(bodyUniqueId, linkIndices, *, physicsClientId):
    """Copy live link-frame positions/matrices without COM or quaternion work.

    Used for rigid safety envelopes, not quaternion-valued policy fields.
    Copies must outlive temporary IK queries and subsequent physics steps.
    """
    w = _world(physicsClientId)
    if bodyUniqueId != w.robot_id or not w.robot_loaded:
        raise ValueError('link frames require the loaded robot')
    w.forward()
    bodies = [w.link_bodies[link] for link in linkIndices]
    return (w.data.xpos[bodies].copy(),
            w.data.xmat[bodies].reshape(-1, 3, 3).copy())


def getLinkFramePosition(bodyUniqueId, linkIndex, *, physicsClientId):
    """Live link origin without allocating velocities or converting rotations."""
    w = _world(physicsClientId)
    if bodyUniqueId != w.robot_id or not w.robot_loaded:
        raise ValueError('link position requires the loaded robot')
    w.forward()
    return w.data.xpos[w.link_bodies[linkIndex]].copy()


def calculateJacobian(bodyUniqueId, linkIndex, localPosition, objPositions, objVelocities, objAccelerations, *, physicsClientId):
    w = _world(physicsClientId)
    w.forward()
    body = w.link_bodies[linkIndex]
    point = w.data.xpos[body] + w.data.xmat[body].reshape(3, 3) @ np.asarray(localPosition)
    jp, jr = np.zeros((3, w.model.nv)), np.zeros((3, w.model.nv))
    mujoco.mj_jac(w.model, w.data, jp, jr, point, body)
    return jp, jr


def calculateInverseKinematics(bodyUniqueId, endEffectorLinkIndex, targetPosition, targetOrientation=None,
        lowerLimits=None, upperLimits=None, jointRanges=None, restPoses=None, maxNumIterations=200,
        residualThreshold=1.e-6, *, physicsClientId):
    w = _world(physicsClientId)
    model, data = w.model, mujoco.MjData(w.model)
    data.qpos[:] = w.data.qpos
    q = np.asarray(restPoses if restPoses is not None else data.qpos, dtype=np.float64).copy()
    lower = np.asarray(lowerLimits if lowerLimits is not None else model.jnt_range[:, 0])
    upper = np.asarray(upperLimits if upperLimits is not None else model.jnt_range[:, 1])
    q = np.clip(q, lower, upper)
    body = w.link_bodies[endEffectorLinkIndex]
    position = np.asarray(targetPosition)
    target_rotation = None if targetOrientation is None else Rotation.from_quat(targetOrientation)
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
            error_vector, jac = np.r_[error_position, error_rotation], np.vstack((jp, jr))
        norm = float(np.linalg.norm(error_vector))
        if norm < best_error:
            best_error, best_q = norm, q.copy()
        if norm < residualThreshold:
            break
        damping = 1.e-4 if norm < .1 else .01
        delta = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(len(error_vector)), error_vector)
        delta *= min(1., .25 / max(np.max(np.abs(delta)), 1.e-12))
        q = np.clip(q + delta, lower, upper)
    return tuple(best_q)


def setJointMotorControlArray(bodyUniqueId, jointIndices, controlMode, targetPositions=None,
        targetVelocities=None, positionGains=None, forces=None, *, physicsClientId):
    w = _world(physicsClientId)
    joints = tuple(jointIndices)
    _, _, actuators = _joint_array_indices(w, joints)
    if controlMode == VELOCITY_CONTROL:
        gain = float(w.parameters['velocity_gain'])
        target = targetVelocities
    elif controlMode == POSITION_CONTROL:
        gain = float(w.parameters['position_gain'])
        target = targetPositions
    else:
        raise ValueError('only position and velocity servos are supported')
    force = None if forces is None else np.asarray(forces)
    force_key = None if force is None else (force.shape, force.dtype.str, force.tobytes())
    configuration = (joints, controlMode, gain, force_key)
    # Only the immediately preceding group is cached. A call for overlapping
    # joints therefore invalidates the fast path too, without per-joint state.
    # Reset/restore invalidate this token whenever they write model parameters.
    if w.servo_configuration != configuration:
        w.model.actuator_gainprm[actuators] = 0.
        w.model.actuator_biasprm[actuators] = 0.
        w.model.actuator_gainprm[actuators, 0] = gain
        if controlMode == VELOCITY_CONTROL:
            w.model.actuator_biasprm[actuators, 2] = -gain
        else:
            w.model.actuator_biasprm[actuators, 1] = -gain
            w.model.actuator_biasprm[actuators, 2] = -2. * np.sqrt(gain)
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
    if not abs(float(w.data.time) - (previous_time + w.timestep)) <= 1.e-10:
        raise FloatingPointError('MuJoCo restarted integration after a physics instability')
    if (not np.isfinite(w.data.qpos).all() or not np.isfinite(w.data.qvel).all()
            or not np.isfinite(w.data.qacc).all()):
        raise FloatingPointError('MuJoCo produced nonfinite joint state')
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
    gain = float(w.parameters['velocity_gain'])
    w.model.actuator_gainprm[:] = 0.
    w.model.actuator_gainprm[:, 0] = gain
    w.model.actuator_biasprm[:] = 0.
    w.model.actuator_biasprm[:, 2] = -gain
    w.servo_configuration = None
    w.dirty = True


def _make_shape(shapeType, halfExtents=None, radius=None, height=None, length=None,
        rgbaColor=(.75, .75, .75, 1.), fileName='', meshScale=(1., 1., 1.),
        collisionFramePosition=(0., 0., 0.), collisionFrameOrientation=(0., 0., 0., 1.), **kwargs):
    if shapeType == GEOM_BOX:
        size = np.asarray(halfExtents, dtype=float)
    elif shapeType == GEOM_PLANE:
        size = np.array([2., 2., .01])
    elif shapeType == GEOM_MESH:
        size = np.ones(3)
    else:
        size = np.array([radius, .5 * (height if height is not None else length or 0.), 0.])
    return Shape(shapeType, size, np.asarray(rgbaColor, dtype=np.float32), str(fileName), tuple(meshScale),
                 tuple(collisionFramePosition), tuple(collisionFrameOrientation))


def createCollisionShape(shapeType, *, physicsClientId, **kwargs):
    w = _world(physicsClientId)
    index = w.next_shape
    w.next_shape += 1
    w.shapes[index] = _make_shape(shapeType, **kwargs)
    return index


def createVisualShape(shapeType, *, physicsClientId, **kwargs):
    return createCollisionShape(shapeType, physicsClientId=physicsClientId, **kwargs)


def _set_geom(model, geom, shape):
    model.geom_type[geom] = _types[shape.kind]
    model.geom_size[geom] = shape.size
    model.geom_rbound[geom] = shape.rbound
    model.geom_dataid[geom] = -1
    model.geom_pos[geom] = 0.
    model.geom_quat[geom] = [1., 0., 0., 0.]
    if shape.kind == GEOM_MESH and shape.filename.startswith('polyhedron_'):
        mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, shape.filename)
        if mesh < 0:
            raise RuntimeError(f'missing compiled convex obstacle mesh {shape.filename}')
        model.geom_dataid[geom] = mesh
        model.geom_pos[geom] = model.mesh_pos[mesh]
        model.geom_quat[geom] = model.mesh_quat[mesh]


def createMultiBody(baseMass=0., baseCollisionShapeIndex=-1, baseVisualShapeIndex=-1,
        basePosition=(0., 0., 0.), baseOrientation=(0., 0., 0., 1.), *, physicsClientId):
    w = _world(physicsClientId)
    if baseMass != 0.:
        raise ValueError('runtime scene objects must be static/kinematic')
    if w.model is None:
        w.empty_model()
    used = {item['slot'] for item in w.bodies.values()}
    slot = next((i for i in range(_AUX_COUNT) if i not in used), None)
    if slot is None:
        raise RuntimeError('MuJoCo runtime-geometry capacity exhausted')
    shape_id = baseCollisionShapeIndex if baseCollisionShapeIndex >= 0 else baseVisualShapeIndex
    if shape_id < 0:
        # A transform-only anchor for wireframe labels, never a collider.
        shape_id = createVisualShape(GEOM_BOX, halfExtents=[.001]*3,
                                     rgbaColor=[0., 0., 0., 0.], physicsClientId=physicsClientId)
    shape = w.shapes[shape_id]
    native = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_BODY, f'runtime_{slot}')
    geom = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_GEOM, f'runtime_geom_{slot}')
    _set_geom(w.model, geom, shape)
    if shape.kind == GEOM_MESH and not shape.filename.startswith('polyhedron_'):
        matching = [i for i, f in w.mesh_files.items() if Path(f).resolve() == Path(shape.filename).resolve()]
        if not matching:
            raise ValueError('visual mesh must belong to the loaded robot model')
        w.model.geom_dataid[geom] = matching[0]
    w.model.geom_contype[geom] = int(baseCollisionShapeIndex >= 0)
    w.model.geom_conaffinity[geom] = int(baseCollisionShapeIndex >= 0)
    w.model.geom_rgba[geom] = shape.rgba
    index = w.next_body
    w.next_body += 1
    w.bodies[index] = dict(slot=slot, native=native, geom=geom, collision=baseCollisionShapeIndex,
                           visual=baseVisualShapeIndex, shape=shape_id, velocity=np.zeros(3))
    w.geom_owners[geom] = (index, -1)
    w.geom_revision += 1
    resetBasePositionAndOrientation(index, basePosition, baseOrientation, physicsClientId=physicsClientId)
    # Recompute bounding volumes when a preallocated geom changes type/size.
    # mj_setConst resets its MjData to qpos0 while computing constants.
    # NEVER pass the live simulation data or scene creation teleports the arm.
    mujoco.mj_setConst(w.model, w.constant_data)
    w.dirty = True
    return index


def removeBody(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    item = w.bodies.pop(bodyUniqueId)
    geom = item['geom']
    w.geom_owners.pop(geom, None)
    w.geom_revision += 1
    w.model.geom_contype[geom] = w.model.geom_conaffinity[geom] = 0
    w.model.geom_rgba[geom, 3] = 0.
    w.data.mocap_pos[w.model.body_mocapid[item['native']]] = [1000. + item['slot'], 0., 0.]
    w.dirty = True


def resetBasePositionAndOrientation(bodyUniqueId, posObj, ornObj, *, physicsClientId):
    w = _world(physicsClientId)
    native = w.bodies[bodyUniqueId]['native']
    mocap = w.model.body_mocapid[native]
    w.data.mocap_pos[mocap] = posObj
    w.data.mocap_quat[mocap] = _wxyz(ornObj)
    w.dirty = True


def resetBaseVelocity(bodyUniqueId, linearVelocity=(0., 0., 0.), angularVelocity=(0., 0., 0.), *, physicsClientId):
    w = _world(physicsClientId)
    w.bodies[bodyUniqueId]['velocity'] = np.asarray(linearVelocity).copy()


def getBasePositionAndOrientation(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    if bodyUniqueId == 0:
        w.forward()
        body = w.link_bodies[-1]
        return tuple(w.data.xpos[body]), tuple(_frame_quaternion(w.data.xmat[body]))
    item = w.bodies[bodyUniqueId]
    mocap = w.model.body_mocapid[item['native']]
    return tuple(w.data.mocap_pos[mocap]), tuple(_xyzw(w.data.mocap_quat[mocap]))


def _point_tuple(bodyA, bodyB, linkA, linkB, distance, fromto):
    vector = fromto[3:] - fromto[:3]
    normal = -vector / distance if abs(distance) > 1.e-12 else np.array([0., 0., 1.])
    normal /= max(np.linalg.norm(normal), 1.e-12)
    return (0, bodyA, bodyB, linkA, linkB, tuple(fromto[:3]), tuple(fromto[3:]), tuple(normal), distance, 0.)


def getClosestPoints(bodyA, bodyB, distance, linkIndexA=None, linkIndexB=None, *, physicsClientId,
        collisionShapeA=None, collisionShapeB=None, collisionShapePositionA=(0., 0., 0.),
        collisionShapePositionB=(0., 0., 0.), collisionShapeOrientationA=(0., 0., 0., 1.),
        collisionShapeOrientationB=(0., 0., 0., 1.)):
    w = _world(physicsClientId)
    result = []
    if collisionShapeA is not None:
        model, data = w.query_model, w.query_data
        for geom, sid, position, quaternion in ((0, collisionShapeA, collisionShapePositionA, collisionShapeOrientationA),
                                               (1, collisionShapeB, collisionShapePositionB, collisionShapeOrientationB)):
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
            value = float(mujoco.mj_geomDistance(w.model, w.data, ga, gb, distance, fromto))
            if value < distance:
                _, la = w.body_and_link(ga)
                _, lb = w.body_and_link(gb)
                result.append(_point_tuple(bodyA, bodyB, la, lb, value, fromto))
    return result


def convexShapeDistances(geometry, shape_ids, box_shape, box_position, box_quaternion, *, physicsClientId):
    """Distance-only native batch: do not allocate unused contacts/normals.

    Uses exactly the same native convex kernel as getClosestPoints, with an
    isolated scratch model. Prepare the shared OBB only once per batch.
    """
    w = _world(physicsClientId)
    model, data = w.query_model, w.query_data
    _set_geom(model, 1, w.shapes[box_shape])
    _query_pose(model, data, 1, box_position, box_quaternion)
    values = np.empty(len(shape_ids), dtype=np.float32)
    for index, (shape, (_, position, quaternion)) in enumerate(zip(shape_ids, geometry, strict=True)):
        _set_geom(model, 0, w.shapes[shape])
        _query_pose(model, data, 0, position, quaternion)
        values[index] = mujoco.mj_geomDistance(model, data, 0, 1, 100., None)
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
    for index, (shape, (_, position, quaternion)) in enumerate(zip(shape_ids, geometry, strict=True)):
        _set_geom(model, index, w.shapes[shape])
        _query_pose(model, data, index, position, quaternion)
    for row, (shape, position, quaternion) in enumerate(boxes):
        other = count + row
        _set_geom(model, other, w.shapes[shape])
        _query_pose(model, data, other, position, quaternion)
        for column in range(count):
            values[row, column] = mujoco.mj_geomDistance(model, data, column, other, 100., None)
    return values


def convexShapeClosestPointsMany(geometry, shape_ids, boxes, *, physicsClientId):
    """Prepare each envelope/obstacle once, then batch exact nearest points."""
    w = _world(physicsClientId)
    count, rows = len(shape_ids), len(boxes)
    if not count or not rows:
        return np.empty((rows, count)), np.empty((rows, count, 6))
    required = count + rows
    if (getattr(w, 'closest_query_model', None) is None
            or w.closest_query_model.ngeom < required):
        capacity = max(16, 1 << (required - 1).bit_length())
        w.closest_query_model = _query_model('<geom type="box" size=".1 .1 .1"/>' * capacity)
        w.closest_query_data = mujoco.MjData(w.closest_query_model)
        w.closest_pair_plans = {}
    model, data = w.closest_query_model, w.closest_query_data
    for i, (shape, (_, position, quaternion)) in enumerate(zip(shape_ids, geometry, strict=True)):
        _set_geom(model, i, w.shapes[shape])
        _query_pose(model, data, i, position, quaternion)
    for row, (shape, position, quaternion) in enumerate(boxes):
        _set_geom(model, count + row, w.shapes[shape])
        _query_pose(model, data, count + row, position, quaternion)
    key = (count, rows)
    if key not in w.closest_pair_plans:
        w.closest_pair_plans[key] = DistancePairs(
            np.tile(np.arange(count), rows), np.repeat(np.arange(count, count + rows), count),
            model.ngeom)
    distances, points = w.closest_pair_plans[key].evaluate_contacts(model, data, 100.)
    return distances.reshape(rows, count), points.reshape(rows, count, 6)


def convexShapeMinimumDistance(geometry, shape_ids, geometry_key, position,
                               half_extents, quaternion, *, physicsClientId, obstacle_kind="box"):
    """Float64 minimum for repeated fixed poses during scene construction.

    Cache only shape/pose preparation in an isolated, bounded scratch model.
    Each candidate still runs the same native convex-distance kernel; no
    contact points, normals, physical bodies or float32 distances are needed.
    """
    if not shape_ids:
        raise ValueError('minimum distance requires at least one envelope')
    w = _world(physicsClientId)
    count = len(shape_ids)
    capacity = max(256, count)
    if (getattr(w, 'minimum_query_model', None) is None
            or w.minimum_query_model.ngeom < count + 1):
        w.minimum_query_model = _query_model(
            '<geom type="box" size=".1 .1 .1"/>' * (capacity + 1))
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
                zip(shape_ids, geometry, strict=True)):
            geom = first + offset
            _set_geom(model, geom, w.shapes[shape])
            _query_pose(model, data, geom, center, orientation)
        w.minimum_query_groups[geometry_key] = first
        w.minimum_query_used += count
    box = model.ngeom - 1
    if obstacle_kind == "box":
        model.geom_type[box] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[box] = half_extents
        model.geom_rbound[box] = np.linalg.norm(np.asarray(half_extents, dtype=np.float64))
    else:
        _set_geom(model, box, obstacleShape(obstacle_kind, half_extents))
    _query_pose(model, data, box, position, quaternion)
    return min(float(mujoco.mj_geomDistance(model, data, first + i, box, 100., None))
               for i in range(count))


def nativeEnvelopeDistances(obbs, *, jointPositions=None, jointIndices=(),
                            minimumOnly=False, physicsClientId):
    """OBB distances and lowest Z for the fixed, link-attached safety sites.

    Sites are updated by native forward kinematics. Counterfactual positions
    use a persistent independent MjData and kinematics only, never modifying
    live integration data, actuator parameters or solver warm starts.
    """
    w = _world(physicsClientId)
    if not len(w.envelope_site_ids):
        raise RuntimeError('native safety-envelope sites were not configured')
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
    radial_z = np.where(w.envelope_cylinders,
                        radii * np.sqrt(np.maximum(0., 1. - axis_z * axis_z)), radii)
    lowest_z = positions[:, 2] - .5 * w.envelope_lengths * np.abs(axis_z) - radial_z
    if not obbs:
        return (np.full(count, np.inf, dtype=np.float32) if minimumOnly
                else np.empty((0, count), dtype=np.float32)), lowest_z
    required = count + len(obbs)
    if w.envelope_query_model is None or w.envelope_query_model.ngeom < required:
        capacity = max(16, 1 << (required - 1).bit_length())
        w.envelope_query_model = _query_model('<geom type="box" size=".1 .1 .1"/>' * capacity)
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
                box = tuple(np.asarray(value, dtype=np.float64) for value in box[:3]) + tuple(box[3:])
                key = _obstacle_query_key(box)
            if w.envelope_query_obbs[row] != key:
                kind = box[3] if len(box) == 4 else 'box'
                if kind == 'box':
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
            model.ngeom, dtype=np.float32,
        )
    plan = w.envelope_pair_plans[key]
    values = (plan.minimum_columns(model, data, 100., count) if minimumOnly
              else plan.evaluate(model, data, 100.).reshape(len(obbs), count))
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


def prepareMappedLinkDistances(bodyA, obstacleBodies, linkSlots, *,
                               planeBody=None, planeIgnoredLinks=(), planeEnabled=(), physicsClientId):
    """Prepare immutable per-action pairing; no pose or distance is cached."""
    w = _world(physicsClientId)
    _distance_plan_cache(w)
    mapping = tuple((link, tuple(slots)) for link, slots in linkSlots.items())
    key = (bodyA, tuple(obstacleBodies), mapping, planeBody,
           tuple(sorted(planeIgnoredLinks)), tuple(bool(v) for v in planeEnabled))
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
                        first.append(ga); second.append(gb)
                        for slot in slots:
                            if not is_plane or planeEnabled[slot]:
                                pair_slots.append(pair); output_slots.append(slot)
        w.mapped_distance_plans[key] = (
            DistancePairs(first, second, w.model.ngeom),
            np.asarray(pair_slots, dtype=np.intp), np.asarray(output_slots, dtype=np.intp))
    plan, pair_slots, output_slots = w.mapped_distance_plans[key]
    return PreparedMappedDistances(w.model, w.geom_revision, plan, pair_slots,
                                   output_slots, len(planeEnabled))


def getMappedLinkDistances(bodyA, obstacleBodies, linkSlots, distance, *,
                          planeBody=None, planeIgnoredLinks=(), planeEnabled=(), physicsClientId,
                          prepared=None):
    """Exact link-mesh distances; scoped plans avoid rebuilding mapping keys."""
    w = _world(physicsClientId)
    w.forward()
    if prepared is None or prepared.model is not w.model or prepared.revision != w.geom_revision:
        prepared = prepareMappedLinkDistances(
            bodyA, obstacleBodies, linkSlots, planeBody=planeBody,
            planeIgnoredLinks=planeIgnoredLinks, planeEnabled=planeEnabled,
            physicsClientId=physicsClientId)
    values = prepared.plan.evaluate(w.model, w.data, distance)
    distances = np.full(prepared.count, distance, dtype=np.float32)
    np.fmin.at(distances, prepared.output_slots, values[prepared.pair_slots])
    return distances


@dataclass(frozen=True)
class PreparedCollisionFlags:
    model: object
    revision: int
    labels: np.ndarray


def prepareCollisionFlags(bodyA, obstacleBodies, collisionLinks, selfLinkRanks,
                          planeBody, planeIgnoredLinks, *, physicsClientId):
    """Prepare geometry labels once for an immutable per-action contract."""
    w = _world(physicsClientId)
    key = (w.geom_revision, bodyA, tuple(sorted(obstacleBodies)),
           tuple(sorted(collisionLinks)), tuple(sorted(selfLinkRanks.items())),
           planeBody, tuple(sorted(planeIgnoredLinks)))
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
                    if (la in selfLinkRanks and lb in selfLinkRanks
                            and abs(selfLinkRanks[la] - selfLinkRanks[lb]) > 1):
                        flag = 2
                elif (bb == planeBody and la in collisionLinks
                      and la not in planeIgnoredLinks):
                    flag = 4
                labels[ga, gb] |= flag
                labels[gb, ga] |= flag
        w.contact_flags_cache = key, labels
    return PreparedCollisionFlags(w.model, w.geom_revision, w.contact_flags_cache[1])


def getCollisionFlags(bodyA, obstacleBodies, collisionLinks, selfLinkRanks,
                      planeBody, planeIgnoredLinks, *, physicsClientId, prepared=None):
    """Read fresh contacts; geometry lifecycle changes invalidate scoped plans.

    Bits 1/2/4 mean external obstacle/self/mounting plane. Unscoped callers
    retain per-query content checks, including mutations of classification.
    """
    w = _world(physicsClientId)
    w.forward()
    if prepared is None or prepared.model is not w.model or prepared.revision != w.geom_revision:
        prepared = prepareCollisionFlags(
            bodyA, obstacleBodies, collisionLinks, selfLinkRanks, planeBody,
            planeIgnoredLinks, physicsClientId=physicsClientId)
    contacts = w.data.contact
    pairs = contacts.geom[contacts.dist <= 0.]
    return int(np.bitwise_or.reduce(
        prepared.labels[pairs[:, 0], pairs[:, 1]], initial=np.uint8(0)))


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
        fromto = np.r_[point - .5 * contact.dist * normal, point + .5 * contact.dist * normal]
        if bodyA is not None and ba != bodyA:
            if bb != bodyA:
                continue
            ba, bb, la, lb = bb, ba, lb, la
            fromto = np.r_[fromto[3:], fromto[:3]]
        if bodyB is not None and bb != bodyB:
            continue
        result.append(_point_tuple(ba, bb, la, lb, float(contact.dist), fromto))
    return result


def saveState(*, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_snapshot
    w.next_snapshot += 1
    # Include derived solver state as well as integration arrays, so temporary
    # IK/Base queries cannot perturb the next physical transition even by a
    # different warm start or an extra forward solve.
    w.snapshots[index] = (copy(w.data), w.model.actuator_gainprm.copy(),
                          w.model.actuator_biasprm.copy(), w.model.actuator_forcerange.copy(), w.dirty)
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
        shape = w.shapes[w.bodies[bodyUniqueId]['shape']]
        return [(bodyUniqueId, -1, shape.kind, tuple(shape.size * 2.), shape.filename.encode(),
                 shape.local_position, shape.local_quaternion)]
    result = []
    for g in w.geom_ids(0, linkIndex):
        mesh = int(w.model.geom_dataid[g])
        result.append((0, linkIndex, GEOM_MESH, (1., 1., 1.), w.mesh_files[mesh].encode(),
                       tuple(w.model.geom_pos[g]), tuple(_xyzw(w.model.geom_quat[g]))))
    return result


def getVisualShapeData(bodyUniqueId, *, physicsClientId):
    w = _world(physicsClientId)
    if bodyUniqueId != 0:
        item = w.bodies[bodyUniqueId]
        shape = w.shapes[item['shape']]
        return [(bodyUniqueId, -1, shape.kind, tuple(shape.size), shape.filename.encode(),
                 (0., 0., 0.), (0., 0., 0., 1.), tuple(w.model.geom_rgba[item['geom']]))]
    return [(0, w.body_links[int(w.model.geom_bodyid[g])], GEOM_MESH, (1., 1., 1.),
             w.mesh_files[int(w.model.geom_dataid[g])].encode(), tuple(w.model.geom_pos[g]),
             tuple(_xyzw(w.model.geom_quat[g])), tuple(w.model.geom_rgba[g])) for g in w.geom_ids(0)]


def changeVisualShape(objectUniqueId, linkIndex, rgbaColor, *, physicsClientId):
    w = _world(physicsClientId)
    for geom in w.geom_ids(objectUniqueId, None if linkIndex == -1 else linkIndex):
        w.model.geom_rgba[geom] = rgbaColor


def addUserDebugLine(lineFromXYZ, lineToXYZ, lineColorRGB=(1., 0., 0.), lineWidth=1., lifeTime=0., replaceItemUniqueId=-1,
        parentObjectUniqueId=-1, parentLinkIndex=-1, *, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_debug if replaceItemUniqueId < 0 else replaceItemUniqueId
    w.next_debug = max(w.next_debug, index + 1)
    w.debug[index] = ('line', tuple(lineFromXYZ), tuple(lineToXYZ), tuple(lineColorRGB), lineWidth,
                       parentObjectUniqueId, parentLinkIndex)
    return index


def addUserDebugText(text, textPosition, textColorRGB=(1., 1., 1.), textSize=1., lifeTime=0., replaceItemUniqueId=-1,
        parentObjectUniqueId=-1, parentLinkIndex=-1, *, physicsClientId):
    w = _world(physicsClientId)
    index = w.next_debug if replaceItemUniqueId < 0 else replaceItemUniqueId
    w.next_debug = max(w.next_debug, index + 1)
    w.debug[index] = ('text', text, tuple(textPosition), tuple(textColorRGB), parentObjectUniqueId, parentLinkIndex)
    return index


def configureDebugVisualizer(flag, value, *, physicsClientId):
    _world(physicsClientId).render()


def resetDebugVisualizerCamera(cameraDistance, cameraYaw, cameraPitch, cameraTargetPosition, *, physicsClientId):
    w = _world(physicsClientId)
    w.camera = (cameraDistance, cameraYaw, cameraPitch, np.asarray(cameraTargetPosition))
    w._camera_update()


def getDebugVisualizerCamera(*, physicsClientId):
    w = _world(physicsClientId)
    w.render()
    if w.viewer is not None:
        c = w.viewer.cam
        distance, yaw, pitch, target = c.distance, c.azimuth, c.elevation, c.lookat.copy()
    else:
        distance, yaw, pitch, target = w.camera
    return (0, 0, (), (), (), (), (1., 0., 0.), (0., 0., 1.), yaw, pitch, distance, tuple(target))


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
