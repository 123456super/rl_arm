"""MuJoCo world ownership, robot compilation and viewer lifecycle."""

from __future__ import annotations

from pathlib import Path
import itertools
import threading
import time
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from rl_risk_sac.simulation.mujoco_primitives import (
    Shape,
    _query_model,
    _add_polyhedron_assets,
    GEOM_SPHERE,
    GEOM_CYLINDER,
    GEOM_CAPSULE,
    KEY_IS_DOWN,
    KEY_WAS_TRIGGERED,
)

_worlds: dict[int, "World"] = {}

_ids = itertools.count()

_AUX_COUNT = 64


class World:
    def __init__(self, gui=False):
        self.gui = gui
        self.viewer = None
        self.viewer_threads = []
        self.renderer = None
        self.last_render = 0.0
        self.key_events = {}
        self.camera = (1.6, 45.0, -30.0, np.array([0.0, 0.3, 0.3]))
        self.parameters = dict(
            velocity_gain=200.0,
            position_gain=2000.0,
            gravity_compensation=True,
            solver_iterations=50,
        )
        self.timestep = 1.0 / 240.0
        self.gravity = np.array([0.0, 0.0, -9.81])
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
            '<geom name="second" type="box" size=".1 .1 .1" pos="1 0 0"/>'
        )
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
        for name in (
            "envelope_query_prepared",
            "envelope_pair_plans",
            "link_distance_plans",
            "mapped_distance_plans",
            "distance_plan_revision",
        ):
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
        xml = ET.Element("mujoco")
        option = ET.SubElement(
            xml,
            "option",
            timestep=str(self.timestep),
            gravity=" ".join(map(str, self.gravity)),
            integrator="implicitfast",
        )
        ET.SubElement(option, "flag", nativeccd="enable")
        ET.SubElement(xml, "statistic", center="0 .3 .3", extent="1.5")
        self._add_runtime_slots(ET.SubElement(xml, "worldbody"))
        _add_polyhedron_assets(xml)
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(xml, encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.constant_data = mujoco.MjData(self.model)

    @staticmethod
    def _add_runtime_slots(worldbody):
        for index in range(_AUX_COUNT):
            body = ET.SubElement(
                worldbody,
                "body",
                name=f"runtime_{index}",
                mocap="true",
                pos=f"{1000+index} 0 0",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"runtime_geom_{index}",
                type="box",
                size=".001 .001 .001",
                contype="0",
                conaffinity="0",
                rgba="0 0 0 0",
            )

    def load(self, path, base_position, self_collision=True, query_envelopes=()):
        if self.robot_loaded:
            raise ValueError("one articulated robot per environment is supported")
        path = Path(path).resolve()
        tree = ET.parse(path).getroot()
        self.joint_defs = tree.findall("joint")
        for mesh in tree.findall(".//mesh"):
            filename = mesh.get("filename")
            if filename.startswith("package://"):
                raise ValueError(
                    "resolve package:// mesh paths before loading the robot"
                )
            mesh.set("filename", str((path.parent / filename).resolve()))
        extension = tree.find("mujoco")
        if extension is None:
            extension = ET.SubElement(tree, "mujoco")
        compiler = extension.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(extension, "compiler")
        compiler.attrib.update(
            fusestatic="false", discardvisual="true", balanceinertia="true"
        )
        spec = mujoco.MjSpec.from_string(ET.tostring(tree, encoding="unicode"))
        spec.compile()
        xml = ET.fromstring(spec.to_xml())
        # Unused runtime slots are parked far away. Exclude them from camera
        # scale/near clipping rather than letting model.stat.extent grow to
        # kilometres and making the real robot disappear from the viewer.
        ET.SubElement(xml, "statistic", center="0 .3 .3", extent="1.5")
        option = ET.SubElement(
            xml,
            "option",
            timestep=str(self.timestep),
            gravity=" ".join(map(str, self.gravity)),
            integrator="implicitfast",
            iterations=str(self.parameters["solver_iterations"]),
        )
        ET.SubElement(option, "flag", nativeccd="enable")
        worldbody = xml.find("worldbody")
        root_body = worldbody.find("body")
        ET.SubElement(
            worldbody,
            "light",
            pos="0 -1 2",
            dir="0 .4 -1",
            directional="true",
            diffuse=".7 .7 .7",
            castshadow="false",
        )
        root_body.set("pos", " ".join(map(str, base_position)))
        for body in worldbody.iter("body"):
            body.set(
                "gravcomp", "1" if self.parameters["gravity_compensation"] else "0"
            )
        # Sites have no mass, inertia or contact participation. Their native
        # frames carry the rigid safety proxies without adding proxy geoms to
        # the physical mesh/contact lists. Distances still use native convex
        # geoms, in a separate reusable query model.
        envelope_shapes, envelope_lengths = [], []
        native_bodies = {body.get("name"): body for body in worldbody.iter("body")}
        for item in query_envelopes:
            start, end = np.asarray(item.start), np.asarray(item.end)
            length = float(np.linalg.norm(end - start))
            quaternion = np.array([1.0, 0.0, 0.0, 0.0])
            if length > 1.0e-12:
                mujoco.mju_quatZ2Vec(quaternion, (end - start) / length)
            size = (
                [item.radius] if item.shape == "sphere" else [item.radius, 0.5 * length]
            )
            ET.SubElement(
                native_bodies[item.link_name],
                "site",
                name="safety_envelope_" + item.name,
                type=item.shape,
                pos=" ".join(map(str, 0.5 * (start + end))),
                quat=" ".join(map(str, quaternion)),
                size=" ".join(map(str, size)),
                group="5",
                rgba="0 0 0 0",
            )
            shape_size = np.array([item.radius, 0.0, 0.0])
            if item.shape != "sphere":
                shape_size[1] = 0.5 * round(length, 10)
            envelope_shapes.append(
                Shape(
                    {
                        "sphere": GEOM_SPHERE,
                        "cylinder": GEOM_CYLINDER,
                        "capsule": GEOM_CAPSULE,
                    }[item.shape],
                    shape_size,
                    np.zeros(4),
                )
            )
            envelope_lengths.append(length)
        # MuJoCo does not automatically filter a world-welded base against
        # its first moving child. URDF meshes overlap at that joint seam;
        # treating it as a real contact locks shoulder rotation. Explicitly
        # exclude adjacent collision links, including across fixed frames.
        collision_links = {
            link.get("name")
            for link in tree.findall("link")
            if link.find("collision") is not None
        }
        parents = {
            joint.find("child").get("link"): joint.find("parent").get("link")
            for joint in self.joint_defs
        }
        contact = ET.SubElement(xml, "contact")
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
            ET.SubElement(contact, "exclude", body1=first, body2=second)
        # Keep the full original per-joint URDF limits. No +/-pi folding.
        actuator = ET.SubElement(xml, "actuator")
        for joint in self.joint_defs:
            if joint.get("type") != "fixed":
                self.movable.append(joint.get("name"))
                limit = joint.find("limit")
                force = float(limit.get("effort"))
                ET.SubElement(
                    actuator,
                    "velocity",
                    name="servo_" + joint.get("name"),
                    joint=joint.get("name"),
                    kv=str(self.parameters["velocity_gain"]),
                    forcelimited="true",
                    forcerange=f"{-force} {force}",
                )
        self._add_runtime_slots(worldbody)
        _add_polyhedron_assets(xml)
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(xml, encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.constant_data = mujoco.MjData(self.model)
        self.robot_loaded = True
        root_native = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, root_body.get("name")
        )
        self.link_bodies = {-1: root_native}
        self.body_links[root_native] = -1
        for index, joint in enumerate(self.joint_defs):
            body = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, joint.find("child").get("link")
            )
            self.link_bodies[index] = body
            self.body_links[body] = index
            if joint.get("type") != "fixed":
                native = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint.get("name")
                )
                self.joint_native[index] = native
                self.joint_addresses[index] = (
                    int(self.model.jnt_qposadr[native]),
                    int(self.model.jnt_dofadr[native]),
                )
                self.actuator_ids[index] = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    "servo_" + joint.get("name"),
                )
                limit = joint.find("limit")
                self.model.jnt_range[native] = [
                    float(limit.get("lower")),
                    float(limit.get("upper")),
                ]
        # URDF collision geoms import into group 3, hidden by the default
        # renderer. They are our sole robot meshes after discardvisual=true.
        self.model.geom_group[:] = 0
        self.robot_geoms = [
            g
            for g in range(self.model.ngeom)
            if int(self.model.geom_bodyid[g]) in self.body_links
        ]
        self.link_geoms = {
            link: [
                g for g in self.robot_geoms if int(self.model.geom_bodyid[g]) == body
            ]
            for link, body in self.link_bodies.items()
        }
        self.geom_owners = {
            geom: (self.robot_id, self.body_links[int(self.model.geom_bodyid[geom])])
            for geom in self.robot_geoms
        }
        self.geom_revision += 1
        self.envelope_site_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SITE, "safety_envelope_" + item.name
                )
                for item in query_envelopes
            ],
            dtype=np.int32,
        )
        self.envelope_shapes = tuple(envelope_shapes)
        self.envelope_query_prepared = None
        self.envelope_pair_plans.clear()
        self.envelope_lengths = np.asarray(envelope_lengths)
        self.envelope_radii = np.asarray([shape.size[0] for shape in envelope_shapes])
        self.envelope_cylinders = np.asarray(
            [shape.kind == GEOM_CYLINDER for shape in envelope_shapes], dtype=bool
        )
        for mesh in xml.findall("./asset/mesh"):
            if mesh.get("file") is None:
                continue
            self.mesh_files[
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_MESH, mesh.get("name")
                )
            ] = mesh.get("file")
        self.dirty = True
        self.forward()

    def geom_ids(self, body, link=None):
        if body == 0:
            return self.robot_geoms if link is None else self.link_geoms[link]
        return [self.bodies[body]["geom"]]

    def body_and_link(self, geom):
        try:
            return self.geom_owners[int(geom)]
        except KeyError as exc:
            raise RuntimeError("contact with an inactive runtime object") from exc

    def render(self, force=False):
        if not self.gui or self.model is None:
            return
        self.forward()
        if self.viewer is None:
            from mujoco import viewer as native_viewer

            previous_threads = set(threading.enumerate())
            self.viewer = native_viewer.launch_passive(
                self.model, self.data, key_callback=self._key_callback
            )
            self.viewer_threads = [
                t
                for t in threading.enumerate()
                if t not in previous_threads and "_launch_internal" in t.name
            ]
            self._camera_update()
        if force or time.monotonic() - self.last_render > 1.0 / 30.0:
            with self.viewer.lock():
                scene = self.viewer.user_scn
                scene.ngeom = 0
                for item in self.debug.values():
                    if scene.ngeom >= scene.maxgeom:
                        break
                    geom = scene.geoms[scene.ngeom]
                    if item[0] == "line":
                        _, start, end, color, width, parent, link = item
                        start, end = self.debug_position(
                            start, parent, link
                        ), self.debug_position(end, parent, link)
                        mujoco.mjv_initGeom(
                            geom,
                            mujoco.mjtGeom.mjGEOM_LINE,
                            np.zeros(3),
                            np.zeros(3),
                            np.eye(3).ravel(),
                            np.array([*color, 1.0], dtype=np.float32),
                        )
                        mujoco.mjv_connector(
                            geom,
                            mujoco.mjtGeom.mjGEOM_LINE,
                            width,
                            np.asarray(start),
                            np.asarray(end),
                        )
                    else:
                        _, text, position, color, parent, link = item
                        position = self.debug_position(position, parent, link)
                        mujoco.mjv_initGeom(
                            geom,
                            mujoco.mjtGeom.mjGEOM_LABEL,
                            np.zeros(3),
                            np.asarray(position),
                            np.eye(3).ravel(),
                            np.array([*color, 1.0], dtype=np.float32),
                        )
                        geom.label = text.encode("utf-8")[:99].decode(
                            "utf-8", errors="ignore"
                        )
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
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise RuntimeError("MuJoCo viewer did not finish shutting down")
            self.viewer = None
            self.viewer_threads = []

    def debug_position(self, point, parent, link):
        if parent < 0:
            return np.asarray(point)
        native = (
            self.link_bodies[link] if parent == 0 else self.bodies[parent]["native"]
        )
        return self.data.xpos[native] + self.data.xmat[native].reshape(
            3, 3
        ) @ np.asarray(point)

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
        raise RuntimeError("MuJoCo world is closed")
    return _worlds[physicsClientId]
