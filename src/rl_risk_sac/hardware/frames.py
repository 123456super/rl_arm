"""Frame transforms shared by robot feedback, goals, and obstacle measurements."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .config import ROOT


def finite_vector(value, size, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'{name} must contain {size} finite numbers')
    return array


def unit_quaternion(value, name='quaternion'):
    q = finite_vector(value, 4, name)
    if abs(np.linalg.norm(q)-1.) > .001:
        raise ValueError(f'{name} must be a unit xyzw quaternion')
    return q/np.linalg.norm(q)


class CoordinateMap:
    def __init__(self):
        root = ET.parse(ROOT/'assets/robots/universal_robots/ur_models/ur5.urdf').getroot()
        def rotation(name):
            joint = root.find(f"joint[@name='{name}']")
            origin = joint.find('origin')
            if not np.allclose([float(x) for x in origin.get('xyz', '0 0 0').split()], 0.):
                raise ValueError('This adapter expects coincident wrist / zero TCP origins')
            return Rotation.from_euler('xyz', [float(x) for x in origin.get('rpy').split()])
        self.base = rotation('base_link-base_fixed_joint')
        self.tool_to_wrist = (rotation('wrist_3-flange')*rotation('flange-tool0')).inv()

    def robot_pose(self, tcp, reference=None):
        tcp = finite_vector(tcp, 6, 'actual TCP pose')
        p = self.base.apply(tcp[:3])
        q = (self.base*Rotation.from_rotvec(tcp[3:])*self.tool_to_wrist).as_quat()
        if reference is not None and np.dot(q, reference) < 0:
            q = -q
        return p, q

    def point(self, point, frame):
        point = finite_vector(point, 3, 'position')
        if frame == 'ur_base':
            return self.base.apply(point)
        if frame == 'training_world':
            return point
        raise ValueError('Frame must be ur_base or training_world; camera data needs calibration first')

    def object_quaternion(self, quaternion, frame):
        r = Rotation.from_quat(unit_quaternion(quaternion))
        if frame == 'ur_base':
            r = self.base*r
        elif frame != 'training_world':
            raise ValueError('Unsupported obstacle frame')
        return r.as_quat()

    def goal(self, data, start_position, start_quaternion, goal_reference):
        if set(data) in ({'relative_translation_m'}, {'relative_translation_m', 'frame'}):
            # Relative displacements default to the real controller's Base
            # axes, so +X means the same as on the teach pendant.
            delta = self.point(data['relative_translation_m'], data.get('frame', 'ur_base'))
            p = start_position+delta
            q = start_quaternion.copy()
        elif set(data) == {'frame', 'tcp_pose_m_rotvec_rad'} and data['frame'] == 'ur_base':
            p, q = self.robot_pose(data['tcp_pose_m_rotvec_rad'])
        elif set(data) == {'frame', 'position_m', 'quaternion_xyzw'}:
            p = self.point(data['position_m'], data['frame'])
            q = self.object_quaternion(data['quaternion_xyzw'], data['frame'])
            if data['frame'] == 'ur_base':
                # UR Base goals describe the active zero TCP, exactly like
                # feedback. Training-world goals describe wrist_3_link.
                q = (Rotation.from_quat(q)*self.tool_to_wrist).as_quat()
        else:
            raise ValueError('Goal requires a relative displacement, absolute pose, or UR Base TCP rotation-vector pose')
        if np.dot(q, goal_reference) < 0:
            q = -q
        return p, q
