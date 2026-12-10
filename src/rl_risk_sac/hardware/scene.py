"""Measured obstacle packets; no random scene generator or hidden future motion."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .frames import finite_vector, unit_quaternion
from rl_risk_sac.simulation import mujoco_backend as sim


@dataclass
class Obstacle:
    id: str
    kind: str
    position: np.ndarray
    quaternion: np.ndarray
    half_extents: np.ndarray
    dynamic: bool
    history: list


@dataclass
class Scene:
    mode: str
    timestamp: float
    sequence: int
    obstacles: list

    @property
    def topology(self):
        return tuple((o.id, o.kind, tuple(o.half_extents), o.dynamic) for o in self.obstacles)


def parse_scene(data, frames, cfg, *, now=None):
    now = time.time() if now is None else now
    if data.get('format') != 'ur5_obstacles_v1' or data.get('mode') not in ('static', 'tracked'):
        raise ValueError('Invalid obstacle format / mode')
    if set(data)-{'format', 'mode', 'frame', 'observed_at_unix_s', 'sequence', 'obstacles'}:
        raise ValueError('Unknown scene fields')
    frame = data['frame']
    # Check even an empty scene's coordinate declaration.
    frames.point([0., 0., 0.], frame)
    sequence = data.get('sequence', 0)
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError('Invalid scene sequence')
    timestamp = float(data.get('observed_at_unix_s', 0.))
    mode = data['mode']
    if not np.isfinite(timestamp):
        raise ValueError('Invalid scene timestamp')
    if mode == 'tracked' and (now-timestamp > cfg.safety.scene_max_age_s or timestamp-now > .02):
        raise RuntimeError('Obstacle measurements are stale or dated in the future')
    objects = data['obstacles']
    if not isinstance(objects, list) or len(objects) > 7:
        raise ValueError('At most seven external primitives plus the mounting plane')
    result = []
    for item in objects:
        if set(item)-{'id', 'kind', 'position_m', 'quaternion_xyzw', 'half_extents_m', 'dynamic', 'history'}:
            raise ValueError('Unknown obstacle fields')
        ident, kind = item['id'], item['kind']
        if not isinstance(ident, str) or not ident or len(ident) > 100 or any(o.id == ident for o in result):
            raise ValueError('Obstacle IDs must be unique nonempty strings')
        if kind not in ('box', 'sphere', 'cylinder', 'capsule'):
            raise ValueError('Supported primitives: box, sphere, cylinder, capsule')
        half = finite_vector(item['half_extents_m'], 3, 'half extents')
        if np.any(half <= 0) or np.any(half > 2.):
            raise ValueError('Obstacle half extents must be positive and <=2 m')
        if kind != 'box' and not np.isclose(half[0], half[1], atol=1e-8):
            raise ValueError('Round primitives need identical X/Y radii')
        if kind == 'sphere' and not np.isclose(half[0], half[2], atol=1e-8):
            raise ValueError('Sphere half extents must equal its radius')
        if kind == 'capsule' and half[2] < half[0]:
            raise ValueError('Capsule half height includes hemispheres and cannot be below its radius')
        dynamic = item.get('dynamic', False)
        if not isinstance(dynamic, bool) or (dynamic and (mode != 'tracked' or kind != 'box')):
            raise ValueError('The one-mover deployment requires one tracked dynamic box')
        p = frames.point(item['position_m'], frame)
        q = frames.object_quaternion(item['quaternion_xyzw'], frame)
        history = []
        for sample in item.get('history', []):
            if set(sample) != {'observed_at_unix_s', 'position_m'}:
                raise ValueError('Invalid obstacle history row')
            stamp = float(sample['observed_at_unix_s'])
            if not np.isfinite(stamp) or stamp > timestamp+.000001 or (history and stamp <= history[-1][0]):
                raise ValueError('History must be causal and strictly increasing')
            history.append((stamp, frames.point(sample['position_m'], frame)))
        if len(history) > 300:
            raise ValueError('Obstacle history exceeds 300 rows')
        if history and abs(history[-1][0]-timestamp) < 1e-6 and np.linalg.norm(history[-1][1]-p) > .001:
            raise ValueError('Latest history position disagrees with measured position')
        result.append(Obstacle(ident, kind, p, q, half, dynamic, history))
    if sum(o.dynamic for o in result) > 1:
        raise ValueError('Only one dynamic obstacle is supported')
    return Scene(mode, timestamp, sequence, result)


class SceneSource:
    def __init__(self, path, frames, cfg):
        self.path = None if path is None else Path(path)
        self.frames, self.cfg = frames, cfg
        self.previous = None
        self.previous_packet = None

    def read(self):
        if self.path is None:
            return Scene('static', 0., 0, [])
        # Atomic replacement by the producer prevents partially written data.
        with self.path.open('rb') as stream:
            raw = stream.read(131073)
        if len(raw) > 131072:
            raise ValueError('Scene packet exceeds 128 KiB')
        packet = json.loads(raw)
        scene = parse_scene(packet, self.frames, self.cfg)
        if self.previous is not None:
            if scene.mode != self.previous.mode or scene.topology != self.previous.topology:
                raise RuntimeError('Obstacle IDs / dimensions / modes changed; stop and reload')
            if scene.mode == 'static':
                for old, new in zip(self.previous.obstacles, scene.obstacles):
                    if not np.array_equal(old.position, new.position) or not np.array_equal(old.quaternion, new.quaternion):
                        raise RuntimeError('A manually declared static scene changed')
            elif scene.sequence < self.previous.sequence or scene.timestamp < self.previous.timestamp:
                raise RuntimeError('Obstacle stream moved backwards')
            elif scene.sequence == self.previous.sequence and scene.timestamp != self.previous.timestamp:
                raise RuntimeError('Obstacle timestamps changed without a new sequence')
            elif scene.sequence > self.previous.sequence and scene.timestamp <= self.previous.timestamp:
                raise RuntimeError('A new tracked packet needs a newer acquisition timestamp')
            elif scene.mode == 'tracked' and scene.sequence == self.previous.sequence and packet != self.previous_packet:
                raise RuntimeError('Obstacle measurements changed without a new sequence')
        self.previous = scene
        self.previous_packet = packet
        return scene


def publish_scene(path, data):
    """Camera/tag producers can use this atomic writer after base calibration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(data, allow_nan=False)+'\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class MeasuredScene:
    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.topology = None
        self.epoch = None
        self.last_timestamp = None
        self.initial_quaternions = None
        self.motion_lines = {}

    def update(self, scene):
        e = self.env
        if len(scene.obstacles)+1 > e.max_obstacles:
            raise ValueError('Measured primitives exceed policy set capacity')
        if self.topology is None:
            self.topology = scene.topology
            self.epoch = scene.timestamp-10. if scene.mode == 'tracked' else 0.
            e.obstacle_kinds = tuple(o.kind for o in scene.obstacles)
            e.obstacle_layouts = ('measured',)*len(scene.obstacles)
            e.obstacle_layout = 'measured'
            e.obstacle_positions = np.array([o.position for o in scene.obstacles], dtype=np.float32).reshape(-1, 3)
            e.obstacle_velocities = np.zeros_like(e.obstacle_positions)
            e.obstacle_quaternions = np.array([o.quaternion for o in scene.obstacles], dtype=np.float32).reshape(-1, 4)
            self.initial_quaternions = e.obstacle_quaternions.copy()
            e.obstacle_half_extents_all = np.array([o.half_extents+self.cfg.safety.obstacle_inflation_m for o in scene.obstacles], dtype=np.float32).reshape(-1, 3)
            e.obstacle_dynamic_mask = np.array([o.dynamic for o in scene.obstacles], dtype=bool)
            e.dynamic_position_history = [[] for _ in scene.obstacles]
            e._create_obstacle_bodies()
            e.configure_episode('hybrid' if np.any(e.obstacle_dynamic_mask) else 'static', terminate_on_success=False)
        if scene.topology != self.topology:
            raise RuntimeError('Measured geometry topology changed')
        e.dynamic_motion_time = scene.timestamp-self.epoch if scene.mode == 'tracked' else 0.
        for i, o in enumerate(scene.obstacles):
            if o.dynamic and not e.dynamic_prediction_enabled:
                raise ValueError('Dynamic obstacle requires the frozen LSTM predictor')
            # Stable local time prevents loss of subsecond precision when
            # existing prediction code converts times to float32.
            h = e.dynamic_position_history[i]
            incoming = o.history+([(scene.timestamp, o.position)] if scene.mode == 'tracked' else [])
            if o.dynamic:
                for stamp, position in incoming:
                    local = stamp-self.epoch
                    if not h or local > h[-1][0]+1e-7:
                        h.append((local, position.astype(np.float32)))
                if len(h) < 2 or h[-1][0]-h[0][0] < (e.dynamic_history_length-1)/e.dynamic_history_sample_hz-1e-6:
                    raise RuntimeError('Dynamic history does not yet cover the LSTM window')
                del h[:-300]
                # Fit the most recent 0.3 s, rather than differentiating two
                # noisy depth measurements. No future samples are used.
                recent = [(t, p) for t, p in h if t >= h[-1][0]-.31]
                if len(recent) < 3 or np.max(np.diff([t for t, _ in recent])) > .10001:
                    raise RuntimeError('Dynamic tracker needs >=10 Hz samples throughout the LSTM window')
                times = np.array([t for t, _ in recent]); times -= times.mean()
                points = np.array([p for _, p in recent], dtype=np.float64)
                velocity = times@(points-points.mean(axis=0))/float(times@times)
                if np.linalg.norm(velocity) > self.cfg.safety.dynamic_speed_limit_m_s+.001:
                    raise RuntimeError('Dynamic obstacle exceeds configured speed limit')
                # This deployment supports translation along a fixed line.
                if np.linalg.norm(velocity) > .001:
                    if i not in self.motion_lines:
                        self.motion_lines[i] = (h[0][1].copy(), velocity/np.linalg.norm(velocity))
                    anchor, unit = self.motion_lines[i]
                    displacements = points-anchor
                    if (velocity@unit < np.linalg.norm(velocity)*np.cos(np.deg2rad(15))
                            or np.max(np.linalg.norm(displacements-np.outer(displacements@unit, unit), axis=1)) > .003):
                        raise RuntimeError('Mover no longer follows one-way linear motion')
                if (Rotation.from_quat(o.quaternion)*Rotation.from_quat(self.initial_quaternions[i]).inv()).magnitude() > .01:
                    raise RuntimeError('Dynamic obstacle orientation changed')
                e.obstacle_velocities[i] = velocity
            e.obstacle_positions[i] = o.position
            e.obstacle_quaternions[i] = o.quaternion
            sim.resetBasePositionAndOrientation(e._obstacle_body_ids[i], o.position, o.quaternion, physicsClientId=e.client_id)
            sim.resetBaseVelocity(e._obstacle_body_ids[i], linearVelocity=e.obstacle_velocities[i], angularVelocity=[0., 0., 0.], physicsClientId=e.client_id)
        e._dynamic_prediction_cache.clear()
        e._dynamic_envelope_cache.clear()
        e._safety_clearance_cache = None
        e._sync_primary_obstacle()
        self.last_timestamp = scene.timestamp
