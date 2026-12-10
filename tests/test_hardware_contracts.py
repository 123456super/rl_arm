"""No hardware IO: frames, packet validation, deadlines and task handoff."""
from dataclasses import replace
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import socket
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rl_risk_sac.hardware.config import HardwareConfig, Profile, load_hardware_config, ROOT
from rl_risk_sac.hardware.frames import CoordinateMap
from rl_risk_sac.hardware.runner import TaskPhases, RunLog
from rl_risk_sac.hardware.scene import parse_scene, SceneSource, publish_scene
from rl_risk_sac.hardware.transport import UR5Transport


@pytest.fixture(autouse=True)
def never_connect_to_hardware(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('Tests must not contact any real robot')
    monkeypatch.setattr(socket, 'create_connection', forbidden)


def object_packet(*, tracked=False, dynamic=False, now=1000.):
    return dict(format='ur5_obstacles_v1', mode='tracked' if tracked else 'static', frame='ur_base',
        sequence=1, observed_at_unix_s=now,
        obstacles=[dict(id='box1', kind='box', position_m=[-.5, -.1, .1],
            quaternion_xyzw=[0., 0., 0., 1.], half_extents_m=[.04, .04, .1], dynamic=dynamic)])


def test_reviewed_units_and_defaults():
    c = load_hardware_config()
    assert (c.home.velocity_deg_s, c.home.acceleration_deg_s2) == (5, 5)
    assert (c.neural.velocity_deg_s, c.neural.acceleration_deg_s2) == (5, 20)
    assert (c.precision.velocity_deg_s, c.precision.acceleration_deg_s2) == (1, 5)
    assert c.neural.velocity == pytest.approx(np.deg2rad(5))
    assert c.neural.acceleration == pytest.approx(np.deg2rad(20))
    assert c.dt == .008 and c.policy_dt_s == .4 and c.neural_steps == 250


@pytest.mark.parametrize('v,a', [(0, 5), (6, 20), (5, 21), (float('nan'), 5)])
def test_unreviewed_profiles_rejected(v, a):
    with pytest.raises(ValueError):
        Profile(v, a)


@pytest.mark.parametrize('changes', [dict(servo_hz=500), dict(policy_dt_s=.1), dict(neural_steps=200), dict(arrival_position_m=.01)])
def test_temporal_and_arrival_contracts_are_not_silently_changed(changes):
    with pytest.raises(ValueError):
        replace(HardwareConfig(), **changes)


def test_coordinate_mapping_goal_and_quaternion_sign():
    f = CoordinateMap()
    p, q = f.robot_pose([.1, .2, .4, 0, 0, 0])
    np.testing.assert_allclose(p, [-.1, -.2, .4], atol=1e-12)
    inverse = f.base.inv()*Rotation.from_quat(q)*f.tool_to_wrist.inv()
    np.testing.assert_allclose(inverse.as_matrix(), np.eye(3), atol=1e-12)
    gp, gq = f.goal({'relative_translation_m': [0, 0, .02]}, p, q, -q)
    np.testing.assert_allclose(gp-p, [0, 0, .02])
    np.testing.assert_allclose(gq, -q)
    gp, _ = f.goal({'relative_translation_m': [.02, 0, 0]}, p, q, q)
    np.testing.assert_allclose(gp-p, [-.02, 0, 0], atol=1e-12)
    gp, gq = f.goal({'frame': 'ur_base', 'position_m': [.1, .2, .4],
                     'quaternion_xyzw': [0, 0, 0, 1]}, p, q, q)
    np.testing.assert_allclose(gp, p)
    np.testing.assert_allclose(gq, q)
    gp, gq = f.goal({'frame': 'ur_base', 'tcp_pose_m_rotvec_rad': [.1, .2, .4, 0, 0, 0]}, p, q, q)
    np.testing.assert_allclose(gp, p)
    np.testing.assert_allclose(gq, q)
    # Obstacle axes do not receive the robot TCP -> wrist rotation.
    np.testing.assert_allclose(Rotation.from_quat(f.object_quaternion([0, 0, 0, 1], 'ur_base')).as_matrix(), f.base.as_matrix())
    with pytest.raises(ValueError):
        f.point([0, 0, 0], 'camera')


def test_tracked_scene_staleness_future_and_shapes():
    f, c = CoordinateMap(), HardwareConfig()
    data = object_packet(tracked=True)
    parsed = parse_scene(data, f, c, now=1000.1)
    np.testing.assert_allclose(parsed.obstacles[0].position, [.5, .1, .1])
    for now in (1001., 999.):
        with pytest.raises(RuntimeError):
            parse_scene(data, f, c, now=now)
    bad = deepcopy(data); bad['obstacles'][0]['kind'] = 'sphere'
    with pytest.raises(ValueError):
        parse_scene(bad, f, c, now=1000.)
    bad = deepcopy(data); bad['obstacles'][0]['half_extents_m'][0] = -.1
    with pytest.raises(ValueError):
        parse_scene(bad, f, c, now=1000.)


def test_no_hidden_future_and_only_one_dynamic_box():
    f, c = CoordinateMap(), HardwareConfig()
    data = object_packet(tracked=True, dynamic=True)
    data['obstacles'][0]['history'] = [dict(observed_at_unix_s=1000.01, position_m=[0, 0, 0])]
    with pytest.raises(ValueError, match='causal'):
        parse_scene(data, f, c, now=1000.)
    data['obstacles'][0].pop('history')
    second = deepcopy(data['obstacles'][0]); second['id'] = 'box2'
    data['obstacles'].append(second)
    with pytest.raises(ValueError, match='one dynamic'):
        parse_scene(data, f, c, now=1000.)
    data = object_packet(dynamic=True)
    with pytest.raises(ValueError, match='tracked dynamic box'):
        parse_scene(data, f, c)


def test_obstacle_disappearance_does_not_become_empty_scene(tmp_path):
    p = tmp_path/'scene.json'
    data = object_packet()
    publish_scene(p, data)
    source = SceneSource(p, CoordinateMap(), HardwareConfig())
    source.read()
    data['obstacles'] = []
    publish_scene(p, data)
    with pytest.raises(RuntimeError, match='IDs'):
        source.read()
    assert not list(tmp_path.glob('*.tmp'))


def test_tracker_sequence_binds_measurements_and_acquisition_time(tmp_path, monkeypatch):
    import rl_risk_sac.hardware.scene as module
    monkeypatch.setattr(module.time, 'time', lambda: 1000.)
    path = tmp_path/'tracked.json'
    packet = object_packet(tracked=True)
    publish_scene(path, packet)
    source = SceneSource(path, CoordinateMap(), HardwareConfig())
    source.read()
    packet['obstacles'][0]['position_m'][0] += .001
    publish_scene(path, packet)
    with pytest.raises(RuntimeError, match='without a new sequence'):
        source.read()
    packet['sequence'] += 1
    publish_scene(path, packet)
    with pytest.raises(RuntimeError, match='newer acquisition'):
        source.read()


def test_lqr_handoff_is_first_pose_and_never_returns_to_network():
    t = TaskPhases(HardwareConfig())
    assert t.boundary(.006, .01) == 'neural'
    t.record_action()
    assert t.boundary(.004, .049) == 'lqr'
    assert t.neural_success and t.hold == 0
    for _ in range(4):
        t.record_action()
        assert t.boundary(.0009, .003) == 'lqr'
    t.record_action()
    assert t.boundary(.0009, .003) == 'done'
    assert t.precision_success
    with pytest.raises(RuntimeError):
        t.record_action()


def test_orientation_is_required_for_handoff():
    t = TaskPhases(HardwareConfig())
    assert t.boundary(.001, .051) == 'neural'


def test_no_lqr_runs_full_horizon_and_requires_final_five():
    c = HardwareConfig(); c = replace(c, lqr=replace(c.lqr, enabled=False))
    t = TaskPhases(c)
    for _ in range(c.neural_steps-1):
        assert t.boundary(.001, .001) == 'neural'
        t.record_action()
    assert not t.neural_success
    assert t.boundary(.001, .001) == 'neural'
    t.record_action()
    assert t.boundary(.001, .001) == 'done' and t.neural_success
    # Earlier arrival is insufficient if the final pose subsequently leaves.
    t = TaskPhases(c)
    for step in range(c.neural_steps):
        t.boundary(.001 if step < c.neural_steps-1 else .01, .001)
        t.record_action()
    assert t.boundary(.001, .001) == 'done' and not t.neural_success


def test_hardware_neural_timeout_is_250_actions_and_lqr_keeps_20():
    cfg = HardwareConfig()
    task = TaskPhases(cfg)
    for _ in range(250):
        assert task.boundary(.02, .1) == 'neural'
        task.record_action()
    assert task.boundary(.02, .1) == 'done'
    assert not task.neural_success
    assert cfg.neural_steps*cfg.policy_dt_s == 100.
    assert cfg.lqr.steps == 20 and cfg.lqr.steps*cfg.policy_dt_s == 8.


class FakeReceive:
    def __init__(self, *a):
        self.t = 1.
        self.disconnected = False
    def getTimestamp(self):
        self.t += .008
        return self.t
    def getActualQ(self): return np.deg2rad([60, -90, 90, -90, -90, -120]).tolist()
    def getActualQd(self): return [0.]*6
    def getActualTCPPose(self): return [0., 0., .4, 0., 0., 0.]
    def getRobotMode(self): return 7
    def getSafetyMode(self): return 1
    def getSpeedScaling(self): return 1.
    def getTargetQd(self): return [0.]*6
    def disconnect(self): self.disconnected = True


class FakeControl:
    def __init__(self, *a): self.calls = []
    def getTCPOffset(self): return [0.]*6
    def setWatchdog(self, hz): self.calls.append(('watchdog', hz)); return True
    def kickWatchdog(self): self.calls.append(('kick',)); return True
    def speedJ(self, qd, a, dt): self.calls.append(('speedJ', qd, a, dt)); return True
    def initPeriod(self): return None
    def waitPeriod(self, p): pass
    def speedStop(self, a): self.calls.append(('speedStop', a)); return True
    def stopJ(self, a): self.calls.append(('stopJ', a))
    def stopScript(self): self.calls.append(('stopScript',))
    def disconnect(self): self.calls.append(('disconnect',))


def fake_transport(monkeypatch, control_factory=FakeControl):
    import rl_risk_sac.hardware.transport as module
    monkeypatch.setattr(module, 'dashboard', lambda ip: {'get robot model': 'UR5', 'running': 'Program running: false'})
    monkeypatch.setattr(module, 'primary_tcp', lambda ip: {'offset': [0.]*6})
    monkeypatch.setattr(module.time, 'sleep', lambda _: None)
    return UR5Transport(HardwareConfig(), receive_factory=FakeReceive, control_factory=control_factory)


def test_preview_never_constructs_control_interface(monkeypatch):
    def forbidden(*a): raise AssertionError('preview uploaded a robot program')
    t = fake_transport(monkeypatch, forbidden)
    f = t.connect()
    assert f.robot_mode == 7 and t.control is None
    receiver = t.receiver
    assert t.close() == [] and receiver.disconnected


def test_radian_units_limits_and_cleanup(monkeypatch):
    t = fake_transport(monkeypatch)
    f = t.connect(); t.arm(f.q)
    control = t.control
    for bad in ([5.]*6, [float('nan')]*6, [np.deg2rad(1)]*6):
        with pytest.raises((ValueError, RuntimeError)):
            t.send_velocity(bad)
    assert not [c for c in control.calls if c[0] == 'speedJ']
    v = np.full(6, np.deg2rad(20)*.008)
    t.send_velocity(v)
    command = next(c for c in control.calls if c[0] == 'speedJ')
    assert command[2] == pytest.approx(np.deg2rad(20)) and command[3] == .008
    assert t.close() == []
    assert control.calls[-2:] == [('stopScript',), ('disconnect',)]


def test_stale_feedback_aborts(monkeypatch):
    import rl_risk_sac.hardware.transport as module
    t = fake_transport(monkeypatch)
    t.connect()
    t.receiver.getTimestamp = lambda: t.last_timestamp
    t.last_fresh = module.time.monotonic()-.2
    with pytest.raises(RuntimeError, match='stale'):
        t.read()
    t.close()


def test_failed_stop_still_stops_script_and_disconnects(monkeypatch):
    class BrokenStop(FakeControl):
        def speedJ(self, *a): raise RuntimeError('broken communication')
        def stopJ(self, *a): raise RuntimeError('broken stop')
    t = fake_transport(monkeypatch, BrokenStop)
    t.connect(); t.arm(t.read().q)
    c, receiver = t.control, t.receiver
    t.mode = 'speed'
    errors = t.close()
    assert len(errors) == 2
    assert c.calls[-2:] == [('stopScript',), ('disconnect',)] and receiver.disconnected


def test_log_never_overwrites_previous_run(tmp_path):
    directory = tmp_path/'run'
    log = RunLog(directory); log.finish({'execute': False})
    with pytest.raises(FileExistsError):
        RunLog(directory)


def test_cli_blocks_execute_preview_and_recorded_execution():
    path = ROOT/'scripts/hardware/control_ur5.py'
    spec = importlib.util.spec_from_file_location('ur5_cli_for_test', path)
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    for args in (['preview', '--execute', '--mode', 'base'],
                 ['run', '--execute', '--mode', 'base', '--state-json', 'saved.json'],
                 ['preview', '--mode', 'gated']):
        with pytest.raises(SystemExit):
            cli.parse_args(args)
