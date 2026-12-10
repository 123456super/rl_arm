"""End-to-end phase/cleanup checks using a fake clock and fake robot only."""
import json
from types import SimpleNamespace
import socket
import numpy as np
import pytest
from rl_risk_sac.hardware.config import HardwareConfig
from rl_risk_sac.hardware.frames import CoordinateMap
from rl_risk_sac.hardware.lqr import controller_for
from rl_risk_sac.hardware.runner import RunLog, run_task
from rl_risk_sac.hardware.transport import Feedback


def setup_fake_task(monkeypatch, *, fault=False):
    import rl_risk_sac.hardware.runner as module
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.now)
    def forbidden(*a, **kw): raise AssertionError('No hardware connections in tests')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    cfg = HardwareConfig()
    motion = dict(position_gain_s_inv=3., trajectory_smoothing=dict(enabled=True,
                  butterworth_cutoff_hz=.5, quintic_blend_duration_s=.4))
    shared = dict(neural_calls=0, lqr_entered=False)
    class Policy:
        def __init__(self, cfg, mode):
            self.frames = CoordinateMap()
            self.measured_scene = SimpleNamespace(update=lambda scene: None)
            self.training_motion = motion
            self.manifest = {'test_only': True}
            self.controller = controller_for(cfg.neural, motion)
            self.env = SimpleNamespace(config={'thesis': {'joint_delta_limit_rad': np.deg2rad(3)}},
                effective_joint_position_limits=lambda: (np.full(6, -2*np.pi), np.full(6, 2*np.pi)))
        def set_goal(self, f, goal): self.goal = (np.array([0., 0., .02]), np.array([0., 0., 0., 1.]))
        def inspect(self, f):
            if fault and clock.now > .415:
                raise RuntimeError('injected live geometry failure')
            pe = .02 if clock.now < .39 else (.004 if clock.now < .79 else .0005)
            return dict(position_error_m=pe, orientation_error_rad=.001,
                        external_clearance_m=.1, self_clearance_m=.1)
        def decide(self, f, measured, step):
            assert not shared['lqr_entered'], 'Network was called after LQR handoff'
            shared['neural_calls'] += 1
            return np.full(6, .001), {'gate_mode': 0}
        def close(self): shared['policy_closed'] = True
    class LQR:
        def __init__(self, cfg, motion): self.manifest = {'test_only': True}
        def observe_velocity(self, v, dt): pass
        def enter(self, c): shared['lqr_entered'] = True
        def action(self, *a): return np.zeros(6)
        def update_profile(self, *a): pass
    class Control:
        def initPeriod(self): return None
        def waitPeriod(self, period): clock.now += .008
    class Transport:
        control = Control()
        armed = closed = braked = False
        def connect(self): return self.read()
        def read(self): return Feedback(1+clock.now, np.deg2rad(cfg.home_joint_deg), np.zeros(6), np.zeros(6))
        def arm(self, q): self.armed = True
        def send_velocity(self, v):
            assert np.isfinite(v).all() and np.max(abs(v)) <= cfg.neural.velocity+1e-7
        def brake(self, emit=None):
            self.braked = True
            if emit: emit(self.read(), np.zeros(6))
        def close(self): self.closed = True; return []
    monkeypatch.setattr(module, 'HardwarePolicy', Policy)
    monkeypatch.setattr(module, 'HardwareLQR', LQR)
    return cfg, Transport(), shared


def test_live_runner_handoff_stops_neural_inference_and_brakes(monkeypatch, tmp_path):
    cfg, t, shared = setup_fake_task(monkeypatch)
    log = RunLog(tmp_path/'run')
    result = run_task(cfg, 'base', {'relative_translation_m': [0, 0, .02]}, None, t, log, execute=True)
    assert result['success'] and result['neural_success'] and result['precision_success']
    assert result['neural_actions'] == 1 and shared['neural_calls'] == 2  # preview + one real decision
    assert t.braked and t.closed and shared['policy_closed']
    saved = json.loads((tmp_path/'run/summary.json').read_text())
    assert saved['success'] and saved['stop_reason'] == 'precision_hold'


def test_live_fault_preserves_handoff_evidence_and_always_closes(monkeypatch, tmp_path):
    cfg, t, shared = setup_fake_task(monkeypatch, fault=True)
    log = RunLog(tmp_path/'fault')
    with pytest.raises(RuntimeError, match='injected'):
        run_task(cfg, 'base', {'relative_translation_m': [0, 0, .02]}, None, t, log, execute=True)
    assert t.closed and shared['policy_closed']
    saved = json.loads((tmp_path/'fault/summary.json').read_text())
    assert saved['neural_success'] and not saved['success'] and saved['stop_reason'] == 'fault'


def test_recorded_state_cannot_arm_robot_even_via_python_api(monkeypatch, tmp_path):
    cfg, t, shared = setup_fake_task(monkeypatch)
    log = RunLog(tmp_path/'recorded')
    with pytest.raises(RuntimeError, match='Recorded feedback'):
        run_task(cfg, 'base', {'relative_translation_m': [0, 0, .02]}, None, t, log,
                 execute=True, feedback=t.read())
    assert not t.armed and t.closed
