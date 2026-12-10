"""Frozen-weight and geometry integration checks; no robot and no scene rollouts."""
from dataclasses import replace
from copy import deepcopy
import socket
from unittest.mock import patch
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rl_risk_sac.hardware.config import HardwareConfig
from rl_risk_sac.hardware.policy import HardwarePolicy
from rl_risk_sac.hardware.scene import parse_scene
from rl_risk_sac.hardware.transport import Feedback
from rl_risk_sac.hardware.lqr import HardwareLQR, controller_for
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv


@pytest.fixture(autouse=True)
def forbid_real_connections_and_rollouts(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('Hardware preparation tests must not connect or roll out a scene')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(ThesisHomotopyEnv, 'step', forbidden)
    monkeypatch.setattr(ThesisHomotopyEnv, 'reset', forbidden)


@pytest.fixture(scope='module')
def cfg():
    return HardwareConfig()


def nominal_feedback(policy, qd=None):
    q = np.deg2rad(policy.cfg.home_joint_deg)
    policy.env._set_joint_state(q)
    p, quat = policy.env.robot.end_effector_pose()
    frames = policy.frames
    tcp = np.r_[frames.base.inv().apply(p),
                (frames.base.inv()*Rotation.from_quat(quat)*frames.tool_to_wrist.inv()).as_rotvec()]
    return Feedback(1., q, np.zeros(6) if qd is None else qd, tcp)


def scene(policy, dynamic=False):
    stamp = 1_800_000_000.
    obstacle = dict(id='test_box', kind='box', position_m=[-.5, -.15, .1],
                    quaternion_xyzw=[0., 0., 0., 1.], half_extents_m=[.04, .04, .10], dynamic=dynamic)
    if dynamic:
        obstacle['history'] = [dict(observed_at_unix_s=stamp+float(t),
            position_m=[-.5+.005*float(t), -.15, .1]) for t in np.linspace(-.4, 0., 13)]
    return parse_scene(dict(format='ur5_obstacles_v1', mode='tracked' if dynamic else 'static', frame='ur_base',
        observed_at_unix_s=stamp, sequence=1, obstacles=[obstacle]), policy.frames, policy.cfg, now=stamp)


def test_base_observation_matches_training_implementation(cfg):
    p = HardwarePolicy(cfg, 'base')
    try:
        f = nominal_feedback(p)
        empty = parse_scene(dict(format='ur5_obstacles_v1', mode='static', frame='ur_base', obstacles=[]), p.frames, cfg)
        p.measured_scene.update(empty)
        p.set_goal(f, {'relative_translation_m': [0, 0, .02]})
        measured = p.inspect(f)
        actual = p.observation(f, measured)
        native = p.env._observe(base_validation=True)[0]
        np.testing.assert_allclose(actual, native, atol=1e-6)
        action, info = p.decide(f, measured, 0)
        assert info['gate_mode'] == 0 and np.max(np.abs(action)) <= np.deg2rad(3.)
    finally:
        p.close()


def test_gated_model_preserves_base_and_training_gate_scales(cfg):
    p, base = HardwarePolicy(cfg, 'gated'), HardwarePolicy(cfg, 'base')
    try:
        f = nominal_feedback(p, qd=np.full(6, .01))
        p.measured_scene.update(scene(p))
        empty = parse_scene(dict(format='ur5_obstacles_v1', mode='static', frame='ur_base', obstacles=[]), base.frames, cfg)
        base.measured_scene.update(empty)
        for policy in (p, base):
            policy.set_goal(f, {'relative_translation_m': [0, 0, .02]})
        m = p.inspect(f)
        obs = p.observation(f, m)
        independent = base.agent.predict_base_actions(base.observation(f, base.inspect(f))[None])
        embedded = p.agent.predict_base_actions(obs[None])
        np.testing.assert_array_equal(embedded, independent)
        captured = {}
        select = p.gate.select
        def capture(features):
            captured.update(features)
            return select(features)
        p.gate.select = capture
        original_predict = p.controller.predict_reachable_position
        def predict(*args):
            np.testing.assert_allclose(p.controller.velocity_limits, np.deg2rad(5))
            np.testing.assert_allclose(p.controller.acceleration_limits, np.deg2rad(20))
            return original_predict(*args)
        with patch.object(p.controller, 'predict_reachable_position', side_effect=predict) as prediction:
            action, info = p.decide(f, m, 0)
        assert prediction.call_count == 1
        np.testing.assert_allclose(captured['state'][0, 6:12], f.qd/np.deg2rad(30), rtol=1e-6)
        assert p.env.horizon == 250
        assert captured['state'][0, -2] == 1.
        p.decide(f, m, 50)
        assert captured['state'][0, -2] == .5
        p.decide(f, m, 100)
        assert captured['state'][0, -2] == 0.
        p.decide(f, m, 249)
        assert captured['state'][0, -2] == 0.
        assert p.manifest['training_horizon_steps'] == 100
        assert p.manifest['neural_steps'] == 250
        np.testing.assert_allclose(p.controller.velocity_limits, np.deg2rad(5))
        np.testing.assert_allclose(p.controller.acceleration_limits, np.deg2rad(20))
        if info['gate_mode'] == 0:
            np.testing.assert_array_equal(action, embedded[0])
        else:
            np.testing.assert_allclose(action, np.array(info['base'])+info['residual'], atol=1e-8)
        assert p.manifest['hardware_transfer_validated'] is False
    finally:
        p.close(); base.close()


def test_measured_dynamic_box_uses_frozen_lstm_and_shifted_window(cfg):
    p = HardwarePolicy(cfg, 'gated')
    try:
        f = nominal_feedback(p)
        measured_scene = scene(p, dynamic=True)
        p.measured_scene.update(measured_scene)
        p.set_goal(f, {'relative_translation_m': [0, 0, .02]})
        obs = p.observation(f, p.inspect(f))
        assert obs.shape == (130,) and p.env.dynamic_prediction_window_start_s == .2
        assert p.env.dynamic_prediction_times[-1] == pytest.approx(5/12, abs=1e-7)
        history = p.env.dynamic_position_history[0]
        assert 9. < history[0][0] < 10. and history[-1][0] == 10.
        future = p.env._predicted_obstacle_positions(0)
        center, half, knots = p.env._predicted_obstacle_envelope(0)
        assert future.shape == (4, 3) and knots.shape[0] >= 2
        assert np.isfinite(center).all() and np.all(half > 0.)
        action, info = p.decide(f, p.inspect(f), 0)
        assert np.isfinite(action).all() and info['gate_mode'] in (0, 1)
    finally:
        p.close()


def test_lqr_gain_and_handoff_keep_controller_histories(cfg):
    p = HardwarePolicy(cfg, 'base')
    try:
        lqr = HardwareLQR(cfg, p.training_motion)
        assert lqr.gain.shape == (6, 30) and 0 < lqr.radius < 1.
        assert lqr.manifest['simulator_gain_reused'] is False
        c = p.controller
        c.reset(np.full(6, cfg.neural.velocity))
        before = c._state_snapshot()
        lqr.enter(c)
        for old, new in zip(before, c._state_snapshot()):
            np.testing.assert_array_equal(old, new)
        q = np.zeros(6)
        c.begin_policy_step(q, q, .4)
        previous = c.previous_velocity.copy()
        for _ in range(60):
            lqr.update_profile(c)
            command = c.command(q, q, .008)
            assert np.max(np.abs(command.velocity-previous)) <= cfg.neural.acceleration*.008+1e-7
            previous = command.velocity.copy()
        assert lqr.ready
        np.testing.assert_allclose(c.velocity_limits, cfg.precision.velocity)
        np.testing.assert_allclose(c.acceleration_limits, cfg.precision.acceleration)
    finally:
        p.close()


def test_lqr_uses_measured_pose_error_and_local_joint_bounds(cfg):
    p = HardwarePolicy(cfg, 'base')
    try:
        f = nominal_feedback(p)
        empty = parse_scene(dict(format='ur5_obstacles_v1', mode='static', frame='ur_base', obstacles=[]), p.frames, cfg)
        p.measured_scene.update(empty)
        p.set_goal(f, {'relative_translation_m': [0, 0, .001]})
        lqr = HardwareLQR(cfg, p.training_motion)
        lqr.enter(p.controller)
        action = lqr.action(p, f, p.inspect(f))
        assert np.isfinite(action).all() and np.max(np.abs(action)) <= np.deg2rad(1.)+1e-9
        measured = p.inspect(f); measured['position_error_m'] = .021
        with pytest.raises(RuntimeError, match='local position'):
            lqr.action(p, f, measured)
    finally:
        p.close()


def test_fixed_training_home_cannot_be_redefined_in_hardware_config(cfg):
    with pytest.raises(ValueError, match='saved training initial'):
        HardwarePolicy(replace(cfg, home_joint_deg=(0., -90., 90., -90., -90., -120.)), 'base')
