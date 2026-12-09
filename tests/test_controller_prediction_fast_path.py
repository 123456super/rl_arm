"""Fast predictions must match the original sequential servo integration."""

from unittest.mock import patch

import numpy as np
import pytest

from rl_risk_sac.envs.joint_motion_controller import BoundedJointMotionController


def controller(acceleration=130., smoothing=True, speed=30., gain=3.):
    return BoundedJointMotionController(
        joint_velocity_limits=np.deg2rad(np.full(6, speed)),
        joint_acceleration_limits=np.deg2rad(np.full(6, acceleration)),
        position_gain=gain, position_tolerance=.0005,
        trajectory_smoothing_enabled=smoothing,
        butterworth_cutoff_hz=.5, quintic_blend_duration_s=.4,
    )


def sequential_prediction(c, q, target, dt, updates):
    position = np.asarray(q, dtype=np.float64).copy()
    snapshot = c._state_snapshot()
    try:
        if c.trajectory_smoothing_enabled:
            c.begin_policy_step(position, target, dt * updates)
        for _ in range(updates):
            position += c.command(position, target, dt).velocity.astype(np.float64) * dt
        return position
    finally:
        c._restore_state(snapshot)


@pytest.mark.parametrize('acceleration,smoothing,speed,gain', [
    (20., True, 10., 1.), (20., True, 10., 3.),
    (40., True, 30., 3.), (130., True, 30., 3.),
    (130., False, 30., 3.),
])
@pytest.mark.parametrize('dt,updates', [(.008, 1), (.008, 50), (.008, 67), (.01, 25)])
def test_fast_and_fallback_match_sequential_with_exact_rounding(acceleration, smoothing, speed, gain, dt, updates):
    rng = np.random.default_rng(11001)
    c = controller(acceleration, smoothing, speed, gain)
    for _ in range(5):
        q = rng.uniform(-2., 2., 6)
        # Warm history is intentionally not zero and includes direction changes.
        for _ in range(2):
            target = q + rng.uniform(-np.deg2rad(9), np.deg2rad(9), 6)
            c.begin_policy_step(q, target, .4)
            for _ in range(50):
                q += c.command(q, target, .008).velocity.astype(np.float64) * .008
        target = q + rng.uniform(-np.deg2rad(9), np.deg2rad(9), 6)
        before = c._state_snapshot()
        q_before, target_before = q.copy(), target.copy()
        expected = sequential_prediction(c, q, target, dt, updates)
        actual = c.predict_reachable_position(q, target, dt, updates)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(q, q_before)
        np.testing.assert_array_equal(target, target_before)
        for left, right in zip(before, c._state_snapshot(), strict=True):
            np.testing.assert_array_equal(left, right)


def test_no_limit_prediction_skips_all_fifty_command_calls():
    c = controller()
    q = np.zeros(6); target = np.full(6, np.deg2rad(3))
    expected = sequential_prediction(c, q, target, .008, 50)
    with patch.object(c, 'command', side_effect=AssertionError('fast path must not loop')):
        np.testing.assert_array_equal(c.predict_reachable_position(q, target, .008, 50), expected)


def test_one_acceleration_limited_joint_forces_exact_sequential_fallback():
    c = controller()
    c.acceleration_limits[0] = np.deg2rad(20.)
    c.reset(np.full(6, np.deg2rad(30.)))
    q = np.zeros(6); target = np.full(6, -np.deg2rad(9.))
    expected = sequential_prediction(c, q, target, .008, 50)
    with patch.object(c, 'command', wraps=c.command) as command:
        np.testing.assert_array_equal(c.predict_reachable_position(q, target, .008, 50), expected)
        assert command.call_count == 50


@pytest.mark.parametrize('target', [0., .0005, -.0005, .0005 - 1.e-12, .0005 + 1.e-12])
def test_tolerance_boundary_still_matches_original(target):
    c = controller()
    q = np.zeros(6); goal = np.full(6, target)
    np.testing.assert_array_equal(c.predict_reachable_position(q, goal, .008, 50),
                                  sequential_prediction(c, q, goal, .008, 50))


@pytest.mark.parametrize('updates', [0, -1, 2.5])
def test_invalid_tick_counts_are_still_rejected(updates):
    c = controller()
    with pytest.raises(ValueError, match='positive integer'):
        c.predict_reachable_position(np.zeros(6), np.ones(6), .008, updates)


def test_scalar_blend_and_cached_ticks_match_original_numpy_clipping():
    from rl_risk_sac.envs.joint_motion_controller import _blend_tick
    def original(s):
        s = float(np.clip(s, 0., 1.))
        return 6. * s**5 - 15. * s**4 + 10. * s**3
    for s in [-np.inf, -1., -0., 0., .2, .9999999, 1., np.inf, np.nan]:
        np.testing.assert_array_equal(BoundedJointMotionController._quintic_smoothstep(s), original(s))
    for dt, duration in [(.008, .4), (.01, .23), (.003, .1)]:
        elapsed = 0.
        for _ in range(150):
            expected = min(elapsed + dt, duration)
            actual, alpha = _blend_tick(elapsed, dt, duration)
            assert actual == expected
            assert alpha == original(expected / duration)
            elapsed = actual
