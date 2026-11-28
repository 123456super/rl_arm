"""Evaluation-only clearance attenuation without changing the Base or latch."""
import numpy as np
import pytest

from rl_risk_sac.tasks.reference_reaching import (
    REFERENCE_BASE_OBSERVATION_DIM,
    base_predicted_effective_clearance,
    clearance_limited_residual_scale,
    compose_base_residual_action,
    reference_ppo_observation_dim,
)


def test_near_transition_and_far_preserve_direction_and_bound_cancellation():
    base = np.full((3, 6), .02, dtype=np.float32)
    residual = -2 * base
    scale = clearance_limited_residual_scale(base, residual, np.array([.05, .065, .08]))
    np.testing.assert_allclose(scale, [1., .5625, .125], atol=1.e-7)
    action = base + scale[:, None] * residual
    np.testing.assert_allclose(action[0], -base[0])
    np.testing.assert_allclose(action[2], .75 * base[2])
    assert np.linalg.norm(scale[2] * residual[2]) <= .250001 * np.linalg.norm(base[2])


def test_already_small_residual_unchanged_zero_base_and_zero_residual_finite():
    base = np.ones((3, 6), dtype=np.float32)
    base[1] = 0
    residual = .1 * np.ones_like(base)
    residual[2] = 0
    scale = clearance_limited_residual_scale(base, residual, np.full(3, .1))
    np.testing.assert_array_equal(scale, [1., 0., 1.])


def test_goal_gate_leaves_early_avoidance_unchanged_and_smoothly_enables_limit():
    base = np.full((5, 6), .02, dtype=np.float32)
    residual = -2 * base
    gap = np.full(5, .10)
    goal = np.array([.60, .10, .0875, .075, .03])
    scale = clearance_limited_residual_scale(base, residual, gap, goal_distance_m=goal)
    np.testing.assert_allclose(scale, [1., 1., .5625, .125, .125], atol=1.e-7)
    np.testing.assert_array_equal(base[:2] + scale[:2, None] * residual[:2],
                                  (base + residual)[:2])
    global_scale = clearance_limited_residual_scale(base, residual, gap)
    np.testing.assert_array_equal(scale[3:], global_scale[3:])


def test_near_goal_does_not_reduce_avoidance_when_clearance_is_small():
    base = np.ones((3, 6), dtype=np.float32)
    residual = -2 * base
    scale = clearance_limited_residual_scale(base, residual, np.array([-.01, .03, .05]),
                                             goal_distance_m=np.full(3, .04))
    np.testing.assert_array_equal(scale, np.ones(3))


def test_leaving_goal_convergence_region_restores_residual_without_latching():
    base = np.ones((1, 6), dtype=np.float32)
    residual = -2 * base
    for goal, expected in ((.07, .125), (.12, 1.)):
        scale = clearance_limited_residual_scale(base, residual, np.array([.1]),
                                                 goal_distance_m=np.array([goal]))
        np.testing.assert_allclose(scale, [expected])


@pytest.mark.parametrize('goal,full,start', [([-.1], .075, .10), ([float('nan')], .075, .10),
                                           ([.1, .2], .075, .10), ([.1], .10, .075)])
def test_invalid_goal_gate_is_rejected(goal, full, start):
    with pytest.raises(ValueError, match='goal gate'):
        clearance_limited_residual_scale(np.zeros((1, 6)), np.zeros((1, 6)), np.array([.1]),
                                         goal_distance_m=np.array(goal),
                                         goal_full_m=full, goal_start_m=start)


def test_gate_does_not_override_one_way_goal_handoff():
    base = np.full((1, 6), .02, dtype=np.float32)
    residual = -2 * base
    latch = np.zeros(1, dtype=bool)
    for goal in [.02, .10]:
        _, authority = compose_base_residual_action(base, residual, goal,
                                                   base_handoff_latched=latch)
        latch = authority == 0
        scale = clearance_limited_residual_scale(base, residual, np.array([-.01]))
        np.testing.assert_array_equal(base + (authority * scale)[:, None] * residual, base)
        assert latch[0]


def test_current_plus_predicted_gap_respects_masks_units_and_plane_exclusion():
    raw_dim = reference_ppo_observation_dim(3, 11)
    obs = np.zeros((2, raw_dim + 8), dtype=np.float32)
    start = REFERENCE_BASE_OBSERVATION_DIM
    rows = obs[:, start:start + 33].reshape(2, 3, 11)
    rows[:, 0, :8] = .10 / .20
    rows[:, 1, :8] = .15 / .20
    rows[:, 1, 0] = -1.  # Fixed envelope/plane pair must not determine risk.
    rows[:, 2, :8] = -10.  # Inactive padding must not determine risk.
    obs[:, start + 33:start + 36] = [1., 1., 0.]
    obs[0, raw_dim + 4] = -.04 / .20
    # Increasing predicted clearance cannot erase the current small gap.
    obs[1, raw_dim:] = .03 / .20
    plane_mask = np.array([False] + [True] * 7)
    gap = base_predicted_effective_clearance(obs, max_obstacles=3, feature_dim=11,
                                            plane_clearance_enabled=plane_mask)
    np.testing.assert_allclose(gap, [.06, .10], atol=1.e-7)


@pytest.mark.parametrize('full,limited,ratio', [(.08, .05, .25), (.05, .08, 1.),
                                               (.05, .08, float('nan'))])
def test_invalid_limiter_settings_fail(full, limited, ratio):
    with pytest.raises(ValueError):
        clearance_limited_residual_scale(np.zeros((1, 6)), np.zeros((1, 6)), np.array([.1]),
                                         full_m=full, limited_m=limited, safe_base_ratio=ratio)
