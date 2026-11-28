"""Evaluation-only, reversible weights using paired envelope predictions."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from rl_risk_sac.tasks.reference_reaching import (
    REFERENCE_BASE_OBSERVATION_DIM,
    base_predicted_envelope_clearances,
    base_predicted_effective_clearance,
    bidirectional_action_weights,
    compose_bidirectional_action,
    reference_ppo_observation_dim,
)


def actions(n=1):
    base = np.full((n, 6), .02, dtype=np.float32)
    return base, -2 * base


def test_safe_far_from_goal_preserves_full_original_sum():
    base, residual = actions()
    current = np.full((1, 8), .12)
    predicted = current - .01
    bw, rw = bidirectional_action_weights(base, residual, current, predicted, np.array([.3]))
    np.testing.assert_array_equal(bw, [1.])
    np.testing.assert_array_equal(rw, [1.])
    np.testing.assert_array_equal(bw[:, None] * base + rw[:, None] * residual, base + residual)


def test_small_fixed_or_improving_gap_never_reduces_base():
    base, residual = actions(2)
    current = np.full((2, 8), .02)
    predicted = current + np.array([[0.], [.01]])
    bw, rw = bidirectional_action_weights(base, residual, current, predicted, np.array([.04, .04]))
    np.testing.assert_array_equal(bw, [1., 1.])
    np.testing.assert_array_equal(rw, [1., 1.])


def test_small_worsening_gap_reduces_base_but_keeps_full_residual():
    base, residual = actions()
    current = np.full((1, 8), .15)
    predicted = current.copy()
    current[0, 4], predicted[0, 4] = .04, .03
    bw, rw = bidirectional_action_weights(base, residual, current, predicted, np.array([.04]))
    np.testing.assert_allclose(bw, [.25])
    np.testing.assert_array_equal(rw, [1.])


def test_closing_gate_is_continuous_and_does_not_mix_envelopes():
    base, residual = actions(3)
    current = np.full((3, 8), .2)
    predicted = current.copy()
    # Envelope 0 is close but fixed; envelope 1 closes, but stays safe.
    current[0, 0] = predicted[0, 0] = .01
    predicted[0, 1] = .10
    # Half the 5mm closing range gives half risk at a 30mm endpoint.
    current[1, 0], predicted[1, 0] = .0325, .03
    current[2, 0], predicted[2, 0] = .0300001, .03
    bw, _ = bidirectional_action_weights(base, residual, current, predicted, np.full(3, .2))
    np.testing.assert_allclose(bw[:2], [1., .625], atol=1.e-6)
    assert bw[2] > .99999


def test_near_goal_safe_region_limits_residual_not_base():
    base, residual = actions()
    current = np.full((1, 8), .12)
    bw, rw = bidirectional_action_weights(base, residual, current, current, np.array([.04]))
    np.testing.assert_array_equal(bw, [1.])
    np.testing.assert_allclose(rw, [.125])
    np.testing.assert_allclose(np.linalg.norm(rw[:, None] * residual, axis=-1),
                               .25 * np.linalg.norm(base, axis=-1))


def test_weights_restore_when_risk_or_goal_changes_without_hidden_latch():
    base, residual = actions()
    safe = np.full((1, 8), .12)
    near = np.full((1, 8), .04)
    bw0, rw0 = bidirectional_action_weights(base, residual, safe, safe, np.array([.04]))
    bw1, rw1 = bidirectional_action_weights(base, residual, near, near - .01, np.array([.04]))
    bw2, rw2 = bidirectional_action_weights(base, residual, safe, safe, np.array([.3]))
    np.testing.assert_allclose([bw0[0], rw0[0], bw1[0], rw1[0], bw2[0], rw2[0]],
                               [1., .125, .25, 1., 1., 1.])


def test_zero_actions_are_finite_and_inputs_not_modified():
    base = np.zeros((1, 6), dtype=np.float32)
    current = np.full((1, 8), .12)
    bw, rw = bidirectional_action_weights(base, base.copy(), current, current.copy(), np.array([.04]))
    assert np.isfinite(bw).all() and np.isfinite(rw).all()
    np.testing.assert_array_equal(base, np.zeros((1, 6)))
    np.testing.assert_array_equal(current, np.full((1, 8), .12))


def test_predictor_extraction_ignores_padding_and_fixed_plane_pair():
    raw = reference_ppo_observation_dim(3, 11)
    obs = np.zeros((1, raw + 8), dtype=np.float32)
    tokens = obs[:, REFERENCE_BASE_OBSERVATION_DIM:REFERENCE_BASE_OBSERVATION_DIM + 33].reshape(1, 3, 11)
    tokens[:, 0, :8] = .10 / .20
    tokens[:, 1, :8] = .15 / .20
    tokens[:, 1, 0] = -10.
    tokens[:, 2, :8] = -10.
    obs[:, REFERENCE_BASE_OBSERVATION_DIM + 33:raw] = [1., 1., 0.]
    obs[:, raw + 4] = -.04 / .20
    mask = np.array([False] + [True] * 7)
    current, predicted = base_predicted_envelope_clearances(
        obs, max_obstacles=3, feature_dim=11, plane_clearance_enabled=mask)
    np.testing.assert_allclose(current, np.full((1, 8), .10))
    np.testing.assert_allclose(predicted[0, 4], .06, atol=1.e-7)
    np.testing.assert_allclose(base_predicted_effective_clearance(
        obs, max_obstacles=3, feature_dim=11, plane_clearance_enabled=mask), [.06], atol=1.e-7)


@pytest.mark.parametrize('settings', [
    {'base_min_weight': 0.}, {'base_min_weight': 1.1},
    {'base_risk_m': .08}, {'base_closing_full_m': 0.},
    {'base_full_m': float('nan')}, {'residual_base_ratio': 1.},
    {'goal_full_m': .2},
])
def test_bad_settings_fail_explicitly(settings):
    base, residual = actions()
    gaps = np.full((1, 8), .1)
    with pytest.raises(ValueError):
        bidirectional_action_weights(base, residual, gaps, gaps, np.array([.04]), **settings)


def test_invalid_shape_or_nonfinite_gap_rejected():
    base, residual = actions()
    for gaps in (np.full((1, 7), .1), np.full((1, 8), np.nan)):
        with pytest.raises(ValueError):
            bidirectional_action_weights(base, residual, gaps, gaps, np.array([.04]))


def test_cli_rejects_incompatible_base_only_before_loading_checkpoint(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        'bidirectional_evaluator_test',
        Path(__file__).resolve().parents[1] / 'scripts/core/evaluate_thesis_ppo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--checkpoint', 'does_not_exist.pt',
        '--output', 'unused.json', '--residual-handoff-mode', 'bidirectional', '--base-only'])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


def test_combined_mode_matches_bidirectional_before_goal_handoff():
    base, residual = actions(2)
    current = np.full((2, 8), .04)
    predicted = current - .01
    goal = np.array([.20, .06])
    bw, rw = bidirectional_action_weights(base, residual, current, predicted, goal)
    action, actual_bw, actual_rw, latch = compose_bidirectional_action(
        base, residual, current, predicted, goal, residual_cutoff_position_m=.05,
        base_handoff_latched=np.zeros(2, dtype=bool))
    np.testing.assert_array_equal(actual_bw, bw)
    np.testing.assert_array_equal(actual_rw, rw)
    np.testing.assert_array_equal(action, bw[:, None] * base + rw[:, None] * residual)
    np.testing.assert_array_equal(latch, [False, False])


def test_handoff_overrides_risk_and_restores_full_base_even_after_leaving_goal():
    base, residual = actions()
    current = np.full((1, 8), .04)
    predicted = current - .01
    latch = np.zeros(1, dtype=bool)
    for goal in (.05, .20):
        action, bw, rw, latch = compose_bidirectional_action(
            base, residual, current, predicted, np.array([goal]),
            residual_cutoff_position_m=.05, base_handoff_latched=latch)
        np.testing.assert_array_equal(action, base)
        np.testing.assert_array_equal(bw, [1.])
        np.testing.assert_array_equal(rw, [0.])
        np.testing.assert_array_equal(latch, [True])


def test_async_reset_of_combined_latch_does_not_affect_other_workers():
    base, residual = actions(3)
    current = np.full((3, 8), .04)
    predicted = current - .01
    latch = np.array([True, True, False])
    latch[1] = False  # Worker 1 resets; worker 0 stays latched.
    workers = [2, 0, 1]
    action, bw, rw, updated = compose_bidirectional_action(
        base[workers], residual[workers], current[workers], predicted[workers], np.full(3, .20),
        residual_cutoff_position_m=.05, base_handoff_latched=latch[workers])
    np.testing.assert_allclose(bw, [.25, 1., .25])
    np.testing.assert_array_equal(rw, [1., 0., 1.])
    np.testing.assert_array_equal(updated, [False, True, False])
    np.testing.assert_array_equal(latch, [True, False, False])
    np.testing.assert_array_equal(action[1], base[0])


def test_zero_residual_weight_is_not_a_goal_handoff():
    base = np.zeros((1, 6), dtype=np.float32)
    residual = np.full_like(base, .02)
    current = np.full((1, 8), .12)
    _, bw, rw, latch = compose_bidirectional_action(
        base, residual, current, current, np.array([.06]),
        residual_cutoff_position_m=.05, base_handoff_latched=np.zeros(1, dtype=bool))
    np.testing.assert_array_equal(bw, [1.])
    np.testing.assert_array_equal(rw, [0.])
    np.testing.assert_array_equal(latch, [False])


def test_no_cutoff_still_matches_original_reversible_mode_exactly():
    base, residual = actions()
    current = np.full((1, 8), .04)
    predicted = current - .01
    bw, rw = bidirectional_action_weights(base, residual, current, predicted, np.array([.04]))
    action, actual_bw, actual_rw, latch = compose_bidirectional_action(
        base, residual, current, predicted, np.array([.04]))
    np.testing.assert_array_equal(action, bw[:, None] * base + rw[:, None] * residual)
    np.testing.assert_array_equal(actual_bw, bw)
    np.testing.assert_array_equal(actual_rw, rw)
    np.testing.assert_array_equal(latch, [False])


@pytest.mark.parametrize('cutoff', [0., -.05, float('nan'), float('inf')])
def test_combined_cutoff_requires_positive_finite_distance(cutoff):
    base, residual = actions()
    current = np.full((1, 8), .12)
    with pytest.raises(ValueError):
        compose_bidirectional_action(base, residual, current, current, np.array([.04]),
                                     residual_cutoff_position_m=cutoff)
