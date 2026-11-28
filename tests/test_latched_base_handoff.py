"""Episode-local one-way handoff; preserve reversible and full-policy ablations."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rl_risk_sac.algorithms.avoidance_ppo import AvoidancePPOAgent
from rl_risk_sac.algorithms.s0_ppo import S0PPOAgent
from rl_risk_sac.tasks.reference_reaching import compose_base_residual_action


def test_once_entered_25mm_does_not_reactivate_after_distance_increases():
    base = np.ones((2, 6), dtype=np.float32)
    residual = np.full_like(base, 2.)
    latch = np.zeros(2, dtype=bool)
    expected = ([1., 1.], [0., 1.], [0., 0.], [0., 0.])
    for distance, authority_expected in zip(([.08, .08], [.025, .04], [.09, .02], [.10, .10]), expected):
        action, authority = compose_base_residual_action(
            base, residual, distance, base_handoff_latched=latch)
        np.testing.assert_array_equal(authority, authority_expected)
        np.testing.assert_array_equal(action, base + authority[:, None] * residual)
        latch = authority == 0.


def test_async_environment_reset_clears_only_that_worker_and_not_policy_weights():
    base = np.ones((3, 6), dtype=np.float32)
    residual = np.ones_like(base)
    latch = np.array([True, True, False])
    # Worker 1 starts a new episode while worker 0 stays in the same one.
    latch[1] = False
    workers = [2, 0, 1]
    _, authority = compose_base_residual_action(base[workers], residual[workers],
                                               [.10, .10, .10], base_handoff_latched=latch[workers])
    np.testing.assert_array_equal(authority, [1., 0., 1.])
    latch[workers] = authority == 0.
    np.testing.assert_array_equal(latch, [True, False, False])


def test_historical_cutoff_is_reversible_if_no_latch_is_supplied():
    base = np.ones((1, 6), dtype=np.float32)
    residual = np.ones_like(base)
    for distance, expected in ((.025, 0.), (.10, 1.)):
        _, authority = compose_base_residual_action(base, residual, distance)
        np.testing.assert_array_equal(authority, [expected])


def test_explicit_full_residual_bypasses_prior_latch():
    base = np.ones((1, 6), dtype=np.float32)
    residual = np.ones_like(base)
    action, authority = compose_base_residual_action(base, residual, .01,
        residual_cutoff_position_m=None, base_handoff_latched=np.array([True]))
    np.testing.assert_array_equal(authority, [1.])
    np.testing.assert_array_equal(action, base + residual)


@pytest.mark.parametrize('latch', [np.array([0, 1]), np.zeros(3, dtype=bool)])
def test_invalid_latch_mask_is_rejected(latch):
    with pytest.raises(ValueError, match='base_handoff_latched'):
        compose_base_residual_action(np.zeros((2, 6)), np.zeros((2, 6)), .1,
                                     base_handoff_latched=latch)


def test_deployment_returns_latch_without_hidden_agent_batch_state():
    total = np.full((2, 6), .3, dtype=np.float32)
    residual = np.full_like(total, .2)
    agent = SimpleNamespace(act=Mock(return_value=(total, np.zeros(2), np.zeros(2),
                                                   {'residual_actions': residual})))
    action, _, _, policy = AvoidancePPOAgent.act_for_deployment(
        agent, np.zeros((2, 1)), np.array([.1, .1]),
        base_handoff_latched=np.array([True, False]))
    np.testing.assert_allclose(action[0], .1)
    np.testing.assert_allclose(action[1], .3)
    np.testing.assert_array_equal(policy['base_handoff_latched'], [True, False])
    assert not hasattr(agent, 'base_handoff_latched')


def test_s0_deployment_accepts_common_latch_argument_without_changing_action():
    action = np.full((1, 6), .03, dtype=np.float32)
    agent = SimpleNamespace(act=Mock(return_value=(action, np.zeros(1), np.zeros(1), {})))
    actual, _, _, policy = S0PPOAgent.act_for_deployment(
        agent, np.zeros((1, 29)), [.1], base_handoff_latched=np.array([True]))
    np.testing.assert_array_equal(actual, action)
    np.testing.assert_array_equal(policy['base_handoff_latched'], [False])
