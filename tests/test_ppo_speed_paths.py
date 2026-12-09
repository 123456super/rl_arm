"""Frozen Base reuse preserves bounded-policy likelihoods and gradients."""
from unittest.mock import patch

import pytest
import numpy as np
import torch
from torch.distributions import Normal

from test_bounded_residual_actions import config, observations
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM


@pytest.mark.parametrize('bounded', [True, False])
def test_deterministic_candidates_preserve_exact_actions_and_skip_critic(bounded):
    cfg = config()
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    if not bounded:
        agent.residual_action_limit = None
    x = observations(agent, 31)
    expected, _, _, policy = agent.act(x, deterministic=True)
    base = agent.predict_base_actions(x)
    with patch.object(agent, '_value_output', side_effect=AssertionError('unused Critic')):
        actual, candidates = agent.deterministic_candidates(x)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(candidates['residual_actions'], policy['residual_actions'])
    np.testing.assert_array_equal(candidates['base_actions'], base)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_log_probability_reuses_frozen_base_without_changing_gradients(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cfg = config()
    cfg['device'] = device
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    x = torch.as_tensor(observations(agent), device=device)
    _, _, _, sampled = agent.act(x.cpu().numpy())
    latent = torch.as_tensor(sampled['raw_actions'], device=device)
    scale = torch.as_tensor(sampled['std_scale'], device=device)
    parameters = agent._actor_parameters()
    with patch.object(agent.actor, 'forward', wraps=agent.actor.forward) as forward:
        actual = agent._log_prob(x, latent, scale)
    assert forward.call_count == 1
    actual_gradients = torch.autograd.grad(actual.sum(), parameters)
    distribution = agent._dist(x)
    original = Normal(distribution.mean, distribution.stddev * scale).log_prob(latent).sum(-1)
    base = torch.tanh(agent.actor(agent._base_actor_input(x))) * agent.action_limit
    original = original - agent._residual_log_jacobian(latent, base)
    expected_gradients = torch.autograd.grad(original.sum(), parameters)
    torch.testing.assert_close(actual, original, rtol=0., atol=0.)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0., atol=0.)
