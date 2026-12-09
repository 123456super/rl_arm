"""Gate fine-tuning transfers learned decisions without resuming an old task."""
from copy import deepcopy
import runpy

import pytest
import torch

from rl_risk_sac.algorithms.gate_ppo import GatePPO, GatePPOSettings
from rl_risk_sac.risk.rl_gate import GATE_FORMAT


initialize_gate_weights = runpy.run_path('scripts/core/train_static_gate.py')['initialize_gate_weights']


def checkpoint():
    torch.manual_seed(41)
    source = GatePPO(dict(hidden=[16, 16]), GatePPOSettings())
    payload = dict(format=GATE_FORMAT, model=deepcopy(source.model.state_dict()),
                   model_config=source.model.model_config,
                   contract=dict(policy_sha256='old-policy', task_horizon_steps=100,
                                 dynamic_observation=dict(motion='one_way_linear')),
                   step=3000000)
    torch.manual_seed(42)
    target = GatePPO(dict(hidden=[16, 16]), GatePPOSettings())
    return payload, target


def test_gate_initialization_accepts_new_policy_and_keeps_fresh_optimizer_and_clock():
    payload, learner = checkpoint()
    expected = {**payload['contract'], 'policy_sha256': 'new-policy'}
    assert any(not torch.equal(v, payload['model'][k])
               for k, v in learner.model.state_dict().items())
    initialize_gate_weights(learner, payload, expected)
    assert all(torch.equal(v, payload['model'][k])
               for k, v in learner.model.state_dict().items())
    assert learner.updates == 0
    assert not learner.actor_optimizer.state and not learner.critic_optimizer.state
    assert expected['policy_sha256'] == 'new-policy'


@pytest.mark.parametrize('change', ['task', 'motion', 'model', 'nonfinite'])
def test_gate_initialization_rejects_incompatible_or_invalid_weights(change):
    payload, learner = checkpoint()
    expected = deepcopy(payload['contract'])
    if change == 'task':
        expected['task_horizon_steps'] = 50
    elif change == 'motion':
        expected['dynamic_observation']['motion'] = 'oscillating'
    elif change == 'model':
        payload['model_config'] = {**payload['model_config'], 'hidden': [32, 32]}
    else:
        next(iter(payload['model'].values())).fill_(float('nan'))
    with pytest.raises(ValueError, match='contract mismatch|nonfinite weights'):
        initialize_gate_weights(learner, payload, expected)
