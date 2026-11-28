"""The 10M continuation changes LRs, not rewards/controller or mature sampling."""
from pathlib import Path

import numpy as np
import pytest

from scripts.core.train_thesis_ppo import policy_sampling_fraction
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_continuation_preserves_environment_and_sets_small_lr_endpoints():
    old = load_config(ROOT / 'configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml')
    new = load_config(ROOT / 'configs/experiments/paper_s1_margin30_process_newbase6m_extend10m.yaml')
    assert old['robot'] == new['robot']
    assert old['thesis'] == new['thesis']
    assert new['train']['total_steps'] == 10000000
    assert new['train']['resume_episode_fraction_min'] == 1.
    new['device'] = 'cpu'
    new['device_selection']['print_summary'] = False
    new['ppo']['hidden_dims'] = [16, 16]
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, new)
    agent.configure_continuation_schedule()
    for progress, expected in ((0., (2.e-5, 6.e-5)), (.5, (1.15e-5, 3.5e-5)), (1., (3.e-6, 1.e-5))):
        np.testing.assert_allclose(agent._apply_learning_rate_schedule(progress), expected)


def test_larger_budget_does_not_reenter_averaging_when_explicitly_preserved():
    assert policy_sampling_fraction(50000, 10000000, 100) == .5
    assert policy_sampling_fraction(50000, 10000000, 100, minimum=1.) == 1.
    assert policy_sampling_fraction(100, 10000000, 100, minimum=0.) == .001


@pytest.mark.parametrize('minimum', [-1., 1.1, float('nan')])
def test_invalid_sampling_floor_fails(minimum):
    with pytest.raises(ValueError):
        policy_sampling_fraction(50000, 10000000, 100, minimum=minimum)
