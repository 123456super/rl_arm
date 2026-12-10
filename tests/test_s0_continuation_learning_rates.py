"""Loaded optimizers get new LR anchors without resetting weights or exploration."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('s0_resume_trainer', ROOT / 'scripts/core/train_thesis_ppo.py')
TRAINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINER)


def test_continuation_uses_new_lr_anchors_and_preserves_parameters():
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['ppo']['hidden_dims'] = [16, 16]
    cfg['ppo'].update(actor_lr=1.e-5, actor_lr_final=3.e-6,
                      actor_lr_min=3.e-6, critic_lr=3.e-5,
                      critic_lr_final=1.e-5)
    agent = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, cfg)
    before = [p.detach().clone() for p in agent._actor_parameters()]
    for group in agent.actor_optimizer.param_groups:
        group['lr'] = 1.e-5
    for group in agent.value_optimizer.param_groups:
        group['lr'] = 1.728e-7
    TRAINER.apply_resume_learning_rate_overrides(
        agent, actor_lr=cfg['ppo']['actor_lr'], critic_lr=cfg['ppo']['critic_lr'])
    agent.configure_continuation_schedule()
    for progress, expected in [(0., (1.e-5, 3.e-5)), (.5, (6.5e-6, 2.e-5)), (1., (3.e-6, 1.e-5))]:
        np.testing.assert_allclose(agent._apply_learning_rate_schedule(progress), expected, rtol=1.e-6)
    for old, new in zip(before, agent._actor_parameters(), strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)
    assert agent.actor_lr_min == pytest.approx(3.e-6)
