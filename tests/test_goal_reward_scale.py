from config_helpers import load_unit_config
"""Reaching-only scaling never rescales proximity or physical contact costs."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.core.train_thesis_ppo import apply_resume_learning_rate_overrides
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import (
    reference_ppo_reward,
)
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM as REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('error', [0.0, .01, .5, 2.0])
def test_only_goal_component_is_scaled(error):
    kwargs = dict(reference_error=error, obstacle_clearances=(.01,),
                  obstacle_collision=True, self_collision=True,
                  environment_collision=True)
    original, original_fields = reference_ppo_reward(**kwargs)
    changed, fields = reference_ppo_reward(**kwargs, goal_reward_scale=.3)
    assert fields['r_goal'] == pytest.approx(.3 * original_fields['r_goal'])
    assert fields['r_goal_unscaled'] == original_fields['r_goal']
    assert changed - original == pytest.approx(-.7 * original_fields['r_goal'])
    for key in ('reference_obstacle_penalty', 'reference_collision_penalty',
                'reference_obstacle_collision_penalty',
                'reference_environment_collision_penalty',
                'reference_self_collision_penalty'):
        assert fields[key] == original_fields[key]


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf')])
def test_invalid_scale_fails_at_config_and_reward_boundaries(bad):
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    cfg['thesis']['reward']['reference_goal_reward_scale'] = bad
    with pytest.raises(ValueError, match='reference_goal_reward_scale'):
        validate_config(cfg)
    with pytest.raises(ValueError, match='goal reward scale'):
        reference_ppo_reward(reference_error=.01, goal_reward_scale=bad)


def test_current_configs_and_missing_field_use_unit_goal_scale():
    assert load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')['thesis']['reward']['reference_goal_reward_scale'] == 1.0
    assert load_unit_config()['thesis']['reward']['reference_goal_reward_scale'] == 1.0
    _, fields = reference_ppo_reward(reference_error=.1)
    assert fields['reference_goal_reward_scale'] == 1.0
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    cfg['thesis']['reward'].pop('reference_goal_reward_scale')
    env = ThesisHomotopyEnv(cfg)
    try:
        assert env.reward_parameters['reference_goal_reward_scale'] == 1.0
    finally:
        env.close()


def test_environment_scale_changes_reward_not_motion_or_plane_cost():
    results = []
    for scale in (1.0, .3):
        cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
        cfg['thesis']['reward']['reference_goal_reward_scale'] = scale
        env = ThesisHomotopyEnv(cfg)
        try:
            env.configure_episode('none', terminate_on_success=False)
            env.reset(seed=41001)
            contacts = dict(obstacle_collision=False, self_collision=False,
                            environment_collision=True)
            with patch.object(env, '_collision_events', return_value=contacts):
                _, reward, _, _, _, info = env.step(np.zeros(6, dtype=np.float32))
            results.append((reward, info, env.robot.joint_state_exact()[0]))
        finally:
            env.close()
    original, changed = results
    np.testing.assert_array_equal(original[2], changed[2])
    assert changed[1]['r_goal'] == pytest.approx(.3 * original[1]['r_goal'])
    assert original[1]['reference_environment_collision_penalty'] == 10.0
    assert changed[1]['reference_environment_collision_penalty'] == 10.0
    assert changed[1]['reference_obstacle_penalty'] == original[1]['reference_obstacle_penalty']
    assert changed[0] - original[0] == pytest.approx(-.7 * original[1]['r_goal'])


def test_explicit_resume_lrs_replace_only_optimizer_rates():
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['ppo']['hidden_dims'] = [16, 16]
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    agent.actor_optimizer.param_groups[0]['lr'] = 1.e-5
    agent.value_optimizer.param_groups[0]['lr'] = 1.728e-7
    state = deepcopy(agent.state_dict())
    restored = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    restored.load_state_dict(state)
    apply_resume_learning_rate_overrides(restored, actor_lr=None, critic_lr=None)
    assert restored.actor_optimizer.param_groups[0]['lr'] == 1.e-5
    assert restored.value_optimizer.param_groups[0]['lr'] == 1.728e-7
    apply_resume_learning_rate_overrides(restored, actor_lr=3.e-5, critic_lr=1.e-4)
    assert restored.configure_continuation_schedule() == (3.e-5, 1.e-4)
    restored._apply_learning_rate_schedule(0.0)
    assert restored.actor_optimizer.param_groups[0]['lr'] == pytest.approx(3.e-5)
    assert restored.value_optimizer.param_groups[0]['lr'] == pytest.approx(1.e-4)
    restored._apply_learning_rate_schedule(.5)
    assert restored.value_optimizer.param_groups[0]['lr'] == pytest.approx(5.5e-5)
    for name in ('actor', 'value'):
        for key, weight in state[name].items():
            torch.testing.assert_close(getattr(restored, name).state_dict()[key], weight, rtol=0, atol=0)
    torch.testing.assert_close(restored.actor_log_std.cpu(), state['actor_log_std'], rtol=0, atol=0)
