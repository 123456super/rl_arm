"""Controller-aware eight-envelope predictions, without joint gradients."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config, validate_config

CONFIG = Path(__file__).resolve().parents[1] / 'configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml'


def config():
    cfg = load_config(CONFIG)
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['ppo'].update(epochs=1, minibatch_size=4)
    return cfg


def test_current_config_has_58d_residual_74d_critic_and_unchanged_base():
    cfg = config()
    assert cfg['thesis']['observation']['base_clearance_prediction'] is True
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    assert agent.residual_actor[0].in_features == 58
    assert agent.value[0].in_features == 74
    assert agent.actor[0].in_features == 34
    assert agent.obs_dim == REFERENCE_PPO_OBSERVATION_DIM + 8
    assert agent.state_dict()['base_clearance_prediction_dim'] == 8
    assert 'gradient' not in agent.policy_contract
    with pytest.raises(ValueError, match='prepared observations'):
        agent.act(np.zeros((1, REFERENCE_PPO_OBSERVATION_DIM), dtype=np.float32))


def test_prediction_columns_reach_residual_and_critic_but_not_base():
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    obs = torch.randn(2, agent.obs_dim, requires_grad=True)
    captured = {}
    handles = [
        agent.residual_actor.register_forward_pre_hook(
            lambda _m, args: captured.update(residual=args[0])),
        agent.value.register_forward_pre_hook(
            lambda _m, args: captured.update(value=args[0])),
    ]
    try:
        agent._policy_components(obs)
        agent._value_output(obs)
        for name in ('residual', 'value'):
            torch.testing.assert_close(captured[name][:, -8:], obs[:, -8:])
        changed = obs.detach().clone()
        changed[:, -8:] += 1
        torch.testing.assert_close(agent._base_actor_input(obs), agent._base_actor_input(changed))
        (agent._actor_output(obs).sum() + agent._value_output(obs).sum()).backward()
        assert obs.grad[:, -8:].abs().sum() > 0
        assert all(p.grad is None for p in agent.actor.parameters())
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize('stage', ['s0', 's1'])
def test_s0_and_prediction_free_contracts_do_not_query_geometry(stage):
    cfg = config()
    cfg['thesis']['stage'] = stage
    cfg['thesis']['observation']['base_clearance_prediction'] = stage == 's0'
    dimension = S0_OBSERVATION_DIM if stage == 's0' else REFERENCE_PPO_OBSERVATION_DIM
    agent = ThesisPPOAgent(dimension, 6, cfg)
    env = Mock()
    raw = np.zeros((2, dimension), dtype=np.float32)
    np.testing.assert_array_equal(agent.prepare_observations(raw, env), raw)
    agent.act(raw)
    assert not env.mock_calls


def test_parallel_predictions_match_worker_rows_and_reject_invalid_shape():
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    raw = np.zeros((3, REFERENCE_PPO_OBSERVATION_DIM), dtype=np.float32)
    # Last eight raw columns are obstacle-presence masks. Two rows contain an
    # external obstacle and plane; row 1 has only the plane and needs no query.
    raw[:, -1] = 1
    raw[[0, 2], -2] = 1
    pool = Mock()
    pool.base_clearance_changes_many.return_value = {
        7: np.arange(8, dtype=np.float32), 3: -np.arange(8, dtype=np.float32),
    }
    prepared = agent.prepare_observations(raw, pool, worker_indices=(7, 9, 3))
    assert set(pool.base_clearance_changes_many.call_args.args[0]) == {7, 3}
    np.testing.assert_array_equal(prepared[0, -8:], np.arange(8))
    np.testing.assert_array_equal(prepared[1, -8:], np.zeros(8))
    np.testing.assert_array_equal(prepared[2, -8:], -np.arange(8))
    pool.base_clearance_changes_many.return_value[7] = np.array([1.])
    with pytest.raises(RuntimeError, match='exactly eight'):
        agent.prepare_observations(raw, pool, worker_indices=(7, 9, 3))


def test_live_predictions_are_repeatable_and_preserve_controller_and_rng():
    cfg = config()
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('static')
        raw, _ = env.reset(seed=41869)
        agent = ThesisPPOAgent(len(raw), 6, cfg)
        # Establish a nonzero filter/acceleration history first.
        raw, *_ = env.step(np.full(6, .01, dtype=np.float32))
        q_before = env.robot.joint_state_exact()
        controller_before = env.motion_controller._state_snapshot()
        rng_before = deepcopy(env.rng.bit_generator.state)
        expected = env.base_clearance_changes(agent.predict_base_actions(raw[None])[0])
        prepared = agent.prepare_observations(raw[None], env)
        np.testing.assert_array_equal(prepared[0, -8:], expected)
        np.testing.assert_array_equal(agent.prepare_observations(raw[None], env), prepared)
        for before, after in zip(q_before, env.robot.joint_state_exact(), strict=True):
            np.testing.assert_array_equal(before, after)
        for before, after in zip(controller_before, env.motion_controller._state_snapshot(), strict=True):
            np.testing.assert_array_equal(before, after)
        assert env.rng.bit_generator.state == rng_before
        assert not hasattr(env, 'nearest_clearance_gradient')
        # Deployment retains the existing 25 mm handoff.
        action, _, _, policy = agent.act_for_deployment(prepared, np.array([.02]))
        np.testing.assert_allclose(action, policy['base_actions'])
    finally:
        env.close()


def test_real_pool_rollout_cached_predictions_update_and_checkpoint_roundtrip():
    cfg = config()
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    rows = []
    with ParallelThesisEnvPool(cfg, [41869]) as pool:
        raw = pool.reset_many({0: {'scene': 'static'}}, seeds={0: 41869})[0][0][None]
        for _ in range(4):
            obs = agent.prepare_observations(raw, pool)
            action, logp, values, policy = agent.act(obs)
            rows.append((obs[0].copy(), policy['raw_actions'][0], logp[0], values[0], policy['std_scale'][0]))
            raw = pool.step_many({0: action[0]})[0][0][None]
    batch = {key: np.array([row[i] for row in rows]) for key, i in (
        ('obs', 0), ('actions', 1), ('logp', 2), ('std_scale', 4),
    )}
    batch['advantages'] = np.linspace(-1., 1., 4, dtype=np.float32)
    batch['returns'] = np.array([row[3] for row in rows]) + .1
    # Updating must use only cached columns; no environment is available here.
    metrics = agent.update(batch, progress=0.)
    assert metrics['optimizer_steps'] == metrics['critic_optimizer_steps'] == 1
    restored = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    restored.load_state_dict(agent.state_dict())
    torch.testing.assert_close(
        agent._policy_components(torch.from_numpy(batch['obs']))[0],
        restored._policy_components(torch.from_numpy(batch['obs']))[0],
    )
    cfg['thesis']['observation']['base_clearance_prediction'] = False
    old = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    with pytest.raises(ValueError, match='incompatible checkpoint'):
        agent.load_state_dict(old.state_dict())


def test_frozen_s0_checkpoint_remains_reusable():
    cfg = config()
    cfg['thesis']['stage'] = 's0'
    source = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, cfg)
    cfg['thesis']['stage'] = 's1'
    target = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    target.replace_base_actor_from_s0_checkpoint(source.state_dict())
    for name, parameter in source.actor.state_dict().items():
        torch.testing.assert_close(parameter, target.actor.state_dict()[name])


def test_prediction_config_rejects_non_boolean():
    cfg = config()
    cfg['thesis']['observation']['base_clearance_prediction'] = 'false'
    with pytest.raises(ValueError, match='base_clearance_prediction'):
        validate_config(cfg)
