"""S0 and avoidance share update mathematics, never task-specific networks."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.algorithms.s0_ppo import S0PPOAgent, PlaneValueEncoder
from rl_risk_sac.algorithms.avoidance_ppo import AvoidancePPOAgent
from rl_risk_sac.algorithms.networks import mlp, ObstacleSetEncoder
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM, S0_STATE_DIM, build_s0_observation
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(stage='s0'):
    c = load_config(ROOT/'configs/experiments/paper_s0_cb31_10deg_kp3_h100_from_old_base3m.yaml')
    c['device'] = 'cpu'
    c['device_selection']['print_summary'] = False
    c['thesis']['stage'] = stage
    c['ppo'].update(hidden_dims=[16, 16], epochs=1, minibatch_size=8)
    return c


def old_s0():
    """The former S0 architecture, including actual padded first-layer weights."""
    actor = mlp(66, [16, 16], 6, activation='tanh')
    value = mlp(66, [16, 16], 1, activation='tanh')
    encoder = ObstacleSetEncoder(11, 8, 32, 32)
    state = dict(stage='s0', reference_ppo=True, policy_contract='ppo_envelope8_clearance_direction_nodelta_nopose_noqdot_noscalar_v23',
                 obs_dim=130, max_obstacles=8, obstacle_feature_dim=11,
                 obstacle_feature_mode='clearance_direction', obstacle_encoding_dim=32,
                 actor=actor.state_dict(), value=value.state_dict(),
                 value_obstacle_encoder=encoder.state_dict(),
                 actor_log_std=torch.full((6,), -3.), actor_std_ema=np.exp(-3.),
                 action_std_lr_reference=.06)
    return actor, value, encoder, state


def test_s0_has_no_avoidance_modules_or_checkpoint_fields():
    c = config()
    del c['thesis']['observation']
    agent = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, c)
    assert isinstance(agent, S0PPOAgent)
    assert not isinstance(agent, AvoidancePPOAgent)
    assert S0_OBSERVATION_DIM == 39
    assert agent.actor[0].in_features == 60
    assert agent.value[0].in_features == 60
    for name in ['residual_actor', 'actor_obstacle_encoder', 'value_obstacle_encoder',
                 'max_obstacles', 'obstacle_feature_mode', 'base_clearance_prediction_dim']:
        assert not hasattr(agent, name)
        assert name not in agent.state_dict()
    assert not any(isinstance(m, ObstacleSetEncoder) for m in agent._value_modules().values())


def test_s0_checkpoint_does_not_depend_on_avoidance_configuration():
    a = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    c = config()
    c['thesis']['observation']['obstacle_set'].update(max_obstacles=15, output_dim=7, feature_mode='route_geometry')
    c['thesis']['observation']['base_clearance_prediction'] = True
    b = S0PPOAgent(S0_OBSERVATION_DIM, 6, c)
    b.load_state_dict(a.state_dict())
    obs = np.random.default_rng(4).normal(size=(8, S0_OBSERVATION_DIM)).astype(np.float32)
    np.testing.assert_array_equal(a.act(obs, deterministic=True)[0], b.act(obs, deterministic=True)[0])


def test_legacy_s0_is_rejected_without_mutating_current_model():
    _, _, _, state = old_s0()
    new = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    before = deepcopy(new.state_dict())
    with pytest.raises(ValueError, match='incompatible S0 checkpoint'):
        load_policy_for_evaluation(new, state)
    for name in ('actor', 'value', 'actor_plane_encoder', 'value_plane_encoder'):
        for key, weight in before[name].items():
            torch.testing.assert_close(new.state_dict()[name][key], weight, rtol=0, atol=0)
    with pytest.raises(ValueError, match='incompatible S0 checkpoint'):
        new.load_state_dict(state)


def test_legacy_optimizer_is_not_imported_across_changed_inputs():
    actor, _, _, state = old_s0()
    logstd = nn.Parameter(torch.full((6,), -3.))
    optimizer = torch.optim.Adam(list(actor.parameters())+[logstd], lr=2e-5)
    loss = actor(torch.randn(8, 66)).square().mean() + logstd.square().mean()
    loss.backward(); optimizer.step()
    state['actor_optimizer'] = deepcopy(optimizer.state_dict())
    new = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    with pytest.raises(ValueError, match='old Base migration is unsupported'):
        new.initialize_from_stage_checkpoint(state, action_std=.03)
    assert not new.actor_optimizer.state


def test_s0_actor_and_critic_both_learn_plane_information_independently():
    agent = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    obs = torch.randn(8, S0_OBSERVATION_DIM, requires_grad=True)
    agent._actor_output(obs).sum().backward()
    assert obs.grad[:, S0_STATE_DIM:].abs().sum() > 0
    assert all(p.grad is None for p in agent.value_plane_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.actor_plane_encoder.parameters())
    obs.grad.zero_()
    agent._value_output(obs).square().mean().backward()
    assert obs.grad[:, S0_STATE_DIM:].abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.value_plane_encoder.parameters())
    assert not {id(p) for p in agent.actor_plane_encoder.parameters()} & {id(p) for p in agent.value_plane_encoder.parameters()}


def test_s0_observation_does_not_contain_joint_velocity():
    state = dict(q=np.arange(6), ee_position=np.zeros(3), ee_quaternion=np.array([0,0,0,1]),
                 goal_position=np.ones(3), goal_quaternion=np.array([0,0,0,1]),
                 position_error=np.ones(3), orientation_error=np.zeros(3),
                 plane_features=np.arange(11))
    a = build_s0_observation(**state, normalized_joint_velocity=np.zeros(6))
    b = build_s0_observation(**state, normalized_joint_velocity=np.full(6, 100))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[28:], np.arange(11))


def test_s0_update_roundtrip_and_independent_training_modules():
    agent = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    obs = np.random.default_rng(1).normal(0, .1, (8, S0_OBSERVATION_DIM)).astype(np.float32)
    _, logp, _, policy = agent.act(obs)
    batch = dict(obs=obs, actions=policy['raw_actions'], std_scale=policy['std_scale'],
                 logp=logp, advantages=np.linspace(-1, 1, 8, dtype=np.float32),
                 returns=np.linspace(0, 2, 8, dtype=np.float32))
    metrics = agent.update(batch, .1)
    assert metrics['optimizer_steps'] == metrics['critic_optimizer_steps'] == 1
    assert metrics['residual_enabled_fraction'] == 0
    restored = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    restored.load_state_dict(agent.state_dict())
    np.testing.assert_array_equal(agent.act(obs, deterministic=True)[0], restored.act(obs, deterministic=True)[0])
    _, _, _, deployment = restored.act_for_deployment(obs, np.zeros(8))
    assert deployment['residual_authority'].shape == (8,)
    np.testing.assert_array_equal(deployment['residual_authority'], 0)


def test_avoidance_can_freeze_an_independent_s0_without_touching_other_modules():
    s0 = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    assert isinstance(avoidance, AvoidancePPOAgent)
    before = deepcopy(avoidance.residual_actor.state_dict())
    avoidance.replace_base_actor_from_s0_checkpoint(s0.state_dict())
    assert not any(p.requires_grad for p in avoidance.actor.parameters())
    for key, weight in s0.actor.state_dict().items():
        torch.testing.assert_close(avoidance.actor.state_dict()[key], weight, rtol=0, atol=0)
    assert not any(p.requires_grad for p in avoidance.base_plane_encoder.parameters())
    for key, weight in before.items():
        torch.testing.assert_close(avoidance.residual_actor.state_dict()[key], weight, rtol=0, atol=0)
    with pytest.raises(ValueError, match='requires an S0'):
        s0.initialize_from_stage_checkpoint(avoidance.state_dict(), action_std=.03)


@pytest.mark.parametrize('count', [0, 1, 3])
def test_new_base_uses_only_plane_and_survives_avoidance_roundtrip(count):
    s0 = S0PPOAgent(S0_OBSERVATION_DIM, 6, config())
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    avoidance.replace_base_actor_from_s0_checkpoint(s0.state_dict())
    obs = torch.randn(8, avoidance.environment_obs_dim)
    start = 34
    end = start + avoidance.max_obstacles * avoidance.obstacle_feature_dim
    mask = obs[:, end:end + avoidance.max_obstacles]
    mask.zero_(); mask[:, :count + 1] = 1
    rows = obs[:, start:end].reshape(8, avoidance.max_obstacles, avoidance.obstacle_feature_dim)
    s0_obs = torch.cat([obs[:, :28], rows[:, count, :11]], -1)
    torch.testing.assert_close(avoidance._base_actor_input(obs), s0._base_actor_input(s0_obs))
    np.testing.assert_array_equal(avoidance.predict_base_actions(obs.numpy()), s0.predict_base_actions(s0_obs.numpy()))
    restored = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    restored.load_state_dict(avoidance.state_dict())
    np.testing.assert_array_equal(restored.predict_base_actions(obs.numpy()), avoidance.predict_base_actions(obs.numpy()))


def test_historical_s0_never_overwrites_avoidance_modules_even_when_contract_matches():
    source = AvoidancePPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    historical = deepcopy(source.state_dict())
    historical['stage'] = 's0'
    historical['actor']['0.weight'] = torch.nn.functional.pad(historical['actor']['0.weight'], (0, 32))
    target = AvoidancePPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config('s1'))
    before = {name: deepcopy(module.state_dict()) for name, module in {
        'residual_actor': target.residual_actor,
        'actor_obstacle_encoder': target.actor_obstacle_encoder,
        'value': target.value,
        'value_obstacle_encoder': target.value_obstacle_encoder,
    }.items()}
    target.initialize_from_stage_checkpoint(historical, action_std=.03)
    for name, state in before.items():
        for key, weight in state.items():
            torch.testing.assert_close(getattr(target, name).state_dict()[key], weight, rtol=0, atol=0)
