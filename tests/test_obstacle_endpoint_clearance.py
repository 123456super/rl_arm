"""Full-arm endpoint buffers and the prediction-free 50-D Residual contract."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config, validate_config

CONFIG = Path(__file__).resolve().parents[1] / 'configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml'


def config():
    result = load_config(CONFIG)
    result['device'] = 'cpu'
    result['device_selection']['print_summary'] = False
    # These regression cases intentionally exercise the historical no-prediction contract.
    result['thesis']['observation']['base_clearance_prediction'] = False
    return result


@pytest.mark.parametrize('layout', ['grounded_path', 'grounded_random', 'suspended_path', 'suspended_random'])
def test_sampled_obbs_have_over_50mm_clearance_to_entire_arm_at_both_endpoints(layout):
    cfg = config()
    cfg['thesis']['static_obstacle_layout_probabilities'] = {layout: 1.}
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('static')
        assert env.obstacle_endpoint_clearance_min == .05
        assert env.obstacle_surface_clearance_min == .10  # separate spacing
        for seed in (41001, 41869, 42001, 43001, 44001):
            env.reset(seed=seed)
            q, qdot = env.robot.joint_state_exact()
            initial = env.robot.envelopes()
            try:
                env._set_joint_state(env.goal_joint_positions)
                goal = env.robot.envelopes()
            finally:
                env._set_joint_state(q, qdot)
            for position, half, quaternion in zip(env.obstacle_positions, env.obstacle_half_extents_all, env.obstacle_quaternions, strict=True):
                assert env._minimum_obstacle_clearance_for(initial, position, half, quaternion) > .05
                assert env._minimum_obstacle_clearance_for(goal, position, half, quaternion) > .05
            assert not hasattr(env, 'residual_safety_context')
            assert not hasattr(env, 'nearest_clearance_gradient')
    finally:
        env.close()


@pytest.mark.parametrize('distances,calls', [([.05], 1), ([.06, .05], 2)])
def test_counterfactual_sampler_rejects_equality_at_either_endpoint(distances, calls):
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('none')
        env.reset(seed=41001)
        env.goal_position = np.array([1., 1., 1.])
        path = [np.array([x, 0., .4]) for x in (-.4, -.2, 0.)]
        with patch.object(env, '_minimum_obstacle_clearance_for', side_effect=distances) as query:
            with pytest.raises(ObstacleSamplingError, match='no TCP-path anchor'):
                env._create_counterfactual_obstacle('low_wide', path, [], [], perf_counter())
        assert query.call_count == calls
    finally:
        env.close()


@pytest.mark.parametrize('value', [0., -.01, np.nan, np.inf])
def test_endpoint_margin_must_be_finite_and_positive(value):
    cfg = config()
    cfg['thesis']['obstacle_endpoint_clearance_min_m'] = value
    with pytest.raises(ValueError, match='obstacle_endpoint_clearance_min_m'):
        validate_config(cfg)


@pytest.mark.parametrize('old_contract,width', [
    ('ppo_envelope8_clearance_direction_delta8_nopose_noqdot_noscalar_v21', 58),
    ('ppo_envelope8_clearance_direction_delta8_gradient6_nopose_noqdot_noscalar_v22', 64),
])
def test_prediction_free_input_roundtrip_and_rejection_of_old_contracts(old_contract, width):
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    assert agent.residual_actor[0].in_features == 50
    assert agent.actor[0].in_features == 34
    assert agent.value[0].in_features == 66
    assert 'residual_safety_context_dim' not in agent.state_dict()
    old_gradient = deepcopy(agent.state_dict())
    old_gradient['policy_contract'] = old_contract
    old_gradient['residual_actor']['0.weight'] = torch.nn.functional.pad(old_gradient['residual_actor']['0.weight'], (0, width - 50))
    with pytest.raises(ValueError, match='incompatible checkpoint'):
        agent.load_state_dict(old_gradient)
    restored = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config())
    restored.load_state_dict(agent.state_dict())
    obs = torch.randn(3, REFERENCE_PPO_OBSERVATION_DIM)
    torch.testing.assert_close(agent._policy_components(obs)[0], restored._policy_components(obs)[0])


def test_parallel_rollout_no_longer_requests_predicted_clearances():
    cfg = config()
    pool = ParallelThesisEnvPool(cfg, [41869])
    try:
        reset = pool.reset_many({0: {'scene': 'static'}}, seeds={0: 41869})
        agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
        obs = reset[0][0][None]
        assert not hasattr(pool, 'residual_safety_context_many')
        actions, _, _, _ = agent.act(obs, deterministic=True)
        result = pool.step_many({0: actions[0]})
        assert np.isfinite(result[0][1])
    finally:
        pool.close()


def test_prediction_free_rollout_updates_without_counterfactual_calls():
    cfg = config()
    cfg['ppo'].update(epochs=1, minibatch_size=8)
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, cfg)
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('static')
        obs, _ = env.reset(seed=41869)
        rollout = []
        with patch.object(env, 'base_clearance_changes', side_effect=AssertionError('must not predict')):
            for _ in range(8):
                action, logp, value, policy = agent.act(obs[None])
                rollout.append((obs.copy(), policy['raw_actions'][0], logp[0], value[0], policy['std_scale'][0]))
                obs, *_ = env.step(action[0])
            batch = {key: np.array([row[index] for row in rollout]) for key, index in (
                ('obs', 0), ('actions', 1), ('logp', 2), ('std_scale', 4),
            )}
            batch['advantages'] = np.linspace(-1., 1., 8, dtype=np.float32)
            batch['returns'] = np.array([row[3] for row in rollout]) + .1
            metrics = agent.update(batch, progress=0.)
        assert metrics['optimizer_steps'] == metrics['critic_optimizer_steps'] == 1
        assert all(parameter.grad is None for parameter in agent.actor.parameters())
    finally:
        env.close()
