from copy import deepcopy

import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.gate_ppo import GatePPO, GatePPOSettings, finite_horizon_gae
from rl_risk_sac.risk.rl_gate import (
    GATE_FORMAT, GATE_STATE_DIM, GateActorCritic, GateEpisode, GateRewardSettings,
    RLStaticGate, compose_gate_actions, freeze_policy, gate_contract, gate_features,
    load_gate_for_environment, stack_gate_features,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.simulation import mujoco_backend as sim
from test_mujoco_speed_paths import config


def info(position=.3, orientation=.4, collision=False, joint_limit=False):
    return dict(goal_error_norm=position, orientation_error_norm=orientation,
                collision=collision, joint_limit=joint_limit)


def features(n=32):
    return dict(state=np.zeros((n, GATE_STATE_DIM), dtype=np.float32),
                obstacles=np.zeros((n, 8, 11), dtype=np.float32),
                mask=np.ones((n, 8), dtype=np.float32),
                base_action=np.zeros((n, 6), dtype=np.float32),
                residual_action=np.zeros((n, 6), dtype=np.float32))


@pytest.fixture
def scene():
    env = ThesisHomotopyEnv(config())
    env.configure_episode('static', terminate_on_success=False)
    obs, reset_info = env.reset(seed=41001)
    try:
        yield env, obs, reset_info
    finally:
        env.close()


def test_binary_selection_preserves_both_frozen_endpoints_and_reactivates():
    rng = np.random.default_rng(12)
    base, full = [rng.normal(size=(6, 6)).astype(np.float32) for _ in range(2)]
    modes = np.array([0, 1, 1, 0, 1, 0])
    result = compose_gate_actions(base, full, modes)
    np.testing.assert_array_equal(result[modes == 0], base[modes == 0])
    np.testing.assert_array_equal(result[modes == 1], full[modes == 1])
    with pytest.raises(ValueError, match='binary'):
        compose_gate_actions(base, full, np.full(6, .5))


def test_success_requires_both_final_errors_and_a_full_final_hold():
    obs = np.zeros(34)
    settings = GateRewardSettings(final_hold_steps=2)
    task = GateEpisode(obs, info(), 4, settings)
    for _ in range(2):
        _, done, record = task.advance(obs, info(.001, .01), 0)
        assert not done and not record['success']
    task.advance(obs, info(.01, .01), 1)
    _, done, record = task.advance(obs, info(.001, .01), 0)
    assert done and not record['success'] and record['final_hold'] == 1
    assert task.switches == 2
    task = GateEpisode(obs, info(), 3, settings)
    task.advance(obs, info(.001, .06), 1)  # position alone cannot qualify
    task.advance(obs, info(.001, .01), 0)
    _, done, record = task.advance(obs, info(.001, .01), 0)
    assert done and record['success'] and record['final_hold'] == 2
    assert record['reward_components']['terminal'] == 50


@pytest.mark.parametrize('failure', ['collision', 'joint_limit'])
def test_real_failure_dominates_goal_progress_and_success(failure):
    task = GateEpisode(np.zeros(34), info(), 5, GateRewardSettings())
    reward, done, record = task.advance(np.zeros(34), info(.001, .001, **{failure: True}), 1)
    assert done and not record['success'] and record['failure']
    assert reward <= -100 and record['reward_components']['progress'] == 0


def test_stopping_outside_goal_has_negative_reward_and_first_choice_is_not_switch():
    task = GateEpisode(np.zeros(34), info(), 5, GateRewardSettings())
    reward, done, record = task.advance(np.zeros(34), info(), 1)
    assert reward < 0 and not done and task.switches == 0
    assert record['reward_components']['switch'] == 0


def test_gae_does_not_cross_resets_and_bootstraps_live_rollout_boundaries():
    adv, returns = finite_horizon_gae([[1, 2], [3, 4]], [[10, 20], [30, 40]],
                                     [[1, 0], [0, 1]], [50, 60], 1., 1.)
    np.testing.assert_array_equal(returns, [[1, 6], [53, 4]])
    np.testing.assert_array_equal(adv, [[-9, -14], [23, -36]])


def test_controller_features_have_previous_choice_validity_and_actual_task_clock(scene):
    env, obs, _ = scene
    base, full = np.full(6, .01, dtype=np.float32), np.full(6, .02, dtype=np.float32)
    first = gate_features(env, obs, base, full)
    assert first['state'].shape == (GATE_STATE_DIM,)
    np.testing.assert_array_equal(first['state'][-4:], [0, 0, 1, 0])
    env.step_count = 5
    second = gate_features(env, obs, base, full, 1, pose_hold=3, hold_steps=5)
    np.testing.assert_allclose(second['state'][-4:], [1, 1, 1-5/env.horizon, .6])
    np.testing.assert_allclose(second['residual_action'], (full-base)/env.config['thesis']['residual_joint_delta_limit_rad'])
    with pytest.raises(ValueError, match='previous gate mode'):
        gate_features(env, obs, base, full, .5)


def test_feature_queries_leave_the_following_real_physics_transition_unchanged(scene):
    env, obs, reset_info = scene
    reference = ThesisHomotopyEnv(deepcopy(env.config))
    import_static_scene(reference, export_static_scene(env, (obs, reset_info)))
    try:
        for mode in [0, 1, 0, 1]:
            base, full = np.full(6, .001, dtype=np.float32), np.full(6, -.001, dtype=np.float32)
            gate_features(env, obs, base, full, mode)
            action = compose_gate_actions(base[None], full[None], np.array([mode]))[0]
            result, expected = env.step(action), reference.step(action)
            np.testing.assert_array_equal(result[0], expected[0])
            np.testing.assert_array_equal(sim._world(env.client_id).data.qpos,
                                          sim._world(reference.client_id).data.qpos)
            obs = result[0]
    finally:
        reference.close()


def test_only_gate_learns_and_categorical_policy_improves_a_known_selection_problem():
    torch.set_num_threads(1); torch.manual_seed(5)
    class Frozen:
        actor = torch.nn.Linear(1, 2)
        residual = torch.nn.Linear(1, 2)
        actor_log_std = torch.nn.Parameter(torch.ones(2))
    frozen = Frozen()
    # Modules normally live on the instance, as in the production PPO agent.
    frozen.actor, frozen.residual = deepcopy(frozen.actor), deepcopy(frozen.residual)
    frozen.actor_log_std = torch.nn.Parameter(torch.ones(2))
    freeze_policy(frozen)
    old = deepcopy(frozen.actor.state_dict())
    assert not frozen.actor.training and not frozen.actor_log_std.requires_grad
    learner = GatePPO(dict(max_obstacles=8, feature_dim=11, hidden=[16, 16]),
                      GatePPOSettings(actor_lr=.003, target_kl=.3, epochs=4, batch_size=64), seed=5)
    x = features(256)
    desired = np.r_[np.zeros(128, dtype=np.int64), np.ones(128, dtype=np.int64)]
    x['state'][:, 0] = desired*2-1
    tensors = learner.tensors(x)
    action = np.random.default_rng(5).integers(0, 2, 256)
    with torch.no_grad():
        distribution = learner.model.distribution(tensors)
        before = distribution.probs[torch.arange(256), desired].mean().item()
        logp = distribution.log_prob(torch.as_tensor(action)).numpy()
    advantage = np.where(action == desired, 1., -1.).astype(np.float32)
    result = learner.update(x, action, logp, advantage, advantage)
    with torch.no_grad():
        after = learner.model.distribution(tensors).probs[torch.arange(256), desired].mean().item()
    assert after > before + .01 and result['actor_steps'] > 0 and result['critic_steps'] > 0
    assert all(torch.equal(v, frozen.actor.state_dict()[k]) for k, v in old.items())


def test_gate_checkpoint_roundtrip_and_contract_rejection(scene, tmp_path):
    env, obs, _ = scene
    policy_path = tmp_path / 'motion.pt'; policy_path.write_bytes(b'motion-policy')
    from rl_risk_sac.risk.static_gate import checkpoint_sha256
    expected = gate_contract(env, checkpoint_sha256(policy_path), GateRewardSettings())
    network = GateActorCritic(hidden=(16, 16))
    target = tmp_path / 'gate.pt'
    payload = dict(format=GATE_FORMAT, contract=expected, model_config=network.model_config, model=network.state_dict())
    torch.save(payload, target)
    gate, _ = load_gate_for_environment(target, env, policy_path)
    x = stack_gate_features([gate_features(env, obs, np.zeros(6), np.ones(6)*.01)])
    mode, probability = gate.select(x)
    assert mode.shape == probability.shape == (1,) and mode[0] in (0, 1)
    mode2, probability2 = gate.select(x)
    np.testing.assert_array_equal(mode, mode2); np.testing.assert_array_equal(probability, probability2)
    with pytest.raises(ValueError, match='contract mismatch'):
        RLStaticGate(target, {**expected, 'task_horizon_steps': env.horizon+1})
    payload['format'] = 'rl_risk_sac.static_risk.v1'; torch.save(payload, target)
    with pytest.raises(ValueError, match='supervised risk'):
        load_gate_for_environment(target, env, policy_path)


def test_optimizer_rng_and_weights_restore_for_gate_resume():
    torch.set_num_threads(1); torch.manual_seed(11)
    settings = GatePPOSettings(epochs=1, batch_size=16)
    learner = GatePPO(dict(hidden=[16, 16]), settings)
    x = features(16)
    actions, logp, _, _ = learner.act(x)
    advantage = np.linspace(-1, 1, 16, dtype=np.float32)
    learner.update(x, actions, logp, advantage, advantage)
    saved = deepcopy(learner.state_dict())
    expected = learner.act(x)
    restored = GatePPO(dict(hidden=[16, 16]), settings)
    restored.load_state_dict(saved)
    actual = restored.act(x)
    for a, b in zip(actual, expected): np.testing.assert_array_equal(a, b)
    assert restored.updates == learner.updates


@pytest.mark.parametrize('settings', [dict(entropy_coef=-1), dict(gamma=0), dict(epochs=0), dict(batch_size=1.5)])
def test_invalid_ppo_settings_are_rejected(settings):
    with pytest.raises(ValueError): GatePPOSettings(**settings)
