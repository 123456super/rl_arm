"""Risk labels must preserve real physics and be tied to a fixed policy."""
from copy import deepcopy
from argparse import Namespace
import json

import numpy as np
import pytest
import torch

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.risk.static_gate import (
    FORMAT, STATE_DIM, RiskSettings, StaticRolloutOracle, StaticRiskGate,
    StaticRiskNetwork, risk_features, risk_contract, checkpoint_sha256,
)
from rl_risk_sac.risk.training import (
    split_scene_groups, validation_threshold, classification_metrics,
)
from rl_risk_sac.simulation import mujoco_backend as sim
from test_mujoco_speed_paths import config


class HoldPolicy:
    def prepare_observations(self, obs, env):
        return obs

    def act(self, obs, deterministic=False):
        assert deterministic
        return (np.zeros((len(obs), 6), dtype=np.float32),)


@pytest.fixture
def scene():
    env = ThesisHomotopyEnv(config(1))
    env.configure_episode('static', terminate_on_success=False)
    obs, info = env.reset(seed=41001)
    try:
        yield env, obs, info
    finally:
        env.close()


def test_oracle_is_independent_and_does_not_change_following_transitions(scene):
    env, obs, info = scene
    reference = ThesisHomotopyEnv(deepcopy(env.config))
    import_static_scene(reference, export_static_scene(env, (obs, info)))
    oracle = StaticRolloutOracle(env, HoldPolicy(), RiskSettings(.8))
    world = sim._world(env.client_id)
    try:
        for action in [np.full(6, .01), np.full(6, -.02), np.zeros(6)]:
            arrays = {key: getattr(world.data, key).copy() for key in
                      ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'ctrl', 'qfrc_constraint')}
            controller = env.motion_controller._state_snapshot()
            rng = json.dumps(env.rng.bit_generator.state, sort_keys=True)
            risk = oracle.assess(obs, action)
            assert risk['simulated_steps'] <= 2
            branch = sim._world(oracle.branch.client_id)
            assert branch.model is not world.model
            assert not np.shares_memory(branch.data.qpos, world.data.qpos)
            for key, value in arrays.items():
                np.testing.assert_array_equal(getattr(world.data, key), value)
            for a, b in zip(controller, env.motion_controller._state_snapshot(), strict=True):
                np.testing.assert_array_equal(a, b)
            assert json.dumps(env.rng.bit_generator.state, sort_keys=True) == rng
            first = env.step(action)
            second = reference.step(action)
            np.testing.assert_array_equal(first[0], second[0])
            assert first[1:5] == second[1:5]
            np.testing.assert_array_equal(world.data.qpos, sim._world(reference.client_id).data.qpos)
            obs = first[0]
    finally:
        oracle.close()
        reference.close()


def test_oracle_checks_beyond_task_timeout_without_changing_live_clock(scene):
    env, obs, _ = scene
    env.step_count = env.horizon - 1
    oracle = StaticRolloutOracle(env, HoldPolicy(), RiskSettings(1.2))
    try:
        risk = oracle.assess(obs, np.zeros(6))
        assert risk['simulated_steps'] == 3
        assert not risk['risky']
        assert env.step_count == env.horizon - 1
    finally:
        oracle.close()


def test_current_real_contact_is_risky_and_reused_slots_resync(scene):
    env, obs, _ = scene
    oracle = StaticRolloutOracle(env, HoldPolicy(), RiskSettings(.4))
    try:
        assert not oracle.assess(obs, np.zeros(6))['risky']
        world = sim._world(env.client_id)
        geom = world.geom_ids(env.robot_id, env._link_name_to_id['wrist_3_link'])[0]
        position = world.data.geom_xpos[geom].copy()
        # Moving a static object changes its pose without a topology revision.
        # The branch must still pick up these edits rather than keep old geoms.
        env.obstacle_positions[0] = position
        sim.resetBasePositionAndOrientation(env.obstacle_id, position, env.obstacle_quaternions[0],
                                           physicsClientId=env.client_id)
        obs = env._observe()[0]
        risk = oracle.assess(obs, np.zeros(6))
        assert risk['risky'] and risk['first_failure_step'] == 0
    finally:
        oracle.close()


def test_numerical_and_programming_errors_are_not_safe_labels(scene, monkeypatch):
    env, obs, _ = scene
    oracle = StaticRolloutOracle(env, HoldPolicy(), RiskSettings(.4))
    try:
        with pytest.raises(ValueError, match='finite'):
            oracle.assess(obs, np.full(6, np.nan))
        oracle.assess(obs, np.zeros(6))
        def fail(*args, **kwargs):
            raise FloatingPointError('injected physics failure')
        monkeypatch.setattr(oracle.branch, 'step', fail)
        with pytest.raises(FloatingPointError, match='physics failure'):
            oracle.assess(obs, np.zeros(6))
        env.contract.scene = 'dynamic'
        with pytest.raises(ValueError, match='static'):
            oracle.assess(obs, np.zeros(6))
    finally:
        oracle.close()


def test_risk_input_contains_actual_velocity_and_controller_history(scene):
    env, obs, _ = scene
    before = risk_features(env, obs, np.zeros(6))
    env.motion_controller.previous_filtered_velocity[0] += .1
    after = risk_features(env, obs, np.zeros(6))
    assert before['state'].shape == (STATE_DIM,)
    assert not np.array_equal(before['state'], after['state'])
    assert np.array_equal(before['obstacles'], after['obstacles'])
    assert np.isfinite(after['state']).all()


def test_learned_gate_roundtrip_and_contract_rejection(scene, tmp_path):
    env, obs, _ = scene
    policy = tmp_path / 'policy.pt'
    policy.write_bytes(b'frozen-policy-identity')
    settings = RiskSettings(.8)
    network = StaticRiskNetwork(env.max_obstacles, env.obstacle_feature_dim)
    for value in network.parameters():
        value.data.zero_()
    payload = dict(format=FORMAT, contract=risk_contract(env, checkpoint_sha256(policy), settings),
                   model_config=network.model_config, model=network.state_dict(), threshold=.51)
    target = tmp_path / 'risk.pt'
    torch.save(payload, target)
    gate = StaticRiskGate(env, policy, settings, mode='learned', risk_checkpoint=target)
    assert gate.assess(obs, np.zeros(6))['score'] == .5
    assert not gate.assess(obs, np.zeros(6))['risky']
    with torch.no_grad():
        gate.network.head[-1].bias.fill_(float('nan'))
    with pytest.raises(FloatingPointError, match='nonfinite learned risk'):
        gate.assess(obs, np.zeros(6))
    policy.write_bytes(b'different-policy')
    with pytest.raises(ValueError, match='contract mismatch'):
        StaticRiskGate(env, policy, settings, mode='learned', risk_checkpoint=target)


def test_network_is_invariant_to_obstacle_order():
    torch.manual_seed(391)
    network = StaticRiskNetwork().eval()
    state, action = torch.randn(2, STATE_DIM), torch.randn(2, 6)
    obstacles, mask = torch.randn(2, 8, 11), torch.ones(2, 8)
    mask[:, -2:] = 0
    order = torch.randperm(8)
    with torch.no_grad():
        first = network(state, obstacles, mask, action)
        second = network(state, obstacles[:, order], mask[:, order], action)
    torch.testing.assert_close(first, second)


def test_scene_split_keeps_all_candidates_of_a_scene_together():
    seeds = np.repeat(np.arange(100), 20)
    split = split_scene_groups(seeds)
    sets = {name: set(seeds[index]) for name, index in split.items()}
    assert not (sets['train'] & sets['test'] or sets['train'] & sets['validation']
                or sets['validation'] & sets['test'])
    assert set.union(*sets.values()) == set(range(100))
    assert sum(map(len, split.values())) == len(seeds)
    threshold = validation_threshold([0, 1, 0, 1], [.1, .2, .5, .7])
    metrics = classification_metrics([0, 1, 0, 1], [.1, .2, .5, .7], threshold)
    assert metrics['false_negative'] == 0
    assert metrics['false_positive'] == 1


def test_supervised_training_checkpoint_roundtrip_on_synthetic_data(scene, tmp_path):
    """Exercise training/threshold/save/load; this is not physical risk data."""
    from scripts.core.train_static_risk import train, DATA_FORMAT
    env, obs, _ = scene
    policy = tmp_path / 'policy.pt'
    policy.write_bytes(b'test-policy')
    contract = risk_contract(env, checkpoint_sha256(policy), RiskSettings(.8))
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'metadata.json').write_text(json.dumps(dict(format=DATA_FORMAT, contract=contract)))
    for seed in range(10):
        state = np.zeros((8, STATE_DIM), dtype=np.float32)
        label = np.tile([0, 1], 4).astype(np.float32)
        state[:, 0] = label * 2 - 1
        np.savez(data / f'scene_{seed}.npz', state=state, label=label,
                 scene_seed=np.full(8, seed), obstacles=np.zeros((8, 8, 11), dtype=np.float32),
                 mask=np.ones((8, 8), dtype=np.float32), action=np.zeros((8, 6), dtype=np.float32))
    target = tmp_path / 'risk.pt'
    train(Namespace(data=data, output=target, epochs=2, batch_size=32, lr=.001,
                    seed=11001, device='cpu', min_risky_per_split=1))
    payload = torch.load(target, weights_only=False)
    assert payload['format'] == FORMAT
    assert payload['metrics']['validation']['false_negative'] == 0
    heldout = payload['split_scene_seeds']
    assert not set(heldout['train']) & set(heldout['test'])
    gate = StaticRiskGate(env, policy, RiskSettings(.8), mode='learned', risk_checkpoint=target)
    assert 0 <= gate.assess(obs, np.zeros(6))['score'] <= 1


@pytest.mark.parametrize('horizon', [0, -.4, float('nan'), .6])
def test_invalid_horizons_are_rejected(horizon):
    with pytest.raises(ValueError, match='horizon'):
        RiskSettings(horizon).steps(.4)


@pytest.mark.parametrize('sample_on_risk,decisions,queries', [(False, [0], 5), (True, [0, 1, 2], 9)])
def test_collection_retains_risky_decisions_between_periodic_samples(
        scene, tmp_path, monkeypatch, sample_on_risk, decisions, queries):
    from scripts.core import train_static_risk as collect
    env, _, _ = scene

    class Policy(HoldPolicy):
        def predict_base_actions(self, obs):
            return np.zeros((len(obs), 6), dtype=np.float32)

    class Oracle:
        calls = 0

        def assess(self, obs, action):
            self.calls += 1
            risky = env.step_count == 1
            return dict(risky=risky, first_failure_step=1 if risky else -1)

    oracle = Oracle()
    options = dict(seed=41001, output=str(tmp_path), behavior='oracle',
                   sample_every=5, max_decisions=3, random_actions=0,
                   action_noise_deg=3., sample_on_risk=sample_on_risk)
    monkeypatch.setattr(collect, '_WORKER', (env, Policy(), oracle, options))
    result = collect.collect_scene(41001)
    with np.load(tmp_path / 'scene_41001.npz', allow_pickle=False) as shard:
        assert np.unique(shard['decision']).tolist() == decisions
        assert shard['label'].tolist() == [0, 0, 0] + ([1, 1, 1, 0, 0, 0] if sample_on_risk else [])
    assert result['samples'] == len(decisions) * 3
    # Base checks used for behavior are reused for labels, never rerun.
    assert oracle.calls == queries


@pytest.mark.parametrize('behavior', ['avoidance', 'learned', 'mixture'])
def test_collection_retains_estimator_mistakes_with_oracle_labels(
        scene, tmp_path, monkeypatch, behavior):
    from scripts.core import train_static_risk as collect
    env, _, _ = scene

    class Policy(HoldPolicy):
        def predict_base_actions(self, obs):
            return np.zeros((len(obs), 6), dtype=np.float32)

        def act(self, obs, deterministic=False):
            assert deterministic
            return (np.full((len(obs), 6), .003, dtype=np.float32),)

    class Oracle:
        calls = 0

        def assess(self, obs, action):
            self.calls += 1
            risky = env.step_count == 1
            return dict(risky=risky, first_failure_step=1 if risky else -1)

    class Estimator:
        def assess(self, obs, action):
            risky = env.step_count == 2
            return dict(risky=risky, score=.9 if risky else .1)

    oracle = Oracle()
    actions = []
    original_step = env.step

    def step(action):
        actions.append(np.asarray(action).copy())
        return original_step(action)

    # The fourth slot in a mixture with a checkpoint uses the learned gate.
    options = dict(seed=40998, output=str(tmp_path), behavior=behavior,
                   sample_every=5, max_decisions=3, random_actions=0,
                   action_noise_deg=3., sample_on_disagreement=True,
                   risk_checkpoint='test-estimator.pt')
    monkeypatch.setattr(env, 'step', step)
    monkeypatch.setattr(collect, '_WORKER', (env, Policy(), oracle, options))
    monkeypatch.setattr(collect, '_COLLECTION_RISK_GATE', Estimator())
    result = collect.collect_scene(41001)
    with np.load(tmp_path / 'scene_41001.npz', allow_pickle=False) as shard:
        assert np.unique(shard['decision']).tolist() == [0, 1, 2]
        assert shard['sample_reason'].tolist() == [1]*3 + [8]*6
        # The estimator says step 1 is safe and step 2 risky; the labels must
        # still come from the oracle, including the missed dangerous state.
        assert shard['label'].tolist() == [0]*3 + [1]*3 + [0]*3
    assert result['compared_decisions'] == 3
    assert result['false_positive_states'] == result['false_negative_states'] == 1
    assert result['disagreement_states'] == 2
    assert oracle.calls == 9
    if behavior in {'learned', 'mixture'}:
        assert result['behavior'] == 'learned'
        np.testing.assert_array_equal(actions[0], np.zeros(6))
        np.testing.assert_array_equal(actions[1], np.zeros(6))
    np.testing.assert_array_equal(actions[2], np.full(6, .003, dtype=np.float32))


def test_disagreement_collection_requires_a_risk_checkpoint():
    from scripts.core.train_static_risk import collect
    with pytest.raises(ValueError, match='requires --risk-checkpoint'):
        collect(Namespace(behavior='mixture', sample_on_disagreement=True, risk_checkpoint=None))


def test_hard_training_warm_start_and_calibrated_selection(scene, tmp_path):
    from scripts.core.train_static_risk import train, DATA_FORMAT
    env, _, _ = scene
    policy = tmp_path / 'policy.pt'
    policy.write_bytes(b'frozen-policy')
    contract = risk_contract(env, checkpoint_sha256(policy), RiskSettings(.8))
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'metadata.json').write_text(json.dumps(dict(format=DATA_FORMAT, contract=contract)))
    for seed in range(10):
        label = np.tile([1, 0], 4).astype(np.float32)
        state = np.zeros((8, STATE_DIM), dtype=np.float32)
        state[:, 0] = seed / 10
        action = np.zeros((8, 6), dtype=np.float32)
        action[:, 0] = label * 2 - 1
        np.savez(data / f'scene_{seed}.npz', state=state, label=label,
                 scene_seed=np.full(8, seed), decision=np.repeat(np.arange(4), 2),
                 candidate_kind=np.tile(['base', 'avoidance'], 4), action=action,
                 obstacles=np.zeros((8, 8, 11), dtype=np.float32), mask=np.ones((8, 8), dtype=np.float32))
    first = tmp_path / 'first.pt'
    common = dict(data=data, epochs=2, batch_size=32, lr=.001, seed=11001,
                  device='cpu', min_risky_per_split=1)
    train(Namespace(output=first, **common))
    target = tmp_path / 'hard.pt'
    train(Namespace(output=target, init_checkpoint=first, loss='balanced_hard', selection='calibrated', **common))
    previous = torch.load(first, weights_only=False)
    result = torch.load(target, weights_only=False)
    assert previous['split_scene_seeds'] == result['split_scene_seeds']
    assert result['training']['switch_training_pairs'] == 32
    assert result['calibration']['max_validation_fnr'] == 0
    assert result['metrics']['validation']['false_negative'] == 0
    initial = json.loads(target.with_suffix('.metrics.json').read_text())['initial_validation']
    assert result['metrics']['validation']['safe_acceptance'] >= initial['validation_safe_acceptance']
