"""Experiment B changes reset selection only and never replays PPO transitions."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rl_risk_sac.utils.config import load_config, validate_config
from rl_risk_sac.utils.hard_scene_sampling import HardSceneRehearsal, validate_hard_scene_rehearsal

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / 'configs/experiments/paper_s1_margin30_process_hard_rehearsal_probe.yaml'
CONTROL = ROOT / 'configs/experiments/paper_s1_margin30_process_hard_rehearsal_control.yaml'


class Pool:
    def __init__(self):
        self.calls = []
        self.layout = 'suspended_path'
        self.error = None
        self.streams = {i: i + 9000 for i in range(1000)}

    def rng_states(self, indices):
        return {i: self.streams[i] for i in indices}

    def set_rng_states(self, states):
        self.streams.update(states)

    def reset_many(self, requests, *, seeds):
        self.calls.append((deepcopy(requests), deepcopy(seeds)))
        if self.error:
            raise self.error
        self.streams.update(seeds)
        return {i: (np.array([seed], dtype=np.float32),
                    dict(obstacle_layout=self.layout, obstacle_count=1))
                for i, seed in seeds.items()}


class Ordinary:
    def __init__(self):
        self.calls = []

    def reset_many(self, requests):
        self.calls.append(deepcopy(requests))
        return {i: (np.zeros(1), dict(obstacle_layout='grounded_path', obstacle_count=1))
                for i in requests}

    def metrics(self):
        return {'base_validation_candidates': 12}


def test_probe_and_control_only_differ_in_reset_mixture_switch():
    a, b = load_config(PROBE), load_config(CONTROL)
    b['train']['hard_scene_rehearsal']['enabled'] = True
    assert a == b
    base = load_config(ROOT/'configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml')
    assert a['thesis'] == base['thesis']
    assert a['ppo'] == base['ppo']
    assert a['robot'] == base['robot']


def test_disabled_is_exact_passthrough_and_does_not_consume_randomness():
    cfg = load_config(CONTROL)
    pool, ordinary = Pool(), Ordinary()
    np.random.seed(421)
    before = deepcopy(np.random.get_state())
    sampler = HardSceneRehearsal(pool, ordinary, cfg)
    requests = {3: dict(scene='static', terminate_on_success=False)}
    actual = sampler.reset_many(requests)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert ordinary.calls == [requests]
    assert not pool.calls
    assert actual[3][1] == dict(obstacle_layout='grounded_path', obstacle_count=1)
    assert sampler.metrics() == ordinary.metrics()


def test_fixed_seeds_reproduce_original_unforced_contract_and_record_source():
    cfg = load_config(PROBE)
    cfg['train']['hard_scene_rehearsal']['probability'] = 1.
    pool, ordinary = Pool(), Ordinary()
    initial_streams = deepcopy(pool.streams)
    sampler = HardSceneRehearsal(pool, ordinary, cfg)
    requests = {i: dict(scene='static', terminate_on_success=False) for i in [2, 0, 1]}
    expected = deepcopy(requests)
    result = sampler.reset_many(requests)
    assert requests == expected
    assert pool.calls[0][0] == expected  # no forced layout, goal or size
    assert not ordinary.calls
    assert list(result) == list(requests)
    for i, (obs, info) in result.items():
        assert info['scene_seed'] in cfg['train']['hard_scene_rehearsal']['seeds']
        assert obs[0] == info['scene_seed'] == pool.calls[0][1][i]
        assert info['sampling_source'] == 'hard_rehearsal'
    assert sampler.metrics()['hard_rehearsal_resets'] == 3
    assert sum(sampler.per_seed.values()) == 3
    assert pool.streams == initial_streams


def test_mixture_uses_existing_validator_for_ordinary_scenes_and_reuses_global_rng():
    cfg = load_config(PROBE)
    requests = {i: dict(scene='static', terminate_on_success=False) for i in range(1000)}
    np.random.seed(42)
    state = deepcopy(np.random.get_state())
    pool, ordinary = Pool(), Ordinary()
    sampler = HardSceneRehearsal(pool, ordinary, cfg)
    result = sampler.reset_many(requests)
    count = sum(info['sampling_source'] == 'hard_rehearsal' for _, info in result.values())
    assert 400 < count < 600
    assert len(ordinary.calls[0]) == 1000-count
    assert all(info['scene_seed'] is None for _, info in result.values() if info['sampling_source']=='random')
    np.random.set_state(state)
    pool2, ordinary2 = Pool(), Ordinary()
    result2 = HardSceneRehearsal(pool2, ordinary2, cfg).reset_many(requests)
    assert pool.calls == pool2.calls
    assert ordinary.calls == ordinary2.calls
    assert [x[1] for x in result.values()] == [x[1] for x in result2.values()]


def test_fixed_scene_drift_or_reset_error_is_not_silently_replaced():
    cfg = load_config(PROBE)
    cfg['train']['hard_scene_rehearsal']['probability'] = 1.
    pool = Pool()
    pool.layout = 'grounded_random'
    sampler = HardSceneRehearsal(pool, Ordinary(), cfg)
    with pytest.raises(RuntimeError, match='no longer reproduces'):
        sampler.reset_many({0:dict(scene='static')})
    pool.error = RuntimeError('real worker failure')
    with pytest.raises(RuntimeError, match='real worker failure'):
        sampler.reset_many({0:dict(scene='static')})


@pytest.mark.parametrize('key,value', [('enabled', 1), ('probability',0),
    ('probability',float('nan')), ('probability',True), ('seeds',[]),
    ('seeds',[41001,41001]), ('seeds',[True]), ('seeds',[-1])])
def test_invalid_probe_config_is_rejected(key,value):
    cfg = load_config(PROBE)
    cfg['train']['hard_scene_rehearsal'][key] = value
    with pytest.raises(ValueError, match='hard_scene_rehearsal'):
        validate_config(cfg)


def test_no_cross_stage_or_dynamic_scene_rehearsal():
    cfg = load_config(PROBE)
    cfg['thesis']['stage'] = 's0'
    with pytest.raises(ValueError, match='S1 only'):
        validate_hard_scene_rehearsal(cfg)
    cfg = load_config(PROBE)
    cfg['thesis']['scene_mixture']['s1']['dynamic'] = .2
    with pytest.raises(ValueError, match='static-only'):
        validate_config(cfg)


def test_hard10_config_preserves_experiment_a_and_balances_difficulty_groups():
    cfg = load_config(ROOT/'configs/experiments/paper_s1_margin30_process_hard10_finetune500k.yaml')
    base = load_config(ROOT/'configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml')
    for key in ('robot', 'thesis', 'ppo'):
        assert cfg[key] == base[key]
    assert cfg['train']['total_steps'] == 500000
    pool = Pool()
    pool.layout = 'suspended_random'
    sampler = HardSceneRehearsal(pool, Ordinary(), cfg)
    assert sampler.probability == .1
    assert sampler.seed_probabilities[:9].sum() == pytest.approx(.5)
    assert sampler.seed_probabilities[9:].sum() == pytest.approx(.5)
    np.random.seed(72)
    requests = {i: dict(scene='static', terminate_on_success=False) for i in range(1000)}
    result = sampler.reset_many(requests)
    hard = [info for _, info in result.values() if info['sampling_source'] == 'hard_rehearsal']
    assert 70 < len(hard) < 130
    arrival = sum(info['scene_seed'] in {41170, 41567, 41361} for info in hard)
    assert .3 < arrival / len(hard) < .7


@pytest.mark.parametrize('key,value', [
    ('seed_weights', [1]), ('seed_weights', [1, 1, 1, 1, 1, 0]),
    ('seed_weights', [1, 1, 1, 1, 1, float('nan')]),
    ('seed_weights', [1, 1, 1, 1, 1, True]),
    ('allowed_layouts', []), ('allowed_layouts', ['dynamic']),
])
def test_invalid_weighted_rehearsal_config_is_rejected(key, value):
    cfg = load_config(PROBE)
    cfg['train']['hard_scene_rehearsal'][key] = value
    with pytest.raises(ValueError, match='hard_scene_rehearsal'):
        validate_config(cfg)
