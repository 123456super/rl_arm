from copy import deepcopy
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from scripts.core.train_thesis_ppo import BasePathSceneValidator
from rl_risk_sac.envs.scene_prefetch import PrefetchedSceneValidator, validate_scene_prefetch
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def config():
    cfg = load_config(ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['train'].update(num_envs=2, cpu_ids=[5, 11], scene_prefetch={
        'enabled': True, 'num_workers': 2, 'capacity': 4, 'cpu_ids': [4, 10]})
    return cfg


class Agent:
    freeze_base_actor = True

    def __init__(self):
        self.actor = torch.nn.Linear(1, 1)
        self.actor.requires_grad_(False)

    def predict_base_actions(self, observations):
        return np.zeros((len(observations), 6), dtype=np.float32)


class Pool:
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.calls = []
        self.scenes = {}

    def reset_many(self, requests, *, seeds):
        self.calls.append((deepcopy(requests), deepcopy(seeds)))
        self.scenes.update(seeds)
        return {i: (np.array([seed % 997], dtype=np.float32),
                    {'path_relevant_obstacle_count': 1}) for i, seed in seeds.items()}

    def try_reset_many(self, requests, *, seeds):
        return {i: (True, observation, info, '')
                for i, (observation, info) in self.reset_many(requests, seeds=seeds).items()}

    def set_mesh_clearance_diagnostics(self, indices, enabled):
        pass

    def step_many(self, actions):
        return {i: (np.zeros(1), 0., 0., False, False, {'obstacle_collision': True})
                for i in actions}

    def close(self):
        self.closed = True

    def export_static_scenes(self, indices):
        return {i: {'seed': self.scenes[i]} for i in indices}

    def import_static_scenes(self, packets):
        return self.reset_many({i: dict(PrefetchedSceneValidator.CONTRACT) for i in packets},
                               seeds={i: packet['seed'] for i, packet in packets.items()})


def requests(n=2):
    return {i: dict(PrefetchedSceneValidator.CONTRACT) for i in range(n)}


def make(pool, agent, cfg, **kwargs):
    return PrefetchedSceneValidator(pool, agent, cfg, BasePathSceneValidator,
                                    pool_factory=Pool, **kwargs)


def test_prefetch_preserves_fifo_across_serialized_checkpoint_without_global_rng(tmp_path):
    pool, agent, cfg = Pool(), Agent(), config()
    before = deepcopy(np.random.get_state())
    sampler = make(pool, agent, cfg)
    try:
        sampler.reset_many(requests())
        path = tmp_path / 'prefetch.pt'
        torch.save(sampler.state_dict(), path)
        expected = []
        # More than queue capacity exercises producer/consumer backpressure.
        for _ in range(5):
            result = sampler.reset_many(requests())
            expected.extend(result[i][1]['scene_seed'] for i in result)
    finally:
        sampler.close()
    assert not any(thread.is_alive() for thread in sampler.threads)
    assert sampler.background_pool.closed
    resumed_pool = Pool()
    resumed = make(resumed_pool, agent, cfg, state=torch.load(path, weights_only=False))
    try:
        actual = []
        for _ in range(5):
            result = resumed.reset_many(requests())
            actual.extend(result[i][1]['scene_seed'] for i in result)
        assert actual == expected
        assert resumed.metrics()['scene_prefetch_consumed'] == 12
    finally:
        resumed.close()
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_prefetch_can_drain_request_larger_than_queue_capacity():
    pool = Pool()
    sampler = make(pool, Agent(), config())
    try:
        result = sampler.reset_many(requests(7))
        assert list(result) == list(range(7))
        assert sampler.metrics()['scene_prefetch_consumed'] == 7
    finally:
        sampler.close()


def test_fast_worker_refills_around_straggler_and_checkpoint_replays_pending_task():
    cfg, agent = config(), Agent()
    master = np.random.RandomState((cfg['seed'] ^ 0x5343454E) & 0xFFFFFFFF)
    first_rng = np.random.RandomState(master.randint(0, 2**31-1))
    first_candidate = int(first_rng.randint(0, 2**31-1))
    entered, release = threading.Event(), threading.Event()

    class DelayedPool(Pool):
        def try_reset_many(self, requests, *, seeds):
            if first_candidate in seeds.values():
                entered.set()
                assert release.wait(10)
            return super().try_reset_many(requests, seeds=seeds)

    def create(state=None):
        return PrefetchedSceneValidator(Pool(), agent, cfg, BasePathSceneValidator,
                                        pool_factory=DelayedPool, state=state)

    sampler = create()
    try:
        assert entered.wait(2)
        with sampler.condition:
            assert sampler.condition.wait_for(lambda: len(sampler.ready) == 3, timeout=2)
        assert sampler.metrics()['scene_prefetch_ready_usable'] == 0
        started = time.monotonic()
        state = sampler.state_dict()
        assert time.monotonic() - started < .5
        assert dict(state['pending']).keys() == {0}
        assert len(state['queue']) == 3
        release.set()
        expected = sampler.reset_many(requests(6))
    finally:
        release.set()
        sampler.close()
    resumed = create(state)
    try:
        actual = resumed.reset_many(requests(6))
        assert [v[1]['scene_seed'] for v in actual.values()] == [
            v[1]['scene_seed'] for v in expected.values()]
        for i in actual:
            np.testing.assert_array_equal(actual[i][0], expected[i][0])
        assert resumed.metrics()['scene_prefetch_consumed'] == 6
    finally:
        resumed.close()


def test_format_two_checkpoint_preserves_all_queued_scenes_before_migrating():
    cfg, agent = config(), Agent()
    sampler = make(Pool(), agent, cfg)
    try:
        with sampler.condition:
            assert sampler.condition.wait_for(lambda: len(sampler.ready) == 4, timeout=2)
        state = sampler.state_dict()
    finally:
        sampler.close()
    state['format'] = 2
    state['queue'] = [packet for _, packet in state['queue']]
    expected_seeds = [p['seed'] for p in state['queue']]
    resumed = make(Pool(), agent, cfg, state=state)
    try:
        actual = resumed.reset_many(requests(4))
        assert [v[1]['scene_seed'] for v in actual.values()] == expected_seeds
        assert resumed.state_dict()['format'] == 3
        # Cannot silently drop saved packets when shrinking the window.
        smaller = deepcopy(cfg)
        smaller['train']['scene_prefetch']['capacity'] = 2
        with pytest.raises(ValueError, match='capacity'):
            make(Pool(), agent, smaller, state=state)
    finally:
        resumed.close()


def test_background_failure_is_propagated_and_workers_are_closed():
    class BrokenPool(Pool):
        def try_reset_many(self, requests, *, seeds):
            raise ValueError('injected validation fault')

    sampler = PrefetchedSceneValidator(Pool(), Agent(), config(), BasePathSceneValidator,
                                       pool_factory=BrokenPool)
    try:
        with pytest.raises(RuntimeError, match='injected validation fault'):
            sampler.reset_many(requests())
        with pytest.raises(RuntimeError, match='injected validation fault'):
            sampler.state_dict()
    finally:
        sampler.close()
    assert sampler.background_pool.closed


def test_nonreproducing_scene_is_rejected_without_replacement():
    class DifferentPool(Pool):
        def reset_many(self, requests, *, seeds):
            result = super().reset_many(requests, seeds=seeds)
            return {i: (obs + 1, info) for i, (obs, info) in result.items()}

    sampler = make(DifferentPool(), Agent(), config())
    try:
        with pytest.raises(RuntimeError, match='did not reproduce'):
            sampler.reset_many(requests())
    finally:
        sampler.close()


def test_close_cancels_inflight_validation():
    entered = threading.Event()

    class WaitingValidator:
        def __init__(self, pool, agent, cfg, *, rng, cancel_event):
            self.cancel_event = cancel_event

        def reset_many(self, requests):
            entered.set()
            self.cancel_event.wait(10)
            raise InterruptedError('cancelled')

    sampler = PrefetchedSceneValidator(Pool(), Agent(), config(), WaitingValidator,
                                       pool_factory=Pool)
    assert entered.wait(2)
    started = time.monotonic()
    sampler.close()
    assert time.monotonic() - started < 2
    assert not any(thread.is_alive() for thread in sampler.threads)


def test_checkpoint_rejects_different_base_and_queue_capacity():
    cfg, agent = config(), Agent()
    sampler = make(Pool(), agent, cfg)
    try:
        sampler.reset_many(requests())
        state = sampler.state_dict()
    finally:
        sampler.close()
    with torch.no_grad():
        agent.actor.weight.add_(1)
    with pytest.raises(ValueError, match='does not match'):
        make(Pool(), agent, cfg, state=state)


@pytest.mark.parametrize('change', ['overlap', 'dynamic', 'disabled_validation', 'small_queue'])
def test_invalid_prefetch_configuration_is_rejected(change):
    cfg = config()
    if change == 'overlap':
        cfg['train']['scene_prefetch']['cpu_ids'] = [5, 10]
    elif change == 'dynamic':
        cfg['thesis']['scene_mixture']['s1'] = {'static': .5, 'dynamic': .5}
    elif change == 'disabled_validation':
        cfg['thesis']['path_scene_base_validation']['enabled'] = False
    elif change == 'small_queue':
        cfg['train']['scene_prefetch']['capacity'] = 1
    with pytest.raises(ValueError, match='scene_prefetch'):
        validate_scene_prefetch(cfg)


def test_real_prefetch_matches_synchronous_seeded_scenes_and_physics():
    from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
    from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

    torch.set_num_threads(1)
    cfg = config()
    template = ThesisHomotopyEnv(cfg)
    agent = ThesisPPOAgent(template.observation_space.shape[0], 6, cfg)
    template.close()
    checkpoint = ROOT / 'outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100/s0_base.pt'
    agent.replace_base_actor_from_s0_checkpoint(torch.load(checkpoint, map_location='cpu', weights_only=False)['agent'])
    with ParallelThesisEnvPool(cfg, [1, 2], cpu_ids=[5, 11]) as pool:
        sampler = PrefetchedSceneValidator(pool, agent, cfg, BasePathSceneValidator)
        try:
            actual_reset = sampler.reset_many(requests())
            actual = pool.step_many({i: np.full(6, .01, dtype=np.float32) for i in range(2)})
        finally:
            sampler.close()
        master = np.random.RandomState((cfg['seed'] ^ 0x5343454E) & 0xFFFFFFFF)
        expected_reset = {}
        for i in range(2):
            synchronous = BasePathSceneValidator(
                pool, agent, cfg, rng=np.random.RandomState(master.randint(0, 2**31-1)))
            expected_reset.update(synchronous.reset_many({i: requests()[i]}))
        expected = pool.step_many({i: np.full(6, .01, dtype=np.float32) for i in range(2)})
        for i in range(2):
            np.testing.assert_array_equal(actual_reset[i][0], expected_reset[i][0])
            np.testing.assert_array_equal(actual[i][0], expected[i][0])
            assert actual[i][1:5] == expected[i][1:5]
            for key in ('collision', 'process_envelope_minimum_m', 'swept_d_min'):
                assert actual[i][-1][key] == expected[i][-1][key]
