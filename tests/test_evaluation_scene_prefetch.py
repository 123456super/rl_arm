"""Background scheduling must not select easy scenes or change fixed seeds."""
import time

import numpy as np
import pytest

from rl_risk_sac.envs.evaluation_scene_prefetch import EvaluationScenePrefetch
from rl_risk_sac.envs.parallel_thesis_env import SceneSamplingResetError


class FakePool:
    def __init__(self, *args, **kwargs):
        self.cases, self.calls = {}, []

    def try_reset_many(self, requests, *, seeds):
        i, contract = next(iter(requests.items()))
        seed = seeds[i]
        self.calls.append(seed)
        if seed == 41:
            time.sleep(.02)  # The first case finishes after later cases.
        if seed == 43:
            return {i: (False, None, {'sampling_retry_contract': {'scene': 'hybrid'}}, 'infeasible')}
        self.cases[i] = seed
        return {i: (True, np.array([seed]), {'obstacle_sampling_spec': {'seed': seed}}, None)}

    def export_reset_scenes(self, indices):
        return {i: self.cases[i] for i in indices}

    def import_reset_scenes(self, packets):
        return {i: (np.array([seed]), {'obstacle_sampling_spec': {'seed': seed}})
                for i, seed in packets.items()}

    def close(self):
        pass


def test_strict_seed_order_transfer_and_failure_without_retry():
    foreground = FakePool()
    queue = EvaluationScenePrefetch(foreground, {'train': {}},
        [('hybrid', seed) for seed in range(41, 45)], cpu_ids=[1, 2], capacity=2,
        pool_factory=FakePool)
    request = lambda indices: {i: dict(scene='hybrid', terminate_on_success=False) for i in indices}
    try:
        resets = queue.reset_many(request([7, 9]), seeds={7: 41, 9: 42})
        assert resets[7][0].tolist() == [41]
        assert resets[9][0].tolist() == [42]
        # A known failed case is raised at consumption, never replaced by seed 44.
        with pytest.raises(SceneSamplingResetError, match='seed=43.*infeasible'):
            queue.reset_many(request([7]), seeds={7: 43})
        assert queue.background_pool.calls.count(43) == 1
        assert queue.metrics()['seed_retries'] == 0
    finally:
        queue.close()


def test_reject_out_of_order_and_duplicate_cases():
    queue = EvaluationScenePrefetch(FakePool(), {'train': {}},
        [('static', 41), ('static', 42)], cpu_ids=[1], capacity=1, pool_factory=FakePool)
    try:
        with pytest.raises(ValueError, match='next planned'):
            queue.reset_many({0: dict(scene='static', terminate_on_success=False)}, seeds={0: 42})
    finally:
        queue.close()


def test_programming_failure_is_not_reinterpreted_as_scene_rejection():
    class Broken(FakePool):
        def try_reset_many(self, *args, **kwargs):
            raise ValueError('broken geometry')
    queue = EvaluationScenePrefetch(FakePool(), {'train': {}}, [('hybrid', 41)],
        cpu_ids=[1], capacity=1, pool_factory=Broken)
    try:
        with pytest.raises(RuntimeError, match='producer failed') as failure:
            queue.reset_many({0: dict(scene='hybrid', terminate_on_success=False)}, seeds={0: 41})
        assert isinstance(failure.value.__cause__, ValueError)
    finally:
        queue.close()


def test_changed_transfer_is_rejected():
    class Changed(FakePool):
        def import_reset_scenes(self, packets):
            result = super().import_reset_scenes(packets)
            for obs, _ in result.values():
                obs[0] += 1
            return result
    queue = EvaluationScenePrefetch(Changed(), {'train': {}}, [('static', 41)],
        cpu_ids=[1], capacity=1, pool_factory=FakePool)
    try:
        with pytest.raises(RuntimeError, match='transfer changed'):
            queue.reset_many({0: dict(scene='static', terminate_on_success=False)}, seeds={0: 41})
    finally:
        queue.close()
