from copy import deepcopy
import threading
import time

import numpy as np
import pytest

from rl_risk_sac.envs.target_scene_prefetch import (
    TargetScenePrefetch,
    validate_target_scene_prefetch,
)
from rl_risk_sac.envs.dynamic_scene_generation import opening_channel_indices
from rl_risk_sac.utils.config import load_config


def config():
    c = load_config("configs/mainline/residual.yaml")
    c["train"]["target_scene_prefetch"].update(
        num_workers=2, capacity=4, cpu_ids=[4, 10]
    )
    return c


class Pool:
    def __init__(self, *args, **kwargs):
        self.scenes = {}
        self.calls = []
        self.closed = False

    def try_reset_many(self, requests, *, seeds):
        result = {}
        for i, request in requests.items():
            seed = seeds[i]
            # Every task first fails. Its family must stay fixed on retry.
            self.calls.append(deepcopy(request))
            if "obstacle_sampling_spec" not in request:
                result[i] = (
                    False,
                    None,
                    {
                        "sampling_retry_contract": {
                            "obstacle_sampling_spec": {
                                "layout": "top_box",
                                "shape_plan": (),
                            }
                        }
                    },
                    "retry",
                )
                continue
            if seed % 2:
                time.sleep(0.005)
            obs = np.array([seed], dtype=np.int64)
            info = dict(
                obstacle_sampling_spec=request["obstacle_sampling_spec"],
                scene=request["scene"],
            )
            self.scenes[i] = obs, info
            result[i] = True, obs, info, ""
        return result

    def export_reset_scenes(self, indices):
        return {i: deepcopy(self.scenes[i]) for i in indices}

    def import_reset_scenes(self, packets):
        return deepcopy(packets)

    def close(self):
        self.closed = True


def requests():
    return {
        0: dict(scene="hybrid", terminate_on_success=False),
        1: dict(scene="static", terminate_on_success=False),
        2: dict(scene="hybrid", terminate_on_success=False),
    }


def sequence(sampler):
    return [
        (i, int(obs[0]), info["scene"])
        for i, (obs, info) in sorted(sampler.reset_many(requests()).items())
    ]


def test_mixed_queue_resume_preserves_each_stream_despite_completion_order():
    c = config()
    sampler = TargetScenePrefetch(Pool(), c, pool_factory=Pool)
    try:
        sequence(sampler)
        state = sampler.state_dict()
        assert state["layout_timings"]
        assert sampler.metrics()["scene_prefetch_layout_timings"]
        assert sampler.metrics()["scene_prefetch_oldest_pending_seconds"] >= 0.0
        expected = [sequence(sampler) for _ in range(5)]
        assert sampler.sampling_retries > 0
        assert any("obstacle_sampling_spec" in r for r in sampler.background_pool.calls)
    finally:
        sampler.close()
    restored = TargetScenePrefetch(Pool(), c, state=state, pool_factory=Pool)
    try:
        for family, timing in state["layout_timings"].items():
            assert (
                restored.metrics()["scene_prefetch_layout_timings"][family]["tasks"]
                >= timing["tasks"]
            )
        assert [sequence(restored) for _ in range(5)] == expected
        assert restored.consumed == 18
    finally:
        restored.close()
    assert all(not t.is_alive() for t in sampler.threads + restored.threads)


def test_worker_failure_propagates_instead_of_replacing_a_difficult_scene():
    class BrokenPool(Pool):
        def try_reset_many(self, *args, **kwargs):
            raise ValueError("broken simulation")

    sampler = TargetScenePrefetch(Pool(), config(), pool_factory=BrokenPool)
    try:
        with pytest.raises(RuntimeError, match="broken simulation"):
            sampler.reset_many(requests())
    finally:
        sampler.close()


def test_prefetch_rejects_conflicting_cpu_assignment():
    c = config()
    c["train"]["target_scene_prefetch"]["cpu_ids"] = [0, 6]
    with pytest.raises(ValueError, match="overlap"):
        validate_target_scene_prefetch(c)


def test_producers_fill_unissued_current_blocks_before_future_packets():
    sampler = object.__new__(TargetScenePrefetch)
    sampler.block_size = 16
    sampler.next_consume = dict(static=0, hybrid=0)
    sampler.next_task = dict(static=19, hybrid=10)
    sampler.limits = dict(static=20, hybrid=30)
    sampler.ready = dict(static=dict.fromkeys(range(19)), hybrid={})
    sampler.pending = {("hybrid", i): i for i in range(10)}
    # Old outstanding/capacity ratios select static; that only builds the
    # next block while six hybrid tasks have not even started.
    assert min(sampler.limits, key=sampler._production_priority) == "hybrid"
    sampler.next_task["hybrid"] = 16
    assert sampler._production_priority("hybrid")[0]


def test_opening_proposals_prioritise_exterior_but_keep_fallback():
    opening = dict(origin=np.array([0.0, 0.0, 1.0]), inward=np.array([0.0, 0.0, -1.0]))
    tcp = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 1.3], [0.0, 0.0, 0.9]])
    np.testing.assert_array_equal(
        opening_channel_indices(
            tcp, np.arange(3), opening, np.array([0.04, 0.04, 0.08]), 0.02
        ),
        [1],
    )
    np.testing.assert_array_equal(
        opening_channel_indices(
            tcp, np.array([0, 2]), opening, np.array([0.04, 0.04, 0.08]), 0.02
        ),
        [0, 2],
    )


def task_seed(scene_index, task):
    rng = np.random.default_rng(
        int(
            np.random.SeedSequence(
                [config()["seed"], scene_index, task, 710029]
            ).generate_state(1)[0]
        )
    )
    rng.integers(0, 2**31 - 1)  # Fake pool's initial rejected reset.
    return int(rng.integers(0, 2**31 - 1))


def test_block_reordering_hides_a_slow_head_but_never_drops_it_on_resume():
    release = threading.Event()
    slow_seed = task_seed(1, 0)

    class SlowPool(Pool):
        def try_reset_many(self, requests, *, seeds):
            if any(s == slow_seed for s in seeds.values()):
                assert release.wait(10), "test did not release slow scene"
            return super().try_reset_many(requests, seeds=seeds)

    c = config()
    c["train"]["target_scene_prefetch"]["block_size"] = 2
    sampler = TargetScenePrefetch(Pool(), c, pool_factory=SlowPool)
    request = {0: dict(scene="hybrid", terminate_on_success=False)}
    try:
        result = sampler.reset_many(request)[0]
        assert result[1]["scene_prefetch_task"] == ("hybrid", 1)
        state = sampler.state_dict()
        assert state["consumed_ahead"]["hybrid"] == {1}
        observed = []
        consumer = threading.Thread(
            target=lambda: observed.append(sampler.reset_many(request)[0])
        )
        consumer.start()
        time.sleep(0.03)
        assert not observed  # Next block cannot bypass the difficult task forever.
        release.set()
        consumer.join(10)
        assert not consumer.is_alive()
        assert observed[0][1]["scene_prefetch_task"] == ("hybrid", 0)
        assert sampler.next_consume["hybrid"] == 2
    finally:
        release.set()
        sampler.close()
    restored = TargetScenePrefetch(Pool(), c, state=state, pool_factory=SlowPool)
    try:
        first = restored.reset_many(request)[0][1]["scene_prefetch_task"]
        assert first == ("hybrid", 0)
        assert restored.next_consume["hybrid"] == 2  # Task 1 was already consumed.
        following = [
            restored.reset_many(request)[0][1]["scene_prefetch_task"] for _ in range(2)
        ]
        assert {task[1] for task in following} == {2, 3}
    finally:
        restored.close()


def test_legacy_ordered_queue_migrates_with_more_workers_without_losing_tasks():
    c = config()
    original = TargetScenePrefetch(Pool(), c, pool_factory=Pool)
    try:
        original.reset_many({0: dict(scene="static", terminate_on_success=False)})
        state = original.state_dict()
    finally:
        original.close()
    state["format"] = "target-reset-v1"
    for key in ("block_size", "consumed_ahead", "bypassed"):
        state.pop(key)
    assigned = {
        (scene, task) for scene, tasks in state["ready"].items() for task in tasks
    }
    assigned.update(dict(state["pending"]))
    c["train"]["target_scene_prefetch"].update(
        num_workers=3, capacity=6, cpu_ids=[4, 10, 5], block_size=2
    )
    restored = TargetScenePrefetch(Pool(), c, state=state, pool_factory=Pool)
    try:
        observed = set()
        for scene in ("static", "hybrid"):
            count = sum(kind == scene for kind, _ in assigned)
            for _ in range(count):
                info = restored.reset_many(
                    {0: dict(scene=scene, terminate_on_success=False)}
                )[0][1]
                observed.add(info["scene_prefetch_task"])
        assert observed == assigned
        assert restored.state_dict()["format"] == "target-reset-v2"
    finally:
        restored.close()


def test_metadata_rename_preserves_saved_queue_but_rejects_physical_changes():
    from rl_risk_sac.envs.target_scene_prefetch import _scene_signature

    c = config()
    c["train"]["target_scene_prefetch"]["block_size"] = 0
    old = deepcopy(c)
    reference = old["thesis"].pop("scene_reference_checkpoint")
    old["thesis"]["generalization_scenes"] = dict(
        enabled=False, reference_checkpoint=reference
    )
    old["thesis"]["path_scene_base_validation"] = dict(enabled=False)
    old["train"]["scene_prefetch"] = dict(enabled=False)
    sampler = TargetScenePrefetch(Pool(), c, pool_factory=Pool)
    try:
        sequence(sampler)
        state = sampler.state_dict()
        expected = [sequence(sampler) for _ in range(3)]
    finally:
        sampler.close()
    state["signature"] = _scene_signature(old)
    restored = TargetScenePrefetch(
        Pool(), c, state=state, checkpoint_config=old, pool_factory=Pool
    )
    try:
        assert [sequence(restored) for _ in range(3)] == expected
    finally:
        restored.close()
    changed = deepcopy(c)
    changed["robot"]["base_position"][0] += 0.1
    with pytest.raises(ValueError, match="contract mismatch"):
        TargetScenePrefetch(
            Pool(), changed, state=state, checkpoint_config=old, pool_factory=Pool
        )
