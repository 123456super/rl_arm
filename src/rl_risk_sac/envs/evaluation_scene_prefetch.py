"""Prepare a finite evaluation cohort without changing or retrying its seeds."""
from __future__ import annotations

from copy import deepcopy
import threading
import time

import numpy as np

from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool, SceneSamplingResetError


class EvaluationScenePrefetch:
    """Each producer owns one pipe; only the caller touches foreground pipes.

    Unlike the training queue, a failed reset remains a failed case. Results
    are keyed by the requested scene and seed, never by completion order.
    """

    def __init__(self, pool, config, tasks, *, cpu_ids, capacity=24,
                 pool_factory=ParallelThesisEnvPool):
        self.tasks = tuple((str(scene), int(seed)) for scene, seed in tasks)
        self.task_set = set(self.tasks)
        if (not self.tasks or len(set(self.tasks)) != len(self.tasks)
                or any(scene not in {'static', 'hybrid'} for scene, _ in self.tasks)):
            raise ValueError('evaluation prefetch needs unique static/hybrid scene-seed pairs')
        if not cpu_ids or len(set(cpu_ids)) != len(cpu_ids) or capacity < len(cpu_ids):
            raise ValueError('evaluation prefetch needs distinct CPUs and capacity >= workers')
        self.pool, self.capacity = pool, capacity
        self.condition = threading.Condition()
        self.next_task = 0
        self.ready, self.pending, self.consumed = {}, set(), set()
        self.stopped = self.closed = False
        self.failure = None
        self.wait_seconds = self.import_seconds = self.producer_seconds = 0.
        self.generated = 0
        background = deepcopy(config)
        background['train'].setdefault('target_scene_prefetch', {})['enabled'] = False
        self.background_pool = pool_factory(background,
            [seed for _, seed in self.tasks[:len(cpu_ids)]]
            + [self.tasks[0][1]] * max(0, len(cpu_ids)-len(self.tasks)), cpu_ids=cpu_ids)
        self.threads = [threading.Thread(target=self._produce, args=(i,), daemon=True,
                                        name=f'evaluation-scenes-{i}') for i in range(len(cpu_ids))]
        for thread in self.threads:
            thread.start()

    def _produce(self, index):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.next_task == len(self.tasks)
                        or len(self.pending)+len(self.ready) < self.capacity)
                    if self.stopped or self.next_task == len(self.tasks):
                        return
                    key = self.tasks[self.next_task]
                    self.next_task += 1
                    self.pending.add(key)
                scene, seed = key
                started = time.perf_counter()
                ok, obs, info, error = self.background_pool.try_reset_many(
                    {index: dict(scene=scene, terminate_on_success=False)}, seeds={index: seed})[index]
                if ok:
                    snapshot = self.background_pool.export_reset_scenes([index])[index]
                    result = (snapshot, obs.copy(), deepcopy(info.get('obstacle_sampling_spec')))
                else:
                    result = SceneSamplingResetError(f'seed={seed}; {error}; '
                        f"retry_contract={info.get('sampling_retry_contract')}")
                with self.condition:
                    if self.stopped:
                        return
                    self.ready[key] = result
                    self.pending.remove(key)
                    self.generated += 1
                    self.producer_seconds += time.perf_counter()-started
                    self.condition.notify_all()
        except BaseException as error:
            with self.condition:
                if not self.stopped:
                    self.failure = error
                self.condition.notify_all()

    def reset_many(self, requests, *, seeds):
        keys = {i: (c.get('scene'), int(seeds[i])) for i, c in requests.items()}
        if (any(c != dict(scene=c.get('scene'), terminate_on_success=False) for c in requests.values())
                or len(keys) > self.capacity or len(set(keys.values())) != len(keys)
                or any(k not in self.task_set or k in self.consumed for k in keys.values())):
            raise ValueError('reset is outside the unused fixed evaluation cohort')
        # The evaluator assigns cases in plan order, regardless of worker finish order.
        requested = set(keys.values())
        remaining_plan = [key for key in self.tasks if key not in self.consumed]
        if set(remaining_plan[:len(requested)]) != requested:
            raise ValueError('evaluation prefetch requests must consume the next planned cases')
        started = time.perf_counter()
        with self.condition:
            self.condition.wait_for(lambda: self.stopped or self.failure is not None
                or all(key in self.ready for key in keys.values()))
            if self.failure is not None:
                raise RuntimeError('evaluation scene producer failed') from self.failure
            if self.stopped:
                raise RuntimeError('evaluation scene prefetch closed')
            packets = {i: self.ready.pop(key) for i, key in keys.items()}
            self.consumed.update(keys.values())
            self.wait_seconds += time.perf_counter()-started
            self.condition.notify_all()
        for packet in packets.values():
            if isinstance(packet, Exception):
                raise packet
        started = time.perf_counter()
        resets = self.pool.import_reset_scenes({i: packet[0] for i, packet in packets.items()})
        self.import_seconds += time.perf_counter()-started
        for i, (_, expected_obs, expected_spec) in packets.items():
            obs, info = resets[i]
            if not np.array_equal(obs, expected_obs) or info.get('obstacle_sampling_spec') != expected_spec:
                raise RuntimeError(f'fixed-seed scene transfer changed observation/spec: {keys[i]}')
        return resets

    def metrics(self):
        with self.condition:
            return dict(enabled=True, fixed_seed_cohort=True, seed_retries=0,
                generated=self.generated, consumed=len(self.consumed), ready=len(self.ready),
                capacity=self.capacity, workers=len(self.threads),
                wait_seconds=self.wait_seconds, import_seconds=self.import_seconds,
                producer_worker_seconds=self.producer_seconds)

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.stopped = self.closed = True
            self.condition.notify_all()
        for process in getattr(self.background_pool, 'processes', ()):
            if process.is_alive():
                process.terminate()
        for thread in self.threads:
            thread.join()
        self.background_pool.close()
