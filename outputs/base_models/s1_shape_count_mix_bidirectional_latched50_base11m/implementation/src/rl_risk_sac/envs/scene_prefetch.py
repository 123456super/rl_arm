"""Bounded background validation of fresh static scenes.

Accepted scenes cross process boundaries as serialized MuJoCo/Python reset
snapshots, never live pointers. The learner collects new on-policy steps.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
from numbers import Integral
import threading
import time
import traceback

import numpy as np

from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool


def validate_scene_prefetch(config: dict) -> None:
    settings = config['train'].get('scene_prefetch', {})
    if not isinstance(settings, dict):
        raise ValueError('train.scene_prefetch must be a mapping')
    unknown = set(settings) - {'enabled', 'num_workers', 'capacity', 'cpu_ids'}
    if unknown:
        raise ValueError(f'unknown scene_prefetch settings: {sorted(unknown)}')
    if not isinstance(settings.get('enabled', False), bool):
        raise ValueError('scene_prefetch.enabled must be a boolean')
    if not settings.get('enabled', False):
        return
    thesis = config['thesis']
    if thesis['stage'] != 's1' or any(
        float(weight) > 0 for scene, weight in thesis['scene_mixture']['s1'].items()
        if scene != 'static'
    ) or float(thesis['scene_mixture']['s1'].get('static', 0)) <= 0:
        raise ValueError('scene_prefetch requires static-only S1')
    if not thesis.get('path_scene_base_validation', {}).get('enabled', False):
        raise ValueError('scene_prefetch requires Base path validation')
    if config['train'].get('hard_scene_rehearsal', {}).get('enabled', False):
        raise ValueError('scene_prefetch does not support hard-scene rehearsal')
    workers = settings.get('num_workers', 4)
    capacity = settings.get('capacity', 2 * int(config['train']['num_envs']))
    for name, value in [('num_workers', workers), ('capacity', capacity)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'scene_prefetch.{name} must be a positive integer')
    if capacity < workers:
        raise ValueError('scene_prefetch.capacity must be at least num_workers')
    cpu_ids = settings.get('cpu_ids')
    if (not isinstance(cpu_ids, list) or len(cpu_ids) != workers
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in cpu_ids)
            or len(set(cpu_ids)) != workers):
        raise ValueError('scene_prefetch.cpu_ids needs one unique CPU per worker')
    training_cpus = (config['train'].get('cpu_ids', [])[:int(config['train']['num_envs'])]
                     if config['train'].get('cpu_affinity', False) else [])
    if set(cpu_ids) & set(training_cpus):
        raise ValueError('scene_prefetch.cpu_ids must not overlap training workers')


class _WorkerView:
    """One coordinator owns one worker pipe; unrelated workers never wait.

    Screening uses the dedicated step_base_validation_many command, which
    does not mutate the foreground pool's pending-step bookkeeping.
    """
    def __init__(self, pool, index):
        self.pool, self.index = pool, index

    def _reset(self, name, requests, seeds):
        if set(requests) != {0} or (seeds is not None and set(seeds) != {0}):
            raise ValueError('scene worker expects one local reset')
        values = getattr(self.pool, name)(
            {self.index: requests[0]},
            seeds=None if seeds is None else {self.index: seeds[0]})
        return {0: values[self.index]}

    def try_reset_many(self, requests, *, seeds=None):
        return self._reset('try_reset_many', requests, seeds)

    def reset_many(self, requests, *, seeds=None):
        return self._reset('reset_many', requests, seeds)

    def replay_reset_many(self, requests, *, seeds):
        name = 'replay_reset_many' if hasattr(self.pool, 'replay_reset_many') else 'reset_many'
        return self._reset(name, requests, seeds)

    def step_many(self, actions):
        return self.step_base_validation_many(actions)

    def step_base_validation_many(self, actions):
        method = getattr(self.pool, 'step_base_validation_many', self.pool.step_many)
        return {0: method({self.index: actions[0]})[self.index]}

    def set_mesh_clearance_diagnostics(self, indices, enabled):
        self.pool.set_mesh_clearance_diagnostics([self.index], enabled)

    def export_static_scenes(self, indices):
        return {0: self.pool.export_static_scenes([self.index])[self.index]}


class PrefetchedSceneValidator:
    """Independent deterministic tasks, consumed in assignment order.

    A fast worker immediately starts its next task. Checkpoints atomically
    capture completed packets, in-flight task seeds and the assignment RNG;
    unfinished tasks replay from their own seed without blocking a save.
    """
    FORMAT = 3
    CONTRACT = {'scene': 'static', 'terminate_on_success': False}

    def __init__(self, pool, agent, config, validator_factory, *, state=None,
                 pool_factory=ParallelThesisEnvPool):
        validate_scene_prefetch(config)
        if not config['train'].get('scene_prefetch', {}).get('enabled', False):
            raise ValueError('scene_prefetch is not enabled')
        if (not getattr(agent, 'freeze_base_actor', False)
                or any(parameter.requires_grad for parameter in agent.actor.parameters())):
            raise ValueError('scene_prefetch requires a frozen Base actor')
        self.pool = pool
        self.settings = config['train']['scene_prefetch']
        self.workers = int(self.settings.get('num_workers', 4))
        self.capacity = int(self.settings.get('capacity', 2 * config['train']['num_envs']))
        self.rng = np.random.RandomState((int(config['seed']) ^ 0x5343454E) & 0xFFFFFFFF)
        self.condition = threading.Condition()
        self.cancel_event = threading.Event()
        self.ready = {}
        self.pending = {}
        self.retry = deque()
        self.next_task = self.next_consume = 0
        self.stopped = False
        self.closed = False
        self.failure = None
        self.generated = self.consumed = 0
        self.wait_seconds = self.reset_seconds = 0.
        self.validation_metrics = {}
        # Exclude clocks, device placement and training budget from identity.
        # Hash actual frozen weights too: an embedded Base must not silently
        # inherit scenes screened against a different actor.
        import mujoco
        digest = hashlib.sha256(json.dumps(
            {'robot': config['robot'], 'thesis': config['thesis'],
             'mujoco': mujoco.__version__,
             'base_direct_plane_input': getattr(agent, 'base_direct_plane_input', None),
             'base_plane_enabled': getattr(agent, 'base_plane_enabled', None),
             'base_observation_scaling': getattr(agent, 'base_observation_scaling', None)},
            sort_keys=True, separators=(',', ':')).encode())
        for name, value in sorted(agent.actor.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        self.signature = digest.hexdigest()
        if state is not None:
            self._restore(state)
        # Spawn before coordinator threads start; process-wide spawn
        # thread-limit variables must not race with learner initialization.
        self.background_pool = pool_factory(
            config, [int(config['seed']) + i * 9973 for i in range(self.workers)],
            cpu_ids=list(self.settings['cpu_ids']))
        try:
            self.threads = [threading.Thread(
                target=self._produce, args=(index, agent, config, validator_factory),
                name=f'scene-prefetch-{index}', daemon=True) for index in range(self.workers)]
            for thread in self.threads:
                thread.start()
        except BaseException:
            with self.condition:
                self.stopped = True
                self.cancel_event.set()
                self.condition.notify_all()
            for thread in getattr(self, 'threads', []):
                if thread.ident is not None:
                    thread.join()
            self.background_pool.close()
            raise

    def _restore(self, state):
        version = state.get('format')
        if (version not in (2, self.FORMAT) or state.get('signature') != self.signature
                or state.get('num_workers') != self.workers):
            raise ValueError('scene_prefetch checkpoint does not match scene rules, Base or workers')
        packets = deepcopy(state['queue'])
        if version == 2:
            # Consume every historical FIFO packet before new independent
            # tasks. Future candidates use the migrated assignment RNG.
            self.ready = dict(enumerate(packets))
            self.next_task = len(packets)
        else:
            self.ready = dict(packets)
            self.pending = dict(state['pending'])
            self.next_task, self.next_consume = state['next_task'], state['next_consume']
            self.retry.extend(sorted(self.pending))
        if self.next_task - self.next_consume > self.capacity:
            raise ValueError('scene_prefetch capacity is smaller than the saved task window')
        if (set(self.ready) & set(self.pending) or
                set(self.ready) | set(self.pending) != set(range(self.next_consume, self.next_task))):
            raise ValueError('scene_prefetch checkpoint has missing or duplicate tasks')
        self.rng.set_state(state['rng'])
        self.generated = int(state['generated'])
        self.consumed = int(state['consumed'])
        self.wait_seconds = float(state['wait_seconds'])
        self.reset_seconds = float(state['reset_seconds'])
        self.validation_metrics = deepcopy(state['validation_metrics'])

    def _raise_failure(self):
        if self.failure is not None:
            error, detail = self.failure
            raise RuntimeError(f'background scene validation failed: {detail}') from error

    def _produce(self, index, agent, config, validator_factory):
        view = _WorkerView(self.background_pool, index)
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or (
                        self.retry or self.next_task - self.next_consume < self.capacity))
                    if self.stopped:
                        return
                    if self.retry:
                        task = self.retry.popleft()
                        task_seed = self.pending[task]
                    else:
                        task, task_seed = self.next_task, int(self.rng.randint(0, 2**31 - 1))
                        self.next_task += 1
                        self.pending[task] = task_seed
                # A task's retry stream is independent of worker identity,
                # completion timing, thread scheduling and checkpoint timing.
                validator = validator_factory(view, agent, config,
                    rng=np.random.RandomState(task_seed), cancel_event=self.cancel_event)
                observation, info = validator.reset_many({0: dict(self.CONTRACT)})[0]
                snapshot = view.export_static_scenes([0])[0]
                contract, seed = validator.accepted_reset_requests[0]
                packet = {'contract': deepcopy(contract), 'seed': int(seed),
                          'observation': observation.copy(), 'scene_state': snapshot,
                          'sampling_spec': deepcopy(info.get('obstacle_sampling_spec'))}
                metrics = validator.metrics()
                with self.condition:
                    if self.stopped:
                        return
                    del self.pending[task]
                    self.ready[task] = packet
                    self.generated += 1
                    for name, value in metrics.items():
                        if name != 'base_validation_acceptance_rate':
                            self.validation_metrics[name] = self.validation_metrics.get(name, 0) + value
                    candidates = self.validation_metrics['base_validation_candidates']
                    self.validation_metrics['base_validation_acceptance_rate'] = (
                        self.validation_metrics['base_validation_accepted_collision']
                        + self.validation_metrics['base_validation_accepted_clearance']) / max(1, candidates)
                    self.condition.notify_all()
        except BaseException as error:
            with self.condition:
                if not self.stopped:
                    self.failure = (error, traceback.format_exc())
                    self.stopped = True
                    self.cancel_event.set()
                self.condition.notify_all()

    def reset_many(self, requests):
        if any(contract != self.CONTRACT for contract in requests.values()):
            raise ValueError('scene_prefetch received an unsupported reset contract')
        result = {}
        remaining = list(requests)
        # Drain in chunks, so a reset larger than queue capacity cannot deadlock.
        while remaining:
            started = time.perf_counter()
            with self.condition:
                self.condition.wait_for(lambda: self.next_consume in self.ready
                                        or self.failure is not None or self.stopped)
                self._raise_failure()
                if self.stopped:
                    raise RuntimeError('scene_prefetch is closed')
                packets = []
                while len(packets) < len(remaining) and self.next_consume in self.ready:
                    packets.append(self.ready.pop(self.next_consume))
                    self.next_consume += 1
                indices = remaining[:len(packets)]
                self.consumed += len(packets)
                self.wait_seconds += time.perf_counter() - started
                self.condition.notify_all()
            started = time.perf_counter()
            resets = self.pool.import_static_scenes({
                index: packet['scene_state'] for index, packet in zip(indices, packets)})
            self.reset_seconds += time.perf_counter() - started
            for index, packet in zip(indices, packets):
                observation, info = resets[index]
                # Fail explicitly if a reset recipe ceased to reproduce the
                # accepted scene. Never silently use an unvalidated replacement.
                if (not np.array_equal(observation, packet['observation'])
                        or info.get('obstacle_sampling_spec') != packet['sampling_spec']):
                    raise RuntimeError(f'prefetched scene seed {packet["seed"]} did not reproduce')
                result[index] = (observation, {**info, 'scene_seed': packet['seed'],
                                               'sampling_source': 'random'})
            remaining = remaining[len(indices):]
        return result

    def metrics(self):
        with self.condition:
            self._raise_failure()
            usable = 0
            while self.next_consume + usable in self.ready:
                usable += 1
            return {**self.validation_metrics,
                    'scene_prefetch_generated': self.generated,
                    'scene_prefetch_consumed': self.consumed,
                    'scene_prefetch_ready': len(self.ready),
                    'scene_prefetch_ready_usable': usable,
                    'scene_prefetch_inflight': len(self.pending),
                    'scene_prefetch_ready_bytes': sum(
                        len(packet['scene_state']) for packet in self.ready.values()
                        if isinstance(packet['scene_state'], bytes)),
                    'scene_prefetch_wait_seconds': self.wait_seconds,
                    'scene_prefetch_reset_seconds': self.reset_seconds}

    def state_dict(self):
        with self.condition:
            self._raise_failure()
            return deepcopy({
                    'format': self.FORMAT, 'signature': self.signature,
                    'num_workers': self.workers, 'queue': sorted(self.ready.items()),
                    'pending': sorted(self.pending.items()),
                    'next_task': self.next_task, 'next_consume': self.next_consume,
                    'rng': self.rng.get_state(), 'generated': self.generated,
                    'consumed': self.consumed, 'wait_seconds': self.wait_seconds,
                    'reset_seconds': self.reset_seconds,
                    'validation_metrics': self.validation_metrics,
                })

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.stopped = True
            self.cancel_event.set()
            self.condition.notify_all()
        # Each coordinator owns its pipe until cancellation is observed;
        # never close it concurrently while an individual reset is running.
        for thread in self.threads:
            thread.join()
        self.background_pool.close()
