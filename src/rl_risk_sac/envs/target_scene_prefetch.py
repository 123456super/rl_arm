"""Fresh certified target scenes produced outside the synchronous PPO pool.

Separate ordered streams for static/hybrid episodes preserve the learner's
mixture. A slow layout is awaited, never discarded in favour of an easy one.
Completed snapshots and independent in-flight seeds survive checkpoints.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
from numbers import Integral
from pathlib import Path
import threading
import time
import traceback

import numpy as np

from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool


def validate_target_scene_prefetch(config):
    s = config["train"].get("target_scene_prefetch", {})
    if (
        not isinstance(s, dict)
        or set(s) - {"enabled", "num_workers", "capacity", "cpu_ids", "block_size"}
        or not isinstance(s.get("enabled", False), bool)
    ):
        raise ValueError("invalid train.target_scene_prefetch settings")
    if not s.get("enabled", False):
        return
    t = config["thesis"]
    mixture = t["scene_mixture"][t["stage"]]
    if (
        not t.get("target_dynamic", {}).get("enabled", False)
        or not t.get("target_scenes", {}).get("enabled", False)
        or any(v > 0 and k not in {"static", "hybrid"} for k, v in mixture.items())
    ):
        raise ValueError("target_scene_prefetch requires target static/hybrid scenes")
    for key in ("num_workers", "capacity"):
        if (
            isinstance(s.get(key), bool)
            or not isinstance(s.get(key), Integral)
            or s[key] < 1
        ):
            raise ValueError(f"target_scene_prefetch.{key} must be a positive integer")
    if s["capacity"] < max(s["num_workers"], sum(v > 0 for v in mixture.values())):
        raise ValueError(
            "target_scene_prefetch capacity must cover workers and scene streams"
        )
    block = s.get("block_size", 0)
    if isinstance(block, bool) or not isinstance(block, Integral) or block < 0:
        raise ValueError(
            "target_scene_prefetch.block_size must be a nonnegative integer"
        )
    cpus = s.get("cpu_ids")
    if (
        not isinstance(cpus, list)
        or len(cpus) != s["num_workers"]
        or any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in cpus
        )
        or len(set(cpus)) != len(cpus)
    ):
        raise ValueError("target_scene_prefetch needs one distinct CPU per worker")
    foreground = (
        config["train"].get("cpu_ids", [])[: config["train"]["num_envs"]]
        if config["train"].get("cpu_affinity", False)
        else []
    )
    if set(cpus) & set(foreground):
        raise ValueError("target_scene_prefetch CPUs overlap foreground workers")


def _signature_payload(config):
    import mujoco

    return dict(
        robot=config["robot"],
        thesis=config["thesis"],
        seed=int(config["seed"]),
        mujoco=mujoco.__version__,
        max_attempts=int(config["train"].get("scene_reset_max_attempts", 16)),
    )


def _scene_signature(config):
    payload = _signature_payload(config)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    t = config["thesis"]
    reference = t.get("scene_reference_checkpoint")
    if reference is None:
        reference = t["generalization_scenes"]["reference_checkpoint"]
    for filename in (
        reference,
        t["target_dynamic"]["reference_gate_checkpoint"],
        t["dynamic_prediction"]["checkpoint"],
    ):
        with Path(filename).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class TargetScenePrefetch:
    # Strict mode reproduces future scene order. Block mode permits readiness
    # order within fixed task blocks; every task in a block must be consumed
    # before the next block. This bounds transient difficulty bias. Resume
    # preserves all tasks/seeds/consumed holes, but future completion order can
    # differ across machines or process counts in the adaptive mode.
    FORMAT = "target-reset-v2"

    def __init__(
        self,
        pool,
        config,
        *,
        state=None,
        pool_factory=ParallelThesisEnvPool,
        checkpoint_config=None,
    ):
        validate_target_scene_prefetch(config)
        self.pool, self.settings = pool, config["train"]["target_scene_prefetch"]
        if not self.settings["enabled"]:
            raise ValueError("target_scene_prefetch is disabled")
        self.workers, self.capacity = (
            self.settings["num_workers"],
            self.settings["capacity"],
        )
        self.block_size = int(self.settings.get("block_size", 0))
        self.seed = int(config["seed"])
        mixture = config["thesis"]["scene_mixture"][config["thesis"]["stage"]]
        self.scenes = tuple(k for k in ("static", "hybrid") if mixture.get(k, 0) > 0)
        # Capacity follows the requested mixture. At least one slot per stream.
        self.limits = dict.fromkeys(self.scenes, 1)
        while sum(self.limits.values()) < self.capacity:
            scene = min(self.scenes, key=lambda k: self.limits[k] / mixture[k])
            self.limits[scene] += 1
        self.ready = {k: {} for k in self.scenes}
        self.pending = {}
        self.retry = deque()
        self.next_task = dict.fromkeys(self.scenes, 0)
        self.next_consume = dict.fromkeys(self.scenes, 0)
        self.consumed_ahead = {k: set() for k in self.scenes}
        self.bypassed = 0
        self.condition = threading.Condition()
        self.pending_started = {}
        self.layout_timings = {}
        self.slow_tasks = deque(maxlen=8)
        self.stopped = self.closed = False
        self.failure = None
        self.generated = self.consumed = self.sampling_retries = 0
        self.wait_seconds = self.reset_seconds = self.producer_seconds = 0.0
        self.max_attempts = int(config["train"].get("scene_reset_max_attempts", 16))
        self.signature = _scene_signature(config)
        if state is not None:
            # Preserve queues only when the prior serialized config and actual
            # frozen weight bytes agree. Field-name cleanup alone is harmless.
            if (
                state.get("signature") != self.signature
                and checkpoint_config is not None
            ):
                from rl_risk_sac.utils.checkpoint_config import normalize_config

                if _signature_payload(
                    normalize_config(checkpoint_config)
                ) == _signature_payload(config) and state.get(
                    "signature"
                ) == _scene_signature(
                    checkpoint_config
                ):
                    state = dict(state, signature=self.signature)
            self._restore(state)
        background = deepcopy(config)
        background["train"]["target_scene_prefetch"]["enabled"] = False
        self.background_pool = pool_factory(
            background,
            [self.seed + i * 9973 for i in range(self.workers)],
            cpu_ids=self.settings["cpu_ids"],
        )
        self.threads = [
            threading.Thread(
                target=self._produce, args=(i,), name=f"target-scenes-{i}", daemon=True
            )
            for i in range(self.workers)
        ]
        for thread in self.threads:
            thread.start()

    def _restore(self, state):
        legacy = state.get("format") == "target-reset-v1"
        if (
            state.get("format") not in ("target-reset-v1", self.FORMAT)
            or state.get("signature") != self.signature
        ):
            raise ValueError(
                "target prefetch checkpoint scene/predictor/reference contract mismatch"
            )
        if not legacy and state["block_size"] != self.block_size:
            raise ValueError("target prefetch checkpoint block ordering changed")
        self.ready = deepcopy(state["ready"])
        for scene, packets in self.ready.items():
            for task, packet in packets.items():
                packet.setdefault("task", (scene, task))
        self.pending = dict(state["pending"])
        self.next_task, self.next_consume = dict(state["next_task"]), dict(
            state["next_consume"]
        )
        if not legacy:
            self.consumed_ahead = {
                k: set(v) for k, v in state["consumed_ahead"].items()
            }
            self.bypassed = int(state["bypassed"])
        if set(self.ready) != set(self.scenes):
            raise ValueError("target prefetch scene streams changed")
        for scene in self.scenes:
            tasks = set(self.ready[scene])
            pending = {task for kind, task in self.pending if kind == scene}
            holes = self.consumed_ahead[scene]
            head = self.next_consume[scene]
            end = (
                ((head // self.block_size) + 1) * self.block_size
                if self.block_size
                else head
            )
            if (
                tasks & pending
                or (tasks | pending) & holes
                or tasks | pending | holes != set(range(head, self.next_task[scene]))
                or len(tasks) + len(pending) > self.limits[scene]
                or any(i <= head or i >= end for i in holes)
            ):
                raise ValueError(
                    "target prefetch has missing/duplicate tasks or insufficient capacity"
                )
        self.retry.extend(sorted(self.pending))
        self.layout_timings = deepcopy(state.get("layout_timings", {}))
        self.slow_tasks.extend(deepcopy(state.get("slow_tasks", [])))
        for name in (
            "generated",
            "consumed",
            "sampling_retries",
            "wait_seconds",
            "reset_seconds",
            "producer_seconds",
        ):
            setattr(self, name, state[name])

    def _available(self):
        return [k for k in self.scenes if self._outstanding(k) < self.limits[k]]

    def _outstanding(self, scene):
        return len(self.ready[scene]) + sum(kind == scene for kind, _ in self.pending)

    def _block_end(self, scene):
        head = self.next_consume[scene]
        return (
            (head // self.block_size + 1) * self.block_size
            if self.block_size
            else head + 1
        )

    def _production_priority(self, scene):
        # Future ready packets do not help a consumer waiting for this block.
        # Issue its not-yet-started tasks before speculative future blocks.
        # Task IDs/seeds, acceptance tests and full-block consumption are fixed.
        deficit = max(0, self._block_end(scene) - self.next_task[scene])
        return (
            not bool(deficit),
            -deficit,
            self._outstanding(scene) / self.limits[scene],
        )

    def _eligible(self, scene):
        head = self.next_consume[scene]
        if not self.block_size:
            return head if head in self.ready[scene] else None
        end = (head // self.block_size + 1) * self.block_size
        return min((i for i in self.ready[scene] if head <= i < end), default=None)

    def _mark_consumed(self, scene, task):
        self.bypassed += int(task != self.next_consume[scene])
        self.consumed_ahead[scene].add(task)
        while self.next_consume[scene] in self.consumed_ahead[scene]:
            self.consumed_ahead[scene].remove(self.next_consume[scene])
            self.next_consume[scene] += 1

    def _raise_failure(self):
        if self.failure is not None:
            error, detail = self.failure
            raise RuntimeError(f"target scene producer failed: {detail}") from error

    def _produce(self, index):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.stopped or self.retry or self._available()
                    )
                    if self.stopped:
                        return
                    if self.retry:
                        key = min(
                            self.retry,
                            key=lambda k: (
                                k[1] >= self._block_end(k[0]),
                                k[1] - self.next_consume[k[0]],
                            ),
                        )
                        self.retry.remove(key)
                        task_seed = self.pending[key]
                    else:
                        scene = min(self._available(), key=self._production_priority)
                        task = self.next_task[scene]
                        self.next_task[scene] += 1
                        key = scene, task
                        task_seed = int(
                            np.random.SeedSequence(
                                [self.seed, self.scenes.index(scene), task, 710029]
                            ).generate_state(1)[0]
                        )
                        self.pending[key] = task_seed
                    self.pending_started[key] = time.perf_counter()
                rng = np.random.default_rng(task_seed)
                contract = dict(scene=key[0], terminate_on_success=False)
                started = time.perf_counter()
                retries = 0
                failed_seconds = 0.0
                last_error = ""
                for attempt in range(self.max_attempts):
                    with self.condition:
                        if self.stopped:
                            return
                    seed = int(rng.integers(0, 2**31 - 1))
                    attempt_started = time.perf_counter()
                    ok, obs, info, error = self.background_pool.try_reset_many(
                        {index: contract}, seeds={index: seed}
                    )[index]
                    if ok:
                        break
                    failed_seconds += time.perf_counter() - attempt_started
                    last_error = error[-400:]
                    contract = {**contract, **info["sampling_retry_contract"]}
                    retries += 1
                else:
                    raise RuntimeError(
                        f"target scene task {key} exhausted retries: {error}; {contract}"
                    )
                snapshot = self.background_pool.export_reset_scenes([index])[index]
                packet = dict(
                    scene_state=snapshot,
                    seed=seed,
                    observation=obs.copy(),
                    sampling_spec=deepcopy(info.get("obstacle_sampling_spec")),
                    reset_contract=deepcopy(contract),
                    task=key,
                )
                with self.condition:
                    if self.stopped:
                        return
                    self.ready[key[0]][key[1]] = packet
                    del self.pending[key]
                    self.pending_started.pop(key, None)
                    self.generated += 1
                    self.sampling_retries += retries
                    seconds = time.perf_counter() - started
                    self.producer_seconds += seconds
                    family = (packet["sampling_spec"] or {}).get("layout", "unknown")
                    label = f"{key[0]}:{family}"
                    timing = self.layout_timings.setdefault(
                        label,
                        dict(
                            tasks=0,
                            seconds=0.0,
                            max_seconds=0.0,
                            retries=0,
                            failed_seconds=0.0,
                        ),
                    )
                    timing["tasks"] += 1
                    timing["seconds"] += seconds
                    timing["max_seconds"] = max(timing["max_seconds"], seconds)
                    timing["retries"] += retries
                    timing["failed_seconds"] += failed_seconds
                    if seconds >= 10.0:
                        self.slow_tasks.append(
                            dict(
                                scene=key[0],
                                task=key[1],
                                family=family,
                                seconds=seconds,
                                retries=retries,
                                failed_seconds=failed_seconds,
                                last_error=last_error,
                            )
                        )
                    self.condition.notify_all()
        except BaseException as error:
            with self.condition:
                if not self.stopped:
                    self.failure = error, traceback.format_exc()
                    self.stopped = True
                self.condition.notify_all()

    def reset_many(self, requests):
        if any(
            c != dict(scene=c.get("scene"), terminate_on_success=False)
            or c["scene"] not in self.scenes
            for c in requests.values()
        ):
            raise ValueError(
                "target prefetch requires static/hybrid nonterminating reset contracts"
            )
        remaining, result = dict(requests), {}
        while remaining:
            started = time.perf_counter()
            with self.condition:
                self.condition.wait_for(
                    lambda: self.stopped
                    or self.failure is not None
                    or any(
                        self._eligible(c["scene"]) is not None
                        for c in remaining.values()
                    )
                )
                self._raise_failure()
                if self.stopped:
                    raise RuntimeError("target scene prefetch closed")
                packets = {}
                for i, contract in remaining.items():
                    scene = contract["scene"]
                    task = self._eligible(scene)
                    if task is not None:
                        packets[i] = self.ready[scene].pop(task)
                        self._mark_consumed(scene, task)
                self.consumed += len(packets)
                self.wait_seconds += time.perf_counter() - started
                self.condition.notify_all()
            started = time.perf_counter()
            resets = self.pool.import_reset_scenes(
                {i: p["scene_state"] for i, p in packets.items()}
            )
            self.reset_seconds += time.perf_counter() - started
            for i, packet in packets.items():
                obs, info = resets[i]
                if (
                    not np.array_equal(obs, packet["observation"])
                    or info.get("obstacle_sampling_spec") != packet["sampling_spec"]
                ):
                    raise RuntimeError(
                        "target reset transfer changed the certified observation/spec"
                    )
                result[i] = obs, {
                    **info,
                    "scene_seed": packet["seed"],
                    "sampling_source": "random",
                    "scene_prefetch_task": packet.get("task"),
                    "scene_reset_contract": packet.get("reset_contract"),
                }
                del remaining[i]
        return result

    def metrics(self):
        with self.condition:
            self._raise_failure()
            streams = {}
            for scene in self.scenes:
                head = self.next_consume[scene]
                if self.block_size:
                    end = (head // self.block_size + 1) * self.block_size
                    usable = sum(head <= i < end for i in self.ready[scene])
                else:
                    usable = 0
                    while head + usable in self.ready[scene]:
                        usable += 1
                streams[f"scene_prefetch_{scene}_ready"] = len(self.ready[scene])
                streams[f"scene_prefetch_{scene}_usable"] = usable
                streams[f"scene_prefetch_{scene}_pending"] = sum(
                    k == scene for k, _ in self.pending
                )
                streams[f"scene_prefetch_{scene}_block_pending"] = sum(
                    k == scene and head <= i < self._block_end(scene)
                    for k, i in self.pending
                )
            return dict(
                **streams,
                scene_prefetch_generated=self.generated,
                scene_prefetch_consumed=self.consumed,
                scene_prefetch_ready=sum(map(len, self.ready.values())),
                scene_prefetch_inflight=len(self.pending),
                scene_prefetch_ready_bytes=sum(
                    len(p["scene_state"])
                    for q in self.ready.values()
                    for p in q.values()
                ),
                scene_prefetch_wait_seconds=self.wait_seconds,
                scene_prefetch_reset_seconds=self.reset_seconds,
                scene_prefetch_producer_seconds=self.producer_seconds,
                scene_prefetch_block_size=self.block_size,
                scene_prefetch_bypassed=self.bypassed,
                scene_prefetch_oldest_pending_seconds=max(
                    (time.perf_counter() - t for t in self.pending_started.values()),
                    default=0.0,
                ),
                scene_prefetch_layout_timings=deepcopy(self.layout_timings),
                scene_prefetch_slow_tasks=list(self.slow_tasks),
                scene_sampling_reset_retries=self.sampling_retries,
                scene_generation_seconds=self.wait_seconds + self.reset_seconds,
            )

    def state_dict(self):
        with self.condition:
            self._raise_failure()
            return deepcopy(
                dict(
                    format=self.FORMAT,
                    signature=self.signature,
                    ready=self.ready,
                    pending=sorted(self.pending.items()),
                    next_task=self.next_task,
                    next_consume=self.next_consume,
                    block_size=self.block_size,
                    consumed_ahead=self.consumed_ahead,
                    bypassed=self.bypassed,
                    generated=self.generated,
                    consumed=self.consumed,
                    sampling_retries=self.sampling_retries,
                    wait_seconds=self.wait_seconds,
                    reset_seconds=self.reset_seconds,
                    producer_seconds=self.producer_seconds,
                    layout_timings=self.layout_timings,
                    slow_tasks=list(self.slow_tasks),
                )
            )

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.stopped = self.closed = True
            self.condition.notify_all()
        # Queue state has already recorded in-flight seeds. These private
        # simulators may be cancelled without touching any learner worker.
        for process in getattr(self.background_pool, "processes", ()):
            if process.is_alive():
                process.terminate()
        for thread in self.threads:
            thread.join()
        self.background_pool.close()
