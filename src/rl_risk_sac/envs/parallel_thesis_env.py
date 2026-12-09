from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Collection

import numpy as np


@dataclass(frozen=True)
class _WorkerFailure:
    exception_type: str
    message: str
    traceback: str


@dataclass(frozen=True)
class _SamplingFailure:
    info: dict[str, Any]
    message: str


class RemoteEnvironmentError(RuntimeError):
    """A non-sampling error, with its original worker traceback."""


class SceneSamplingResetError(RuntimeError):
    """A failed strict reset; the worker is still alive and can be retried."""


# Every MuJoCo environment is deliberately pinned to one physical CPU.  A
# spawned child imports NumPy/PyTorch before entering ``_worker``; without
# these limits their native runtimes size thread pools for the whole machine
# and then all of those threads contend for the child's single assigned CPU.
# Set the variables only while children are spawned so the CUDA learner keeps
# its own process-wide threading policy.
_WORKER_THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _restore_environment(previous: dict[str, str | None]) -> None:
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _environment_class(config: dict[str, Any]):
    """Return the sole supported reference-PPO environment."""
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
    return ThesisHomotopyEnv


def _worker(
    connection: Connection,
    config: dict[str, Any],
    seed: int,
    cpu_id: int | None,
    step_info_keys: tuple[str, ...] | None,
) -> None:
    if cpu_id is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(cpu_id)})
    # The environment's LSTM performs small CPU inference calls.  One native
    # thread is faster here and, crucially, matches the one-core affinity
    # contract.  The inter-op setter must run before the first Torch operation
    # in this process.
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = _environment_class(config)(config)
    from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
    from rl_risk_sac.envs.thesis_scene_replay import (
        StaticSceneReplay, export_static_scene, import_static_scene, export_reset_scene,
    )
    scene_replay = StaticSceneReplay(env)
    last_reset = None
    current_observation = None
    risk_gate = None
    terminal_lqr = None
    cache_validation_resets = bool(
        config["thesis"].get("path_scene_base_validation", {}).get("enabled", False)
    )
    env.rng = np.random.default_rng(seed)
    try:
        connection.send(("ready", env.observation_space.shape[0], env.action_space.shape[0]))
        while True:
            command, payload = connection.recv()
            if command in {"reset", "try_reset", "replay_reset"}:
                if terminal_lqr is not None:
                    terminal_lqr.reset()
                contract, reset_seed = payload
                if command == "replay_reset":
                    cached = scene_replay.restore(contract, reset_seed)
                    if cached is not None:
                        last_reset = cached
                        current_observation = cached[0]
                        connection.send(cached)
                        continue
                # Release MuJoCo snapshots before a reset can remove bodies.
                scene_replay.clear()
                last_reset = None
                current_observation = None
                try:
                    env.configure_episode(**contract)
                    observation, info = env.reset(seed=reset_seed)
                except ObstacleSamplingError as error:
                    info = {"reset_seed": reset_seed,
                            "sampling_retry_contract": error.retry_contract}
                    message = f"seed={reset_seed}; {error}"
                    connection.send(
                        (False, None, info, message) if command == "try_reset"
                        else _SamplingFailure(info, message)
                    )
                else:
                    last_reset = (observation, info)
                    current_observation = observation
                    if command == "try_reset" and cache_validation_resets:
                        scene_replay.capture(contract, reset_seed, (observation, info))
                    connection.send((True, observation, info, "")
                                    if command == "try_reset" else (observation, info))
            elif command in {'export_static_scene', 'export_reset_scene'}:
                scene_replay.clear()
                if last_reset is None:
                    raise RuntimeError('no static reset is available for transfer')
                export = export_static_scene if command == 'export_static_scene' else export_reset_scene
                connection.send(export(env, last_reset))
            elif command in {'import_static_scene', 'import_reset_scene'}:
                if terminal_lqr is not None:
                    terminal_lqr.reset()
                scene_replay.clear()
                last_reset = import_static_scene(env, payload)
                current_observation = last_reset[0]
                connection.send(last_reset)
            elif command in {"step", "step_base_validation"}:
                profile_started = time.perf_counter() if os.environ.get("THESIS_PROFILE") == "1" else None
                if command == "step_base_validation":
                    result = env.step_base_validation(payload)
                elif isinstance(payload, dict):
                    result = (terminal_lqr.step if terminal_lqr is not None else env.step)(
                        payload["action"],
                        base_clearance_changes=payload.get(
                            "base_clearance_changes"
                        ),
                    )
                else:
                    result = (terminal_lqr.step if terminal_lqr is not None else env.step)(payload)
                current_observation = result[0]
                if profile_started is not None:
                    observation, reward, cost, terminated, truncated, info = result
                    info = dict(info)
                    info["_profile_env_step_s"] = time.perf_counter() - profile_started
                    result = (observation, reward, cost, terminated, truncated, info)
                if step_info_keys is not None and command == "step":
                    observation, reward, cost, terminated, truncated, info = result
                    info = {key: info[key] for key in step_info_keys}
                    result = (
                        observation, reward, cost, terminated, truncated, info,
                    )
                connection.send(result)
            elif command == 'configure_terminal_lqr':
                from rl_risk_sac.envs.terminal_lqr import TerminalLQR, TerminalLQRSettings
                if terminal_lqr is not None:
                    terminal_lqr.close()
                terminal_lqr = TerminalLQR(env, TerminalLQRSettings(**payload))
                connection.send(None)
            elif command == 'configure_static_risk':
                from rl_risk_sac.risk.static_gate import StaticRiskGate, RiskSettings
                if risk_gate is not None:
                    risk_gate.close()
                options = dict(payload)
                settings = RiskSettings(horizon_s=options.pop('horizon_s'))
                risk_gate = StaticRiskGate(env, settings=settings, **options)
                connection.send(risk_gate.contract)
            elif command == 'assess_static_risk':
                if risk_gate is None or current_observation is None:
                    raise RuntimeError('static risk requires a configured gate and a current observation')
                started = time.perf_counter()
                result = risk_gate.assess(current_observation, payload)
                result['threshold'] = risk_gate.threshold
                result['seconds'] = time.perf_counter() - started
                connection.send(result)
            elif command == 'static_rl_gate_features':
                from rl_risk_sac.risk.rl_gate import gate_features
                if current_observation is None:
                    raise RuntimeError('RL gate features require a current observation')
                connection.send(gate_features(env, current_observation, **payload))
            elif command == "rng_state":
                connection.send(env.rng.bit_generator.state)
            elif command == "pose_crossing_diagnostics":
                connection.send(env.pose_crossing_diagnostics())
            elif command == "base_clearance_changes":
                connection.send(env.base_clearance_changes(payload))
            elif command == "set_mesh_clearance_diagnostics":
                env.set_mesh_clearance_diagnostics(bool(payload))
                connection.send(None)
            elif command == 'set_training_diagnostics':
                scene_replay.clear()
                env.set_training_diagnostics(payload)
                connection.send(None)
            elif command == "set_rng":
                env.rng.bit_generator.state = payload
                connection.send(None)
            elif command == "close":
                connection.send(None)
                break
            else:
                raise ValueError(f"unknown parallel environment command {command!r}")
    except Exception as error:
        # Never reinterpret a programming/physics/configuration error as an
        # infeasible scene. Send its traceback before the worker terminates.
        connection.send(_WorkerFailure(type(error).__name__, str(error), traceback.format_exc()))
        raise
    finally:
        if terminal_lqr is not None:
            terminal_lqr.close()
        if risk_gate is not None:
            risk_gate.close()
        scene_replay.clear()
        env.close()
        connection.close()


class ParallelThesisEnvPool:
    """Process-isolated MuJoCo environments controlled by one learner process."""

    supports_base_clearance_step_context = True

    def set_training_diagnostics(self, mode: str) -> None:
        if mode not in {'full', 'minimal'}:
            raise ValueError('training diagnostics must be full or minimal')
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot change diagnostics during an environment step')
        for connection in self.connections:
            connection.send(('set_training_diagnostics', mode))
        for index in range(len(self.connections)):
            self._receive(index)

    def __init__(
        self,
        config: dict[str, Any],
        seeds: list[int],
        *,
        cpu_ids: list[int] | None = None,
        step_info_keys: Collection[str] | None = None,
        start_method: str = "spawn",
    ) -> None:
        if not seeds:
            raise ValueError("parallel environment pool requires at least one seed")
        if cpu_ids is not None and len(cpu_ids) != len(seeds):
            raise ValueError("cpu_ids must match the number of environment seeds")
        if start_method not in mp.get_all_start_methods():
            raise ValueError(f"unsupported multiprocessing start method {start_method!r}")
        context = mp.get_context(start_method)
        selected_info_keys = (
            None if step_info_keys is None else tuple(dict.fromkeys(step_info_keys))
        )
        self.connections: list[Connection] = []
        self.processes: list[mp.Process] = []
        self._pending_step_indices: tuple[int, ...] | None = None
        previous_thread_environment = {
            name: os.environ.get(name) for name in _WORKER_THREAD_ENVIRONMENT
        }
        os.environ.update(_WORKER_THREAD_ENVIRONMENT)
        try:
            for index, seed in enumerate(seeds):
                parent, child = context.Pipe()
                cpu_id = None if cpu_ids is None else int(cpu_ids[index])
                process = context.Process(
                    target=_worker,
                    args=(child, config, int(seed), cpu_id, selected_info_keys),
                    name=f"thesis-env-{index}",
                )
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        finally:
            _restore_environment(previous_thread_environment)
        ready = [self._receive(index) for index in range(len(self.connections))]
        if any(message[0] != "ready" for message in ready):
            self.close()
            raise RuntimeError(f"parallel environment failed to initialize: {ready}")
        dimensions = {(int(message[1]), int(message[2])) for message in ready}
        if len(dimensions) != 1:
            self.close()
            raise RuntimeError(f"parallel environments disagree on dimensions: {dimensions}")
        self.observation_dim, self.action_dim = dimensions.pop()

    def __len__(self) -> int:
        return len(self.connections)

    def _receive(self, index: int):
        message = self.connections[index].recv()
        if isinstance(message, _WorkerFailure):
            raise RemoteEnvironmentError(
                f"environment worker {index}: {message.exception_type}: "
                f"{message.message}\n{message.traceback}"
            )
        return message

    def reset_many(
        self, requests: dict[int, dict[str, Any]],
        *, seeds: dict[int, int] | None = None,
    ) -> dict[int, tuple[np.ndarray, dict[str, Any]]]:
        if seeds is not None and set(seeds) != set(requests):
            raise ValueError("reset seeds must match reset request workers")
        for index, contract in requests.items():
            reset_seed = None if seeds is None else int(seeds[index])
            self.connections[index].send(("reset", (contract, reset_seed)))
        results = {index: self._receive(index) for index in requests}
        for index, result in results.items():
            if isinstance(result, _SamplingFailure):
                raise SceneSamplingResetError(
                    f"worker {index}: {result.message}; retry_contract="
                    f"{result.info['sampling_retry_contract']}"
                )
        return results

    def try_reset_many(
        self, requests: dict[int, dict[str, Any]],
        *, seeds: dict[int, int] | None = None,
    ) -> dict[int, tuple[bool, np.ndarray | None, dict[str, Any] | None, str]]:
        """Return retryable sampling failures; propagate all other errors."""
        if seeds is not None and set(seeds) != set(requests):
            raise ValueError("reset seeds must match reset request workers")
        for index, contract in requests.items():
            reset_seed = None if seeds is None else int(seeds[index])
            self.connections[index].send(("try_reset", (contract, reset_seed)))
        return {index: self._receive(index) for index in requests}

    def replay_reset_many(
        self, requests: dict[int, dict[str, Any]],
        *, seeds: dict[int, int],
    ) -> dict[int, tuple[np.ndarray, dict[str, Any]]]:
        """Restore validated static scenes; other cases use exact-seed reset."""
        if self._pending_step_indices is not None:
            raise RuntimeError("cannot replay a reset while an environment step is pending")
        if set(seeds) != set(requests):
            raise ValueError("reset seeds must match reset request workers")
        for index, contract in requests.items():
            self.connections[index].send(("replay_reset", (contract, int(seeds[index]))))
        results = {index: self._receive(index) for index in requests}
        for index, result in results.items():
            if isinstance(result, _SamplingFailure):
                raise SceneSamplingResetError(
                    f"worker {index}: {result.message}; retry_contract="
                    f"{result.info['sampling_retry_contract']}"
                )
        return results

    def step_many(
        self,
        actions: dict[int, np.ndarray],
        *,
        base_clearance_changes: dict[int, np.ndarray] | None = None,
    ) -> dict[int, tuple[np.ndarray, float, float, bool, bool, dict[str, Any]]]:
        self.send_steps(
            actions, base_clearance_changes=base_clearance_changes
        )
        return self.recv_steps()

    def export_static_scenes(self, indices: Collection[int]) -> dict[int, bytes]:
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot export scenes while a step is pending')
        indices = tuple(indices)
        for index in indices:
            self.connections[index].send(('export_static_scene', None))
        return {index: self._receive(index) for index in indices}

    def export_reset_scenes(self, indices: Collection[int]) -> dict[int, bytes]:
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot export scenes while a step is pending')
        indices = tuple(indices)
        for index in indices:
            self.connections[index].send(('export_reset_scene', None))
        return {index: self._receive(index) for index in indices}

    def import_reset_scenes(self, packets: dict[int, bytes]) -> dict[int, tuple]:
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot import scenes while a step is pending')
        for index, packet in packets.items():
            self.connections[index].send(('import_reset_scene', packet))
        return {index: self._receive(index) for index in packets}

    def import_static_scenes(self, packets: dict[int, bytes]) -> dict[int, tuple]:
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot import scenes while a step is pending')
        for index, packet in packets.items():
            self.connections[index].send(('import_static_scene', packet))
        return {index: self._receive(index) for index in packets}

    def static_rl_gate_features_many(self, candidates: dict[int, dict]) -> dict[int, dict]:
        """Read controller-aware features; never roll out or assess future risk."""
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot read RL gate features while a step is pending')
        for index, payload in candidates.items():
            self.connections[index].send(('static_rl_gate_features', payload))
        return {index: self._receive(index) for index in candidates}

    def configure_terminal_lqr(self, settings: dict) -> None:
        """Enable deployment refinement only in foreground execution workers."""
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot configure terminal LQR while a step is pending')
        for connection in self.connections:
            connection.send(('configure_terminal_lqr', settings))
        for index in range(len(self.connections)):
            self._receive(index)

    def pose_crossing_diagnostics_many(
        self, indices: Collection[int],
    ) -> dict[int, dict[str, object]]:
        """Collect on-demand kinematic diagnostics from selected workers."""
        selected = tuple(dict.fromkeys(int(index) for index in indices))
        if self._pending_step_indices is not None:
            raise RuntimeError(
                "cannot request diagnostics while an environment step is pending"
            )
        for index in selected:
            self.connections[index].send(("pose_crossing_diagnostics", None))
        return {index: self._receive(index) for index in selected}

    def base_clearance_changes_many(
        self, actions: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """Evaluate Base-only counterfactual link-clearance changes."""
        if self._pending_step_indices is not None:
            raise RuntimeError(
                "cannot request Base clearance changes while a step is pending"
            )
        for index, action in actions.items():
            self.connections[index].send((
                "base_clearance_changes",
                np.asarray(action, dtype=np.float32),
            ))
        return {index: self._receive(index) for index in actions}

    def step_base_validation_many(
        self, actions: dict[int, np.ndarray],
    ) -> dict[int, tuple]:
        """Counterfactual scene screening, never used for PPO transitions.

        The compact response bypasses training's step_info_keys because the
        validator needs only its own explicitly defined decision fields.
        """
        if self._pending_step_indices is not None:
            raise RuntimeError("cannot validate a scene while a step is pending")
        for index, action in actions.items():
            self.connections[index].send((
                "step_base_validation", np.asarray(action, dtype=np.float32),
            ))
        return {index: self._receive(index) for index in actions}

    def set_mesh_clearance_diagnostics(
        self, indices: Collection[int], enabled: bool
    ) -> None:
        """Toggle exact obstacle-mesh clearance for selected workers."""
        selected = tuple(dict.fromkeys(int(index) for index in indices))
        if self._pending_step_indices is not None:
            raise RuntimeError(
                "cannot change mesh diagnostics while a step is pending"
            )
        for index in selected:
            self.connections[index].send((
                "set_mesh_clearance_diagnostics", bool(enabled)
            ))
        for index in selected:
            self._receive(index)

    def send_steps(
        self,
        actions: dict[int, np.ndarray],
        *,
        base_clearance_changes: dict[int, np.ndarray] | None = None,
    ) -> None:
        """Start one simulation step on every selected worker without waiting."""
        if self._pending_step_indices is not None:
            raise RuntimeError("parallel environment step is already in flight")
        indices = tuple(actions)
        if not indices:
            raise ValueError("parallel environment step requires at least one action")
        if len(set(indices)) != len(indices) or any(
            index < 0 or index >= len(self.connections) for index in indices
        ):
            raise IndexError("parallel environment action index is out of range")
        if (
            base_clearance_changes is not None
            and set(base_clearance_changes) != set(actions)
        ):
            raise ValueError(
                "Base clearance-change workers must match action workers"
            )
        for index, action in actions.items():
            action_array = np.asarray(action, dtype=np.float32)
            payload: Any = action_array
            if base_clearance_changes is not None:
                payload = {
                    "action": action_array,
                    "base_clearance_changes": np.asarray(
                        base_clearance_changes[index], dtype=np.float32
                    ),
                }
            self.connections[index].send(("step", payload))
        self._pending_step_indices = indices

    def recv_steps(
        self,
    ) -> dict[int, tuple[np.ndarray, float, float, bool, bool, dict[str, Any]]]:
        """Collect the simulation step most recently started by ``send_steps``."""
        if self._pending_step_indices is None:
            raise RuntimeError("no parallel environment step is in flight")
        indices = self._pending_step_indices
        try:
            return {index: self._receive(index) for index in indices}
        finally:
            self._pending_step_indices = None

    def rng_states(
        self, indices: list[int] | None = None,
    ) -> dict[int, dict[str, Any]]:
        selected = list(range(len(self))) if indices is None else list(indices)
        for index in selected:
            self.connections[index].send(("rng_state", None))
        return {index: self._receive(index) for index in selected}

    def configure_static_risk(self, checkpoint, *, mode, horizon_s, risk_checkpoint=None):
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot configure risk while an environment step is pending')
        options = dict(checkpoint=str(checkpoint), mode=mode, horizon_s=horizon_s,
                       risk_checkpoint=None if risk_checkpoint is None else str(risk_checkpoint))
        for connection in self.connections:
            connection.send(('configure_static_risk', options))
        contracts = [self._receive(index) for index in range(len(self))]
        if any(contract != contracts[0] for contract in contracts):
            raise RuntimeError('risk workers disagree on policy/execution contract')
        return contracts[0]

    def assess_static_risk_many(self, actions):
        if self._pending_step_indices is not None:
            raise RuntimeError('cannot assess risk while an environment step is pending')
        for index, action in actions.items():
            self.connections[index].send(('assess_static_risk', np.asarray(action, dtype=np.float32)))
        return {index: self._receive(index) for index in actions}

    def set_rng_states(self, states: dict[int, dict[str, Any]]) -> None:
        for index, state in states.items():
            self.connections[index].send(("set_rng", state))
        for index in states:
            self._receive(index)

    def close(self) -> None:
        if self._pending_step_indices is not None:
            try:
                self.recv_steps()
            except (BrokenPipeError, ConnectionResetError, EOFError, RemoteEnvironmentError):
                self._pending_step_indices = None
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.send(("close", None))
                except (BrokenPipeError, ConnectionResetError, EOFError):
                    pass
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.recv()
                except (BrokenPipeError, ConnectionResetError, EOFError):
                    pass
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            connection.close()

    def __enter__(self) -> "ParallelThesisEnvPool":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
