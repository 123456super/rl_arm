"""Worker-local replay and serialized transfer of static reset scenes.

The one-shot replay cache stays in its original worker. Background prefetch
uses separate versioned snapshots containing model/data and Python state.
Dynamic scenes retain the exact-seed reset path.
"""

from __future__ import annotations

from copy import deepcopy
from copy import copy
import pickle
from typing import Any

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p


class StaticSceneReplay:
    # Fields changed by static step()/step_base_validation(). Immutable scene
    # metadata, goals and obstacle bodies are never changed by those methods.
    _FIELDS = (
        "step_count", "success_hold_count", "obstacle_contact_seen",
        "environment_contact_seen", "tcp_path_length_m", "joint_path_length_rad",
        "route_lateral_min_m", "route_lateral_max_m",
        "route_vertical_deviation_min_m", "route_vertical_deviation_max_m",
        "previous_rho_position", "previous_rho_orientation",
        "previous_safety_clearances", "_safety_clearance_cache",
        "mesh_clearance_diagnostics_enabled",
        "generalization_scene_info", "_target_scene_previous_tcp",
    )

    def __init__(self, env: Any) -> None:
        self.env = env
        self._state_id: int | None = None
        self._key: bytes | None = None
        self._python_state: dict[str, Any] = {}
        self._controller_state: tuple | None = None
        self._rng_state: dict | None = None
        self._reset_result: tuple | None = None

    @staticmethod
    def _request_key(contract: dict, seed: int | None) -> bytes:
        # Serialization also handles optional ndarray-valued evaluation goals.
        # A different dictionary order merely misses the cache safely.
        return pickle.dumps((contract, seed), protocol=5)

    def capture(self, contract: dict, seed: int | None, result: tuple) -> None:
        self.clear()
        if (
            self.env.contract.scene != "static"
            or np.any(self.env.obstacle_dynamic_mask)
            or (int(result[1].get("path_relevant_obstacle_count", 0)) <= 0
                and result[1].get('target_scene_family') is None)
        ):
            return
        self._key = self._request_key(contract, seed)
        self._python_state = deepcopy({
            name: getattr(self.env, name) for name in self._FIELDS
        })
        self._controller_state = (
            None if self.env.motion_controller is None
            else self.env.motion_controller._state_snapshot()
        )
        self._rng_state = deepcopy(self.env.rng.bit_generator.state)
        self._reset_result = deepcopy(result)
        self._state_id = p.saveState(physicsClientId=self.env.client_id)

    def restore(self, contract: dict, seed: int | None) -> tuple | None:
        if self._state_id is None or self._key != self._request_key(contract, seed):
            self.clear()
            return None
        try:
            p.restoreState(stateId=self._state_id, physicsClientId=self.env.client_id)
            for name, value in deepcopy(self._python_state).items():
                setattr(self.env, name, value)
            if self._controller_state is not None:
                self.env.motion_controller._restore_state(deepcopy(self._controller_state))
            self.env.rng.bit_generator.state = deepcopy(self._rng_state)
            return deepcopy(self._reset_result)
        finally:
            self.clear()

    def clear(self) -> None:
        if self._state_id is not None:
            p.removeState(stateUniqueId=self._state_id, physicsClientId=self.env.client_id)
        self._state_id = None
        self._key = None
        self._python_state = {}
        self._controller_state = None
        self._rng_state = None
        self._reset_result = None


# Retain process-local clients, robot/query objects and immutable interfaces.
# All remaining Python episode/controller/RNG state is serialized together
# with the exact MuJoCo model and data, including solver warm starts. Copying
# only qpos/qvel or replaying a seed would either change state or resample IK.
_LOCAL_FIELDS = {
    'client_id', 'robot', 'runtime', 'config', 'observation_space', 'action_space',
    'dynamic_predictor', 'render_mode',
    'training_diagnostics_mode',
    '_generalization_generator',
    '_target_dynamic_generator',
}


def export_static_scene(env: Any, reset_result: tuple) -> bytes:
    import mujoco
    if (env.contract.scene != 'static' or np.any(env.obstacle_dynamic_mask)
            or env.step_count != 0 or env.render_mode is not None):
        raise ValueError('only headless, unstepped static reset scenes can be transferred')
    return export_static_branch(env, reset_result=reset_result)


def export_static_branch(env: Any, *, reset_result=None) -> bytes:
    """Clone an arbitrary static decision state into an independent world.

    Unlike a reset packet, this does not call observation/forward functions on
    the source. It is also valid mid-episode. Static risk rollouts use it only
    when topology changes, then copy independent MjData between decisions.
    """
    import mujoco
    if (env.contract.scene != 'static' or np.any(env.obstacle_dynamic_mask)
            or env.render_mode is not None):
        raise ValueError('static branches require a headless static environment')
    return _export_scene_branch(env, reset_result=reset_result)


def export_dynamic_branch(env: Any) -> bytes:
    """Exact independent branch of a one-mover probe, including its history."""
    if (env.contract.scene != 'hybrid' or np.count_nonzero(env.obstacle_dynamic_mask) != 1
            or env.render_mode is not None):
        raise ValueError('dynamic branches require a headless one-mover hybrid environment')
    return _export_scene_branch(env)


def export_reset_scene(env: Any, reset_result: tuple) -> bytes:
    """Transfer a fresh static or certified one-mover target reset."""
    if env.contract.scene == 'static':
        return export_static_scene(env, reset_result)
    if (env.step_count != 0 or env.render_mode is not None
            or env.contract.scene != 'hybrid' or not env.target_dynamic_enabled
            or np.count_nonzero(env.obstacle_dynamic_mask) != 1
            or not env.generalization_scene_info.get('dynamic_counterfactual_collision')):
        raise ValueError('reset transfer requires a fresh certified target scene')
    return _export_scene_branch(env, reset_result=reset_result)


def _export_scene_branch(env: Any, *, reset_result=None) -> bytes:
    import mujoco
    world = p._world(env.client_id)
    if world.snapshots or world.viewer is not None or world.renderer is not None:
        raise ValueError('release worker-local snapshots/renderers before transferring a scene')
    # Runtime shape IDs increase across resets. Only active shapes belong to
    # this scene; carrying historical shapes would grow every queued packet.
    world = copy(world)
    active_shapes = {item['shape'] for item in world.bodies.values()}
    world.shapes = {key: world.shapes[key] for key in active_shapes}
    state = {name: value for name, value in vars(env).items()
             if name not in _LOCAL_FIELDS and not name.startswith('_visualization_')}
    return pickle.dumps({'format': 1, 'mujoco': mujoco.__version__,
                         'state': state, 'world': world,
                         'robot': env.runtime.robot,
                         'reset_result': reset_result}, protocol=5)


def import_static_scene(env: Any, packet: bytes) -> tuple:
    payload = import_static_branch(env, packet)
    if payload['reset_result'] is None:
        raise ValueError('a branch packet is not a reset scene')
    observation, _, geometry, self_geometry, *_ = env._observe()
    expected, info = payload['reset_result']
    if not np.array_equal(observation, expected):
        raise RuntimeError('transferred MuJoCo scene did not reproduce its reset observation')
    info = dict(info)
    info.update(env._geometry_info(geometry))
    info.update(env._self_geometry_info(self_geometry))
    env._mark_training_diagnostics(info)
    return observation, info


def import_static_branch(env: Any, packet: bytes) -> dict:
    """Install a copied model/data and Python state without recomputing FK."""
    import mujoco
    payload = pickle.loads(packet)
    if payload.get('format') != 1 or payload.get('mujoco') != mujoco.__version__:
        raise ValueError('incompatible static scene snapshot')
    if payload.get('robot') != env.runtime.robot or _LOCAL_FIELDS.intersection(payload['state']):
        raise ValueError('static scene snapshot has incompatible robot or local state')
    previous = p._world(env.client_id)
    world = payload['world']
    if (env.render_mode is not None or previous.gui or world.gui
            or any(getattr(previous.model, name) != getattr(world.model, name)
                   for name in ('nq', 'nv', 'nu', 'nbody', 'ngeom', 'nsite'))):
        raise ValueError('static scene snapshot requires the same headless robot model')
    # The distance-query world is independent of this physical world. Its
    # bounded caches contain shape dimensions and exact pose keys, not handles
    # into the replaced model. Reuse it across imports instead of recompiling.
    previous.close_viewer()
    if previous.renderer is not None:
        previous.renderer.close()
    world.servo_configuration = None
    p._worlds[env.client_id] = world
    vars(env).update(payload['state'])
    return payload
