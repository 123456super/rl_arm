"""One-shot, worker-local replay of a static scene before Base validation.

This cache is deliberately not a checkpoint format. Bullet bodies must stay
in the same worker/world, and dynamic scenes retain the exact-seed reset path.
"""

from __future__ import annotations

from copy import deepcopy
import pickle
from typing import Any

import numpy as np
import pybullet as p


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
            or int(result[1].get("path_relevant_obstacle_count", 0)) <= 0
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
