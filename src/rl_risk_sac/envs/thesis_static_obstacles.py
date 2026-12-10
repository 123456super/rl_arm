"""Obstacle generator dispatch and MuJoCo body lifecycle."""

from __future__ import annotations

from time import perf_counter
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.envs.obstacle_sampling_geometry import (
    ObstacleSamplingError,
    _PHYSICAL_STATIC_LAYOUTS,
    _sample_physical_layout_plan,
    _obb_vertical_half_extent,
    _obb_pair_projections,
    _synchronized_obb_separated,
)
from rl_risk_sac.envs.physical_obstacle_sampling import PhysicalObstacleSamplingMixin


class StaticObstacleMixin(PhysicalObstacleSamplingMixin):
    """Choose the scene generator and own obstacle bodies in one world."""

    def configure_evaluation_low_overpass(
        self,
        *,
        top_height_m: float = 0.375,
        path_half_depth_m: float = 0.075,
        cross_path_half_width_m: float = 0.28,
        plane_gap_m: float = 0.012,
    ) -> None:
        """Enable a single low wall for deterministic visualization only.

        The wall is centred on the nominal Base TCP path in the horizontal
        plane, aligned with that path, and widened across it.  Training never
        calls this method, so the sampled training distribution is unchanged.
        """
        values = np.asarray(
            [
                top_height_m,
                path_half_depth_m,
                cross_path_half_width_m,
                plane_gap_m,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("low-overpass dimensions must be finite and positive")
        bottom_height = float(self.mounting_plane_height + plane_gap_m)
        if top_height_m <= bottom_height:
            raise ValueError("low-overpass top must be above its plane clearance")
        self._evaluation_low_overpass = {
            "top_height_m": float(top_height_m),
            "bottom_height_m": bottom_height,
            "path_half_depth_m": float(path_half_depth_m),
            "cross_path_half_width_m": float(cross_path_half_width_m),
        }

    def _disable_obstacle(self) -> None:
        self.obstacle_id = None
        self._obstacle_body_id = None
        self.obstacle_layout = "none"
        self.obstacle_layouts: tuple[str, ...] = ()
        self.obstacle_kinds: tuple[str, ...] = ()
        self.obstacle_positions = np.empty((0, 3), dtype=np.float32)
        self.obstacle_velocities = np.empty((0, 3), dtype=np.float32)
        self.obstacle_half_extents_all = np.empty((0, 3), dtype=np.float32)
        self.obstacle_quaternions = np.empty((0, 4), dtype=np.float32)
        self.obstacle_dynamic_mask = np.empty(0, dtype=bool)
        self.dynamic_motion_centers = np.empty((0, 3), dtype=np.float32)
        self.dynamic_motion_directions = np.empty((0, 3), dtype=np.float32)
        self.dynamic_motion_amplitudes = np.empty(0, dtype=np.float32)
        self.dynamic_motion_angular_frequencies = np.empty(0, dtype=np.float32)
        self.dynamic_motion_phases = np.empty(0, dtype=np.float32)
        self.dynamic_motion_time = 0.0
        self.dynamic_history_substeps = 0
        self.dynamic_position_history = []
        self._dynamic_prediction_cache = {}
        self._dynamic_envelope_cache = {}
        self.obstacle_position.fill(0.0)
        self.obstacle_velocity.fill(0.0)
        for body_id in self._obstacle_body_ids:
            p.removeBody(body_id, physicsClientId=self.client_id)
        self._obstacle_body_ids = []

    def _create_obstacle(self) -> None:
        self._disable_obstacle()
        if self.contract.scene == "none":
            self.obstacle_sampling_proposals = 0
            self.obstacle_sampling_time_s = 0.0
            return
        if getattr(self, "target_scenes_enabled", False):
            from rl_risk_sac.envs.target_scenes import TargetSceneGenerator

            self.obstacle_sampling_proposals = 0
            started = perf_counter()
            try:
                TargetSceneGenerator(self).build()
                if self.contract.scene == "hybrid":
                    from rl_risk_sac.envs.target_dynamic_scenes import (
                        TargetDynamicSceneGenerator,
                    )

                    if self._target_dynamic_generator is None:
                        self._target_dynamic_generator = TargetDynamicSceneGenerator(
                            self
                        )
                    self._target_dynamic_generator.attach()
            finally:
                self.obstacle_sampling_time_s = perf_counter() - started
            return
        self._sample_physical_obstacles()

    def _sync_primary_obstacle(self) -> None:
        if len(self.obstacle_positions) == 0:
            self.obstacle_position.fill(0.0)
            self.obstacle_velocity.fill(0.0)
            return
        self.obstacle_position = self.obstacle_positions[0].copy()
        self.obstacle_velocity = self.obstacle_velocities[0].copy()
        self.obstacle_half_extents = self.obstacle_half_extents_all[0].copy()
        self.obstacle_quaternion = self.obstacle_quaternions[0].copy()

    def _create_obstacle_bodies(self) -> None:
        for body_id in self._obstacle_body_ids:
            p.removeBody(body_id, physicsClientId=self.client_id)
        self._obstacle_body_ids = []
        for position, velocity, half_extents, quaternion in zip(
            self.obstacle_positions,
            self.obstacle_velocities,
            self.obstacle_half_extents_all,
            self.obstacle_quaternions,
            strict=True,
        ):
            obstacle_index = len(self._obstacle_body_ids)
            kind = self._obstacle_kind(obstacle_index)
            collision_shape = (
                p.createCollisionShape(
                    p.GEOM_BOX,
                    halfExtents=half_extents.tolist(),
                    physicsClientId=self.client_id,
                )
                if kind == "box"
                else p.createObstacleShape(
                    kind, half_extents, physicsClientId=self.client_id
                )
            )
            body_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision_shape,
                basePosition=position.tolist(),
                baseOrientation=quaternion.tolist(),
                physicsClientId=self.client_id,
            )
            self._obstacle_body_ids.append(body_id)
            p.resetBaseVelocity(
                body_id,
                linearVelocity=velocity.tolist(),
                angularVelocity=[0.0, 0.0, 0.0],
                physicsClientId=self.client_id,
            )
        self._obstacle_body_id = (
            self._obstacle_body_ids[0] if self._obstacle_body_ids else None
        )
        self.obstacle_id = self._obstacle_body_id
