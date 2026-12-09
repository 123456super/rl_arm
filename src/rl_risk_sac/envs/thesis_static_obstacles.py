"""Static obstacle sampling, placement and MuJoCo body lifecycle."""

from __future__ import annotations

from time import perf_counter
from functools import lru_cache
from typing import Any

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p

from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS, sample_half_extents, vertical_support

from rl_risk_sac.envs.thesis_obstacles import (
    _horizontal_obb_surface_distance,
    _swept_obb_envelope,
)


class ObstacleSamplingError(RuntimeError):
    """Raised when no valid obstacle set exists for the sampled goal."""

    def __init__(self, message: str, *, retry_contract: dict[str, Any] | None = None):
        super().__init__(message)
        self.retry_contract = {} if retry_contract is None else retry_contract


_PHYSICAL_STATIC_LAYOUTS = {
    "grounded_path",
    "grounded_random",
    "suspended_path",
    "suspended_random",
}


def _sample_physical_layout_plan(
    obstacle_count: int,
    *,
    challenging_probability: float,
    grounded_probability: float,
    extra_path_probability: float,
    max_path_obstacles: int,
    rng: np.random.Generator,
) -> tuple[str, ...]:
    """Sample independent support and placement labels for one obstacle set.

    A challenging episode always starts with one path-relevant object. Extra
    objects may add at most one further path constraint under the formal
    configuration; all remaining objects provide random scene context.
    """
    if obstacle_count < 0:
        raise ValueError("obstacle_count must be non-negative")
    if obstacle_count == 0:
        return ()
    path_flags = np.zeros(obstacle_count, dtype=bool)
    if rng.random() < challenging_probability:
        path_flags[0] = True
        path_count = 1
        for index in range(1, obstacle_count):
            if (
                path_count < max_path_obstacles
                and rng.random() < extra_path_probability
            ):
                path_flags[index] = True
                path_count += 1
    grounded_flags = rng.random(obstacle_count) < grounded_probability
    return tuple(
        f"{'grounded' if grounded else 'suspended'}_"
        f"{'path' if path_relevant else 'random'}"
        for grounded, path_relevant in zip(
            grounded_flags, path_flags, strict=True
        )
    )


def _obb_vertical_half_extent(
    half_extents: np.ndarray, quaternion: np.ndarray
) -> float:
    """Return the world-Z half extent of an arbitrarily oriented OBB."""
    rotation = np.asarray(
        p.getMatrixFromQuaternion(np.asarray(quaternion, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(3, 3)
    return float(
        np.abs(rotation[2]) @ np.asarray(half_extents, dtype=np.float64)
    )


@lru_cache(maxsize=128)
def _obb_pair_projections(half_a, quat_a, half_b, quat_b):
    # Dimensions/orientations stay fixed across hundreds of position proposals.
    # Cache only immutable geometry, never a trajectory or acceptance decision.
    rotation_a = np.asarray(p.getMatrixFromQuaternion(quat_a)).reshape(3, 3)
    rotation_b = np.asarray(p.getMatrixFromQuaternion(quat_b)).reshape(3, 3)
    axes = np.concatenate([rotation_a.T, rotation_b.T,
        np.cross(rotation_a.T[:, None, :], rotation_b.T[None, :, :]).reshape(-1, 3)])
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1.e-8] / lengths[lengths > 1.e-8, None]
    radii = np.abs(axes @ rotation_a) @ half_a + np.abs(axes @ rotation_b) @ half_b
    axes.setflags(write=False)
    radii.setflags(write=False)
    return axes, radii


def _synchronized_obb_separated(motion_a, half_a, quat_a, motion_b, half_b, quat_b,
                                *, duration, clearance, initial_clearance=None, sample_dt=0.1):
    """Conservatively separate translated OBBs throughout a finite episode.

    SAT projection gaps lower-bound Euclidean clearance. A Lipschitz margin
    covers the interval between samples using both analytical speed bounds.
    This uses generator trajectories only for scene validity, never inference.
    """
    axes, radii = _obb_pair_projections(tuple(half_a), tuple(quat_a), tuple(half_b), tuple(quat_b))
    center_a, direction_a, amplitude_a, frequency_a, phase_a = motion_a
    center_b, direction_b, amplitude_b, frequency_b, phase_b = motion_b
    def delta(times):
        return (np.asarray(center_a) - center_b
            + np.cos(times[:, None] * frequency_a + phase_a) * amplitude_a * np.asarray(direction_a)
            - np.cos(times[:, None] * frequency_b + phase_b) * amplitude_b * np.asarray(direction_b))
    if initial_clearance is None:
        initial_clearance = clearance
    if np.max(np.abs(delta(np.array([0.])) @ axes.T) - radii) < initial_clearance:
        return False
    intervals = max(1, int(np.ceil(duration / sample_dt)))
    times = np.linspace(0., duration, intervals + 1)
    speed_bound = (abs(amplitude_a * frequency_a) * np.linalg.norm(direction_a)
                   + abs(amplitude_b * frequency_b) * np.linalg.norm(direction_b))
    margin = speed_bound * duration / intervals / 2 + 1.e-6
    gaps = np.max(np.abs(delta(times) @ axes.T) - radii, axis=1)
    return bool(np.all(gaps >= clearance + margin))


class StaticObstacleMixin:
    def _sample_hybrid_static_count(self):
        counts=self.hybrid_static_obstacle_counts
        return int(counts[0] if len(counts)==1 else self.rng.choice(
            counts,p=self.hybrid_static_obstacle_count_probabilities))

    def _nominal_path_is_blocked(
        self, path_states: list[list[Any]], position: np.ndarray,
        half_extents: np.ndarray, quaternion: np.ndarray, *, obstacle_kind="box",
    ) -> bool:
        """Equivalent to min(path clearances) <= threshold, without a full scan."""
        return any(
            self._minimum_obstacle_clearance_for(
                envelopes, position, half_extents, quaternion,
                **({} if obstacle_kind == "box" else {"obstacle_kind": obstacle_kind})
            ) <= self.physical_path_clearance_max
            for envelopes in path_states
        )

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
        if getattr(self, 'target_scenes_enabled', False):
            from rl_risk_sac.envs.target_scenes import TargetSceneGenerator
            self.obstacle_sampling_proposals = 0
            started = perf_counter()
            try:
                TargetSceneGenerator(self).build()
                if self.contract.scene == 'hybrid':
                    from rl_risk_sac.envs.target_dynamic_scenes import TargetDynamicSceneGenerator
                    if self._target_dynamic_generator is None:
                        self._target_dynamic_generator = TargetDynamicSceneGenerator(self)
                    self._target_dynamic_generator.attach()
            finally:
                self.obstacle_sampling_time_s = perf_counter() - started
            return
        if self.generalization_scenes_enabled:
            from rl_risk_sac.envs.generalization_scenes import GeneralizationSceneGenerator
            self.obstacle_sampling_proposals = 0
            started = perf_counter()
            if self._generalization_generator is None:
                self._generalization_generator = GeneralizationSceneGenerator(self)
            try:
                self._generalization_generator.build()
            finally:
                self.obstacle_sampling_time_s = perf_counter() - started
            return
        sampling_started = perf_counter()
        self.obstacle_sampling_proposals = 0
        self.obstacle_sampling_time_s = 0.0
        if self.contract.scene == "static":
            static_obstacle_count = (
                self._requested_static_obstacle_count
                if self._requested_static_obstacle_count is not None
                else int(self.rng.choice(
                    self.static_obstacle_counts,
                    p=self.static_obstacle_count_probabilities,
                ))
            )
            obstacle_count = static_obstacle_count
        elif self.contract.scene == "dynamic":
            static_obstacle_count = 0
            obstacle_count = self.dynamic_obstacle_count
        elif self.contract.scene == "hybrid":
            static_obstacle_count = (self._requested_static_obstacle_count
                if self._requested_static_obstacle_count is not None else self._sample_hybrid_static_count())
            obstacle_count = 1 + static_obstacle_count
        else:
            raise ValueError(f"unsupported obstacle scene {self.contract.scene!r}")
        probabilities = self.static_obstacle_shape_probabilities
        active = np.flatnonzero(probabilities)
        shape_plan = getattr(self, "_requested_shape_plan", None) or tuple(
            OBSTACLE_KINDS[int(active[0]) if len(active) == 1 else int(self.rng.choice(len(OBSTACLE_KINDS), p=probabilities))]
            for _ in range(obstacle_count))
        low_overpass = getattr(self, "_evaluation_low_overpass", None)
        if low_overpass is not None:
            if self.contract.scene != "static" or obstacle_count != 1:
                raise ValueError(
                    "evaluation low_overpass requires one static obstacle"
                )
            if not self.blocking_obstacle_mode:
                raise ValueError("evaluation low_overpass requires blocking mode")
            layout = "low_overpass"
        elif (
            self.contract.scene in {"static", "hybrid"}
            and self.blocking_obstacle_mode
        ):
            layout = self._requested_obstacle_layout or str(self.rng.choice(
                self.static_obstacle_layouts,
                p=self.static_obstacle_layout_probabilities,
            ))
        else:
            layout = "legacy_blocking"
        self.obstacle_layout = layout
        physical_layout_plan = (
            self._requested_physical_layout_plan
            or _sample_physical_layout_plan(
                    static_obstacle_count,
                    challenging_probability=(
                        self.physical_challenging_episode_probability
                    ),
                    grounded_probability=self.physical_grounded_probability,
                    extra_path_probability=self.physical_extra_path_probability,
                    max_path_obstacles=self.physical_max_path_obstacles,
                    rng=self.rng,
                )
            if layout == "physical_mixed"
            else ()
        )
        if self.shape_generalization_enabled and low_overpass is not None:
            raise ValueError("box-specific low_overpass cannot be combined with new shapes")
        blocking_candidates: list[np.ndarray] = []
        secondary_link_candidates: list[np.ndarray] = []
        blocking_candidates_by_state: list[list[np.ndarray]] = []
        low_overpass_candidates: list[tuple[np.ndarray, float]] = []
        if (
            self.contract.scene in {"static", "hybrid"}
            and self.blocking_obstacle_mode
        ):
            # The target pose has already been converted to an IK-valid goal
            # configuration.  Interpolate from reset to that configuration,
            # use FK to trace the tool centre, and place path-critical boxes
            # only on this nominal end-effector trajectory.  Link envelopes are
            # retained separately for clearance checks and offset layouts.
            initial_q, initial_qdot = self.robot.joint_state_exact()
            path_states: list[list[Any]] = []
            for fraction in np.linspace(0.20, 0.80, 13):
                self._set_joint_state(
                    initial_q + float(fraction) * (self.goal_joint_positions - initial_q)
                )
                path_states.append(self.robot.envelopes())
                end_effector_position, _ = self.robot.end_effector_pose()
                candidate = np.asarray(
                    end_effector_position, dtype=np.float32
                ).copy()
                blocking_candidates.append(candidate)
                blocking_candidates_by_state.append([candidate])
                for envelope in path_states[-1]:
                    secondary_link_candidates.extend((
                        np.asarray(envelope.start, dtype=np.float32).copy(),
                        np.asarray(envelope.end, dtype=np.float32).copy(),
                        np.asarray(
                            0.5 * (envelope.start + envelope.end),
                            dtype=np.float32,
                        ).copy(),
                    ))
            self._set_joint_state(initial_q, initial_qdot)
            if low_overpass is not None:
                top_height = float(low_overpass["top_height_m"])
                start = np.asarray(
                    self.episode_start_ee_position, dtype=np.float64
                )
                goal = np.asarray(self.goal_position, dtype=np.float64)
                tangent = goal[:2] - start[:2]
                if float(np.linalg.norm(tangent)) <= 1.0e-8:
                    tangent = np.asarray([1.0, 0.0], dtype=np.float64)
                yaw = float(np.arctan2(tangent[1], tangent[0]))
                # The wall is centred on the actual straight start--goal
                # route, not on a joint-interpolation TCP trace.  This makes
                # its finite width symmetric about the route and prevents an
                # accidentally easy side exit caused by an offset target.
                # Reverse the preference because candidates are consumed via
                # pop() below: try the midpoint first, then nearby anchors.
                for fraction in (0.70, 0.30, 0.60, 0.40, 0.50):
                    position = np.asarray(
                        [
                            start[0] + fraction * (goal[0] - start[0]),
                            start[1] + fraction * (goal[1] - start[1]),
                            0.5 * (
                                float(low_overpass["bottom_height_m"])
                                + top_height
                            ),
                        ],
                        dtype=np.float32,
                    )
                    low_overpass_candidates.append((position, yaw))
        initial_q, initial_qdot = self.robot.joint_state_exact()
        initial_envelopes = self.robot.envelopes()
        self._set_joint_state(self.goal_joint_positions)
        goal_envelopes = self.robot.envelopes()
        self._set_joint_state(initial_q, initial_qdot)

        # Dense multi-obstacle layouts occasionally need several complete-set
        # retries even though every individual proposal is valid.
        # Reuse the FK path, but redraw dimensions/orientation and rebuild the
        # full candidate lists after a failed set. One unlucky large/rotated
        # box must not cause an otherwise feasible target to be discarded.
        set_attempts = (
            self.obstacle_shape_sample_max_attempts
            if layout == "physical_mixed" or layout in _PHYSICAL_STATIC_LAYOUTS
            else 32
        )
        for _ in range(set_attempts):
            positions: list[np.ndarray] = []
            velocities: list[np.ndarray] = []
            half_extents_all: list[np.ndarray] = []
            quaternions: list[np.ndarray] = []
            motion_centers: list[np.ndarray] = []
            motion_directions: list[np.ndarray] = []
            motion_amplitudes: list[float] = []
            motion_angular_frequencies: list[float] = []
            motion_phases: list[float] = []
            dynamic_mask: list[bool] = []
            obstacle_layouts: list[str] = []
            obstacle_kinds: list[str] = []
            sampling_positions: list[np.ndarray] = []
            sampling_half_extents: list[np.ndarray] = []
            legacy_candidates = [
                blocking_candidates[int(index)].copy()
                for index in self.rng.permutation(len(blocking_candidates))
            ]
            secondary_candidates = [
                secondary_link_candidates[int(index)].copy()
                for index in self.rng.permutation(
                    len(secondary_link_candidates)
                )
            ]
            tcp_blocker_placed = False
            # A mixed scene contains one broad-workspace random obstacle and
            # keeps the remaining obstacles path-critical.  The random box is
            # sampled first so later blocking boxes can satisfy set clearance.
            structured_angle = float(self.rng.uniform(-np.pi, np.pi))
            structured_direction = np.asarray(
                [np.cos(structured_angle), np.sin(structured_angle), 0.0],
                dtype=np.float32,
            )
            structured_states = np.rint(np.linspace(
                0, max(0, len(blocking_candidates_by_state) - 1), obstacle_count
            )).astype(np.int64)
            valid_set = True
            for obstacle_index in range(obstacle_count):
                is_dynamic = bool(
                    self.contract.scene == "dynamic"
                    or (
                        self.contract.scene == "hybrid"
                        and obstacle_index == 0
                    )
                )
                mixed_is_random = bool(
                    layout == "mixed"
                    and static_obstacle_count > 1
                    and obstacle_index == (1 if self.contract.scene == "hybrid" else 0)
                )
                static_index = (
                    obstacle_index - 1
                    if self.contract.scene == "hybrid"
                    else obstacle_index
                )
                obstacle_layout = (
                    physical_layout_plan[static_index]
                    if layout == "physical_mixed" and not is_dynamic
                    else ("dynamic" if is_dynamic else layout)
                )
                half_extents = (
                    self.dynamic_obstacle_half_extents.copy()
                    if is_dynamic and not self.dynamic_obstacle_randomize_size
                    else
                    self.rng.uniform(
                        self.obstacle_half_extents_min,
                        self.obstacle_half_extents_max,
                    ).astype(np.float32)
                )
                obstacle_kind = shape_plan[obstacle_index]
                if obstacle_kind != "box":
                    half_extents = sample_half_extents(obstacle_kind, half_extents)
                query_kwargs = {} if obstacle_kind == "box" else {"obstacle_kind": obstacle_kind}
                if low_overpass is not None and not is_dynamic:
                    half_extents = np.asarray(
                        [
                            low_overpass["path_half_depth_m"],
                            low_overpass["cross_path_half_width_m"],
                            0.5 * (
                                low_overpass["top_height_m"]
                                - low_overpass["bottom_height_m"]
                            ),
                        ],
                        dtype=np.float32,
                    )
                physical_layout = bool(
                    not is_dynamic
                    and obstacle_layout in _PHYSICAL_STATIC_LAYOUTS
                )
                grounded_layout = bool(
                    physical_layout and obstacle_layout.startswith("grounded_")
                )
                path_relevant_layout = bool(
                    physical_layout and obstacle_layout.endswith("_path")
                )
                if physical_layout and not grounded_layout:
                    obstacle_euler = self.rng.uniform(-np.pi, np.pi, size=3)
                else:
                    obstacle_euler = np.asarray(
                        [0.0, 0.0, self.rng.uniform(-np.pi, np.pi)]
                    )
                obstacle_yaw = float(obstacle_euler[2])
                quaternion = np.asarray(
                    p.getQuaternionFromEuler(obstacle_euler.tolist()),
                    dtype=np.float32,
                )
                vertical_half_extent = (
                    (_obb_vertical_half_extent(half_extents, quaternion) if obstacle_kind == "box"
                     else vertical_support(obstacle_kind, half_extents, p.getMatrixFromQuaternion(quaternion)))
                    if physical_layout else 0.0
                )
                if grounded_layout and path_relevant_layout:
                    # Only swept-link points low enough to intersect this
                    # ground-supported box can possibly satisfy the path test.
                    # Filtering them before envelope--OBB queries removes many
                    # guaranteed rejections without changing accepted scenes.
                    candidate_height_limit = (
                        self.mounting_plane_height
                        + 2.0 * vertical_half_extent
                        + 0.11
                    )
                    secondary_candidates = [
                        candidate for candidate in secondary_candidates
                        if float(candidate[2]) <= candidate_height_limit
                    ]
                accepted = False
                proposal_attempts = 500
                for _ in range(proposal_attempts):
                    self.obstacle_sampling_proposals += 1
                    candidate_is_tcp_blocker = False
                    if low_overpass is not None and not is_dynamic:
                        if not low_overpass_candidates:
                            break
                        position, obstacle_yaw = low_overpass_candidates.pop()
                        quaternion = np.asarray(
                            p.getQuaternionFromEuler([0.0, 0.0, obstacle_yaw]),
                            dtype=np.float32,
                        )
                        candidate_is_tcp_blocker = True
                        velocity = np.zeros(3, dtype=np.float32)
                        if np.linalg.norm(position - self.goal_position) < 0.15:
                            continue
                    elif not is_dynamic:
                        requires_path_candidate = bool(
                            self.blocking_obstacle_mode
                            and (
                                layout == "legacy_blocking"
                                or (layout == "mixed" and not mixed_is_random)
                                or path_relevant_layout
                            )
                        )
                        primary_path_candidates = (
                            secondary_candidates
                            if grounded_layout
                            else legacy_candidates
                        )
                        if (
                            requires_path_candidate
                            and not tcp_blocker_placed
                            and primary_path_candidates
                        ):
                            # Ground-supported boxes cannot be translated to a
                            # high TCP waypoint without ceasing to be grounded.
                            # Anchor their XY coordinates to the swept robot
                            # links instead. Suspended boxes use the TCP trace.
                            position = primary_path_candidates.pop()
                            candidate_is_tcp_blocker = True
                        elif (
                            requires_path_candidate
                            and not tcp_blocker_placed
                        ):
                            # The mandatory TCP blocker could not satisfy the
                            # endpoint/plane constraints for this box sample.
                            break
                        elif requires_path_candidate and secondary_candidates:
                            # Once the direct TCP route is blocked, additional
                            # boxes may occupy other link swept volumes. This
                            # keeps dense 2--5 obstacle scenes geometrically
                            # feasible without weakening the primary blocker.
                            position = secondary_candidates.pop()
                        elif requires_path_candidate:
                            # The direct route is already blocked. If all
                            # secondary link-sweep candidates conflict with the
                            # existing set, use the broad reachable workspace
                            # for the remaining context obstacles only.
                            position = np.asarray(
                                [
                                    self.rng.uniform(-0.70, 0.78),
                                    self.rng.uniform(-0.70, 0.70),
                                    self.rng.uniform(0.18, 0.78),
                                ],
                                dtype=np.float32,
                            )
                        elif (
                            layout == "workspace_random"
                            or (physical_layout and not path_relevant_layout)
                        ):
                            # Broad workspace sampling for non-path-critical
                            # scenes. The common endpoint envelope checks below
                            # guarantee clearance from both the initial and
                            # target robot configurations.
                            position = np.asarray(
                                [
                                    self.rng.uniform(-0.70, 0.78),
                                    self.rng.uniform(-0.70, 0.70),
                                    self.rng.uniform(0.18, 0.78),
                                ],
                                dtype=np.float32,
                            )
                        elif layout == "path_offset":
                            position = np.asarray(
                                [
                                    self.rng.uniform(0.22, 0.72),
                                    self.rng.uniform(-0.48, 0.48),
                                    self.rng.uniform(0.18, 0.62),
                                ],
                                dtype=np.float32,
                            )
                        elif (
                            layout == "structured"
                            and blocking_candidates_by_state
                        ):
                            static_index = (
                                obstacle_index - 1
                                if self.contract.scene == "hybrid"
                                else obstacle_index
                            )
                            state_index = int(np.clip(
                                structured_states[static_index]
                                + int(self.rng.integers(-1, 2)),
                                0,
                                len(blocking_candidates_by_state) - 1,
                            ))
                            state_candidates = blocking_candidates_by_state[state_index]
                            position = state_candidates[int(self.rng.integers(
                                0, len(state_candidates)
                            ))].copy()
                            side = -1.0 if static_index % 2 == 0 else 1.0
                            position += side * structured_direction * float(
                                self.rng.uniform(
                                    self.structured_offset_min,
                                    self.structured_offset_max,
                                )
                            )
                            position[2] += float(self.rng.uniform(-0.04, 0.04))
                        elif mixed_is_random:
                            # Sample the workspace-random obstacle from a broader
                            # reachable-workspace envelope.  Restricting it to
                            # the blocking corridor made dense five-box sets
                            # unnecessarily hard to construct.
                            position = np.asarray(
                                [
                                    self.rng.uniform(-0.70, 0.78),
                                    self.rng.uniform(-0.70, 0.70),
                                    self.rng.uniform(0.18, 0.78),
                                ],
                                dtype=np.float32,
                            )
                        else:
                            position = np.asarray(
                                [
                                    self.rng.uniform(0.22, 0.72),
                                    self.rng.uniform(-0.48, 0.48),
                                    self.rng.uniform(0.18, 0.62),
                                ],
                                dtype=np.float32,
                            )
                        if physical_layout:
                            if grounded_layout:
                                # A supported obstacle rests exactly on the
                                # mounting plane. The validation below exempts
                                # only this intentional obstacle--plane contact;
                                # robot--plane collision handling is unchanged.
                                position[2] = (
                                    self.mounting_plane_height
                                    + vertical_half_extent
                                )
                            elif not path_relevant_layout:
                                min_center_z = (
                                    self.mounting_plane_height
                                    + self.physical_suspended_bottom_min
                                    + vertical_half_extent
                                )
                                max_center_z = (
                                    self.physical_obstacle_top_max
                                    - vertical_half_extent
                                )
                                if min_center_z >= max_center_z:
                                    continue
                                position[2] = float(
                                    self.rng.uniform(min_center_z, max_center_z)
                                )
                        velocity = np.zeros(3, dtype=np.float32)
                        if np.linalg.norm(position - self.goal_position) < 0.15:
                            continue
                    else:
                        side = -1.0 if self.rng.random() < 0.5 else 1.0
                        path_start = np.asarray(
                            [self.rng.uniform(0.22, 0.72), side * self.rng.uniform(0.42, 0.62), self.rng.uniform(0.18, 0.62)],
                            dtype=np.float32,
                        )
                        path_end = np.asarray(
                            [self.rng.uniform(0.22, 0.72), -side * self.rng.uniform(0.24, 0.48), self.rng.uniform(0.18, 0.62)],
                            dtype=np.float32,
                        )
                        path_delta = path_end - path_start
                        path_length = float(np.linalg.norm(path_delta))
                        if path_length <= 1.0e-6:
                            continue
                        motion_center = 0.5 * (path_start + path_end)
                        motion_direction = (path_delta / path_length).astype(
                            np.float32
                        )
                        motion_amplitude = 0.5 * path_length
                        motion_angular_frequency = (
                            self.obstacle_speed / motion_amplitude
                        )
                        motion_phase = float(self.rng.uniform(-np.pi, np.pi))
                        position = (
                            motion_center
                            + motion_direction
                            * motion_amplitude
                            * np.cos(motion_phase)
                        ).astype(np.float32)
                        velocity = (
                            -motion_direction
                            * motion_amplitude
                            * motion_angular_frequency
                            * np.sin(motion_phase)
                        ).astype(np.float32)
                        path_envelope_position, path_envelope_half_extents = (
                            _swept_obb_envelope(
                                np.stack([path_start, path_end]),
                                half_extents,
                                quaternion,
                            )
                        )
                    obstacle_bottom = (
                        float(position[2])
                        - (_obb_vertical_half_extent(half_extents, quaternion) if obstacle_kind == "box"
                           else vertical_support(obstacle_kind, half_extents, p.getMatrixFromQuaternion(quaternion)))
                    ) if not is_dynamic else (
                        float(path_envelope_position[2])
                        - float(path_envelope_half_extents[2])
                    )
                    obstacle_top = (
                        float(position[2])
                        + (_obb_vertical_half_extent(half_extents, quaternion) if obstacle_kind == "box"
                           else vertical_support(obstacle_kind, half_extents, p.getMatrixFromQuaternion(quaternion)))
                    ) if not is_dynamic else (
                        float(path_envelope_position[2])
                        + float(path_envelope_half_extents[2])
                    )
                    if (
                        self.mounting_plane_enabled
                        and not grounded_layout
                        and obstacle_bottom
                        < self.mounting_plane_height + 0.01
                    ):
                        continue
                    if (
                        physical_layout
                        and not grounded_layout
                        and (
                            obstacle_bottom
                            < self.mounting_plane_height
                            + self.physical_suspended_bottom_min
                            or obstacle_top > self.physical_obstacle_top_max
                        )
                    ):
                        continue
                    # Reject overlapping obstacle sets before the much more
                    # expensive envelope--OBB endpoint/path queries. This is an
                    # exact OBB test, so it changes only computation order,
                    # never the accepted scene distribution.
                    if self.dynamic_obstacle_spacing == "synchronized" and self.contract.scene in {"dynamic", "hybrid"}:
                        candidate_motion = (
                            motion_center, motion_direction, motion_amplitude,
                            motion_angular_frequency, motion_phase,
                        ) if is_dynamic else (position, np.zeros(3), 0., 0., 0.)
                        separated = all(
                            _synchronized_obb_separated(
                                candidate_motion, half_extents, quaternion,
                                other_motion, other_half, other_quaternion,
                                duration=self.horizon * self.control_dt,
                                clearance=0.,
                                initial_clearance=self.obstacle_surface_clearance_min,
                            )
                            for other_motion, other_half, other_quaternion in zip(
                                zip(motion_centers, motion_directions, motion_amplitudes,
                                    motion_angular_frequencies, motion_phases, strict=True),
                                half_extents_all, quaternions, strict=True)
                        )
                        if separated and self.dynamic_composition_pairing and self.contract.scene == "dynamic":
                            # Validate the same proposed scene with only object
                            # zero moving as well. Sampling never depends on
                            # which composition will actually be deployed.
                            stationary = (position, np.zeros(3), 0., 0., 0.)
                            separated = all(
                                _synchronized_obb_separated(
                                    stationary, half_extents, quaternion,
                                    other_motion if j == 0 else (positions[j], np.zeros(3), 0., 0., 0.),
                                    other_half, other_quaternion,
                                    duration=self.horizon * self.control_dt, clearance=0.,
                                    initial_clearance=self.obstacle_surface_clearance_min,
                                )
                                for j, (other_motion, other_half, other_quaternion) in enumerate(zip(
                                    zip(motion_centers, motion_directions, motion_amplitudes,
                                        motion_angular_frequencies, motion_phases, strict=True),
                                    half_extents_all, quaternions, strict=True))
                            )
                    elif not self.shape_generalization_enabled:
                        separated = all(
                            _horizontal_obb_surface_distance(
                                (
                                    path_envelope_position
                                    if is_dynamic else position
                                ),
                                (
                                    path_envelope_half_extents
                                    if is_dynamic else half_extents
                                ),
                                quaternion,
                                other_position,
                                other_half_extents,
                                other_quaternion,
                            ) >= self.obstacle_surface_clearance_min
                            for other_position, other_half_extents, other_quaternion in zip(
                                sampling_positions,
                                sampling_half_extents,
                                quaternions,
                                strict=True,
                            )
                        )
                    else:
                        separated = all(
                            self.robot.envelope_model.distance_query.obstacle_distance(
                                path_envelope_position if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else position,
                                path_envelope_half_extents if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else half_extents,
                                quaternion, 'box' if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else obstacle_kind,
                                other_position, other_half, other_quaternion,
                                'box' if other_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else other_kind,
                            ) >= self.obstacle_surface_clearance_min
                            for other_position, other_half, other_quaternion, other_kind, other_dynamic in zip(
                                sampling_positions, sampling_half_extents, quaternions, obstacle_kinds, dynamic_mask, strict=True))
                    if not separated:
                        continue
                    query_position = (
                        path_envelope_position if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path'
                        else position
                    )
                    query_half_extents = (
                        path_envelope_half_extents if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path'
                        else half_extents
                    )
                    initial_distance = self._minimum_obstacle_clearance_for(
                        initial_envelopes,
                        query_position,
                        query_half_extents,
                        quaternion,
                        **({} if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else query_kwargs),
                    )
                    # Both robot endpoints must clear the initial obstacle.
                    # Legacy dynamic scenes also exclude the entire motion path;
                    # explicit intrusion cohorts permit later target-region entry.
                    endpoint_surface_clearance = self.obstacle_endpoint_clearance_min
                    if initial_distance <= endpoint_surface_clearance:
                        continue
                    goal_distance = self._minimum_obstacle_clearance_for(
                        goal_envelopes,
                        query_position,
                        query_half_extents,
                        quaternion,
                        **({} if is_dynamic and self.dynamic_endpoint_clearance_scope == 'full_path' else query_kwargs),
                    )
                    if goal_distance <= endpoint_surface_clearance:
                        continue
                    if path_relevant_layout and not is_dynamic:
                        # This only states where the object is placed. It does
                        # not label or prescribe an over/side avoidance route.
                        # Only an existence predicate is needed: stop at the
                        # first blocking pose without changing accepted scenes
                        # or consuming any additional random samples.
                        blocks_path = self._nominal_path_is_blocked(
                            path_states, position, half_extents, quaternion, **query_kwargs,
                        )
                        if not blocks_path:
                            continue
                    if (
                        layout == "path_offset"
                        and not is_dynamic
                        and not self.path_offset_min <= min(
                            self._minimum_obstacle_clearance_for(
                                envelopes, position, half_extents, quaternion, **query_kwargs
                            )
                            for envelopes in path_states
                        ) <= self.path_offset_max
                    ):
                        continue
                    if (
                        initial_distance > endpoint_surface_clearance
                        and goal_distance > endpoint_surface_clearance
                    ):
                        positions.append(position.copy())
                        velocities.append(velocity.copy())
                        half_extents_all.append(half_extents.copy())
                        quaternions.append(quaternion.copy())
                        sampling_positions.append(query_position.copy())
                        sampling_half_extents.append(query_half_extents.copy())
                        dynamic_mask.append(is_dynamic)
                        obstacle_layouts.append(obstacle_layout)
                        obstacle_kinds.append(obstacle_kind)
                        if candidate_is_tcp_blocker:
                            tcp_blocker_placed = True
                        if is_dynamic:
                            motion_centers.append(motion_center.copy())
                            motion_directions.append(motion_direction.copy())
                            motion_amplitudes.append(motion_amplitude)
                            motion_angular_frequencies.append(
                                motion_angular_frequency
                            )
                            motion_phases.append(motion_phase)
                        else:
                            motion_centers.append(position.copy())
                            motion_directions.append(np.zeros(3, dtype=np.float32))
                            motion_amplitudes.append(0.0)
                            motion_angular_frequencies.append(0.0)
                            motion_phases.append(0.0)
                        accepted = True
                        break
                if not accepted:
                    valid_set = False
                    break
            if not valid_set:
                continue
            self.obstacle_positions = np.asarray(positions, dtype=np.float32)
            self.obstacle_velocities = np.asarray(velocities, dtype=np.float32)
            self.obstacle_half_extents_all = np.asarray(
                half_extents_all, dtype=np.float32
            )
            self.obstacle_quaternions = np.asarray(quaternions, dtype=np.float32)
            self.obstacle_dynamic_mask = np.asarray(dynamic_mask, dtype=bool)
            if self.contract.scene == "dynamic":
                self.obstacle_dynamic_mask[self.dynamic_active_count:] = False
                self.obstacle_velocities[~self.obstacle_dynamic_mask] = 0.
            self.obstacle_layouts = tuple(obstacle_layouts)
            self.obstacle_kinds = tuple(obstacle_kinds)
            if np.any(self.obstacle_dynamic_mask):
                self.dynamic_motion_centers = np.asarray(
                    motion_centers, dtype=np.float32
                )
                self.dynamic_motion_directions = np.asarray(
                    motion_directions, dtype=np.float32
                )
                self.dynamic_motion_amplitudes = np.asarray(
                    motion_amplitudes, dtype=np.float32
                )
                self.dynamic_motion_angular_frequencies = np.asarray(
                    motion_angular_frequencies, dtype=np.float32
                )
                self.dynamic_motion_phases = np.asarray(
                    motion_phases, dtype=np.float32
                )
                self.dynamic_motion_time = 0.0
                self.dynamic_history_substeps = 0
                history_dt = 1.0 / self.dynamic_history_sample_hz
                self.dynamic_position_history = [
                    [] for _ in range(len(self.obstacle_positions))
                ]
                for obstacle_index, (
                    center, direction, amplitude, frequency, phase,
                ) in enumerate(zip(
                    self.dynamic_motion_centers,
                    self.dynamic_motion_directions,
                    self.dynamic_motion_amplitudes,
                    self.dynamic_motion_angular_frequencies,
                    self.dynamic_motion_phases,
                    strict=True,
                )):
                    if not self.obstacle_dynamic_mask[obstacle_index]:
                        continue
                    history: list[tuple[float, np.ndarray]] = []
                    for history_index in range(
                        self.dynamic_history_length - 1, -1, -1
                    ):
                        timestamp = -history_index * history_dt
                        angle = phase + frequency * timestamp
                        historical_position = (
                            center
                            + direction * amplitude * np.cos(angle)
                        ).astype(np.float32)
                        history.append((timestamp, historical_position))
                    self.dynamic_position_history[obstacle_index] = history
            self._sync_primary_obstacle()
            self.obstacle_layout = layout
            self._create_obstacle_bodies()
            p.performCollisionDetection(physicsClientId=self.client_id)
            if not self._collision_events()["obstacle_collision"]:
                self.obstacle_sampling_time_s = perf_counter() - sampling_started
                return
            self._disable_obstacle()
        self.obstacle_sampling_time_s = perf_counter() - sampling_started
        raise ObstacleSamplingError(
            f"failed to sample a valid set of {obstacle_count} obstacles "
            f"after {self.obstacle_sampling_proposals} proposals"
        )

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
                p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents.tolist(), physicsClientId=self.client_id)
                if kind == "box" else p.createObstacleShape(kind, half_extents, physicsClientId=self.client_id)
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

