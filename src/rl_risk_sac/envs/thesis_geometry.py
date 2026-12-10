"""Safety geometry, distances, contacts and counterfactual queries."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.envs.thesis_dynamic_obstacles import DynamicObstacleMixin
from rl_risk_sac.robots.ur5_envelopes import ENVELOPE_COUNT, COLLISION_LINK_NAMES
from rl_risk_sac.tasks.reference_reaching import (
    BASE_CLEARANCE_DELTA_FEATURE_DIM,
    OBSTACLE_CLEARANCE_SCALE_M,
    PLANE_CLEARANCE_SCALE_M,
    SelfCollisionGeometry,
    ThesisGeometry,
    compute_self_collision_geometry,
    compute_thesis_geometry,
)


class GeometryMixin:
    """Safety geometry, distances, contacts and counterfactual queries."""

    def base_clearance_changes(self, base_action: np.ndarray) -> np.ndarray:
        """Controller-aware counterfactual used by optional policy features.

        Predict all eight envelope safety-clearance changes from Base.

        The query is counterfactual.  With the bounded CB3.1 controller it
        evaluates the robot at the joint position reachable after one policy
        period under the same 125 Hz velocity/acceleration contract used by
        :meth:`step`; it must not jump directly to an unreachable ``q +
        action`` target.  The legacy unbounded route still evaluates its full
        position target.  Each link uses its minimum signed clearance over
        external obstacles and the mounting plane before and after the Base
        command.  Values use the same 0.20 m scale as the set observations.

        Prediction uses independent MuJoCo kinematics data, so this query
        never modifies live state or the subsequent physical transition.
        """
        action = np.asarray(base_action, dtype=np.float64)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("base_action must contain six finite joint increments")
        q, _ = self.robot.joint_state_exact()
        current_key = self._safety_clearance_key(q)
        cached = self._safety_clearance_cache
        if cached is not None and cached[0] == current_key:
            current_distances = cached[1]
        else:
            current_distances = self._distance_only_safety_clearances()
            self._safety_clearance_cache = (current_key, current_distances.copy())
        command_lower, command_upper = self.effective_joint_position_limits()
        target = np.clip(q + action, command_lower, command_upper)
        if self.bounded_joint_motion_enabled:
            if self.motion_controller is None:
                raise RuntimeError("bounded joint controller was not initialized")
            predicted_q = self.motion_controller.predict_reachable_position(
                q,
                target,
                self.real_control_dt,
                self.controller_updates_per_policy_step,
            )
            predicted_q = np.clip(predicted_q, command_lower, command_upper)
        else:
            predicted_q = target
        predicted_distances = self._distance_only_safety_clearances(
            joint_positions=predicted_q
        )
        changes = (
            np.asarray(predicted_distances, dtype=np.float64)
            - np.asarray(current_distances, dtype=np.float64)
        ) / OBSTACLE_CLEARANCE_SCALE_M
        if not np.isfinite(changes).all():
            raise RuntimeError("non-finite Base clearance-change prediction")
        result = changes.astype(np.float32)
        if result.shape != (BASE_CLEARANCE_DELTA_FEATURE_DIM,):
            raise RuntimeError("invalid moving-link clearance-change vector")
        return result

    def _safety_clearance_key(self, q: np.ndarray | None = None) -> tuple:
        """Fingerprint only quantities that determine signed safety distances."""
        if q is None:
            q, _ = self.robot.joint_state_exact()
        obbs = (
            ()
            if self.obstacle_id is None
            else tuple(
                tuple(
                    np.asarray(value).tobytes()
                    for value in self._policy_query_obstacle(index)
                )
                for index in range(len(self.obstacle_positions))
            )
        )
        return (
            np.asarray(q, dtype=np.float64).tobytes(),
            obbs,
            self.mounting_plane_id,
            self.mounting_plane_height,
            self._plane_clearance_enabled.tobytes(),
        )

    def _distance_only_safety_clearances(self, *, joint_positions=None) -> np.ndarray:
        """Same convex/OBB distances as observations, without velocity/risk/TTC.

        Keep float32 rounding and per-pair plane exclusions identical to
        _aggregate_obstacle_geometries. Never populate the current-state cache
        here: this function also queries an independent counterfactual pose.
        """
        obbs = getattr(self, "_process_envelope_obbs", None)
        if isinstance(obbs, p.PreparedMovingEnvelopeObbs):
            tokens = getattr(self, "_process_dynamic_tokens", None)
            if tokens is not None:
                current = tuple(
                    self.dynamic_position_history[i][-1][0]
                    for i in obbs.dynamic_indices
                )
                if current != tokens:
                    obbs.update(
                        self._policy_query_obstacle(i) for i in obbs.dynamic_indices
                    )
                    self._process_dynamic_tokens = current
                obbs = obbs.snapshot
            else:
                obbs = obbs.update(
                    self._policy_query_obstacle(i) for i in obbs.dynamic_indices
                )
        if obbs is None:
            obbs = (
                []
                if self.obstacle_id is None
                else [
                    self._policy_query_obstacle(index)
                    for index in range(len(self.obstacle_positions))
                ]
            )
        external, lowest_z = p.nativeEnvelopeDistances(
            obbs,
            jointPositions=joint_positions,
            jointIndices=self.robot.joint_ids,
            minimumOnly=True,
            physicsClientId=self.client_id,
        )
        # Reduce the native matrix directly. Avoid building/stacking a list of
        # tiny rows on every physical substep; the result is still owned and
        # float32, with the same NaN/plane-mask semantics as the full query.
        distances = (
            external
            if external.ndim == 1
            else (
                np.min(external, axis=0)
                if len(external)
                else np.full(ENVELOPE_COUNT, np.inf, dtype=np.float32)
            )
        )
        if self.mounting_plane_id is not None:
            plane = (lowest_z - self.mounting_plane_height).astype(np.float32)
            np.minimum(
                distances, plane, out=distances, where=self._plane_clearance_enabled
            )
        return np.where(
            np.isfinite(distances), distances, PLANE_CLEARANCE_SCALE_M
        ).astype(np.float32, copy=False)

    @contextmanager
    def _prepared_process_envelopes(self, enabled):
        """Snapshot static OBBs once per physical action, never cache distances.

        Dynamic OBB poses remain fresh. Mesh/contact pairing depends only on
        topology and can be shared by static and moving scenes alike.
        """
        previous = getattr(self, "_process_envelope_obbs", None)
        previous_mesh = getattr(self, "_process_mesh_plan", None)
        previous_contacts = getattr(self, "_process_contact_plan", None)
        previous_tokens = getattr(self, "_process_dynamic_tokens", None)
        self._process_envelope_obbs = None
        self._process_dynamic_tokens = None
        self._process_mesh_plan = self._process_contact_plan = None
        try:
            if (
                enabled
                and self.contract.scene == "static"
                and not np.any(self.obstacle_dynamic_mask)
            ):
                self._process_envelope_obbs = p.prepareEnvelopeObbs(
                    []
                    if self.obstacle_id is None
                    else [
                        self._policy_query_obstacle(index)
                        for index in range(len(self.obstacle_positions))
                    ]
                )
            elif (
                enabled
                and np.any(self.obstacle_dynamic_mask)
                and self._visualization_input_callback is None
            ):
                self._process_envelope_obbs = p.prepareMovingEnvelopeObbs(
                    [
                        self._policy_query_obstacle(i)
                        for i in range(len(self.obstacle_positions))
                    ],
                    np.flatnonzero(self.obstacle_dynamic_mask),
                )
                # In a shifted window beyond the first prediction knot the
                # current centre is outside the sweep. Between tracker samples
                # its geometry is unchanged. Scope this shortcut to one action:
                # shape/window edits, resets and branch restores cannot retain
                # stale tokens. General mutable/visualization queries keep the
                # content-checked path above.
                if (
                    getattr(self, "dynamic_prediction_enabled", False)
                    and self.dynamic_prediction_window_start_s
                    >= float(self.dynamic_prediction_times[0])
                    and self._scene_reference_callback is None
                    and getattr(self, "prediction_evaluation_mode", "lstm") == "lstm"
                    and type(self)._predicted_obstacle_envelope
                    is DynamicObstacleMixin._predicted_obstacle_envelope
                    and type(self)._predicted_obstacle_positions
                    is DynamicObstacleMixin._predicted_obstacle_positions
                ):
                    self._process_dynamic_tokens = tuple(
                        self.dynamic_position_history[i][-1][0]
                        for i in self._process_envelope_obbs.dynamic_indices
                    )
            # A visualization callback may edit topology/masks mid-action.
            # Ordinary static and moving scenes keep these pairings fixed;
            # evaluating the plan still reads current MuJoCo poses/contacts.
            if enabled and self._visualization_input_callback is None:
                self._process_mesh_plan = p.prepareMappedLinkDistances(
                    self.robot_id,
                    self._obstacle_body_ids,
                    self._clearance_link_id_to_slots,
                    planeBody=self.mounting_plane_id,
                    planeIgnoredLinks=self._mounting_plane_ignored_link_ids,
                    planeEnabled=self._plane_clearance_enabled,
                    physicsClientId=self.client_id,
                )
                self._process_contact_plan = p.prepareCollisionFlags(
                    self.robot_id,
                    self._obstacle_body_ids,
                    self._collision_link_ids,
                    self._self_link_rank,
                    self.mounting_plane_id,
                    self._mounting_plane_ignored_link_ids,
                    physicsClientId=self.client_id,
                )
            yield
        finally:
            self._process_envelope_obbs = previous
            self._process_mesh_plan = previous_mesh
            self._process_contact_plan = previous_contacts
            self._process_dynamic_tokens = previous_tokens

    def _plane_link_clearances(self, envelopes: list[Any] | None = None) -> np.ndarray:
        """Plane distances, with safe finite padding for excluded envelopes.

        Excluded slots are not measured and are masked out of safety-set
        aggregation. Padding is one after the 0.20 m observation scaling;
        zero would incorrectly encode contact with the mounting plane.
        """
        if self.mounting_plane_id is None:
            return np.full(ENVELOPE_COUNT, PLANE_CLEARANCE_SCALE_M, dtype=np.float32)
        result = np.asarray(
            [
                (
                    item.lowest_z() - self.mounting_plane_height
                    if enabled
                    else PLANE_CLEARANCE_SCALE_M
                )
                for item, enabled in zip(
                    self.robot.envelopes() if envelopes is None else envelopes,
                    self._plane_clearance_enabled,
                    strict=True,
                )
            ],
            dtype=np.float32,
        )
        if result.shape != (ENVELOPE_COUNT,) or not np.isfinite(result).all():
            raise RuntimeError("invalid link-to-plane clearance vector")
        return result

    def _plane_geometry(self) -> ThesisGeometry | None:
        """Represent the rigid mounting plane as one obstacle-set element."""
        if self.mounting_plane_id is None:
            return None
        distances = self._plane_link_clearances()
        direction = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        relative_vectors = distances[:, None] * direction[None, :]
        ttc = np.full(ENVELOPE_COUNT, self.self_ttc_max, dtype=np.float32)
        approach = np.zeros(ENVELOPE_COUNT, dtype=np.float32)
        risk = np.clip((self.d_safe - distances) / self.d_safe, 0.0, 1.0).astype(
            np.float32
        )
        risk[~self._plane_clearance_enabled] = 0.0
        return ThesisGeometry(
            relative_vectors=relative_vectors,
            distances=distances,
            nearest_direction=direction,
            ttc=ttc,
            approach_velocities=approach,
            risk_per_link=risk,
            risk_max=float(np.max(risk)),
            distance_min=float(
                np.min(distances[self._plane_clearance_enabled], initial=np.inf)
            ),
            clearance_mask=self._plane_clearance_enabled.copy(),
        )

    def _safety_geometries(self) -> list[ThesisGeometry]:
        """Return external obstacles and the plane under one geometry contract."""
        geometries = self._obstacle_geometries()
        plane = self._plane_geometry()
        if plane is not None:
            geometries.append(plane)
        if len(geometries) > self.max_obstacles:
            raise RuntimeError(
                "unified safety set exceeds observation obstacle capacity"
            )
        return geometries

    def effective_joint_position_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the one authoritative command range for all six joints.

        The configured CB3.1 limits may be narrowed to match an installation's
        PolyScope safety settings, but can never extend beyond the robot URDF.
        Execution, prediction, IK filtering and diagnostics all use this same
        intersection so a policy cannot be silently blocked by a second range.
        """
        lower = np.maximum(
            self.robot.joint_lower_limits.astype(np.float64),
            self.configured_joint_lower_limits,
        )
        upper = np.minimum(
            self.robot.joint_upper_limits.astype(np.float64),
            self.configured_joint_upper_limits,
        )
        if np.any(upper <= lower):
            raise RuntimeError(
                "configured and URDF joint-position limits do not overlap"
            )
        return lower, upper

    def _obstacle_kind(self, obstacle_index):
        kinds = getattr(self, "obstacle_kinds", ())
        return kinds[obstacle_index] if obstacle_index < len(kinds) else "box"

    def _policy_query_obstacle(self, obstacle_index):
        obb = self._policy_obstacle_obb(obstacle_index)
        kind = self._policy_obstacle_kind(obstacle_index)
        return obb if kind == "box" else (*obb, kind)

    def _policy_obstacle_kind(self, obstacle_index):
        # Prediction encloses any physical shape in a box. Its stretched axes
        # must never be interpreted as native sphere/capsule dimensions.
        if (
            self.dynamic_prediction_enabled
            and self.obstacle_dynamic_mask[obstacle_index]
        ):
            return "box"
        return self._obstacle_kind(obstacle_index)

    def _policy_obstacle_obb(
        self,
        obstacle_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the same current/predicted OBB represented by the encoder."""
        position = self.obstacle_positions[obstacle_index]
        half_extents = self.obstacle_half_extents_all[obstacle_index]
        if (
            self.obstacle_dynamic_mask[obstacle_index]
            and self.dynamic_prediction_enabled
        ):
            position, half_extents, _ = self._predicted_obstacle_envelope(
                obstacle_index
            )
        return (
            np.asarray(position, dtype=np.float32),
            np.asarray(half_extents, dtype=np.float32),
            np.asarray(self.obstacle_quaternions[obstacle_index], dtype=np.float32),
        )

    def _obstacle_geometry_for(
        self,
        envelopes: list[Any],
        position: np.ndarray,
        velocity: np.ndarray,
        half_extents: np.ndarray | None = None,
        quaternion: np.ndarray | None = None,
        link_motion: dict | None = None,
        obstacle_kind: str = "box",
        closest_points: list | None = None,
    ) -> ThesisGeometry:
        obstacle_half_extents = (
            self.obstacle_half_extents if half_extents is None else half_extents
        )
        obstacle_quaternion = (
            self.obstacle_quaternion if quaternion is None else quaternion
        )
        contacts = (
            closest_points
            if closest_points is not None
            else self.robot.envelope_model.distance_query.closest_points(
                envelopes,
                position,
                obstacle_half_extents,
                obstacle_quaternion,
                **({} if obstacle_kind == "box" else {"obstacle_kind": obstacle_kind}),
            )
        )
        if self.training_diagnostics_mode == "minimal":
            distances = np.asarray([item[3] for item in contacts], dtype=np.float32)
            relative = np.asarray(
                [item[1] - item[0] for item in contacts], dtype=np.float32
            )
            nearest = np.asarray(
                contacts[int(np.argmin(distances))][2], dtype=np.float32
            )
            return ThesisGeometry(
                relative,
                distances,
                nearest.copy(),
                np.zeros(ENVELOPE_COUNT),
                np.zeros(ENVELOPE_COUNT),
                np.zeros(ENVELOPE_COUNT),
                0.0,
                float(np.min(distances)),
            )
        return compute_thesis_geometry(
            envelopes,
            position,
            velocity,
            self._envelope_point_velocities(envelopes, contacts, link_motion),
            closest_points=contacts,
            d_safe=self.d_safe,
        )

    def _minimum_obstacle_clearance_for(
        self,
        envelopes: list[Any],
        position: np.ndarray,
        half_extents: np.ndarray | None = None,
        quaternion: np.ndarray | None = None,
        *,
        obstacle_kind: str = "box",
    ) -> float:
        """Return the exact minimum envelope-to-current-OBB signed clearance."""
        obstacle_half_extents = (
            self.obstacle_half_extents if half_extents is None else half_extents
        )
        obstacle_quaternion = (
            self.obstacle_quaternion if quaternion is None else quaternion
        )
        return self.robot.envelope_model.distance_query.minimum_distance(
            envelopes,
            position,
            obstacle_half_extents,
            obstacle_quaternion,
            **({} if obstacle_kind == "box" else {"obstacle_kind": obstacle_kind}),
        )

    def _obstacle_geometries(self) -> list[ThesisGeometry]:
        if self.obstacle_id is None:
            return []
        envelopes = self.robot.envelopes()
        # Link state is shared by all obstacles at one policy timestamp.
        link_motion = (
            self._envelope_link_motion(envelopes)
            if self.training_diagnostics_mode == "full"
            else None
        )
        geometries: list[ThesisGeometry] = []
        obstacles = []
        velocities = []
        for obstacle_index, (
            position,
            velocity,
            half_extents,
            quaternion,
        ) in enumerate(
            zip(
                self.obstacle_positions,
                self.obstacle_velocities,
                self.obstacle_half_extents_all,
                self.obstacle_quaternions,
                strict=True,
            )
        ):
            if (
                self.obstacle_dynamic_mask[obstacle_index]
                and self.dynamic_prediction_enabled
            ):
                position, half_extents, _ = self._predicted_obstacle_envelope(
                    obstacle_index
                )
                velocity = self._tracked_obstacle_velocity(obstacle_index)
            obstacles.append(
                (
                    position,
                    half_extents,
                    quaternion,
                    self._policy_obstacle_kind(obstacle_index),
                )
            )
            velocities.append(velocity)
        contact_rows = self.robot.envelope_model.distance_query.closest_points_many(
            envelopes, obstacles
        )
        for (position, half_extents, quaternion, kind), velocity, contacts in zip(
            obstacles, velocities, contact_rows, strict=True
        ):
            geometries.append(
                self._obstacle_geometry_for(
                    envelopes,
                    position,
                    velocity,
                    half_extents,
                    quaternion,
                    link_motion=link_motion,
                    obstacle_kind=kind,
                    closest_points=contacts,
                )
            )
        return geometries

    @staticmethod
    def _aggregate_obstacle_geometries(
        geometries: list[ThesisGeometry],
    ) -> ThesisGeometry | None:
        if not geometries:
            return None
        distances = np.stack([item.distances for item in geometries])
        valid = np.stack(
            [
                (
                    np.ones_like(item.distances, dtype=bool)
                    if item.clearance_mask is None
                    else item.clearance_mask
                )
                for item in geometries
            ]
        )
        selectable_distances = np.where(valid, distances, np.inf)
        nearest_obstacle = np.argmin(selectable_distances, axis=0)
        link_indices = np.arange(distances.shape[1])
        nearest_distances = selectable_distances[nearest_obstacle, link_indices]
        has_clearance = np.any(valid, axis=0)
        nearest_distances = np.where(
            has_clearance, nearest_distances, PLANE_CLEARANCE_SCALE_M
        )
        relative_vectors = np.stack([item.relative_vectors for item in geometries])[
            nearest_obstacle, link_indices
        ]
        relative_vectors[~has_clearance] = 0.0
        ttc = np.min(np.stack([item.ttc for item in geometries]), axis=0)
        approaches = np.max(
            np.stack([item.approach_velocities for item in geometries]), axis=0
        )
        risks = np.max(np.stack([item.risk_per_link for item in geometries]), axis=0)
        closest_geometry = min(geometries, key=lambda item: item.distance_min)
        return ThesisGeometry(
            relative_vectors=relative_vectors.astype(np.float32),
            distances=nearest_distances.astype(np.float32),
            nearest_direction=closest_geometry.nearest_direction.copy(),
            ttc=ttc.astype(np.float32),
            approach_velocities=approaches.astype(np.float32),
            risk_per_link=risks.astype(np.float32),
            risk_max=float(np.max(risks)),
            distance_min=float(
                np.min(nearest_distances[has_clearance], initial=np.inf)
            ),
            clearance_mask=has_clearance,
        )

    def _geometry(self) -> ThesisGeometry | None:
        return self._aggregate_obstacle_geometries(self._obstacle_geometries())

    def _self_geometry(self) -> SelfCollisionGeometry:
        pair_distances, pair_approaches = self._self_pair_geometry()
        return compute_self_collision_geometry(
            pair_distances,
            pair_approaches,
            self._self_pair_slots,
            d_safe=self.d_self_safe,
            query_distance=self.self_query_distance,
            ttc_max=self.self_ttc_max,
            approach_velocity_scale=self.self_approach_velocity_scale,
            ttc_tau=self.self_ttc_tau,
        )

    def _self_pair_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        pair_distances = np.full(
            len(self._self_pair_link_ids), self.self_query_distance, dtype=np.float32
        )
        pair_approaches = np.zeros(len(self._self_pair_link_ids), dtype=np.float32)
        # A whole-body self query returns contacts for adjacent and otherwise
        # ignored links, then Python discards most of them.  Asking MuJoCo for
        # only the 15 monitored pairs preserves the exact geometry contract
        # while avoiding that broad-phase/result-conversion overhead.
        for pair_index, (first, second) in enumerate(self._self_pair_link_ids):
            points = p.getClosestPoints(
                bodyA=self.robot_id,
                bodyB=self.robot_id,
                distance=self.self_query_distance,
                linkIndexA=first,
                linkIndexB=second,
                physicsClientId=self.client_id,
            )
            for point in points:
                point_first = np.asarray(point[5], dtype=np.float32)
                point_second = np.asarray(point[6], dtype=np.float32)
                if float(point[8]) >= pair_distances[pair_index]:
                    continue
                vector = point_second - point_first
                norm = float(np.linalg.norm(vector))
                if norm > 1e-8:
                    normal = vector / norm
                else:
                    normal = -np.asarray(point[7], dtype=np.float32)
                velocity_first = self._link_world_point_velocity(first, point_first)
                velocity_second = self._link_world_point_velocity(second, point_second)
                distance_rate = float(np.dot(normal, velocity_second - velocity_first))
                pair_distances[pair_index] = float(point[8])
                pair_approaches[pair_index] = max(-distance_rate, 0.0)
        return pair_distances, pair_approaches

    def _link_world_point_velocity(
        self, link_id: int, world_point: np.ndarray
    ) -> np.ndarray:
        state = p.getLinkState(
            self.robot_id,
            link_id,
            computeLinkVelocity=True,
            computeForwardKinematics=True,
            physicsClientId=self.client_id,
        )
        center_of_mass = np.asarray(state[0], dtype=np.float32)
        linear = np.asarray(state[6], dtype=np.float32)
        angular = np.asarray(state[7], dtype=np.float32)
        return linear + np.cross(angular, np.asarray(world_point) - center_of_mass)

    def _envelope_link_motion(self, envelopes: list[Any]) -> dict:
        """Cache COM positions and rigid-link velocities across all obstacles."""
        motion = {}
        for envelope in envelopes:
            if envelope.link_name in motion:
                continue
            state = p.getLinkState(
                self.robot_id,
                self._link_name_to_id[envelope.link_name],
                computeLinkVelocity=True,
                computeForwardKinematics=True,
                physicsClientId=self.client_id,
            )
            motion[envelope.link_name] = tuple(
                np.asarray(state[index], dtype=np.float64) for index in (0, 6, 7)
            )
        return motion

    def _envelope_point_velocities(
        self,
        envelopes: list[Any],
        contacts: list,
        motion: dict | None = None,
    ) -> np.ndarray:
        if motion is None:
            motion = self._envelope_link_motion(envelopes)
        velocities = []
        for envelope, contact in zip(envelopes, contacts, strict=True):
            center_of_mass, linear, angular = motion[envelope.link_name]
            velocities.append(linear + np.cross(angular, contact[0] - center_of_mass))
        return np.asarray(velocities, dtype=np.float32)

    def _resolve_collision_links(self) -> None:
        self._link_name_to_id = {}
        for joint_id in range(
            p.getNumJoints(self.robot_id, physicsClientId=self.client_id)
        ):
            info = p.getJointInfo(
                self.robot_id, joint_id, physicsClientId=self.client_id
            )
            self._link_name_to_id[info[12].decode("utf-8")] = joint_id
        collision_link_names = set(COLLISION_LINK_NAMES)
        self._collision_link_ids = {
            self._link_name_to_id[link_name]
            for link_name in collision_link_names
            if self._link_name_to_id[link_name] >= 0
        }
        # Swept physical-mesh diagnostics map each real link to the spatial
        # envelope slots covering it. Wrist2/3 share the accepted eighth proxy.
        self._clearance_link_id_to_slots = {
            self._link_name_to_id[name]: slots
            for name, slots in {
                "shoulder_link": (0,),
                "upper_arm_link": (0, 1, 2),
                "forearm_link": (3, 4),
                "wrist_1_link": (5, 6),
                "wrist_2_link": (7,),
                "wrist_3_link": (7,),
            }.items()
        }
        self._mounting_plane_ignored_link_ids = {
            self._link_name_to_id[name]
            for name in self.mounting_plane_ignored_link_names
            if name in self._link_name_to_id
        }
        names = [
            "base_link_inertia",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
        ]
        self._self_link_order = [self._link_name_to_id[name] for name in names]
        self._self_link_rank = {
            link_id: index for index, link_id in enumerate(self._self_link_order)
        }
        self._self_pair_link_ids = []
        self._self_pair_slots = []
        for first_index, first_link in enumerate(self._self_link_order):
            for second_index in range(first_index + 2, len(self._self_link_order)):
                second_link = self._self_link_order[second_index]
                self._self_pair_link_ids.append(
                    tuple(sorted((first_link, second_link)))
                )
                self._self_pair_slots.append((first_index - 1, second_index - 1))

    def _collision_events(self) -> dict[str, bool]:
        flags = p.getCollisionFlags(
            self.robot_id,
            self._obstacle_body_ids,
            self._collision_link_ids,
            self._self_link_rank,
            self.mounting_plane_id,
            self._mounting_plane_ignored_link_ids,
            physicsClientId=self.client_id,
            prepared=getattr(self, "_process_contact_plan", None),
        )
        return {
            "obstacle_collision": bool(flags & 1),
            "self_collision": bool(flags & 2),
            "environment_collision": bool(flags & 4),
        }

    def _mesh_link_clearances(
        self,
        query_distance: float = OBSTACLE_CLEARANCE_SCALE_M,
        *,
        include_mounting_plane: bool = False,
    ) -> np.ndarray:
        """Map true link-mesh clearances to the eight safety-envelope slots.

        Query the identical native mesh distances without constructing unused
        contact-point/normal tuples. Retain every 240 Hz substep, link/plane
        exclusion and eight-slot mapping used by the original diagnostics.
        """
        distance_limit = float(query_distance)
        if not np.isfinite(distance_limit) or distance_limit <= 0.0:
            raise ValueError("mesh-clearance query distance must be positive")
        return p.getMappedLinkDistances(
            self.robot_id,
            self._obstacle_body_ids,
            self._clearance_link_id_to_slots,
            distance_limit,
            planeBody=self.mounting_plane_id if include_mounting_plane else None,
            planeIgnoredLinks=self._mounting_plane_ignored_link_ids,
            planeEnabled=self._plane_clearance_enabled,
            physicsClientId=self.client_id,
            prepared=(
                getattr(self, "_process_mesh_plan", None)
                if include_mounting_plane
                else None
            ),
        )

    def _external_mesh_clearance(self, query_distance: float = 0.20) -> float:
        """Return native convex-mesh clearance to external obstacle bodies.

        Envelope distances remain the policy's shape-independent OBB feature.
        This independent metric is used to verify whether a generated path
        scene genuinely challenges the frozen Base rather than merely
        intersecting a conservative envelope approximation.
        """
        return float(
            np.min(
                self._mesh_link_clearances(
                    query_distance=query_distance,
                    include_mounting_plane=False,
                )
            )
        )
