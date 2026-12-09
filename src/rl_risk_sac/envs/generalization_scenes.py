"""Static blocking layouts and dynamic obstacles that obstruct a reference motion.

This opt-in sampler uses a private, persistent simulator. Reference rollouts
never touch the learner's state or count as PPO samples. Geometry tests use
the same robot collision geoms as physical contact. There is no path planner
or requirement that a policy already solve a generated scene.

Dynamic blocking generation is deliberate: obtain the robot's motion without
the mover, choose a mover trajectory and phase, then replay the same commands.
Accept only if the robot actually contacts that mover at least 1.2 seconds after
reset. Random motion or spatial overlap alone does not qualify as blocking.
This dynamic-specific generation and replay run only during scene creation
for dynamic/hybrid episodes. Static episodes skip them, and ordinary policy
steps never rerun them. The private simulator also serves separate static
layout checks; those are not the dynamic blocking mechanism.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.simulation.obstacle_primitives import sample_half_extents, vertical_support
from rl_risk_sac.tasks.reference_reaching import pose_error

SCENE_INFO_FIELDS = ('scene_generation_version', 'static_blocker_count', 'static_blocker_times_s',
                     'scene_reference_success', 'dynamic_motion_type', 'dynamic_conflict_time_s',
                     'dynamic_counterfactual_collision',
                     'dynamic_reference_route',
                     'dynamic_counterfactual_contact_s', 'dynamic_generation_replays',
                     'dynamic_generation_rejections',
                     'target_scene_family', 'scene_object_count', 'scene_primitive_count',
                     'target_compartment_index', 'target_depth_m', 'opening_width_m',
                     'opening_height_m', 'opening_origin', 'opening_inward_normal',
                     'nominal_approach_blocked', 'target_scene_entry_crossed',
                     'target_scene_rejections')


def validate_scene_reference_actor(agent, config):
    """Never generate a nominal route using a different frozen Base."""
    if not config['thesis'].get('generalization_scenes', {}).get('enabled', False):
        return
    import torch
    path = Path(config['thesis']['generalization_scenes']['reference_checkpoint'])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    state = torch.load(path, map_location='cpu', weights_only=False)['agent']['actor']
    current = agent.actor.state_dict()
    if current.keys() != state.keys() or any(not torch.equal(current[k].detach().cpu(), state[k]) for k in current):
        raise ValueError('scene reference Base differs from the evaluated/trained Base; '
                         'set generalization_scenes.reference_checkpoint to a matching S1/S2 checkpoint')


def validate_generalization_scenes(config):
    settings = config['thesis'].get('generalization_scenes', {})
    if not isinstance(settings, dict) or not isinstance(settings.get('enabled', False), bool):
        raise ValueError('generalization_scenes must be a mapping with boolean enabled')
    if not settings.get('enabled', False):
        return
    required = {'enabled', 'reference_checkpoint', 'static_path_count_probabilities',
                'path_fraction_range', 'sequential_fraction_gap', 'background_clearance_m',
                'motion_types', 'motion_amplitude_range_m',
                'max_layout_attempts', 'max_object_attempts', 'max_motion_attempts'}
    if set(settings) != required:
        raise ValueError(f'generalization_scenes fields must be {sorted(required)}')
    if not isinstance(settings['reference_checkpoint'], str) or not settings['reference_checkpoint']:
        raise ValueError('generalization_scenes.reference_checkpoint is required')
    for key, allowed in [('static_path_count_probabilities', {0, 1, 2}),
                         ('motion_types', {'crossing', 'approaching', 'detour_intrusion'})]:
        values = settings[key]
        if (not isinstance(values, dict) or not values or set(values) - allowed
                or any(isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in values.values())
                or not np.isclose(sum(values.values()), 1.)):
            raise ValueError(f'generalization_scenes.{key} must sum to one with supported keys')
    lo, hi = settings['path_fraction_range']
    if not 0 < lo < hi < 1:
        raise ValueError('path_fraction_range must lie strictly inside (0, 1)')
    gap = settings['sequential_fraction_gap']
    if not np.isfinite(gap) or not 0 < gap < hi - lo:
        raise ValueError('sequential_fraction_gap must fit inside path_fraction_range')
    lo, hi = settings['motion_amplitude_range_m']
    if not 0 < lo <= hi or not np.isfinite([lo, hi]).all():
        raise ValueError('motion_amplitude_range_m must be finite and positive')
    if not np.isfinite(settings['background_clearance_m']) or settings['background_clearance_m'] <= 0:
        raise ValueError('background_clearance_m must be positive')
    for key in ('max_layout_attempts', 'max_object_attempts', 'max_motion_attempts'):
        value = settings[key]
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f'generalization_scenes.{key} must be a positive integer')
    thesis = config['thesis']
    if thesis['simple_reaching_mode'] or not thesis['blocking_obstacle_mode']:
        raise ValueError('generalization scenes require an avoidance environment with blocking mode')
    if int(thesis.get('dynamic_obstacle_count', 1)) != 1 or int(thesis.get('dynamic_active_count', 1)) != 1:
        raise ValueError('generalization scenes support exactly one dynamic obstacle')
    if thesis.get('dynamic_composition_pairing', False):
        raise ValueError('generalization scenes do not support all-moving composition pairing')
    if thesis.get('path_scene_base_validation', {}).get('enabled', False):
        raise ValueError('generalization scenes already validate their paths; disable the legacy Base filter')
    if config['train'].get('scene_prefetch', {}).get('enabled', False):
        raise ValueError('generalization scenes currently require scene_prefetch.enabled=false')


def sample_path_count(count, probabilities, rng):
    """Fold the two-blocker mass into one when only one object is available."""
    if count == 0:
        return 0
    keys = tuple(probabilities)
    return min(count, int(rng.choice(keys, p=[probabilities[k] for k in keys])))


def prepare_generalization_request(env, spec=None):
    """Fix count, blocker class, shape labels and motion class before retries."""
    from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS, draw_training_shape_plan
    scene, rng = env.contract.scene, env.rng
    moving = scene in {'hybrid', 'dynamic'}
    if spec is None:
        count = (int(rng.choice(env.static_obstacle_counts, p=env.static_obstacle_count_probabilities))
                 if scene == 'static' else env._sample_hybrid_static_count() if scene == 'hybrid' else 0)
        blockers = sample_path_count(count, env.config['thesis']['generalization_scenes'][
            'static_path_count_probabilities'], rng)
        labels = tuple(f"{'grounded' if rng.random() < env.physical_grounded_probability else 'suspended'}_"
                       f"{'path' if i < blockers else 'random'}" for i in range(count))
        shapes, mode = draw_training_shape_plan(count + int(moving), env.static_obstacle_shape_probabilities,
                                                rng, env.static_obstacle_box_episode_probability)
        motion_type = 'none'
        if moving:
            options = dict(env.config['thesis']['generalization_scenes']['motion_types'])
            if blockers == 0:
                options.pop('detour_intrusion', None)
            names = tuple(options)
            weights = np.array(list(options.values()), dtype=float)
            if not weights.sum() > 0:
                raise ValueError('motion_types must allow a non-detour motion when no static blocker exists')
            motion_type = str(rng.choice(names, p=weights/weights.sum()))
        spec = {'layout': 'physical_mixed', 'static_obstacle_count': count,
                'physical_layout_plan': labels, 'shape_plan': shapes,
                'shape_sampling_mode': mode, 'dynamic_motion_type': motion_type}
    else:
        spec = deepcopy(spec)
    required = {'layout', 'static_obstacle_count', 'physical_layout_plan', 'shape_plan',
                'shape_sampling_mode', 'dynamic_motion_type'}
    if set(spec) != required or spec['layout'] != 'physical_mixed':
        raise ValueError('invalid generalization obstacle_sampling_spec fields')
    count = spec['static_obstacle_count']
    allowed_counts = env.static_obstacle_counts if scene == 'static' else env.hybrid_static_obstacle_counts if scene == 'hybrid' else [0]
    if isinstance(count, bool) or int(count) != count or count not in allowed_counts:
        raise ValueError('generalization obstacle count is outside the configured distribution')
    labels = tuple(spec['physical_layout_plan'])
    allowed_labels = {'grounded_path', 'grounded_random', 'suspended_path', 'suspended_random'}
    if len(labels) != count or not set(labels) <= allowed_labels or sum(l.endswith('_path') for l in labels) > 2:
        raise ValueError('invalid generalization physical_layout_plan')
    shapes = tuple(spec['shape_plan'])
    allowed_shapes = {kind for kind, weight in zip(OBSTACLE_KINDS, env.static_obstacle_shape_probabilities) if weight > 0}
    if env.static_obstacle_box_episode_probability > 0:
        allowed_shapes.add('box')
    if len(shapes) != count + int(moving) or not set(shapes) <= allowed_shapes:
        raise ValueError('invalid generalization shape_plan')
    if (spec['shape_sampling_mode'] not in {'box_rehearsal', 'mixed_shapes'}
            or (spec['shape_sampling_mode'] == 'box_rehearsal' and set(shapes) != {'box'})):
        raise ValueError('invalid generalization shape_sampling_mode')
    motion_type = spec['dynamic_motion_type']
    if ((not moving and motion_type != 'none') or (moving and motion_type not in {
            'crossing', 'approaching', 'detour_intrusion'})
            or (motion_type == 'detour_intrusion' and not any(l.endswith('_path') for l in labels))):
        raise ValueError('invalid generalization dynamic_motion_type')
    return {**spec, 'static_obstacle_count': int(count), 'physical_layout_plan': labels, 'shape_plan': shapes}


def crossing_motion(anchor, direction, conflict_time, amplitude, speed):
    """Cross anchor at conflict_time with instantaneous speed == peak speed."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if not norm > 1.e-8:
        raise ValueError('motion direction must be nonzero')
    direction /= norm
    omega = float(speed / amplitude)
    phase = float(-np.pi / 2 - omega * conflict_time)
    return (np.asarray(anchor, dtype=np.float64), direction, float(amplitude), omega, phase)


def motion_position(motion, time):
    center, direction, amplitude, omega, phase = motion
    # Positive rate + zero angular frequency encodes single-pass translation.
    # Legacy oscillations have omega > 0; static pieces have a zero rate.
    if omega == 0:
        return center + direction * amplitude * np.asarray(time)[..., None]
    return center + direction * amplitude * np.cos(phase + omega * time)


def linear_crossing_motion(anchor, direction, conflict_time, speed):
    """Reach anchor once, at conflict_time, without reversing or wrapping."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if (not np.isfinite(direction).all() or norm <= 1.e-8
            or not np.isfinite([conflict_time, speed]).all() or speed <= 0):
        raise ValueError('linear motion requires a finite direction/time and positive speed')
    direction = direction / norm
    start = np.asarray(anchor, dtype=np.float64) - direction * speed * conflict_time
    return start, direction, float(speed), 0., 0.


def motion_velocity(motion, time):
    _, direction, amplitude, omega, phase = motion
    if omega == 0:
        return direction * amplitude
    return -direction * amplitude * omega * np.sin(phase + omega * time)


@dataclass
class SceneObject:
    kind: str
    half: np.ndarray
    quaternion: np.ndarray
    position: np.ndarray
    layout: str
    motion: tuple | None = None


@dataclass
class ReferenceTrace:
    times: np.ndarray
    joints: np.ndarray
    tcp: np.ndarray
    actions: list
    success: bool
    collision: bool
    moving_collision: bool = False
    moving_collision_time: float | None = None

    def fractions(self):
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.tcp, axis=0), axis=1))]
        if arc[-1] < .05:
            # Joint arc length covers full-body motion with a stationary TCP.
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.joints, axis=0), axis=1))]
        return arc / max(float(arc[-1]), 1.e-12)


class GeneralizationSceneGenerator:
    def __init__(self, owner):
        import torch
        from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
        from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

        self.settings = deepcopy(owner.config['thesis']['generalization_scenes'])
        path = Path(self.settings['reference_checkpoint'])
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[3] / path
        payload = torch.load(path, map_location='cpu', weights_only=False)
        reference_config = payload['config']
        # A reference trajectory must use the same arm and servo.
        for key in ('joint_motion_controller', 'physics_dt', 'control_dt',
                    'joint_delta_limit_rad', 'fixed_orientation_goal'):
            if reference_config['thesis'][key] != owner.config['thesis'][key]:
                raise ValueError(f'scene reference checkpoint has different {key}')
        if reference_config['robot'] != owner.config['robot']:
            raise ValueError('scene reference checkpoint has different robot geometry')
        config = deepcopy(owner.config)
        config['device'] = 'cpu'
        config['device_selection']['print_summary'] = False
        config['thesis']['generalization_scenes']['enabled'] = False
        if 'target_dynamic' in config['thesis']:
            config['thesis']['target_dynamic']['enabled'] = False
            config['thesis']['dynamic_motion']['mode'] = 'smooth_linear_oscillation'
        config['thesis']['stage'] = payload['agent']['stage']
        if config['thesis']['stage'] not in {'s1', 's2'}:
            raise ValueError('scene reference requires an S1/S2 checkpoint including Base and Residual')
        # Use the reference network's exact input contract, with current scene physics.
        for key in ('observation', 's0_observation_scaling', 'residual_joint_delta_limit_rad'):
            config['thesis'][key] = deepcopy(reference_config['thesis'][key])
        config['ppo']['hidden_dims'] = reference_config['ppo']['hidden_dims']
        config['thesis']['terminate_on_collision'] = False
        config['thesis']['dynamic_prediction']['enabled'] = False
        config['thesis']['dynamic_prediction']['window_start_s'] = 0.
        config['thesis']['static_obstacle_box_episode_probability'] = 0.
        config['thesis']['hybrid_static_obstacle_count_probabilities'] = {1: 1.}
        config['train']['scene_prefetch'] = {'enabled': False}
        config['train']['target_scene_prefetch'] = {'enabled': False}
        self.env = ThesisHomotopyEnv(config)
        self.env.dynamic_prediction_enabled = owner.dynamic_prediction_enabled
        self.env.dynamic_predictor = owner.dynamic_predictor
        self.env.dynamic_prediction_times = owner.dynamic_prediction_times.copy()
        self.env.dynamic_prediction_window_start_s = owner.dynamic_prediction_window_start_s
        try:
            self.agent = ThesisPPOAgent(self.env.observation_space.shape[0], 6, config)
            # Optimizer momentum is irrelevant for the frozen scene reference.
            load_policy_for_evaluation(self.agent, {k: v for k, v in payload['agent'].items()
                                                   if not k.endswith('_optimizer')})
        except BaseException:
            self.env.close()
            raise
        self.owner = owner

    def close(self):
        self.env.close()

    def reset_reference(self, objects, *, base_validation=False):
        e, owner = self.env, self.owner
        e.configure_episode('none', terminate_on_success=False,
            forced_goal_position=owner.goal_position,
            forced_goal_quaternion=owner.goal_quaternion,
            forced_goal_joint_positions=owner.goal_joint_positions)
        e.reset(seed=0)
        self.install(e, objects)
        return e._observe(base_validation=base_validation)[0]

    @staticmethod
    def install(env, objects):
        env._disable_obstacle()
        count = len(objects)
        env.obstacle_positions = np.asarray([o.position for o in objects], dtype=np.float32).reshape(count, 3)
        env.obstacle_velocities = np.zeros((count, 3), dtype=np.float32)
        env.obstacle_half_extents_all = np.asarray([o.half for o in objects], dtype=np.float32).reshape(count, 3)
        env.obstacle_quaternions = np.asarray([o.quaternion for o in objects], dtype=np.float32).reshape(count, 4)
        env.obstacle_dynamic_mask = np.asarray([o.motion is not None for o in objects], dtype=bool)
        env.obstacle_layouts = tuple(o.layout for o in objects)
        env.obstacle_kinds = tuple(o.kind for o in objects)
        motions = [o.motion if o.motion is not None else (o.position, np.zeros(3), 0., 0., 0.) for o in objects]
        env.dynamic_motion_centers = np.asarray([m[0] for m in motions], dtype=np.float32).reshape(count, 3)
        env.dynamic_motion_directions = np.asarray([m[1] for m in motions], dtype=np.float32).reshape(count, 3)
        env.dynamic_motion_amplitudes = np.asarray([m[2] for m in motions], dtype=np.float32)
        env.dynamic_motion_angular_frequencies = np.asarray([m[3] for m in motions], dtype=np.float32)
        env.dynamic_motion_phases = np.asarray([m[4] for m in motions], dtype=np.float32)
        env.dynamic_position_history = [[] for _ in objects]
        for i, obj in enumerate(objects):
            if obj.motion is None:
                continue
            center, direction, amplitude, omega, phase = obj.motion
            env.obstacle_velocities[i] = motion_velocity(obj.motion, 0.)
            env.dynamic_position_history[i] = [
                (float(t), motion_position(obj.motion, t).astype(np.float32))
                for t in -np.arange(env.dynamic_history_length - 1, -1, -1) / env.dynamic_history_sample_hz]
        env._sync_primary_obstacle()
        env._create_obstacle_bodies()
        env._safety_clearance_cache = None

    def rollout(self, objects, *, base=False, actions=None, stop_on_collision=True,
                stop_on_moving_collision=False):
        e = self.env
        observation = self.reset_reference(objects, base_validation=base or actions is not None)
        times, joints, tcp, chosen = [0.], [e.robot.joint_state_exact()[0]], [e.robot.end_effector_pose()[0]], []
        collision = success = False
        moving_collision = False
        moving_collision_time = None
        moving_bodies = [body for body, dynamic in zip(e._obstacle_body_ids, e.obstacle_dynamic_mask) if dynamic]
        moving_contacts = (sim.prepareCollisionFlags(e.robot_id, moving_bodies, e._collision_link_ids,
            e._self_link_rank, e.mounting_plane_id, e._mounting_plane_ignored_link_ids,
            physicsClientId=e.client_id) if moving_bodies else None)
        # Capture FK at 60 Hz; a negative exact-geom distance at any captured
        # pose establishes blocking. Dynamic conflict checks below read contacts
        # at all 240 Hz substeps rather than only these sampled frames.
        def capture(timestamp):
            nonlocal moving_collision, moving_collision_time
            if moving_bodies and not moving_collision:
                flags = sim.getCollisionFlags(e.robot_id, moving_bodies, e._collision_link_ids,
                    e._self_link_rank, e.mounting_plane_id, e._mounting_plane_ignored_link_ids,
                    physicsClientId=e.client_id, prepared=moving_contacts)
                moving_collision |= bool(flags & 1)
                if flags & 1 and moving_collision_time is None:
                    moving_collision_time = float(timestamp)
            if actions is None and (len(times) == 1 or timestamp - times[-1] >= 1. / 60. - 1.e-9):
                times.append(timestamp)
                joints.append(e.robot.joint_state_exact()[0])
                tcp.append(e.robot.end_effector_pose()[0])
        e._scene_reference_callback = capture
        try:
            for step in range(e.horizon):
                if actions is not None:
                    action = np.zeros(6, dtype=np.float32) if step >= len(actions) else actions[step]
                elif base:
                    action = self.agent.predict_base_actions(observation[None, :])[0]
                else:
                    from rl_risk_sac.tasks.reference_reaching import (
                        base_predicted_envelope_clearances, compose_bidirectional_action)
                    prepared = self.agent.prepare_observations(observation[None, :], e)
                    policy_action, _, _, policy = self.agent.act(prepared, deterministic=True)
                    residual = policy['residual_actions']
                    if self.agent.base_clearance_prediction_enabled:
                        current, predicted = base_predicted_envelope_clearances(prepared,
                            max_obstacles=self.agent.max_obstacles, feature_dim=self.agent.obstacle_feature_dim,
                            plane_clearance_enabled=e._plane_clearance_enabled
                            if self.agent.mounting_plane_in_safety_set else None)
                        # Reversible weighting avoids the archived permanent
                        # handoff while matching its full static avoidance behavior.
                        action = compose_bidirectional_action(policy_action-residual, residual,
                            current, predicted, np.array([np.linalg.norm(
                                e.goal_position-e.robot.end_effector_pose()[0])]))[0][0]
                    else:
                        action = policy_action[0]
                chosen.append(np.asarray(action).copy())
                base_observation, _, _, terminated, truncated, info = e.step_base_validation(action)
                collision |= bool(info['obstacle_collision'] or info['self_collision']
                                  or info['environment_collision'] or info['joint_limit'])
                success = bool(info['goal_error_norm'] <= .005
                               and np.linalg.norm(pose_error(e.goal_position, e.goal_quaternion,
                                   *e.robot.end_effector_pose())[1]) <= .05)
                if ((collision and stop_on_collision) or (moving_collision and stop_on_moving_collision)
                        or success or terminated or truncated):
                    break
                # Fixed-action validation needs no policy input or LSTM. Base
                # uses the observation already returned by the cheap step path.
                if actions is None:
                    observation = base_observation if base else e._observe()[0]
        finally:
            e._scene_reference_callback = None
        return ReferenceTrace(np.asarray(times), np.asarray(joints), np.asarray(tcp), chosen,
                              success and not collision, collision, moving_collision, moving_collision_time)

    def _distance(self, body):
        e = self.env
        values = sim.getMappedLinkDistances(e.robot_id, [body], e._clearance_link_id_to_slots,
            .20, planeEnabled=e._plane_clearance_enabled, physicsClientId=e.client_id)
        return float(np.min(values))

    def _place_probe(self, obj):
        self.install(self.env, [obj])
        return self.env._obstacle_body_ids[0]

    def _sample_shape(self, kind, rng, *, grounded=False):
        e = self.owner
        half = sample_half_extents(kind, rng.uniform(e.obstacle_half_extents_min, e.obstacle_half_extents_max))
        angles = np.array([0., 0., rng.uniform(-np.pi, np.pi)]) if grounded else rng.uniform(-np.pi, np.pi, 3)
        return half, np.asarray(sim.getQuaternionFromEuler(angles.tolist()))

    def _pair_clear(self, candidate, others, *, full_motion=False):
        query = self.owner.robot.envelope_model.distance_query
        # Static/mover pair spacing is certified conservatively by its complete
        # swept OBB, so obstacles cannot move through static objects between samples.
        if full_motion:
            from rl_risk_sac.envs.thesis_obstacles import _swept_obb_envelope
            center, direction, amplitude, _, _ = candidate.motion
            pos, half = _swept_obb_envelope(np.stack([center-direction*amplitude, center+direction*amplitude]),
                                           candidate.half, candidate.quaternion)
            return all(query.obstacle_distance(pos, half, candidate.quaternion, 'box',
                other.position, other.half, other.quaternion, other.kind) >= self.owner.obstacle_surface_clearance_min
                for other in others)
        return all(query.obstacle_distance(pos, candidate.half, candidate.quaternion, candidate.kind,
            other.position, other.half, other.quaternion, other.kind) >= self.owner.obstacle_surface_clearance_min
            for pos in [candidate.position] for other in others)

    def _endpoints_clear(self, candidate):
        e = self.env
        # These three robot poses do not change during one goal's sampling.
        # Reject against cached envelopes before creating any query body.
        for envelopes in self.endpoint_envelopes:
            if e._minimum_obstacle_clearance_for(envelopes, candidate.position,
                    candidate.half, candidate.quaternion, obstacle_kind=candidate.kind
                    ) <= self.owner.obstacle_endpoint_clearance_min:
                return False
        body = self._place_probe(candidate)
        for q in self.endpoint_joints:
            e._set_joint_state(q)
            if self._distance(body) <= self.owner.obstacle_endpoint_clearance_min:
                return False
        return True

    def _prepare_static_geometry(self, trace, geoms):
        """Cache the actual Base poses once; candidate queries never advance time."""
        e = self.env
        world = sim._world(e.client_id)
        self.endpoint_joints = (self.initial_q, self.owner.goal_joint_positions, trace.joints[-1])
        self.endpoint_envelopes, endpoint_centers = [], []
        for q in self.endpoint_joints:
            e._set_joint_state(q)
            self.endpoint_envelopes.append(e.robot.envelopes())
            endpoint_centers.append(world.data.geom_xpos[geoms].copy())
        self.path_geom_positions = []
        for q in trace.joints:
            e._set_joint_state(q)
            world.forward()
            self.path_geom_positions.append(world.data.geom_xpos[geoms].copy())
        self.path_geom_positions = np.asarray(self.path_geom_positions)
        self.path_geom_motion = np.minimum(
            np.linalg.norm(self.path_geom_positions - endpoint_centers[0], axis=-1),
            np.linalg.norm(self.path_geom_positions - endpoint_centers[1], axis=-1))
        self.path_geom_radii = world.model.geom_rbound[geoms].copy()

    def _motion_goals_clear(self, obj):
        e = self.env
        center, direction, amplitude, _, _ = obj.motion
        margin = self.owner.obstacle_endpoint_clearance_min + amplitude/24
        body = e._obstacle_body_ids[0]
        for q in (self.owner.goal_joint_positions, self.base_trace.joints[-1]):
            e._set_joint_state(q)
            envelopes = e.robot.envelopes()
            for fraction in np.linspace(-1., 1., 25):
                position = center + direction * amplitude * fraction
                sim.resetBasePositionAndOrientation(body, position, obj.quaternion, physicsClientId=e.client_id)
                if (self._distance(body) <= margin or e._minimum_obstacle_clearance_for(
                        envelopes, position, obj.half, obj.quaternion, obstacle_kind=obj.kind) <= margin):
                    return False
        return True

    def _sample_static(self, kind, label, trace, window, others, rng):
        from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
        e, owner = self.env, self.owner
        fractions = trace.fractions()
        indices = np.flatnonzero((fractions >= window[0]) & (fractions <= window[1]))
        path = label.endswith('_path')
        grounded = label.startswith('grounded_')
        rejected = Counter()
        if path:
            # Propose only moving geometry in this path window. Weight toward
            # its middle motion, away from both endpoint poses. Grounded
            # obstacles also need geometry within their possible height.
            centers = self.path_geom_positions[indices]
            motion = self.path_geom_motion[indices]
            eligible = motion >= .05
            if grounded:
                eligible &= (centers[..., 2] - self.path_geom_radii
                             <= owner.mounting_plane_height + 2 * np.max(owner.obstacle_half_extents_max))
            frames, slots = np.nonzero(eligible)
            if not len(frames):
                raise ObstacleSamplingError(f'no moving geometry for {label} {kind} in this path window')
            weights = motion[frames, slots] ** 2
            weights /= weights.sum()
        for _ in range(self.settings['max_object_attempts']):
            owner.obstacle_sampling_proposals += 1
            half, quat = self._sample_shape(kind, rng, grounded=grounded)
            height = vertical_support(kind, half, sim.getMatrixFromQuaternion(quat))
            if path:
                available = np.ones(len(frames), dtype=bool)
                if grounded:
                    available = (centers[frames, slots, 2] - self.path_geom_radii[slots]
                                 <= owner.mounting_plane_height + 2 * height)
                choices = np.flatnonzero(available)
                if not len(choices):
                    rejected['height'] += 1
                    continue
                probabilities = weights[choices]
                selected = int(rng.choice(choices, p=probabilities/probabilities.sum()))
                index = int(indices[frames[selected]])
                position = centers[frames[selected], slots[selected]].copy()
                radial = position.copy()
                radial[2] = 0.
                radial /= max(np.linalg.norm(radial), 1.e-8)
                position += radial * rng.uniform(.02, .12) + rng.uniform(-.035, .035, 3)
            else:
                position = rng.uniform([-.70, -.70, .18], [.78, .70, .78])
            if grounded:
                position[2] = owner.mounting_plane_height + height
            elif (position[2] - height < owner.mounting_plane_height + owner.physical_suspended_bottom_min
                  or position[2] + height > owner.physical_obstacle_top_max):
                rejected['height'] += 1
                continue
            obj = SceneObject(kind, half, quat, position, label)
            if not self._pair_clear(obj, others):
                rejected['spacing'] += 1
                continue
            if not self._endpoints_clear(obj):
                rejected['endpoints'] += 1
                continue
            body = e._obstacle_body_ids[0]
            if path:
                # An exact negative distance, rather than a near miss, is required.
                e._set_joint_state(trace.joints[index])
                if self._distance(body) >= 0.:
                    rejected['no_collision'] += 1
                    continue
            else:
                # Context objects must stay outside the original full-body route.
                clear = True
                for q in trace.joints[::4]:
                    e._set_joint_state(q)
                    if (self._distance(body) < self.settings['background_clearance_m']
                            or e._minimum_obstacle_clearance_for(e.robot.envelopes(), position,
                                half, quat, obstacle_kind=kind) < self.settings['background_clearance_m']):
                        clear = False
                        break
                if not clear:
                    continue
            return obj, (float(trace.times[index]) if path else None)
        raise ObstacleSamplingError(f'could not place object {len(others)+1}, {label} {kind} '
                                    f'against the actual Base trajectory: {dict(rejected)}')

    def _sample_dynamic(self, kind, statics, trace, rng, motion_type):
        """Generate a timed obstruction of trace; reject movers that miss the arm."""
        from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
        e, owner = self.env, self.owner
        lo, hi = self.settings['path_fraction_range']
        fractions = trace.fractions()
        candidates = np.flatnonzero((fractions >= lo) & (fractions <= hi) & (trace.times >= 1.2))
        if not len(candidates):
            raise ObstacleSamplingError('reference route is too short for a dynamic encounter')
        rejected = Counter()
        for _ in range(self.settings['max_motion_attempts']):
            owner.obstacle_sampling_proposals += 1
            index = int(rng.choice(candidates))
            if motion_type == 'detour_intrusion' and np.min(np.linalg.norm(
                    self.base_trace.tcp - trace.tcp[index], axis=1)) < .025:
                rejected['no_detour'] += 1
                continue
            e._set_joint_state(trace.joints[index])
            world = sim._world(e.client_id)
            world.forward()
            geoms = self.moving_geom_ids
            anchor = world.data.geom_xpos[int(rng.choice(geoms))].copy()
            radial = anchor.copy()
            radial[2] = 0.
            radial /= max(np.linalg.norm(radial), 1.e-8)
            anchor += radial * rng.uniform(.02, .10)
            a, b = max(0, index-4), min(len(trace.tcp)-1, index+4)
            tangent = trace.tcp[b] - trace.tcp[a]
            direction = np.cross(tangent, rng.normal(size=3))
            if motion_type == 'approaching':
                direction = -radial
            if np.linalg.norm(direction) < 1.e-6:
                direction = np.array([1., 0., 0.])
            if motion_type != 'approaching' and rng.random() < .5:
                direction *= -1
            amplitude = float(rng.uniform(*self.settings['motion_amplitude_range_m']))
            motion = crossing_motion(anchor, direction, trace.times[index], amplitude, owner.obstacle_speed)
            half, quat = self._sample_shape(kind, rng, grounded=True)
            if not owner.dynamic_obstacle_randomize_size:
                half = sample_half_extents(kind, owner.dynamic_obstacle_half_extents.copy())
            obj = SceneObject(kind, half, quat, motion_position(motion, 0.), 'dynamic_' + motion_type, motion)
            height = vertical_support(kind, half, sim.getMatrixFromQuaternion(quat))
            if motion[0][2] - abs(motion[1][2]) * amplitude - height < owner.mounting_plane_height + .01:
                rejected['plane'] += 1
                continue
            if not self._pair_clear(obj, statics, full_motion=True):
                rejected['static_spacing'] += 1
                continue
            if not self._endpoints_clear(obj):
                rejected['endpoints'] += 1
                continue
            # The goal remains safe throughout every oscillation, preventing
            # an obstacle from repeatedly invading a completed target pose.
            if not self._motion_goals_clear(obj):
                rejected['goal_motion'] += 1
                continue
            # Dynamic blocking acceptance: the unchanged reference commands
            # must cause real contact with this mover. A moving obstacle that
            # merely crosses the spatial route at a different time is rejected.
            all_objects = [obj, *statics]
            counterfactual = self.rollout(all_objects, actions=trace.actions, stop_on_collision=False,
                                          stop_on_moving_collision=True)
            if not counterfactual.moving_collision:
                rejected['no_timed_collision'] += 1
                continue
            if counterfactual.moving_collision_time < 1.2:
                rejected['too_early'] += 1
                continue
            return obj, float(counterfactual.moving_collision_time)
        raise ObstacleSamplingError(f'could not find a timed dynamic conflict: {dict(rejected)}')

    def build(self):
        from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
        owner, rng = self.owner, self.owner.rng
        statics = (owner._requested_static_obstacle_count if owner.contract.scene in {'static', 'hybrid'} else 0)
        if statics is None:
            statics = int(rng.choice(owner.static_obstacle_counts, p=owner.static_obstacle_count_probabilities))
        moving = owner.contract.scene in {'dynamic', 'hybrid'}
        labels = owner._requested_physical_layout_plan
        kinds = owner._requested_shape_plan
        if kinds is None:
            from rl_risk_sac.simulation.obstacle_primitives import OBSTACLE_KINDS
            kinds = tuple(rng.choice(OBSTACLE_KINDS, p=owner.static_obstacle_shape_probabilities,
                                     size=statics + int(moving)))
        self.initial_q = owner.robot.joint_state_exact()[0]
        base = self.rollout([], base=True)
        self.base_trace = base
        if not base.success:
            raise ObstacleSamplingError('Base could not reach this goal without obstacles')
        world = sim._world(self.env.client_id)
        geoms = [g for link in self.env._collision_link_ids for g in world.geom_ids(self.env.robot_id, link)]
        self.env._set_joint_state(self.initial_q)
        world.forward()
        initial_centers = world.data.geom_xpos[geoms].copy()
        self.env._set_joint_state(owner.goal_joint_positions)
        world.forward()
        displacements = np.linalg.norm(world.data.geom_xpos[geoms]-initial_centers, axis=1)
        self.moving_geom_ids = [g for g, d in zip(geoms, displacements) if d >= .15]
        if not self.moving_geom_ids and (moving or any(label.endswith('_path') for label in labels)):
            raise ObstacleSamplingError('reference motion is too short for a clear middle-path blocker')
        self._prepare_static_geometry(base, geoms)
        lo, hi = self.settings['path_fraction_range']
        path_count = sum(label.endswith('_path') for label in labels)
        window_width = min(.08, (hi-lo-self.settings['sequential_fraction_gap'])/2)
        windows = [(lo, lo+window_width), (hi-window_width, hi)] if path_count == 2 else [(lo, hi)]
        last_error = None
        by_index, encounter_by_index = {}, {}
        order = sorted(range(statics), key=lambda i: not labels[i].endswith('_path'))
        for _ in range(self.settings['max_layout_attempts']):
            objects = [by_index[i] for i in order if i in by_index]
            try:
                # Place mandatory blockers first. Background proposals then
                # respect both obstacle spacing and the complete Base route.
                for i in order:
                    if i in by_index:
                        continue
                    window = windows[len(encounter_by_index)] if labels[i].endswith('_path') else (lo, hi)
                    obj, encounter = self._sample_static(kinds[i + int(moving)], labels[i], base, window, objects, rng)
                    objects.append(obj)
                    by_index[i] = obj
                    if encounter is not None:
                        encounter_by_index[i] = encounter
                objects = [by_index[i] for i in range(statics)]
                # Background proposals were already checked against the Base
                # trajectory in _sample_static; do not simulate it again here.
                reference = base
                route_source = 'base'
                if moving and objects:
                    # Generation only: prepare the no-mover reference for this
                    # dynamic/hybrid episode. Static episodes skip this branch.
                    # Preserve difficult cases too. A failed static policy is
                    # recorded, not used to reject the scene. Nonterminal
                    # contact behavior matches the configured training pipeline.
                    reference = self.rollout(objects, stop_on_collision=False)
                    route_source = ('static_policy' if reference.success else
                                    'static_policy_with_contact' if reference.collision else
                                    'static_policy_incomplete')
                metadata = {'static_blocker_count': path_count,
                    'static_blocker_times_s': tuple(encounter_by_index[i] for i in order if i in encounter_by_index),
                    'scene_reference_success': reference.success if moving else None,
                    'dynamic_motion_type': 'none', 'dynamic_conflict_time_s': None,
                    'dynamic_counterfactual_collision': False,
                    'scene_generation_version': 4}
                metadata['dynamic_reference_route'] = route_source if moving else 'none'
                if moving:
                    # Dynamic blocking generation runs only when this new scene
                    # contains a mover, never for static scenes or policy steps.
                    spec = owner._generalization_request
                    motion_type = spec.get('dynamic_motion_type')
                    if motion_type is None:
                        options = dict(self.settings['motion_types'])
                        if path_count == 0:
                            options.pop('detour_intrusion', None)
                        names = tuple(options)
                        weights = np.array(list(options.values()), dtype=float)
                        motion_type = str(rng.choice(names, p=weights/weights.sum()))
                    if motion_type == 'detour_intrusion' and path_count == 0:
                        raise ValueError('detour_intrusion requires a static path blocker')
                    obj, conflict = self._sample_dynamic(kinds[0], objects, reference, rng, motion_type)
                    objects = [obj, *objects]
                    metadata.update(dynamic_motion_type=motion_type, dynamic_conflict_time_s=conflict,
                                    dynamic_counterfactual_collision=True)
                self.install(owner, objects)
                owner.obstacle_layout = 'reference_generalization'
                owner.generalization_scene_info = metadata
                return
            except ObstacleSamplingError as error:
                last_error = error
                if not by_index:
                    # Repeating an empty layout against the same unsuitable
                    # goal wastes the full candidate budget again. Resample
                    # the goal while retaining count/shape/support classes.
                    raise
                # Backtrack only the last placed object. Earlier placements
                # remain valid; there are no later objects to invalidate.
                previous = next(i for i in reversed(order) if i in by_index)
                by_index.pop(previous)
                encounter_by_index.pop(previous, None)
        raise ObstacleSamplingError(f'generalization layout rejected: {last_error}')
