"""Goal-centred clutter and hollow structures, without online policy rollouts.

Templates specify relations, not a fixed world-space route. All installed
pieces are real collision/query/observation bodies. Endpoint checks certify
only initial and final configurations; they do not claim path feasibility.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter

import numpy as np

from rl_risk_sac.envs.scene_common import FrozenSceneReference, SceneObject
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.simulation.obstacle_primitives import (
    OBSTACLE_KINDS, draw_training_shape_plan, sample_half_extents,
)

LEGACY_CLUTTER_PATTERNS = ('side_entry', 'between_objects', 'staggered')
CLUTTER_FAMILIES = ('clutter',) + LEGACY_CLUTTER_PATTERNS
STRUCTURE_FAMILIES = ('frame', 'front_shelf', 'top_box', 'multi_shelf')
FAMILIES = ('clutter',) + STRUCTURE_FAMILIES
SUPPORTED_FAMILIES = FAMILIES + LEGACY_CLUTTER_PATTERNS
DEFAULT_CLUTTER_PATTERNS = dict(side_entry=.5, between_objects=.3, staggered=.2)
STRUCTURE_RANGE_KEYS = {'opening_width_range_m', 'opening_height_range_m',
                        'depth_range_m', 'target_depth_range_m'}


def clutter_pattern(spec):
    """Legacy names are internal placement patterns for the unified family."""
    return spec.get('clutter_pattern', spec['layout'])


def requires_approach_obstruction(spec, settings):
    required = settings['require_approach_obstruction_families']
    return spec['layout'] in required or clutter_pattern(spec) in required


def target_settings(config, family):
    """Resolve each family's dimensions without changing its sampled identity."""
    base = config['thesis']['target_scenes']
    overrides = (base.get('family_parameters') or {}).get(family)
    return {**base, **overrides} if overrides else base


def validate_target_scenes(config):
    t = config['thesis']
    s = t.get('target_scenes', {})
    if not isinstance(s, dict) or not isinstance(s.get('enabled', False), bool):
        raise ValueError('target_scenes must be a mapping with boolean enabled')
    if not s.get('enabled', False):
        return
    required = {'enabled', 'families', 'max_layout_attempts', 'radius_range_m',
                'half_extents_min_m', 'half_extents_max_m', 'sphere_radius_range_m', 'surface_gap_m',
                'goal_height_range_m', 'opening_width_range_m', 'opening_height_range_m',
                'depth_range_m', 'target_depth_range_m', 'panel_thickness_m',
                'yaw_jitter_rad', 'clutter_yaw_jitter_rad',
                'require_approach_obstruction_families', 'shelf_levels', 'other_shelf_height_m'}
    if set(s) - {'family_parameters', 'clutter_pattern_probabilities'} != required:
        raise ValueError(f'target_scenes fields must be {sorted(required)}')
    overrides = s.get('family_parameters')
    if overrides is not None and (not isinstance(overrides, dict)
            or set(overrides) - set(STRUCTURE_FAMILIES)):
        raise ValueError('target_scenes.family_parameters must map structure families to dimensions')
    for family, values in (overrides or {}).items():
        if not isinstance(values, dict) or set(values) - STRUCTURE_RANGE_KEYS:
            raise ValueError(f'unknown target scene dimensions for {family}')
        resolved = target_settings(config, family)
        for key in STRUCTURE_RANGE_KEYS:
            a = np.asarray(resolved[key], dtype=float)
            if a.shape != (2,) or not np.isfinite(a).all() or not 0 < a[0] <= a[1]:
                raise ValueError(f'invalid {family}.{key}')
        if resolved['target_depth_range_m'][1] >= resolved['depth_range_m'][0]:
            raise ValueError(f'{family} target depth must leave space before its back/bottom panel')
    weights = s['families']
    if (not isinstance(weights, dict) or not weights or set(weights) - set(SUPPORTED_FAMILIES)
            or any(isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in weights.values())
            or not np.isclose(sum(weights.values()), 1.)):
        raise ValueError('target_scenes.families must sum to one with supported names')
    patterns = s.get('clutter_pattern_probabilities', DEFAULT_CLUTTER_PATTERNS)
    if (not isinstance(patterns, dict) or not patterns
            or set(patterns) - set(LEGACY_CLUTTER_PATTERNS)
            or any(isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in patterns.values())
            or not np.isclose(sum(patterns.values()), 1.)):
        raise ValueError('target_scenes.clutter_pattern_probabilities must sum to one')
    for key in ('radius_range_m', 'sphere_radius_range_m', 'goal_height_range_m', 'opening_width_range_m',
                'opening_height_range_m', 'depth_range_m', 'target_depth_range_m'):
        a = np.asarray(s[key], dtype=float)
        if a.shape != (2,) or not np.isfinite(a).all() or not 0 < a[0] <= a[1]:
            raise ValueError(f'target_scenes.{key} must be a positive ordered pair')
    low, high = (np.asarray(s[key], dtype=float)
                 for key in ('half_extents_min_m', 'half_extents_max_m'))
    if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all()
            or np.any(low <= 0) or np.any(high < low)):
        raise ValueError('target_scenes half extents must be positive ordered 3-vectors')
    if (not isinstance(s['require_approach_obstruction_families'], list)
            or set(s['require_approach_obstruction_families']) - set(CLUTTER_FAMILIES)):
        raise ValueError('approach obstruction families must be a list of clutter families')
    for key in ('surface_gap_m', 'panel_thickness_m', 'yaw_jitter_rad',
                'clutter_yaw_jitter_rad', 'other_shelf_height_m'):
        if isinstance(s[key], bool) or not np.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f'target_scenes.{key} must be positive')
    for key in ('max_layout_attempts', 'shelf_levels'):
        if isinstance(s[key], bool) or int(s[key]) != s[key] or s[key] < 1:
            raise ValueError(f'target_scenes.{key} must be a positive integer')
    if s['shelf_levels'] < 2:
        raise ValueError('multi_shelf requires at least two levels')
    if s['target_depth_range_m'][1] >= s['depth_range_m'][0]:
        raise ValueError('target depth must leave space before the back/bottom panel')
    if t['simple_reaching_mode'] or not t['blocking_obstacle_mode']:
        raise ValueError('target_scenes require an avoidance task')
    capacity = int(t['observation']['obstacle_set']['max_obstacles']) - int(
        t['reference_ppo']['mounting_plane']['enabled'])
    sizes = {'frame': 4, 'front_shelf': 5, 'top_box': 5,
             'multi_shelf': 5 + s['shelf_levels'] - 1}
    for family, weight in weights.items():
        if weight <= 0:
            continue
        needed = (max(int(k) for k, v in t['static_obstacle_count_probabilities'].items() if v > 0)
                  if family in CLUTTER_FAMILIES else sizes[family])
        if family in CLUTTER_FAMILIES:
            if needed > 5:
                raise ValueError('target clutter supports one to five objects')
            if not t['reference_ppo']['mounting_plane']['enabled']:
                raise ValueError('target clutter requires the existing mounting plane')
        needed += int(t.get('target_dynamic', {}).get('enabled', False))
        if needed > capacity:
            raise ValueError(f'{family} needs {needed} obstacle slots plus the mounting plane; '
                             'increase capacity or reduce the layout, never truncate panels')


def prepare_target_request(env, spec=None):
    """Freeze family/count/shapes/layer before any goal or layout rejection."""
    if env.contract.scene != 'static' and not (env.contract.scene == 'hybrid'
                                              and getattr(env, 'target_dynamic_enabled', False)):
        raise ValueError('target_scenes currently support static episodes only')
    s, rng = env.config['thesis']['target_scenes'], env.rng
    if spec is None:
        families = tuple(s['families'])
        family = str(rng.choice(families, p=[s['families'][k] for k in families]))
        count = (int(rng.choice(env.static_obstacle_counts, p=env.static_obstacle_count_probabilities))
                 if family in CLUTTER_FAMILIES else 1)
        shapes, mode = (draw_training_shape_plan(count, env.static_obstacle_shape_probabilities,
                           rng, env.static_obstacle_box_episode_probability)
                        if family in CLUTTER_FAMILIES else ((), 'structure'))
        spec = dict(layout=family, static_obstacle_count=count, shape_plan=shapes,
                    shape_sampling_mode=mode,
                    compartment=int(rng.integers(s['shelf_levels'])) if family == 'multi_shelf' else 0)
        if family == 'clutter':
            patterns = s.get('clutter_pattern_probabilities', DEFAULT_CLUTTER_PATTERNS)
            names = tuple(patterns)
            spec['clutter_pattern'] = str(rng.choice(names, p=[patterns[k] for k in names]))
    spec = deepcopy(spec)
    fields = {'layout', 'static_obstacle_count', 'shape_plan', 'shape_sampling_mode', 'compartment'}
    if spec.get('layout') == 'clutter':
        fields.add('clutter_pattern')
        patterns = s.get('clutter_pattern_probabilities', DEFAULT_CLUTTER_PATTERNS)
        if patterns.get(spec.get('clutter_pattern'), 0) <= 0:
            raise ValueError('clutter pattern is outside the configured distribution')
    if set(spec) != fields:
        raise ValueError('invalid target scene request fields')
    family, count = spec['layout'], spec['static_obstacle_count']
    if family not in s['families'] or s['families'][family] <= 0:
        raise ValueError('target scene family is outside the configured distribution')
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise ValueError('invalid target scene object count')
    shapes = tuple(spec['shape_plan'])
    if family in CLUTTER_FAMILIES:
        allowed = {k for k, w in zip(OBSTACLE_KINDS, env.static_obstacle_shape_probabilities) if w > 0}
        if env.static_obstacle_box_episode_probability > 0:
            allowed.add('box')
        if (count > 5 or count not in env.static_obstacle_counts or len(shapes) != count
                or not set(shapes) <= allowed or spec['shape_sampling_mode'] not in {'mixed_shapes', 'box_rehearsal'}
                or (spec['shape_sampling_mode'] == 'box_rehearsal' and set(shapes) != {'box'})):
            raise ValueError('invalid target clutter count or shapes')
    elif count != 1 or shapes or spec['shape_sampling_mode'] != 'structure':
        raise ValueError('a structure is one logical object, with explicit box panels')
    layer = spec['compartment']
    if (isinstance(layer, bool) or int(layer) != layer or layer < 0
            or layer >= (s['shelf_levels'] if family == 'multi_shelf' else 1)):
        raise ValueError('invalid target compartment')
    return {**spec, 'shape_plan': shapes}


def local_axes(start, goal, yaw=0.):
    direction = np.asarray(goal, dtype=float) - start
    angle = np.arctan2(direction[1], direction[0]) + yaw
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def target_goal_height_valid(env, position):
    """Reject incompatible goal heights before IK, without policy filtering."""
    spec = env._target_scene_request
    if spec is None:
        return True
    family = spec['layout']
    s = target_settings(env.config, family)
    if family in CLUTTER_FAMILIES:
        if (requires_approach_obstruction(spec, s)
                and np.linalg.norm(np.asarray(position)[:2] - env.episode_start_ee_position[:2])
                <= s['radius_range_m'][0] + .12):
            return False
        height = position[2] - env.mounting_plane_height
        lower, upper = s['goal_height_range_m']
        if requires_approach_obstruction(spec, s):
            max_half_height = max(s['sphere_radius_range_m'][1] if kind == 'sphere'
                                  else sample_half_extents(kind, s['half_extents_max_m'])[2]
                                  for kind in spec['shape_plan'])
            upper = min(upper, 2*max_half_height - .02)
        return bool(lower <= height <= upper)
    elif family == 'top_box':
        minimum = s['opening_height_range_m'][0] - s['target_depth_range_m'][1] + 2*s['panel_thickness_m']
    else:
        minimum = (spec['compartment']*s['other_shelf_height_m']
                   + .5*s['opening_height_range_m'][0] + 2*s['panel_thickness_m'])
    return bool(position[2] > env.mounting_plane_height + minimum)


def crosses_opening(before, after, origin, inward, tangents, half_size):
    """Segment-plane entry through the finite aperture, not just its plane."""
    before, after = np.asarray(before) - origin, np.asarray(after) - origin
    a, b = np.dot(before, inward), np.dot(after, inward)
    if a >= 0 or b < 0:
        return False
    at = before + a / (a - b) * (after - before)
    return bool(np.all(np.abs(np.asarray(tangents) @ at) <= half_size))


class TargetSceneGenerator:
    def __init__(self, env):
        self.env = env
        self.s = target_settings(env.config, env._target_scene_request['layout'])
        self.rng = env.rng

    def _piece(self, position, half, axes, label, kind='box'):
        yaw = np.arctan2(axes[1, 0], axes[0, 0])
        return SceneObject(kind, np.asarray(half, dtype=float),
                           np.asarray(sim.getQuaternionFromEuler([0., 0., yaw])),
                           np.asarray(position, dtype=float), label)

    def _clear_endpoints(self, objects):
        e = self.env
        return all(e._minimum_obstacle_clearance_for(envelopes, o.position, o.half,
                        o.quaternion, obstacle_kind=o.kind) > e.obstacle_endpoint_clearance_min
                   for o in objects for envelopes in self.endpoints)

    def _approach_blocked(self, objects):
        # Cheap template filter/diagnostic: a 20mm TCP probe on a straight approach.
        # This is neither a Base rollout nor a whole-arm feasibility guarantee.
        e = self.env
        start, goal = np.asarray(e.episode_start_ee_position), np.asarray(e.goal_position)
        query = e.robot.envelope_model.distance_query
        for fraction in np.linspace(0., 1., 25):
            point = start + fraction*(goal-start)
            for o in objects:
                if query.obstacle_distance(point, np.full(3, .02), np.array([0., 0., 0., 1.]),
                        'sphere', o.position, o.half, o.quaternion, o.kind) < 0:
                    return True
        return False

    def _cluster(self, spec, axes):
        s, rng, e = self.s, self.rng, self.env
        goal = np.asarray(e.goal_position, dtype=float)
        plane = e.mounting_plane_height
        objects = []
        halves = [np.full(3, rng.uniform(*s['sphere_radius_range_m'])) if kind == 'sphere'
                  else sample_half_extents(kind, rng.uniform(s['half_extents_min_m'],
                                                             s['half_extents_max_m']))
                  for kind in spec['shape_plan']]
        # Assign the tall object to the approach-facing role. Shape order in
        # observations stays fixed; a low sphere must not monopolise the only
        # blocking slot while a tall cylinder is forced onto a distant flank.
        order = (np.argsort([-h[2] for h in halves], kind='stable')
                 if requires_approach_obstruction(spec, s)
                 else np.arange(len(halves)))
        roles = np.empty(len(halves), dtype=int)
        roles[order] = np.arange(len(halves))
        for i, (kind, half) in enumerate(zip(spec['shape_plan'], halves, strict=True)):
            radius = rng.uniform(*s['radius_range_m'])
            # Internal placement variations of one clutter family. They do
            # not define distinct tasks or distinct evaluation groups.
            angles = {'side_entry': [np.pi, np.pi/2, 0., -np.pi/2, np.pi/4],
                      'between_objects': [np.pi/2, -np.pi/2, np.pi, 0., 3*np.pi/4],
                      'staggered': [np.pi, np.pi/2, -np.pi/2, 0., 3*np.pi/4]}
            angle = angles[clutter_pattern(spec)][roles[i]] + rng.uniform(-.08, .08)
            xy = radius * np.array([np.cos(angle), np.sin(angle)])
            local = np.array([*xy, 0.])
            position = goal + axes @ local
            position[2] = plane + half[2]
            o = self._piece(position, half, axes, 'target_' + spec['layout'], kind)
            query = e.robot.envelope_model.distance_query
            if any(query.obstacle_distance(o.position, o.half, o.quaternion, o.kind,
                    p.position, p.half, p.quaternion, p.kind) < s['surface_gap_m'] for p in objects):
                return None
            objects.append(o)
        return objects, {}, None

    def _structure(self, spec, axes):
        s, rng, e = self.s, self.rng, self.env
        goal = np.asarray(e.goal_position, dtype=float)
        w = rng.uniform(*s['opening_width_range_m'])
        depth, reach = rng.uniform(*s['depth_range_m']), rng.uniform(*s['target_depth_range_m'])
        t, plane = s['panel_thickness_m'], e.mounting_plane_height
        h_max = (goal[2]+reach-plane-2*t if spec['layout'] == 'top_box'
                 else 2*(goal[2]-plane-2*t-spec['compartment']*s['other_shelf_height_m']))
        h_max = min(s['opening_height_range_m'][1], h_max)
        if h_max < s['opening_height_range_m'][0]:
            return None
        h = rng.uniform(s['opening_height_range_m'][0], h_max)
        objects = []
        def add(x, y, z, dx, dy, dz, label):
            center = goal + axes @ np.array([x, y, 0.])
            center[2] = z
            objects.append(self._piece(center, np.array([dx, dy, dz])/2, axes, label))
        family = spec['layout']
        if family == 'top_box':
            top = goal[2] + reach
            floor = top - h
            if floor <= plane + t:
                return None
            center_z = (plane + top)/2
            # Place the target toward the robot-facing edge rather than
            # centring a large floor over the shoulder/base workspace.
            offset = .24 * w
            add(offset, 0, floor-t/2, w, depth, t, 'box_bottom')
            for sign in (-1, 1):
                add(offset+sign*(w+t)/2, 0, center_z, t, depth+2*t, top-plane, 'box_wall')
                add(offset, sign*(depth+t)/2, center_z, w, t, top-plane, 'box_wall')
            origin, inward = goal + offset*axes[:, 0], np.array([0., 0., -1.])
            origin[2] = top
            tangents, half_size = axes[:, :2].T, np.array([w, depth])/2
        else:
            levels = s['shelf_levels'] if family == 'multi_shelf' else 1
            heights = np.full(levels, s['other_shelf_height_m'])
            heights[spec['compartment']] = h
            floor = goal[2] - np.sum(heights[:spec['compartment']]) - .5*h
            boundaries = floor + np.r_[0., np.cumsum(heights)]
            ceiling = boundaries[-1]
            if floor <= plane + t:
                return None
            front, back = -reach, depth-reach
            if family == 'frame':
                for sign in (-1, 1):
                    add(front, sign*(w+t)/2, (plane+ceiling)/2, t, t,
                        ceiling-plane, 'frame_post')
                for z in (floor-t/2, ceiling+t/2):
                    add(front, 0, z, t, w+2*t, t, 'frame_beam')
            else:
                for sign in (-1, 1):
                    add((front+back)/2, sign*(w+t)/2, (plane+ceiling)/2,
                        depth, t, ceiling-plane, 'shelf_side')
                add(back+t/2, 0, (plane+ceiling)/2, t, w+2*t, ceiling-plane, 'shelf_back')
                for index in range(levels+1):
                    z = floor-t/2 if index == 0 else ceiling+t/2 if index == levels else boundaries[index]
                    add((front+back)/2, 0, z, depth, w, t, 'shelf_panel')
            origin, inward = goal + front*axes[:, 0], axes[:, 0]
            tangents, half_size = np.array([axes[:, 1], axes[:, 2]]), np.array([w, h-t])/2
        opening = dict(origin=origin, inward=inward, tangents=tangents, half_size=half_size)
        info = dict(target_depth_m=float(reach), opening_width_m=float(2*half_size[0]),
                    opening_height_m=float(2*half_size[1]), opening_origin=origin.tolist(),
                    opening_inward_normal=inward.tolist())
        # Start outside the compartment, not necessarily on the approach side
        # of its plane. A robot below a top-opening box must first lift up.
        relative_start = e.episode_start_ee_position-origin
        signed_depth = np.dot(relative_start, inward)
        volume_depth = h if family == 'top_box' else depth
        if (family != 'frame' and 0 <= signed_depth <= volume_depth
                and np.all(np.abs(tangents @ relative_start) < half_size)):
            return None
        return objects, info, opening

    def build(self):
        from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
        e, spec = self.env, self.env._target_scene_request
        initial_q, initial_v = e.robot.joint_state_exact()
        rejections = Counter()
        try:
            self.endpoints = [e.robot.envelopes()]
            e._set_joint_state(e.goal_joint_positions)
            self.endpoints.append(e.robot.envelopes())
            e._set_joint_state(initial_q, initial_v)
            for _ in range(self.s['max_layout_attempts']):
                e.obstacle_sampling_proposals += 1
                yaw = self.s['clutter_yaw_jitter_rad' if spec['layout'] in CLUTTER_FAMILIES
                             else 'yaw_jitter_rad']
                axes = local_axes(e.episode_start_ee_position, e.goal_position,
                                  self.rng.uniform(-yaw, yaw))
                candidate = (self._cluster(spec, axes) if spec['layout'] in CLUTTER_FAMILIES
                             else self._structure(spec, axes))
                if candidate is None:
                    rejections['template_or_spacing'] += 1
                    continue
                objects, details, opening = candidate
                if not self._clear_endpoints(objects):
                    rejections['endpoint_envelopes'] += 1
                    continue
                approach_blocked = self._approach_blocked(objects)
                if (requires_approach_obstruction(spec, self.s)
                        and not approach_blocked):
                    rejections['nominal_approach_clear'] += 1
                    continue
                if len(objects) + int(e.mounting_plane_enabled) > e.max_obstacles:
                    raise ValueError('target scene exceeds observation capacity')
                FrozenSceneReference.install(e, objects)
                mesh_clear = True
                for q in (initial_q, e.goal_joint_positions):
                    e._set_joint_state(q)
                    distances = sim.getMappedLinkDistances(e.robot_id, e._obstacle_body_ids,
                        e._clearance_link_id_to_slots, .20,
                        planeEnabled=e._plane_clearance_enabled, physicsClientId=e.client_id)
                    if np.min(distances) <= e.obstacle_endpoint_clearance_min:
                        mesh_clear = False
                        break
                if not mesh_clear:
                    rejections['endpoint_collision_geometry'] += 1
                    continue
                e.obstacle_layout = spec['layout']
                e._target_scene_opening = opening
                # Used immediately by the dynamic attachment pass. These are
                # pure geometry values at the already checked endpoint poses.
                e._target_scene_endpoint_envelopes = self.endpoints
                e._target_scene_previous_tcp = e.episode_start_ee_position.copy()
                e.generalization_scene_info = dict(scene_generation_version=(7 if spec['layout']=='clutter' else 6),
                    target_scene_family=spec['layout'], scene_object_count=spec['static_obstacle_count'],
                    scene_primitive_count=len(objects), target_compartment_index=spec['compartment'],
                    target_scene_entry_crossed=False, target_scene_rejections=dict(rejections),
                    nominal_approach_blocked=approach_blocked,
                    **details)
                if spec['layout'] == 'clutter':
                    e.generalization_scene_info['clutter_pattern'] = spec['clutter_pattern']
                return
            raise ObstacleSamplingError(f'target layout {spec["layout"]} rejected: {dict(rejections)}')
        finally:
            e._set_joint_state(initial_q, initial_v)
            sim.performCollisionDetection(physicsClientId=e.client_id)


def update_target_entry(env):
    opening = env._target_scene_opening
    if opening is None:
        return
    current = env.robot.end_effector_position()
    crossed = crosses_opening(env._target_scene_previous_tcp, current, **opening)
    env.generalization_scene_info['target_scene_entry_crossed'] |= crossed
    env._target_scene_previous_tcp = current.copy()
