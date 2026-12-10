from config_helpers import load_unit_config
"""Sampling and reset replay optimizations must preserve the original MDP."""

from copy import deepcopy
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
import pytest

from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import StaticObstacleMixin
from rl_risk_sac.robots.ur5_envelopes import (
    EnvelopeDistanceQuery, EnvelopeState, segment_quaternion,
)
from rl_risk_sac.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def config():
    cfg = load_unit_config()
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    cfg['thesis']['static_obstacle_shape_probabilities'] = {
        'box': 1.0, 'cylinder': 0.0, 'sphere': 0.0, 'capsule': 0.0,
        'ellipsoid': 0.0, 'polyhedron_octahedron': 0.0,
        'polyhedron_prism': 0.0, 'polyhedron_beveled': 0.0,
    }
    return cfg


def legacy_envelope_geometry(_query, envelope):
    key = (envelope.shape, envelope.radius)
    if envelope.shape != 'sphere':
        key += (round(envelope.length, 10),)
    return key, envelope.center.tolist(), segment_quaternion(envelope.start, envelope.end)


def legacy_path_is_blocked(env, states, position, half, quaternion, **query):
    return min(
        env._minimum_obstacle_clearance_for(state, position, half, quaternion, **query)
        for state in states
    ) <= env.physical_path_clearance_max


def test_geometry_cache_reuses_exact_poses_and_invalidates_endpoint_mutation():
    envelope = EnvelopeState(np.array([0., 0., -.1]), np.array([0., 0., .1]),
                             .05, 'test', 'test', 'cylinder', (1., 0., 0.))
    query = EnvelopeDistanceQuery()
    args = (np.array([.12, .01, .05]), np.full(3, .02), [0., 0., 0., 1.])
    try:
        with patch('rl_risk_sac.robots.ur5_envelopes.segment_quaternion', wraps=segment_quaternion) as orientation:
            first = query.closest_points([envelope], *args)
            for _ in range(5):
                result = query.closest_points([envelope], *args)
                for actual, expected in zip(result[0], first[0], strict=True):
                    np.testing.assert_array_equal(actual, expected)
            assert orientation.call_count == 1
            envelope.start[0] += .02
            query.closest_points([envelope], *args)
            assert orientation.call_count == 2
            envelope.shape = 'capsule'
            query.closest_points([envelope], *args)
            assert orientation.call_count == 3
        for i in range(1050):
            envelope.start[0] = i * .001
            query._envelope_geometry(envelope)
            assert len(query._geometry_cache) <= 1024
    finally:
        query.close()
    assert not query._geometry_cache


@pytest.mark.parametrize('distances', [
    [.03, .2, .1], [.04, -.01, .1], [.031, .04, .2], [.03 + 1.e-12, .03 - 1.e-12],
])
def test_path_short_circuit_preserves_threshold_boundary(distances):
    query = SimpleNamespace(
        physical_path_clearance_max=.03,
        _minimum_obstacle_clearance_for=lambda state, *_: distances[state],
    )
    states = list(range(len(distances)))
    with patch.object(query, '_minimum_obstacle_clearance_for', wraps=query._minimum_obstacle_clearance_for) as distance:
        actual = StaticObstacleMixin._nominal_path_is_blocked(query, states, None, None, None)
        assert actual == (min(distances) <= .03)
        first_hit = next((i + 1 for i, d in enumerate(distances) if d <= .03), len(distances))
        assert distance.call_count == first_hit


@pytest.mark.parametrize('seed,layout', [
    (41001, 'grounded_path'), (41869, 'suspended_path'),
    (41057, 'grounded_random'), (41013, 'suspended_random'),
    (41001, 'physical_mixed'),
])
def test_optimized_sampler_matches_full_scan_and_uncached_geometry(seed, layout):
    cfg = config()
    if layout == 'physical_mixed':
        cfg['thesis']['static_obstacle_layout_probabilities'] = {'physical_mixed': 1.}
    fast, original = ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(deepcopy(cfg))
    try:
        original._nominal_path_is_blocked = MethodType(legacy_path_is_blocked, original)
        query = original.robot.envelope_model.distance_query
        query._envelope_geometry = MethodType(legacy_envelope_geometry, query)
        contract = dict(scene='static', obstacle_sampling_spec={
            'layout': layout, 'static_obstacle_count': 1,
            'physical_layout_plan': ('grounded_path',) if layout == 'physical_mixed' else (),
        })
        fast.configure_episode(**contract); original.configure_episode(**contract)
        obs, info = fast.reset(seed=seed)
        expected, previous_info = original.reset(seed=seed)
        np.testing.assert_array_equal(obs, expected)
        for field in ('goal_position', 'goal_joint_positions', 'obstacle_positions',
                      'obstacle_quaternions', 'obstacle_half_extents_all'):
            np.testing.assert_array_equal(getattr(fast, field), getattr(original, field))
        assert fast.rng.bit_generator.state == original.rng.bit_generator.state
        assert info['obstacle_sampling_proposals'] == previous_info['obstacle_sampling_proposals']
    finally:
        fast.close(); original.close()








@pytest.mark.parametrize('validation', [False, True])
def test_one_joint_state_read_per_physics_tick_preserves_contact_checks(validation):
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('static'); env.reset(seed=41001)
        with (
            patch.object(env.robot, 'joint_state', wraps=env.robot.joint_state) as state,
            patch.object(env, '_collision_events', wraps=env._collision_events) as contacts,
        ):
            result = (env.step_base_validation(np.zeros(6)) if validation
                      else env.step(np.zeros(6)))
        assert result[-1]['controller_updates'] == 50
        assert result[-1]['executed_substeps'] == 96
        assert contacts.call_count == 96
        assert state.call_count <= 110  # Previously approximately 245 / 148.
    finally:
        env.close()
