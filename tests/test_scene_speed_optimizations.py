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
from rl_risk_sac.envs.thesis_scene_replay import StaticSceneReplay
from rl_risk_sac.envs.thesis_static_obstacles import StaticObstacleMixin
from rl_risk_sac.robots.ur5_envelopes import (
    EnvelopeDistanceQuery, EnvelopeState, segment_quaternion,
)
from rl_risk_sac.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def config():
    cfg = load_config(ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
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


@pytest.mark.parametrize('bounded,seed,layout', [
    (True, 41001, 'grounded_path'), (True, 41869, 'suspended_path'),
    (False, 41001, 'grounded_path'),
])
def test_static_replay_matches_resampling_and_subsequent_physical_trajectory(bounded, seed, layout):
    cfg = config(); cfg['thesis']['joint_motion_controller']['enabled'] = bounded
    replay_env, reset_env = ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(deepcopy(cfg))
    replay = StaticSceneReplay(replay_env)
    contract = dict(scene='static', terminate_on_success=False, obstacle_sampling_spec={
        'layout': layout, 'static_obstacle_count': 1, 'physical_layout_plan': (),
    })
    try:
        replay_env.configure_episode(**contract); reset_env.configure_episode(**contract)
        initial = replay_env.reset(seed=seed)
        reset_env.reset(seed=seed)
        replay.capture(contract, seed, initial)
        assert replay._state_id is not None
        for env in (replay_env, reset_env):
            env.set_mesh_clearance_diagnostics(True)
            for _ in range(8):
                env.step_base_validation(np.array([.03, -.02, .02, .01, -.03, .02]))
            env.set_mesh_clearance_diagnostics(False)
        actual = replay.restore(contract, seed)
        reset_env.configure_episode(**contract)
        expected = reset_env.reset(seed=seed)
        assert replay._state_id is None
        np.testing.assert_array_equal(actual[0], expected[0])
        assert replay_env.step_count == reset_env.step_count == 0
        assert replay_env.obstacle_contact_seen == reset_env.obstacle_contact_seen is False
        assert replay_env.rng.bit_generator.state == reset_env.rng.bit_generator.state
        actions = np.random.default_rng(95).uniform(-.07, .07, (8, 6)).astype(np.float32)
        for action in actions:
            np.testing.assert_array_equal(replay_env.base_clearance_changes(action), reset_env.base_clearance_changes(action))
            left, right = replay_env.step(action), reset_env.step(action)
            np.testing.assert_array_equal(left[0], right[0])
            assert left[1:5] == right[1:5]
            for field in ('swept_d_min', 'obstacle_collision', 'environment_collision', 'self_collision'):
                assert left[-1][field] == right[-1][field]
            for a, b in zip(replay_env.robot.joint_state_exact(), reset_env.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(a, b)
        assert replay_env.rng.bit_generator.state == reset_env.rng.bit_generator.state
    finally:
        replay.clear(); replay_env.close(); reset_env.close()


def test_static_replay_is_one_shot_and_mismatched_seeds_fall_back():
    env = ThesisHomotopyEnv(config()); replay = StaticSceneReplay(env)
    contract = dict(scene='static', obstacle_sampling_spec={
        'layout': 'suspended_path', 'static_obstacle_count': 1, 'physical_layout_plan': (),
    })
    try:
        env.configure_episode(**contract); result = env.reset(seed=41001)
        replay.capture(contract, 41001, result)
        assert replay.restore(contract, 41002) is None
        assert replay._state_id is None
        replay.capture(contract, 41001, result)
        assert replay.restore(contract, 41001) is not None
        assert replay.restore(contract, 41001) is None
    finally:
        replay.clear(); env.close()


def test_worker_replay_protocol_restores_scene_and_rng_without_resampling():
    cfg = config()
    contract = dict(scene='static', terminate_on_success=False, obstacle_sampling_spec={
        'layout': 'grounded_path', 'static_obstacle_count': 1, 'physical_layout_plan': (),
    })
    with ParallelThesisEnvPool(cfg, [11001]) as pool:
        initial = pool.try_reset_many({0: contract}, seeds={0: 41001})[0]
        assert initial[0]
        rng = pool.rng_states()
        pool.set_mesh_clearance_diagnostics([0], True)
        for _ in range(4):
            pool.step_base_validation_many({0: np.full(6, .03)})
        pool.set_mesh_clearance_diagnostics([0], False)
        replay = pool.replay_reset_many({0: contract}, seeds={0: 41001})[0]
        np.testing.assert_array_equal(replay[0], initial[1])
        assert pool.rng_states() == rng
        assert pool.processes[0].is_alive()
        # The second replay is a cache miss, and must safely use normal reset.
        fresh = pool.replay_reset_many({0: contract}, seeds={0: 41001})[0]
        np.testing.assert_array_equal(replay[0], fresh[0])
        assert pool.rng_states() == rng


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
