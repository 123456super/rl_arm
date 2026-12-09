"""Scene semantics, deterministic retries and real MuJoCo integration."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rl_risk_sac.envs.generalization_scenes import (
    GeneralizationSceneGenerator, SceneObject, crossing_motion, motion_position,
    prepare_generalization_request, sample_path_count,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def config(name='paper_s1_generalization_static'):
    cfg = load_config(ROOT / f'configs/experiments/{name}.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    return cfg


def request(count=1, labels=('suspended_path',), motion='none'):
    return {'layout': 'physical_mixed', 'static_obstacle_count': count,
            'physical_layout_plan': labels, 'shape_plan': ('box',) * (count + int(motion != 'none')),
            'shape_sampling_mode': 'mixed_shapes', 'dynamic_motion_type': motion}


def test_scene_profiles_keep_total_counts_and_one_mover():
    static = config()['thesis']
    mixed = config('paper_s2_generalization_one_dynamic')['thesis']
    assert mixed['scene_mixture']['s2'] == {'static': .4, 'dynamic': 0., 'hybrid': .6}
    assert mixed['dynamic_obstacle_count'] == mixed['dynamic_active_count'] == 1
    assert mixed['dynamic_prediction']['enabled']
    assert {k+1: v for k, v in mixed['hybrid_static_obstacle_count_probabilities'].items()} == static['static_obstacle_count_probabilities']
    assert static['generalization_scenes']['static_path_count_probabilities'] == {0: .2, 1: .6, 2: .2}
    assert config('paper_generalization_demo')['thesis']['generalization_scenes']['static_path_count_probabilities'] == {0: 0., 1: 1., 2: 0.}


def test_blocker_distribution_is_independent_of_obstacle_count():
    probabilities = {0: .2, 1: .6, 2: .2}
    for count in (2, 5):
        rng = np.random.default_rng(11001)
        draws = np.array([sample_path_count(count, probabilities, rng) for _ in range(10000)])
        np.testing.assert_allclose(np.bincount(draws)/len(draws), [.2, .6, .2], atol=.015)
    rng = np.random.default_rng(11001)
    assert sample_path_count(0, probabilities, rng) == 0
    assert max(sample_path_count(1, probabilities, rng) for _ in range(100)) == 1


def test_motion_intersects_at_the_prescribed_time_and_peak_speed():
    anchor = np.array([.3, .2, .4])
    motion = crossing_motion(anchor, [2., -1., 0.], 5.3, .2, .05)
    np.testing.assert_allclose(motion_position(motion, 5.3), anchor, atol=1.e-12)
    dt = 1.e-5
    velocity = (motion_position(motion, 5.3+dt)-motion_position(motion, 5.3-dt))/(2*dt)
    assert np.linalg.norm(velocity) == pytest.approx(.05)
    assert np.linalg.norm(motion_position(motion, 0.)-anchor) > .1


@pytest.mark.parametrize('change', [
    {'dynamic_obstacle_count': 2}, {'dynamic_active_count': 2},
    {'path_scene_base_validation': {'enabled': True}},
    {'dynamic_composition_pairing': True},
])
def test_profile_rejects_multiple_movers_and_conflicting_filters(change):
    cfg = config()
    cfg['thesis'].update(change)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_retry_keeps_shape_count_support_and_motion_class():
    cfg = config('paper_s2_generalization_one_dynamic')
    cfg['thesis']['scene_sample_max_attempts'] = 1
    env = ThesisHomotopyEnv(cfg)
    spec = request(2, ('suspended_path', 'grounded_random'), 'detour_intrusion')
    try:
        env.configure_episode('hybrid', obstacle_sampling_spec=spec)
        env.obstacle_sampling_proposals = 0
        env.obstacle_sampling_time_s = 0.
        with patch.object(env, '_create_obstacle', side_effect=ObstacleSamplingError('injected')):
            with pytest.raises(ObstacleSamplingError) as caught:
                env.reset(seed=41001)
        assert caught.value.retry_contract == {'obstacle_sampling_spec': spec}
        env.rng = np.random.default_rng(7)
        assert prepare_generalization_request(env, spec) == spec
    finally:
        env.close()


@pytest.mark.parametrize('count', [1, 2, 3, 4, 5])
def test_install_and_step_move_exactly_one_object(count):
    cfg = config()
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('none')
        env.reset(seed=41001)
        motion = crossing_motion([1.5, 0., .5], [0., 1., 0.], 2., .15, .05)
        objects = [SceneObject('box', np.full(3, .05), np.array([0., 0., 0., 1.]),
                    motion_position(motion, 0.), 'dynamic_crossing', motion)]
        objects += [SceneObject('box', np.full(3, .05), np.array([0., 0., 0., 1.]),
                    np.array([1.5, .4 + i*.2, .5]), 'suspended_random') for i in range(count-1)]
        GeneralizationSceneGenerator.install(env, objects)
        before = env.obstacle_positions.copy()
        env.step(np.zeros(6, dtype=np.float32))
        assert env._contract_info()['obstacle_count'] == count
        assert env._contract_info()['dynamic_obstacle_count'] == 1
        assert env._contract_info()['static_obstacle_count'] == count - 1
        assert not np.array_equal(before[0], env.obstacle_positions[0])
        np.testing.assert_array_equal(before[1:], env.obstacle_positions[1:])
        assert len(env.dynamic_position_history[0]) >= 2
    finally:
        env.close()


def test_real_blocker_does_not_require_residual_success_and_transfers_exactly():
    torch.set_num_threads(1)
    cfg = config()
    cfg['thesis']['static_obstacle_count_probabilities'] = {1: 1.}
    cfg['thesis']['scene_sample_max_attempts'] = 1
    source, target = ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(cfg)
    try:
        source.configure_episode('static', terminate_on_success=False, obstacle_sampling_spec=request())
        with patch('rl_risk_sac.algorithms.avoidance_ppo.AvoidancePPOAgent.act',
                   side_effect=AssertionError('static scenes must not be filtered by Residual success')):
            reset = source.reset(seed=41001)
        assert reset[1]['static_blocker_count'] == 1
        generator = source._generalization_generator
        assert generator is not None
        obstacle = SceneObject(source.obstacle_kinds[0], source.obstacle_half_extents_all[0],
            source.obstacle_quaternions[0], source.obstacle_positions[0], source.obstacle_layouts[0])
        assert generator.rollout([obstacle], base=True).collision
        assert not hasattr(generator, 'planned_witness')
        assert reset[1]['scene_generation_version'] == 4
        assert reset[1]['scene_reference_success'] is None
        packet = export_static_scene(source, reset)
        restored = import_static_scene(target, packet)
        np.testing.assert_array_equal(restored[0], reset[0])
        assert target._generalization_generator is None
        np.testing.assert_array_equal(source.robot.joint_state_exact()[0], target.robot.joint_state_exact()[0])
        assert np.isfinite(target.step(np.zeros(6, dtype=np.float32))[0]).all()
    finally:
        source.close()
        target.close()


def test_five_objects_can_form_two_separate_verified_blockers():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config())
    try:
        labels = ('suspended_path', 'suspended_path', 'suspended_random',
                  'suspended_random', 'suspended_random')
        env.configure_episode('static', obstacle_sampling_spec=request(5, labels))
        _, info = env.reset(seed=41001)
        assert info['static_blocker_count'] == 2
        assert info['obstacle_count'] == 5
        times = info['static_blocker_times_s']
        assert times[1] > times[0] + .4
        generator = env._generalization_generator
        for i in (0, 1):
            obj = SceneObject(env.obstacle_kinds[i], env.obstacle_half_extents_all[i],
                env.obstacle_quaternions[i], env.obstacle_positions[i], env.obstacle_layouts[i])
            assert generator.rollout([obj], base=True).collision
    finally:
        env.close()


def test_single_dynamic_scene_has_real_timed_contact_without_a_planner():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config('paper_s2_generalization_one_dynamic'))
    rollouts = []
    original = GeneralizationSceneGenerator.rollout

    def record(generator, objects, **kwargs):
        observe = generator.env._observe

        def lightweight_observation(*args, **options):
            if np.any(generator.env.obstacle_dynamic_mask):
                assert options.get('base_validation', False), 'fixed-action replay must not run LSTM observations'
            return observe(*args, **options)

        if kwargs.get('actions') is not None:
            with patch.object(generator.env, '_observe', side_effect=lightweight_observation):
                result = original(generator, objects, **kwargs)
        else:
            result = original(generator, objects, **kwargs)
        rollouts.append((kwargs, result))
        return result

    try:
        env.configure_episode('hybrid', obstacle_sampling_spec=request(0, (), 'crossing'))
        with patch.object(GeneralizationSceneGenerator, 'rollout', record):
            _, info = env.reset(seed=41001)
        assert info['dynamic_obstacle_count'] == info['obstacle_count'] == 1
        assert info['static_obstacle_count'] == 0
        assert info['dynamic_counterfactual_collision']
        assert info['dynamic_conflict_time_s'] >= 1.2
        assert info['scene_generation_version'] == 4
        assert 'dynamic_witness_type' not in info
        assert 'dynamic_stationary_collision' not in info
        kwargs, replay = rollouts[-1]
        assert kwargs['stop_on_moving_collision']
        assert replay.moving_collision_time == info['dynamic_conflict_time_s']
        assert len(replay.actions) * env.control_dt <= replay.moving_collision_time + env.control_dt
        assert len(replay.actions) < len(kwargs['actions'])
        observation, *_ = env.step(np.zeros(6, dtype=np.float32))
        assert np.isfinite(observation).all()
    finally:
        env.close()


def test_background_checks_do_not_repeat_base_or_start_dynamic_generation():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config())
    calls = []
    original = GeneralizationSceneGenerator.rollout

    def record(generator, objects, **kwargs):
        calls.append((objects, kwargs))
        return original(generator, objects, **kwargs)

    try:
        env.configure_episode('static', obstacle_sampling_spec=request(
            3, ('suspended_random',) * 3))
        with patch.object(GeneralizationSceneGenerator, 'rollout', record), patch.object(
                GeneralizationSceneGenerator, '_sample_dynamic',
                side_effect=AssertionError('static scenes must not start dynamic blocking generation')):
            _, info = env.reset(seed=41001)
        assert info['static_blocker_count'] == 0
        assert info['obstacle_count'] == 3
        assert len(calls) == 1
        assert calls[0] == ([], {'base': True})
    finally:
        env.close()


def test_first_blocker_failure_resamples_goal_without_repeating_empty_layout():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('none')
        env.reset(seed=41001)
        env.configure_episode('static', obstacle_sampling_spec=request(),
            forced_goal_position=env.goal_position.copy(),
            forced_goal_quaternion=env.goal_quaternion.copy(),
            forced_goal_joint_positions=env.goal_joint_positions.copy())
        with patch.object(GeneralizationSceneGenerator, '_sample_static',
                side_effect=ObstacleSamplingError('no first blocker fits')) as sample:
            with pytest.raises(ObstacleSamplingError) as caught:
                env.reset(seed=41001)
        assert sample.call_count == 1
        assert caught.value.retry_contract['obstacle_sampling_spec'] == request()
    finally:
        env.close()


def test_late_placement_failure_retains_earlier_objects():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config())
    original = GeneralizationSceneGenerator._sample_static
    calls, first = [], []
    injected = False

    def sample(generator, kind, label, trace, window, others, rng):
        nonlocal injected
        calls.append(len(others))
        if len(others) == 2 and not injected:
            first.append(others[0])
            injected = True
            raise ObstacleSamplingError('injected late placement failure')
        if injected:
            assert others[0] is first[0], 'the earlier valid object must survive local backtracking'
        return original(generator, kind, label, trace, window, others, rng)

    try:
        env.configure_episode('static', obstacle_sampling_spec=request(3, ('suspended_random',) * 3))
        with patch.object(GeneralizationSceneGenerator, '_sample_static', sample):
            _, info = env.reset(seed=41001)
        assert calls == [0, 1, 2, 1, 2]
        assert info['obstacle_count'] == 3
    finally:
        env.close()


def test_cached_endpoint_filter_matches_fresh_fk_for_all_three_poses():
    torch.set_num_threads(1)
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('static', obstacle_sampling_spec=request(3, ('suspended_random',) * 3))
        env.reset(seed=41001)
        generator = env._generalization_generator
        e = generator.env
        rng = np.random.default_rng(53)
        positions = [env.obstacle_positions[0], generator.path_geom_positions[0, 0]]
        positions.extend(rng.uniform([-.7, -.7, .1], [.7, .7, .7], size=(12, 3)))
        decisions = []
        for index, position in enumerate(positions):
            kind = ('box', 'sphere', 'cylinder', 'capsule')[index % 4]
            half, quaternion = generator._sample_shape(kind, rng)
            obj = SceneObject(kind, half, quaternion, np.asarray(position), 'suspended_random')
            cached = generator._endpoints_clear(obj)
            body = generator._place_probe(obj)
            fresh = True
            for q in generator.endpoint_joints:
                e._set_joint_state(q)
                if (e._minimum_obstacle_clearance_for(e.robot.envelopes(), obj.position,
                        half, quaternion, obstacle_kind=kind) <= env.obstacle_endpoint_clearance_min
                        or generator._distance(body) <= env.obstacle_endpoint_clearance_min):
                    fresh = False
                    break
            assert cached == fresh
            decisions.append(cached)
        assert any(decisions) and not all(decisions)
    finally:
        env.close()
