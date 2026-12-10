"""Real MuJoCo tests for task-centred layouts, apertures and reset contracts."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rl_risk_sac.envs.scene_common import FrozenSceneReference
from rl_risk_sac.envs.target_scenes import (
    crosses_opening, prepare_target_request, FAMILIES,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def config(family='clutter'):
    c = load_config(ROOT / f'configs/mainline/evaluation/{family}.yaml')
    c['device'] = 'cpu'
    c['device_selection']['print_summary'] = False
    return c


def test_finite_aperture_entry_is_directional_and_requires_crossing():
    opening = dict(origin=np.zeros(3), inward=np.array([1., 0., 0.]),
                   tangents=np.array([[0., 1., 0.], [0., 0., 1.]]), half_size=np.array([.2, .3]))
    assert crosses_opening([-1., 0., 0.], [1., 0., 0.], **opening)
    assert not crosses_opening([1., 0., 0.], [-1., 0., 0.], **opening)
    assert not crosses_opening([-1., .3, 0.], [1., .3, 0.], **opening)
    assert not crosses_opening([-1., 0., .4], [1., 0., .4], **opening)
    assert not crosses_opening([.1, 0., 0.], [.2, 0., 0.], **opening)


@pytest.mark.parametrize('name,count', [('frame', 4), ('front_shelf', 5),
                                      ('top_box', 5), ('multi_shelf', 6)])
def test_structures_have_real_empty_interiors_and_complete_panel_sets(name, count):
    torch.set_num_threads(1)
    e = ThesisHomotopyEnv(config(name))
    try:
        e.configure_episode('static')
        with patch.object(FrozenSceneReference, '__init__',
                          side_effect=AssertionError('new layouts must not run reference policies')):
            obs, info = e.reset(seed=41001)
        assert np.isfinite(obs).all()
        assert e._target_dynamic_generator is None
        assert info['scene_object_count'] == 1
        assert info['scene_primitive_count'] == info['obstacle_count'] == count
        assert count + int(e.mounting_plane_enabled) <= e.max_obstacles
        np.testing.assert_array_equal(e.robot.joint_state_exact()[0], e.fixed_initial_joint_positions)
        query = e.robot.envelope_model.distance_query
        # A small physical probe at the target is outside every real panel.
        # A single enclosing solid OBB would fail this test.
        for position, half, quat in zip(e.obstacle_positions, e.obstacle_half_extents_all,
                                        e.obstacle_quaternions, strict=True):
            assert query.obstacle_distance(e.goal_position, np.full(3, .002),
                np.array([0., 0., 0., 1.]), 'sphere', position, half, quat, 'box') > 0.
            assert query.obstacle_distance(position, np.full(3, .002),
                np.array([0., 0., 0., 1.]), 'sphere', position, half, quat, 'box') < 0.
        observation, _, _, _, _, after = e.step(np.zeros(6, dtype=np.float32))
        assert np.isfinite(observation).all()
        assert after['target_scene_family'] == name
        assert isinstance(after['target_scene_entry_crossed'], bool)
    finally:
        e.close()


def test_clutter_keeps_requested_shapes_around_goal_and_on_mounting_plane():
    torch.set_num_threads(1)
    c = config()
    c['thesis']['target_scenes']['families'] = {'between_objects': 1.}
    c['thesis']['static_obstacle_count_probabilities'] = {5: 1.}
    e = ThesisHomotopyEnv(c)
    spec = dict(layout='between_objects', static_obstacle_count=5,
                shape_plan=('box', 'cylinder', 'sphere', 'capsule', 'box'),
                shape_sampling_mode='mixed_shapes', compartment=0)
    try:
        e.configure_episode('static', obstacle_sampling_spec=spec)
        _, info = e.reset(seed=41001)
        assert info['obstacle_sampling_spec'] == spec
        assert info['scene_object_count'] == 5
        assert info['obstacle_count'] == info['scene_primitive_count'] == 5
        assert 'target_support' not in e.obstacle_layouts
        assert e.obstacle_kinds[:5] == spec['shape_plan']
        radius = np.linalg.norm(e.obstacle_positions[:5, :2] - e.goal_position[:2], axis=1)
        assert np.all((radius >= .25-1.e-6) & (radius <= .38+1.e-6))
        np.testing.assert_allclose(e.obstacle_positions[:5, 2] - e.obstacle_half_extents_all[:5, 2],
                                   e.mounting_plane_height, atol=1.e-7)
        height = e.goal_position[2] - e.mounting_plane_height
        low, high = c['thesis']['target_scenes']['goal_height_range_m']
        assert low <= height <= high
        # With four or more objects, the goal is surrounded in the horizontal
        # plane while the gap between native primitives remains open.
        offsets = e.obstacle_positions[:, :2] - e.goal_position[:2]
        angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
        assert np.max(np.diff(np.r_[angles, angles[0] + 2*np.pi])) < np.pi
    finally:
        e.close()


@pytest.mark.parametrize('family', ['side_entry', 'staggered'])
def test_blocking_templates_intersect_nominal_approach_without_policy_rollouts(family):
    torch.set_num_threads(1)
    c = config()
    c['thesis']['target_scenes']['families'] = {family: 1.}
    c['thesis']['static_obstacle_count_probabilities'] = {5: 1.}
    e = ThesisHomotopyEnv(c)
    try:
        e.configure_episode('static')
        with patch.object(FrozenSceneReference, '__init__',
                          side_effect=AssertionError('no policy rollout during reset')):
            _, info = e.reset(seed=51001)
        assert info['nominal_approach_blocked']
        assert info['target_scene_family'] == family
        assert info['scene_object_count'] == 5
    finally:
        e.close()


@pytest.mark.parametrize('seed,family,shapes', [
    (41019, 'staggered', ('sphere', 'cylinder', 'sphere')),
    (41043, 'staggered', ('box', 'cylinder', 'capsule', 'cylinder')),
    (41033, 'side_entry', ('sphere',)),
])
def test_reported_clutter_sampling_failures_recover_without_changing_request(seed, family, shapes):
    torch.set_num_threads(1)
    c = config()
    # Frozen old seeds retain their old family selection and RNG sequence.
    c['thesis']['target_scenes']['families'] = dict(side_entry=.5, between_objects=.3, staggered=.2)
    e = ThesisHomotopyEnv(c)
    try:
        e.configure_episode('static')
        with patch.object(FrozenSceneReference, '__init__',
                          side_effect=AssertionError('no policy rollout during reset')):
            observation, info = e.reset(seed=seed)
        assert np.isfinite(observation).all()
        assert info['obstacle_sampling_spec'] == dict(
            layout=family, static_obstacle_count=len(shapes), shape_plan=shapes,
            shape_sampling_mode='mixed_shapes', compartment=0)
        assert e.obstacle_kinds == shapes
        assert info['nominal_approach_blocked']
        assert info['obstacle_count'] == len(shapes)
        np.testing.assert_allclose(e.obstacle_positions[:, 2] - e.obstacle_half_extents_all[:, 2],
                                   e.mounting_plane_height, atol=1.e-7)
        # Both endpoint configurations must still pass the original margin.
        for q in (e.fixed_initial_joint_positions, e.goal_joint_positions):
            e._set_joint_state(q)
            for position, half, quaternion, kind in zip(e.obstacle_positions,
                    e.obstacle_half_extents_all, e.obstacle_quaternions, e.obstacle_kinds, strict=True):
                assert e._minimum_obstacle_clearance_for(e.robot.envelopes(), position, half,
                    quaternion, obstacle_kind=kind) > e.obstacle_endpoint_clearance_min
    finally:
        e.close()


@pytest.mark.parametrize('pattern', ['side_entry', 'between_objects', 'staggered'])
def test_unified_clutter_reports_one_family_and_preserves_internal_pattern(pattern):
    torch.set_num_threads(1)
    c = config()
    spec = dict(layout='clutter', static_obstacle_count=5,
                shape_plan=('box', 'cylinder', 'sphere', 'capsule', 'box'),
                shape_sampling_mode='mixed_shapes', compartment=0, clutter_pattern=pattern)
    e = ThesisHomotopyEnv(c)
    try:
        e.configure_episode('static', obstacle_sampling_spec=spec)
        _, info = e.reset(seed=41001)
        assert info['target_scene_family'] == info['obstacle_layout'] == 'clutter'
        assert info['obstacle_sampling_spec'] == spec
        assert info['scene_generation_version'] == 7
        assert info['obstacle_count'] == 5
        if pattern != 'between_objects':
            assert info['nominal_approach_blocked']
        np.testing.assert_allclose(e.obstacle_positions[:, 2]-e.obstacle_half_extents_all[:, 2],
                                   e.mounting_plane_height, atol=1.e-7)
        _, _, _, _, _, stepped = e.step(np.zeros(6, dtype=np.float32))
        assert stepped['target_scene_family'] == 'clutter'
    finally:
        e.close()




@pytest.mark.parametrize('change', [
    {'target_scenes': {'shelf_levels': 5, 'families': {'multi_shelf': 1.}}},
])
def test_conflicting_filters_and_panel_capacity_are_rejected(change):
    c = config()
    for key, value in change.items():
        c['thesis'][key].update(value)
    with pytest.raises(ValueError):
        validate_config(c)


def test_new_requests_reject_dynamic_scenes_and_preserve_failure_contract():
    torch.set_num_threads(1)
    c = config()
    c['thesis']['target_dynamic']['enabled'] = False
    c['thesis']['dynamic_motion']['mode'] = 'smooth_linear_oscillation'
    c['thesis']['scene_sample_max_attempts'] = 2
    e = ThesisHomotopyEnv(c)
    try:
        with pytest.raises(ValueError, match='static'):
            e.configure_episode('hybrid')
        e.configure_episode('static')
        e.rng = np.random.default_rng(17)
        spec = prepare_target_request(e)
        e.configure_episode('static', obstacle_sampling_spec=spec)
        e.obstacle_sampling_proposals = 0
        e.obstacle_sampling_time_s = 0.
        with patch.object(e, '_create_obstacle', side_effect=ObstacleSamplingError('injected')):
            with pytest.raises(ObstacleSamplingError) as error:
                e.reset(seed=41001)
        assert error.value.retry_contract == {'obstacle_sampling_spec': spec}
    finally:
        e.close()
