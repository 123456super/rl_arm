"""Native shape geometry must agree across observations, prediction and physics."""
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import export_static_scene, import_static_scene
from rl_risk_sac.robots.ur5_envelopes import EnvelopeDistanceQuery, EnvelopeState
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.simulation.obstacle_primitives import (
    OBSTACLE_KINDS, ORIGINAL_KINDS, POLYHEDRON_KINDS, native_size, sample_half_extents, shape_probabilities, vertical_support,
    polyhedron_vertices, evaluation_shape_probabilities,
)
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml'


def five_obstacle_config():
    config = load_config(CONFIG)
    config['thesis']['static_obstacle_count_probabilities'] = {5: 1.}
    return config


@pytest.mark.parametrize('raw', [{'torus': 1}, {'sphere': -1}, {'sphere': float('nan')}, {'box': 0}, []])
def test_invalid_shape_distribution_is_rejected(raw):
    with pytest.raises(ValueError):
        shape_probabilities(raw)


@pytest.mark.parametrize('kind', OBSTACLE_KINDS)
def test_round_dimensions_and_exact_support(kind):
    half = sample_half_extents(kind, [.07, .11, .14])
    size = native_size(kind, half)
    identity = np.eye(3)
    horizontal = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    assert vertical_support(kind, half, identity) == pytest.approx(half[2])
    assert vertical_support(kind, half, horizontal) == pytest.approx(half[0])
    if kind == 'capsule':
        assert size[0] + size[1] == pytest.approx(half[2])


@pytest.mark.parametrize('kind', ORIGINAL_KINDS)
def test_corner_distances_use_native_shape_not_its_box(kind):
    q = EnvelopeDistanceQuery()
    e = EnvelopeState(np.array([.2, .2, 0.]), np.array([.2, .2, 0.]),
                      .04, 'probe', 'link', 'sphere', (1., 0., 0.))
    try:
        half = np.array([.1, .1, .16 if kind in {'cylinder', 'capsule'} else .1])
        args = ([0., 0., 0.], half, [0., 0., 0., 1.])
        expected = np.sqrt(.02) - .04 if kind == 'box' else np.sqrt(.08) - .14
        contacts = q.closest_points([e], *args, obstacle_kind=kind)
        assert contacts[0][3] == pytest.approx(expected, abs=1e-7)
        assert q.minimum_distance([e], *args, obstacle_kind=kind) == pytest.approx(expected, abs=1e-7)
        assert q.closest_distances([e], *args, obstacle_kind=kind)[0] == pytest.approx(expected, abs=1e-7)
        # A cached scratch geom must switch back from a round shape to a box.
        assert q.minimum_distance([e], *args) == pytest.approx(np.sqrt(.02) - .04, abs=1e-7)
        distance = q.obstacle_distance([.2, .2, 0.], [.04]*3, [0., 0., 0., 1.], 'sphere',
                                       *args, kind)
        assert distance == pytest.approx(expected, abs=1e-7)
    finally:
        q.close()


@pytest.mark.parametrize('separation', [.02, .3])
def test_signed_sphere_distances(separation):
    q = EnvelopeDistanceQuery()
    e = EnvelopeState(np.zeros(3), np.zeros(3), .04, 'probe', 'link', 'sphere', (1., 0., 0.))
    try:
        assert q.minimum_distance([e], [separation, 0., 0.], np.full(3, .1),
                                  [0., 0., 0., 1.], obstacle_kind='sphere') == pytest.approx(separation - .14)
    finally:
        q.close()


@pytest.mark.parametrize('kind', [*OBSTACLE_KINDS, 'mixed'])
def test_five_obstacle_scene_agrees_across_all_geometry_paths(kind):
    config = five_obstacle_config()
    config['thesis']['static_obstacle_shape_probabilities'] = (
        {name: .25 for name in OBSTACLE_KINDS} if kind == 'mixed' else {kind: 1.})
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode('static', terminate_on_success=False)
        obs, info = env.reset(seed=51001)
        assert obs.shape == (130,)
        assert info['obstacle_count'] == 5
        if kind != 'mixed':
            assert info['obstacle_shapes'] == (kind,)*5
        expected = np.stack([np.array([row[3] for row in env.robot.envelope_model.distance_query.closest_points(
            env.robot.envelopes(), *env._policy_obstacle_obb(i), obstacle_kind=env._obstacle_kind(i))], dtype=np.float32)
            for i in range(5)])
        queries = [env._policy_query_obstacle(i) for i in range(5)]
        actual, _ = p.nativeEnvelopeDistances(queries, physicsClientId=env.client_id)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-7)
        prepared = p.prepareEnvelopeObbs(queries)
        again, _ = p.nativeEnvelopeDistances(prepared, physicsClientId=env.client_id)
        np.testing.assert_array_equal(again, actual)
        world = p._world(env.client_id)
        for i, body in enumerate(env._obstacle_body_ids):
            geom = world.bodies[body]['geom']
            shape = p.obstacleShape(env._obstacle_kind(i), env.obstacle_half_extents_all[i])
            assert world.model.geom_type[geom] == p._types[shape.kind]
            np.testing.assert_array_equal(world.model.geom_size[geom], shape.size)
            if env.obstacle_layouts[i].startswith('grounded_'):
                support = vertical_support(env._obstacle_kind(i), env.obstacle_half_extents_all[i],
                                           p.getMatrixFromQuaternion(env.obstacle_quaternions[i]))
                assert env.obstacle_positions[i, 2] - support == pytest.approx(env.mounting_plane_height, abs=1e-7)
        # Prediction has to use the same shape while leaving the live world untouched.
        before = deepcopy(world.data)
        predicted_q = env.robot.joint_state_exact()[0] + .01
        predicted, _ = p.nativeEnvelopeDistances(queries, jointPositions=predicted_q,
                                                jointIndices=env.robot.joint_ids, physicsClientId=env.client_id)
        for name in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl', 'geom_xpos', 'site_xpos'):
            np.testing.assert_array_equal(getattr(world.data, name), getattr(before, name))
        saved = p.saveState(physicsClientId=env.client_id)
        try:
            env._set_joint_state(predicted_q)
            reference, _ = p.nativeEnvelopeDistances(queries, physicsClientId=env.client_id)
            np.testing.assert_allclose(predicted, reference, rtol=0., atol=1e-7)
        finally:
            p.restoreState(saved, physicsClientId=env.client_id)
            p.removeState(saved, physicsClientId=env.client_id)
        _, _, _, _, _, step_info = env.step(np.zeros(6))
        assert step_info['executed_substeps'] == 96
        assert step_info['process_envelope_queries'] == 97
    finally:
        env.close()


def test_mixed_scene_snapshot_preserves_shapes_and_observation():
    config = five_obstacle_config()
    config['thesis']['static_obstacle_shape_probabilities'] = dict.fromkeys(OBSTACLE_KINDS, .25)
    source, target = ThesisHomotopyEnv(config), ThesisHomotopyEnv(config)
    try:
        source.configure_episode('static', terminate_on_success=False)
        result = source.reset(seed=51001)
        packet = export_static_scene(source, result)
        restored, info = import_static_scene(target, packet)
        np.testing.assert_array_equal(restored, result[0])
        assert target.obstacle_kinds == source.obstacle_kinds == info['obstacle_shapes']
        np.testing.assert_array_equal(target._distance_only_safety_clearances(), source._distance_only_safety_clearances())
    finally:
        source.close()
        target.close()


@pytest.mark.parametrize('kind', ['ellipsoid', *POLYHEDRON_KINDS])
@pytest.mark.parametrize('offset', [[.27, .19, .13], [.02, -.01, .01]])
def test_heldout_queries_match_independently_compiled_geometry(kind, offset):
    half = sample_half_extents(kind, [.06, .10, .14])
    position = np.asarray([.04, -.03, .02])
    rotation = p.getQuaternionFromEuler([.4, -.7, .9])
    wxyz = np.asarray(rotation)[[3, 0, 1, 2]]
    xyz = lambda values: ' '.join(map(str, values))
    if kind == 'ellipsoid':
        asset = ''
        geom = f'type="ellipsoid" size="{xyz(half)}"'
    else:
        vertices = polyhedron_vertices(kind, half)
        asset = f'<asset><mesh name="test" vertex="{xyz(vertices.ravel())}"/></asset>'
        geom = 'type="mesh" mesh="test"'
    centre = position + np.asarray(offset)
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option><flag nativeccd="enable"/></option>' + asset + '<worldbody>'
        + f'<geom name="target" {geom} pos="{xyz(position)}" quat="{xyz(wxyz)}"/>'
        + f'<geom name="probe" type="sphere" size=".04" pos="{xyz(centre)}"/>'
        + '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    reference = mujoco.mj_geomDistance(model, data, 1, 0, 100., None)
    query = EnvelopeDistanceQuery()
    probe = EnvelopeState(centre, centre, .04, 'test', 'test', 'sphere', (1., 0., 0.))
    world = p.connect(p.DIRECT)
    try:
        actual = query.closest_points([probe], position, half, rotation, obstacle_kind=kind)[0][3]
        assert actual == pytest.approx(reference, abs=2e-7)
        assert query.minimum_distance([probe], position, half, rotation, obstacle_kind=kind) == pytest.approx(reference, abs=2e-7)
        target_shape = p.createObstacleShape(kind, half, physicsClientId=world)
        target = p.createMultiBody(baseCollisionShapeIndex=target_shape, basePosition=position,
                                   baseOrientation=rotation, physicsClientId=world)
        probe_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=.04, physicsClientId=world)
        physical_probe = p.createMultiBody(baseCollisionShapeIndex=probe_shape, basePosition=centre,
                                           physicsClientId=world)
        physical = p.getClosestPoints(physical_probe, target, 100., physicsClientId=world)[0][8]
        assert physical == pytest.approx(reference, abs=2e-7)
    finally:
        query.close()
        p.disconnect(world)


def test_heldout_groups_do_not_change_original_mixed_distribution():
    mixed = evaluation_shape_probabilities('mixed')
    assert all(mixed[kind] == .25 for kind in ORIGINAL_KINDS)
    assert all(mixed[kind] == 0. for kind in ['ellipsoid', *POLYHEDRON_KINDS])
    assert all(evaluation_shape_probabilities('polyhedron')[kind] == pytest.approx(1./3.)
               for kind in POLYHEDRON_KINDS)
