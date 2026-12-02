"""Native training queries preserve the pre-optimization geometry contracts."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.robots.ur5_envelopes import EnvelopeState
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def compatibility_envelopes(model, robot_id, client_id):
    """Independent reference: the former COM/tuple/quaternion roundtrip."""
    poses = {}
    result = []
    for spec in model.specs:
        link = model.link_name_to_id[spec.link_name]
        if link not in poses:
            state = sim.getLinkState(robot_id, link, computeForwardKinematics=True,
                                     physicsClientId=client_id)
            poses[link] = (np.asarray(state[4], dtype=np.float64),
                           np.asarray(sim.getMatrixFromQuaternion(state[5])).reshape(3, 3))
        position, rotation = poses[link]
        result.append(EnvelopeState(position + rotation @ spec.start,
                                    position + rotation @ spec.end,
                                    spec.radius, spec.name, spec.link_name,
                                    spec.shape, spec.color))
    return result


def compatibility_collision_events(env):
    flags = dict(obstacle_collision=False, self_collision=False, environment_collision=False)
    for point in sim.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id):
        if point[8] > 0.:
            continue
        other, first, second = map(int, (point[2], point[3], point[4]))
        if other in env._obstacle_body_ids and first in env._collision_link_ids:
            flags['obstacle_collision'] = True
        elif other == env.robot_id:
            if (first in env._self_link_rank and second in env._self_link_rank
                    and abs(env._self_link_rank[first]-env._self_link_rank[second]) > 1):
                flags['self_collision'] = True
        elif (other == env.mounting_plane_id and first in env._collision_link_ids
              and first not in env._mounting_plane_ignored_link_ids):
            flags['environment_collision'] = True
    return flags


def compatibility_mesh_clearances(env, query_distance=.20, *, include_mounting_plane=False):
    result = np.full(8, query_distance, dtype=np.float32)
    bodies = [(body, False) for body in env._obstacle_body_ids]
    if include_mounting_plane and env.mounting_plane_id is not None:
        bodies.append((env.mounting_plane_id, True))
    for body, is_plane in bodies:
        for point in sim.getClosestPoints(env.robot_id, body, query_distance,
                                         physicsClientId=env.client_id):
            link = int(point[3])
            if is_plane and link in env._mounting_plane_ignored_link_ids:
                continue
            for slot in env._clearance_link_id_to_slots.get(link, ()):
                if not is_plane or env._plane_clearance_enabled[slot]:
                    result[slot] = min(result[slot], float(point[8]))
    return result


def config(count=1):
    cfg = load_config(ROOT/'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_count_probabilities'] = {count: 1.}
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    cfg['thesis']['static_obstacle_shape_probabilities'] = {
        'box': 1.0, 'cylinder': 0.0, 'sphere': 0.0, 'capsule': 0.0,
        'ellipsoid': 0.0, 'polyhedron_octahedron': 0.0,
        'polyhedron_prism': 0.0, 'polyhedron_beveled': 0.0,
    }
    cfg['thesis']['dynamic_prediction']['enabled'] = False
    return cfg


@pytest.fixture
def env():
    instance = ThesisHomotopyEnv(config())
    instance.configure_episode('none', terminate_on_success=False)
    instance.reset(seed=41001)
    try:
        yield instance
    finally:
        instance.close()


def test_batched_link_frames_match_compatibility_and_do_not_alias_live_state(env):
    rng = np.random.default_rng(613)
    for _ in range(20):
        env._set_joint_state(rng.uniform(-2., 2., 6))
        expected = compatibility_envelopes(env.robot.envelope_model, env.robot_id, env.client_id)
        actual = env.robot.envelopes()
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a.start, b.start, atol=1e-14, rtol=0.)
            np.testing.assert_allclose(a.end, b.end, atol=1e-14, rtol=0.)
    links = env.robot.envelope_model._frame_links
    positions, rotations = sim.getLinkFrameMatrices(env.robot_id, links, physicsClientId=env.client_id)
    saved = positions.copy(), rotations.copy()
    env._set_joint_state(np.zeros(6))
    sim.performCollisionDetection(physicsClientId=env.client_id)
    np.testing.assert_array_equal(positions, saved[0])
    np.testing.assert_array_equal(rotations, saved[1])
    state = sim.saveState(physicsClientId=env.client_id)
    try:
        expected = env.robot.envelopes()
        env._set_joint_state(np.ones(6))
        env.robot.envelopes()
        sim.restoreState(state, physicsClientId=env.client_id)
        for a, b in zip(env.robot.envelopes(), expected, strict=True):
            np.testing.assert_array_equal(a.start, b.start)
            np.testing.assert_array_equal(a.end, b.end)
    finally:
        sim.removeState(state, physicsClientId=env.client_id)


def test_runtime_geometry_owners_follow_slot_reuse(env):
    shape = sim.createCollisionShape(sim.GEOM_BOX, halfExtents=[.03]*3,
                                     physicsClientId=env.client_id)
    first = sim.createMultiBody(baseCollisionShapeIndex=shape, basePosition=[2., 2., 2.],
                                physicsClientId=env.client_id)
    world = sim._world(env.client_id)
    geom = world.geom_ids(first)[0]
    assert world.body_and_link(geom) == (first, -1)
    sim.removeBody(first, physicsClientId=env.client_id)
    with pytest.raises(RuntimeError, match='inactive'):
        world.body_and_link(geom)
    second = sim.createMultiBody(baseCollisionShapeIndex=shape, basePosition=[2., 2., 2.],
                                 physicsClientId=env.client_id)
    assert second != first
    assert world.geom_ids(second) == [geom]
    assert world.body_and_link(geom) == (second, -1)


def test_native_contacts_and_link_distances_match_full_queries_at_contacts(env):
    world = sim._world(env.client_id)
    world.forward()
    wrist = world.geom_ids(env.robot_id, env._link_name_to_id['wrist_3_link'])[0]
    shape = sim.createCollisionShape(sim.GEOM_BOX, halfExtents=[.04]*3,
                                     physicsClientId=env.client_id)
    body = sim.createMultiBody(baseCollisionShapeIndex=shape,
                               basePosition=world.data.geom_xpos[wrist],
                               physicsClientId=env.client_id)
    env._obstacle_body_ids = [body]
    rng = np.random.default_rng(782)
    q, _ = env.robot.joint_state_exact()
    for pose in [q, np.zeros(6), *rng.uniform(-2., 2., (12, 6))]:
        env._set_joint_state(pose)
        expected = [(point[2], point[3], point[4], point[8])
                    for point in sim.getContactPoints(env.robot_id, physicsClientId=env.client_id)
                    if point[8] <= 0.]
        assert sim.getContactLinkPairs(env.robot_id, physicsClientId=env.client_id) == expected
        assert env._collision_events() == compatibility_collision_events(env)
        for include_plane in [False, True]:
            np.testing.assert_array_equal(
                env._mesh_link_clearances(include_mounting_plane=include_plane),
                compatibility_mesh_clearances(env, include_mounting_plane=include_plane))


def test_contact_classification_cache_tracks_geometry_reuse_configuration_and_restore(env):
    world = sim._world(env.client_id)
    world.forward()
    wrist_link = env._link_name_to_id['wrist_3_link']
    wrist_geom = world.geom_ids(env.robot_id, wrist_link)[0]
    position = world.data.geom_xpos[wrist_geom].copy()
    shape = sim.createCollisionShape(sim.GEOM_BOX, halfExtents=[.04]*3,
                                    physicsClientId=env.client_id)
    first = sim.createMultiBody(baseCollisionShapeIndex=shape, basePosition=position,
                               physicsClientId=env.client_id)
    env._obstacle_body_ids = [first]
    assert env._collision_events() == compatibility_collision_events(env)
    assert env._collision_events()['obstacle_collision']
    table = world.contact_flags_cache[1]
    assert env._collision_events() == compatibility_collision_events(env)
    assert world.contact_flags_cache[1] is table
    state = sim.saveState(physicsClientId=env.client_id)
    try:
        sim.resetBasePositionAndOrientation(first, [2., 2., 2.], [0., 0., 0., 1.],
                                           physicsClientId=env.client_id)
        assert not env._collision_events()['obstacle_collision']
        sim.restoreState(state, physicsClientId=env.client_id)
        assert env._collision_events()['obstacle_collision']
    finally:
        sim.removeState(state, physicsClientId=env.client_id)
    sim.removeBody(first, physicsClientId=env.client_id)
    second = sim.createMultiBody(baseCollisionShapeIndex=shape, basePosition=position,
                                physicsClientId=env.client_id)
    assert not env._collision_events()['obstacle_collision']  # stale body ID
    env._obstacle_body_ids = [second]
    assert env._collision_events()['obstacle_collision']
    env._collision_link_ids = set()
    assert not env._collision_events()['obstacle_collision']
    assert env._collision_events() == compatibility_collision_events(env)
    env._resolve_collision_links()
    for _ in range(2):
        env.configure_episode('static', terminate_on_success=False)
        env.reset(seed=41001)
        assert env._collision_events() == compatibility_collision_events(env)


@pytest.mark.parametrize('scene,count', [('static', 1), ('static', 2), ('dynamic', 1), ('hybrid', 1)])
def test_full_training_transition_matches_compatibility_geometry(scene, count):
    instances = []
    try:
        instances = [ThesisHomotopyEnv(deepcopy(config(count))) for _ in range(2)]
        reference, native = instances
        reference.robot.envelope_model.states = MethodType(
            compatibility_envelopes, reference.robot.envelope_model)
        reference._collision_events = MethodType(compatibility_collision_events, reference)
        reference._mesh_link_clearances = MethodType(compatibility_mesh_clearances, reference)
        for instance in instances:
            instance.configure_episode(scene, terminate_on_success=False)
        observations = [instance.reset(seed=41001)[0] for instance in instances]
        np.testing.assert_allclose(*observations, atol=2e-7, rtol=0.)
        rng = np.random.default_rng(827)
        for _ in range(12):
            base = rng.uniform(-.052, .052, 6)
            predictions = [instance.base_clearance_changes(base) for instance in instances]
            np.testing.assert_allclose(*predictions, atol=2e-7, rtol=0.)
            action = base + rng.uniform(-.104, .104, 6)
            a, b = [instance.step(action, base_clearance_changes=prediction)
                    for instance, prediction in zip(instances, predictions, strict=True)]
            np.testing.assert_allclose(a[0], b[0], atol=2e-7, rtol=0.)
            np.testing.assert_allclose(a[1:3], b[1:3], atol=5e-5, rtol=0.)
            assert a[3:5] == b[3:5]
            for key in ('obstacle_collision', 'self_collision', 'environment_collision',
                        'joint_limit', 'executed_substeps', 'controller_updates',
                        'process_envelope_queries', 'swept_clearance_queries',
                        'process_envelope_below_margin_duration_s'):
                assert a[-1][key] == b[-1][key], key
            for key in ('process_envelope_minimum_m', 'endpoint_envelope_minimum_m'):
                assert a[-1][key] == pytest.approx(b[-1][key], abs=2e-8)
            for x, y in zip(reference.robot.joint_state_exact(), native.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(x, y)
            for x, y in zip(reference.motion_controller._state_snapshot(), native.motion_controller._state_snapshot(), strict=True):
                np.testing.assert_array_equal(x, y)
            assert reference.rng.bit_generator.state == native.rng.bit_generator.state
    finally:
        for instance in instances:
            instance.close()
