"""Query plans preserve distances, prediction state and scene lifecycle."""
import pickle
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from test_mujoco_speed_paths import config, compatibility_mesh_clearances
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.simulation import distance_pairs, mujoco_queries


@pytest.fixture
def env():
    value = ThesisHomotopyEnv(config(2))
    value.configure_episode('static', terminate_on_success=False)
    value.reset(seed=41001)
    try:
        yield value
    finally:
        value.close()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_native_pairs_and_scalar_fallback_match_each_kernel_call(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="capsule" size=".1 .2"/>
      <geom type="box" size=".1 .1 .1" pos=".05 0 0"/>
      <geom type="sphere" size=".1" pos="1 0 0"/>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    first, second = [0, 0, 1], [1, 2, 2]
    plan = distance_pairs.DistancePairs(first, second, model.ngeom, dtype=dtype)
    for cutoff in (.03, .2, 100.):
        expected = np.asarray([mujoco.mj_geomDistance(model, data, a, b, cutoff, None)
                               for a, b in zip(first, second)], dtype=dtype)
        np.testing.assert_array_equal(plan.evaluate(model, data, cutoff), expected)
        with patch.object(distance_pairs, '_native_library', return_value=None):
            np.testing.assert_array_equal(plan.evaluate(model, data, cutoff), expected)
    assert expected[0] < 0 < expected[1]
    with pytest.raises(ValueError, match='topology'):
        plan.evaluate(mujoco.MjModel.from_xml_string('<mujoco/>'), data, .2)
    assert not plan.first.flags.writeable and not plan.second.flags.writeable


def test_native_column_minima_preserve_pair_rounding_and_fallback():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="capsule" size=".1 .2"/>
      <geom type="box" size=".1 .1 .1" pos=".05 0 0"/>
      <geom type="sphere" size=".1" pos="1 0 0"/>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    plan = distance_pairs.DistancePairs([0, 1, 0, 2], [1, 0, 2, 1], model.ngeom,
                                       dtype=np.float32)
    for cutoff in (.03, .2, 100.):
        expected = plan.evaluate(model, data, cutoff).reshape(2, 2).min(axis=0)
        np.testing.assert_array_equal(plan.minimum_columns(model, data, cutoff, 2), expected)
        with patch.object(distance_pairs, '_native_library', return_value=None):
            np.testing.assert_array_equal(plan.minimum_columns(model, data, cutoff, 2), expected)
    empty = distance_pairs.DistancePairs([], [], model.ngeom, dtype=np.float32)
    np.testing.assert_array_equal(empty.minimum_columns(model, data, 100., 2), [np.inf, np.inf])
    with pytest.raises(ValueError, match='rectangular'):
        plan.minimum_columns(model, data, 100., 3)


@pytest.mark.parametrize('first,second', [([-1], [0]), ([0], [0]), ([0], [3]), ([[0]], [[1]]), ([0], [])])
def test_pair_plans_validate_ids_before_entering_native_code(first, second):
    with pytest.raises(ValueError):
        distance_pairs.DistancePairs(first, second, 3)


def test_prepared_obbs_are_owned_and_switch_safely_with_mutable_queries(env):
    obbs = [tuple(np.array(v, copy=True) for v in env._policy_obstacle_obb(i)) for i in range(2)]
    prepared = sim.prepareEnvelopeObbs(obbs)
    first = sim.nativeEnvelopeDistances(prepared, physicsClientId=env.client_id)
    reduced, plane = sim.nativeEnvelopeDistances(prepared, minimumOnly=True,
                                                physicsClientId=env.client_id)
    np.testing.assert_array_equal(reduced, first[0].min(axis=0))
    np.testing.assert_array_equal(plane, first[1])
    obbs[0][0][0] += .1
    assert prepared.boxes[0][0][0] != obbs[0][0][0]
    sim.nativeEnvelopeDistances(obbs, physicsClientId=env.client_id)
    for a, b in zip(first, sim.nativeEnvelopeDistances(prepared, physicsClientId=env.client_id)):
        np.testing.assert_array_equal(a, b)
    with patch.object(sim, 'getMatrixFromQuaternion', side_effect=AssertionError('prepared OBB reused')):
        sim.nativeEnvelopeDistances(prepared, physicsClientId=env.client_id)
    assert all(not v.flags.writeable for box in prepared.boxes for v in box)


def test_static_context_keeps_distances_fresh_and_cleans_up_on_failure(env):
    q, _ = env.robot.joint_state_exact()
    with pytest.raises(RuntimeError, match='probe'):
        with env._prepared_process_envelopes(True):
            assert env._process_envelope_obbs is not None
            expected = env._distance_only_safety_clearances()
            env._set_joint_state(q + .02)
            actual = env._distance_only_safety_clearances()
            assert np.any(expected != actual)
            with patch.object(env, '_policy_obstacle_obb', side_effect=AssertionError('no per-substep rebuild')):
                np.testing.assert_array_equal(env._distance_only_safety_clearances(), actual)
            raise RuntimeError('probe')
    assert env._process_envelope_obbs is None
    env.obstacle_positions[0, 0] += .2
    after_edit = env._distance_only_safety_clearances()
    assert np.any(after_edit != actual)
    env.configure_episode('dynamic', terminate_on_success=False)
    with env._prepared_process_envelopes(True):
        assert env._process_envelope_obbs is None


def test_mapped_mesh_plan_tracks_pose_plane_masks_slot_reuse_and_owned_outputs(env):
    world = sim._world(env.client_id)
    q, _ = env.robot.joint_state_exact()
    rng = np.random.default_rng(761)
    for pose in [q, *rng.uniform(-2., 2., (12, 6))]:
        env._set_joint_state(pose)
        for plane in (False, True):
            np.testing.assert_array_equal(
                env._mesh_link_clearances(include_mounting_plane=plane),
                compatibility_mesh_clearances(env, include_mounting_plane=plane))
    env._plane_clearance_enabled[:] = False
    np.testing.assert_array_equal(env._mesh_link_clearances(include_mounting_plane=True),
                                 compatibility_mesh_clearances(env, include_mounting_plane=True))
    value = env._mesh_link_clearances()
    value[:] = -100
    assert np.all(env._mesh_link_clearances() > -100)
    first = env._obstacle_body_ids[0]
    shape = world.bodies[first]['shape']
    slot = world.bodies[first]['slot']
    sim.removeBody(first, physicsClientId=env.client_id)
    second = sim.createMultiBody(baseCollisionShapeIndex=shape, basePosition=[.1, .1, .1],
                                 physicsClientId=env.client_id)
    assert world.bodies[second]['slot'] == slot
    env._obstacle_body_ids[0] = second
    np.testing.assert_array_equal(env._mesh_link_clearances(include_mounting_plane=True),
                                 compatibility_mesh_clearances(env, include_mounting_plane=True))


def test_scene_serialization_discards_query_plans_and_rebuilds_native_addresses(env):
    env._mesh_link_clearances(include_mounting_plane=True)
    world = sim._world(env.client_id)
    assert world.mapped_distance_plans
    before = env._distance_only_safety_clearances()
    restored = pickle.loads(pickle.dumps(world))
    assert not restored.mapped_distance_plans and not restored.envelope_pair_plans
    assert restored.envelope_query_prepared is None
    sim._worlds[env.client_id] = restored
    try:
        np.testing.assert_array_equal(env._distance_only_safety_clearances(), before)
        np.testing.assert_array_equal(env._mesh_link_clearances(include_mounting_plane=True),
                                     compatibility_mesh_clearances(env, include_mounting_plane=True))
    finally:
        sim._worlds[env.client_id] = world
    # Restoring a historical World dictionary also initializes all new caches.
    legacy = {k: v for k, v in vars(world).items() if k not in (
        'envelope_query_prepared', 'envelope_pair_plans', 'distance_plan_revision',
        'link_distance_plans', 'mapped_distance_plans')}
    restored.__setstate__(legacy)
    assert not restored.mapped_distance_plans


def test_scoped_mesh_and_contact_plans_prepare_once_keep_pose_fresh_and_cleanup(env):
    q, _ = env.robot.joint_state_exact()
    with patch.object(sim, 'prepareMappedLinkDistances', wraps=sim.prepareMappedLinkDistances) as mesh, \
            patch.object(sim, 'prepareCollisionFlags', wraps=sim.prepareCollisionFlags) as contacts, \
            patch.object(mujoco_queries, 'prepareCollisionFlags', contacts):
        with pytest.raises(RuntimeError, match='scope probe'):
            with env._prepared_process_envelopes(True):
                for pose in [q, q + .05, q - .02]:
                    env._set_joint_state(pose)
                    np.testing.assert_array_equal(
                        env._mesh_link_clearances(include_mounting_plane=True),
                        compatibility_mesh_clearances(env, include_mounting_plane=True))
                    actual = env._collision_events()
                    cached = env._process_contact_plan
                    env._process_contact_plan = None
                    try:
                        assert env._collision_events() == actual
                    finally:
                        env._process_contact_plan = cached
                assert mesh.call_count == 1
                # Each comparison deliberately made an additional unscoped call.
                assert contacts.call_count == 4
                raise RuntimeError('scope probe')
    assert env._process_mesh_plan is env._process_contact_plan is None
    env._plane_clearance_enabled[:] = False
    with env._prepared_process_envelopes(True):
        np.testing.assert_array_equal(env._mesh_link_clearances(include_mounting_plane=True),
                                     compatibility_mesh_clearances(env, include_mounting_plane=True))


def test_scoped_plans_fall_back_after_topology_change_and_for_callbacks(env):
    with env._prepared_process_envelopes(True):
        previous = env._process_mesh_plan
        body = env._obstacle_body_ids[0]
        world = sim._world(env.client_id)
        shape = world.bodies[body]['shape']
        sim.removeBody(body, physicsClientId=env.client_id)
        env._obstacle_body_ids[0] = sim.createMultiBody(
            baseCollisionShapeIndex=shape, basePosition=[.2, .1, .1], physicsClientId=env.client_id)
        assert previous.revision != world.geom_revision
        np.testing.assert_array_equal(env._mesh_link_clearances(include_mounting_plane=True),
                                     compatibility_mesh_clearances(env, include_mounting_plane=True))
        env._collision_events()
    env._visualization_input_callback = lambda: None
    with env._prepared_process_envelopes(True):
        assert env._process_mesh_plan is env._process_contact_plan is None
