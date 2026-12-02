"""MuJoCo-native query frames must not change physics or policy quantities."""
from copy import deepcopy
from types import MethodType
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from test_distance_only_geometry import legacy_clearances
from test_mujoco_speed_paths import config, compatibility_collision_events
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.simulation import mujoco_backend as sim


@pytest.fixture
def env():
    instance = ThesisHomotopyEnv(config(2))
    instance.configure_episode('static', terminate_on_success=False)
    instance.reset(seed=41001)
    try:
        yield instance
    finally:
        instance.close()


def test_native_state_arrays_and_velocity_match_full_interface_and_are_owned(env):
    rng = np.random.default_rng(544)
    for _ in range(20):
        for joint, q, qdot in zip(env.robot.joint_ids, rng.uniform(-2., 2., 6),
                                 rng.uniform(-.5, .5, 6), strict=True):
            sim.resetJointState(env.robot_id, joint, q, targetVelocity=qdot,
                                physicsClientId=env.client_id)
        old = sim.getJointStates(env.robot_id, env.robot.joint_ids, physicsClientId=env.client_id)
        for dtype in (np.float32, np.float64):
            q, qdot = sim.getJointStateArrays(env.robot_id, env.robot.joint_ids,
                                             dtype=dtype, physicsClientId=env.client_id)
            np.testing.assert_array_equal(q, np.asarray([row[0] for row in old], dtype=dtype))
            np.testing.assert_array_equal(qdot, np.asarray([row[1] for row in old], dtype=dtype))
            q[:] = qdot[:] = 100.
        old_velocity = env.robot.end_effector_kinematics()[2:]
        for a, b in zip(old_velocity, env.robot.end_effector_velocity(), strict=True):
            np.testing.assert_array_equal(a, b)


def test_native_site_distances_match_rotated_signed_convex_queries_and_plane(env):
    rng = np.random.default_rng(512)
    for _ in range(100):
        env._set_joint_state(rng.uniform(-2., 2., 6))
        envelopes = env.robot.envelopes()
        obbs = [(rng.uniform(-.2, .4, 3), rng.uniform(.03, .2, 3),
                 sim.getQuaternionFromEuler(rng.uniform(-3., 3., 3))) for _ in range(5)]
        actual, lowest = sim.nativeEnvelopeDistances(obbs, physicsClientId=env.client_id)
        expected = env.robot.envelope_model.distance_query.closest_distances_many(envelopes, obbs)
        np.testing.assert_allclose(actual, expected, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(lowest, [item.lowest_z() for item in envelopes], atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(env._distance_only_safety_clearances(), legacy_clearances(env),
                                   atol=1.e-7, rtol=0.)


def test_prediction_uses_persistent_data_without_live_state_or_solver_mutation(env):
    action = np.full(6, .02)
    expected = env.base_clearance_changes(action)
    world = sim._world(env.client_id)
    prediction = world.envelope_prediction_data
    before = deepcopy(world.data)
    filter_before = env.motion_controller._state_snapshot()
    random_before = deepcopy(env.rng.bit_generator.state)
    with (
        patch.object(sim, 'saveState', side_effect=AssertionError('no live snapshot required')),
        patch.object(sim, 'resetJointState', side_effect=AssertionError('must not move live joints')),
    ):
        for _ in range(4):
            np.testing.assert_array_equal(env.base_clearance_changes(action), expected)
            assert world.envelope_prediction_data is prediction
    for name in ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'ctrl', 'mocap_pos', 'mocap_quat',
                 'geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat', 'efc_force',
                 'actuator_force', 'qfrc_constraint'):
        np.testing.assert_array_equal(getattr(world.data, name), getattr(before, name), err_msg=name)
    assert world.data.time == before.time
    for a, b in zip(filter_before, env.motion_controller._state_snapshot(), strict=True):
        np.testing.assert_array_equal(a, b)
    assert env.rng.bit_generator.state == random_before


@pytest.mark.parametrize('mode', [sim.POSITION_CONTROL, sim.VELOCITY_CONTROL])
def test_batched_motor_writes_match_original_scalar_contract_after_restore(env, mode):
    world = sim._world(env.client_id)
    saved = sim.saveState(physicsClientId=env.client_id)
    try:
        for links in (env.robot.joint_ids, env.robot.joint_ids[::-2]):
            targets = np.linspace(-.1, .2, len(links))
            forces = np.linspace(20., 80., len(links))
            sim.setJointMotorControlArray(
                env.robot_id, links, mode, targetPositions=targets, targetVelocities=targets,
                forces=forces, physicsClientId=env.client_id)
            for i, link in enumerate(links):
                native = world.joint_native[link]
                actuator = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                            'servo_' + world.model.joint(native).name)
                gain = float(world.parameters['velocity_gain' if mode == sim.VELOCITY_CONTROL else 'position_gain'])
                expected_gain = np.zeros_like(world.model.actuator_gainprm[actuator])
                expected_bias = np.zeros_like(world.model.actuator_biasprm[actuator])
                expected_gain[0] = gain
                if mode == sim.VELOCITY_CONTROL:
                    expected_bias[2] = -gain
                else:
                    expected_bias[1:3] = [-gain, -2. * np.sqrt(gain)]
                np.testing.assert_array_equal(world.model.actuator_gainprm[actuator], expected_gain)
                np.testing.assert_array_equal(world.model.actuator_biasprm[actuator], expected_bias)
                np.testing.assert_array_equal(world.model.actuator_forcerange[actuator], [-forces[i], forces[i]])
                assert world.data.ctrl[actuator] == targets[i]
            sim.restoreState(saved, physicsClientId=env.client_id)
    finally:
        sim.removeState(saved, physicsClientId=env.client_id)


def test_servo_cache_tracks_overlapping_groups_forces_gain_and_state_restore(env):
    world = sim._world(env.client_id)
    joints = env.robot.joint_ids
    ids = [world.actuator_ids[joint] for joint in joints]
    forces = np.arange(6, dtype=float) + 40.

    def command(mode, selected=joints, force=forces):
        target = np.linspace(-.1, .2, len(selected))
        sim.setJointMotorControlArray(
            env.robot_id, selected, mode, targetPositions=target,
            targetVelocities=target, forces=force, physicsClientId=env.client_id)

    command(sim.VELOCITY_CONTROL)
    saved = sim.saveState(physicsClientId=env.client_id)
    try:
        command(sim.POSITION_CONTROL)
        expected_gain = world.model.actuator_gainprm.copy()
        expected_bias = world.model.actuator_biasprm.copy()
        # Restore/reset write servo parameters independently of the last
        # command. Issuing that same command must configure them again.
        sim.restoreState(saved, physicsClientId=env.client_id)
        command(sim.POSITION_CONTROL)
        np.testing.assert_array_equal(world.model.actuator_gainprm, expected_gain)
        np.testing.assert_array_equal(world.model.actuator_biasprm, expected_bias)
        sim.resetDynamics(physicsClientId=env.client_id)
        command(sim.POSITION_CONTROL)
        np.testing.assert_array_equal(world.model.actuator_biasprm, expected_bias)

        command(sim.VELOCITY_CONTROL, joints[::-2], forces[::-2])
        command(sim.POSITION_CONTROL)
        np.testing.assert_array_equal(world.model.actuator_biasprm, expected_bias)
        forces[:] += 3.
        command(sim.POSITION_CONTROL)
        np.testing.assert_array_equal(world.model.actuator_forcerange[ids],
                                      np.column_stack((-forces, forces)))
        command(sim.POSITION_CONTROL, force=None)
        np.testing.assert_array_equal(world.model.actuator_forcerange[ids],
                                      np.column_stack((-forces, forces)))
        world.parameters['position_gain'] *= 1.5
        command(sim.POSITION_CONTROL, force=None)
        np.testing.assert_array_equal(world.model.actuator_gainprm[ids, 0],
                                      np.full(6, world.parameters['position_gain']))
        # The unchanged configuration still accepts a fresh control target.
        sim.setJointMotorControlArray(env.robot_id, joints, sim.POSITION_CONTROL,
                                       targetPositions=np.full(6, .37),
                                       physicsClientId=env.client_id)
        np.testing.assert_array_equal(world.data.ctrl[ids], np.full(6, .37))
    finally:
        sim.removeState(saved, physicsClientId=env.client_id)


def test_query_cache_tracks_in_place_obb_edits_slot_reuse_and_growth(env):
    rng = np.random.default_rng(953)
    boxes = [(rng.uniform(-.2, .5, 3), rng.uniform(.03, .1, 3),
              np.asarray(sim.getQuaternionFromEuler(rng.uniform(-1., 1., 3))))
             for _ in range(17)]

    def check(selected):
        expected = env.robot.envelope_model.distance_query.closest_distances_many(
            env.robot.envelopes(), selected)
        actual, _ = sim.nativeEnvelopeDistances(selected, physicsClientId=env.client_id)
        np.testing.assert_allclose(actual, expected, atol=1.e-7, rtol=0.)

    check(boxes[:2])
    with patch.object(sim, 'getMatrixFromQuaternion',
                      side_effect=AssertionError('static OBB rotation should be reused')):
        sim.nativeEnvelopeDistances(boxes[:2], physicsClientId=env.client_id)
    boxes[0][0][:] += .12
    check(boxes[:2])
    boxes[0][1][:] *= 1.2
    check(boxes[:2])
    boxes[0][2][:] = sim.getQuaternionFromEuler([.4, -.3, .2])
    check(boxes[:2])
    check(boxes[1:2])
    check(boxes)
    check(boxes[:2])
    env.reset(seed=41869)
    check(boxes[:2])


@pytest.mark.parametrize('fault', ['time_reset', 'time_nan', 'qpos', 'qvel', 'qacc'])
def test_fast_step_checks_still_reject_invalid_integration(env, fault):
    world = sim._world(env.client_id)
    original = mujoco.mj_step

    def invalid_step(model, data):
        if fault == 'time_reset':
            return
        original(model, data)
        if fault == 'time_nan':
            data.time = np.nan
        else:
            getattr(data, fault)[0] = np.nan

    with patch.object(mujoco, 'mj_step', side_effect=invalid_step):
        with pytest.raises(FloatingPointError):
            sim.stepSimulation(physicsClientId=env.client_id)


@pytest.mark.parametrize('scene,count', [('none', 1), ('static', 1), ('static', 2),
                                         ('dynamic', 1), ('hybrid', 1)])
def test_sites_leave_physical_model_and_complete_transition_unchanged(scene, count):
    instances = []
    original_load = sim.loadURDF

    def without_sites(*args, **kwargs):
        kwargs.pop('queryEnvelopes', None)
        return original_load(*args, **kwargs)

    try:
        with patch.object(sim, 'loadURDF', side_effect=without_sites):
            old = ThesisHomotopyEnv(config(count))
        instances.append(old)
        old._distance_only_safety_clearances = MethodType(legacy_clearances, old)
        new = ThesisHomotopyEnv(config(count))
        instances.append(new)
        for instance in instances:
            instance.configure_episode(scene, terminate_on_success=False)
        observations = [instance.reset(seed=41001)[0] for instance in instances]
        np.testing.assert_array_equal(*observations)
        models = [sim._world(instance.client_id).model for instance in instances]
        assert models[1].nsite == models[0].nsite + 8
        assert models[1].ngeom == models[0].ngeom
        for name in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat',
                     'jnt_range', 'geom_contype', 'geom_conaffinity',
                     'actuator_gainprm', 'actuator_biasprm'):
            np.testing.assert_array_equal(getattr(models[0], name), getattr(models[1], name), err_msg=name)
        rng = np.random.default_rng(621)
        for _ in range(12):
            base, residual = rng.uniform(-.052, .052, (2, 6))
            predictions = [instance.base_clearance_changes(base) for instance in instances]
            np.testing.assert_allclose(*predictions, atol=5.e-7, rtol=0.)
            a, b = [instance.step(base + residual, base_clearance_changes=prediction)
                    for instance, prediction in zip(instances, predictions, strict=True)]
            np.testing.assert_array_equal(a[0], b[0])
            # Rigid sites and endpoint-derived rotations are mathematically
            # equivalent; native convex iteration can differ by a float32 ULP.
            assert a[1] == pytest.approx(b[1], abs=2.e-5)
            assert a[2:5] == b[2:5]
            for key in ('obstacle_collision', 'self_collision', 'environment_collision',
                        'executed_substeps', 'controller_updates',
                        'process_envelope_queries', 'process_envelope_below_margin_duration_s',
                        'endpoint_envelope_minimum_m', 'swept_d_min', 'joint_speed_peak_rad_s',
                        'tcp_linear_speed_peak_m_s', 'tcp_angular_speed_peak_rad_s'):
                assert a[-1][key] == b[-1][key], key
            assert a[-1]['process_envelope_minimum_m'] == pytest.approx(
                b[-1]['process_envelope_minimum_m'], abs=1.e-7)
            assert new._collision_events() == compatibility_collision_events(new)
            for x, y in zip(old.robot.joint_state_exact(), new.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(x, y)
            assert old.rng.bit_generator.state == new.rng.bit_generator.state
    finally:
        for instance in instances:
            instance.close()
