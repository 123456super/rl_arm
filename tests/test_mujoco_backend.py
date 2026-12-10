"""Native MuJoCo migration contracts; no PyBullet dependency/reference path."""
from copy import deepcopy
import ast
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_has_no_pybullet_imports():
    for directory in (ROOT / 'src', ROOT / 'scripts'):
        for source in directory.rglob('*.py'):
            for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    assert all(not name.name.startswith('pybullet') for name in node.names), source
                elif isinstance(node, ast.ImportFrom):
                    assert not (node.module or '').startswith('pybullet'), source


@pytest.fixture
def env():
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    config['device'] = 'cpu'
    config['device_selection']['print_summary'] = False
    environment = ThesisHomotopyEnv(config)
    environment.configure_episode('none', terminate_on_success=False)
    environment.reset(seed=41001)
    try:
        yield environment
    finally:
        environment.close()


def test_only_mujoco_backend_and_valid_servo_settings_are_accepted():
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
    assert config['thesis']['simulation_backend'] == 'mujoco'
    for value in ('pybullet', 'other'):
        invalid = deepcopy(config)
        invalid['thesis']['simulation_backend'] = value
        with pytest.raises(ValueError, match='mujoco'):
            validate_config(invalid)
    invalid = deepcopy(config)
    invalid['thesis']['mujoco']['velocity_gain'] = 0.
    with pytest.raises(ValueError, match='positive'):
        validate_config(invalid)


def test_live_model_and_data_are_native_and_joint_limits_are_not_rounded(env):
    world = sim._world(env.client_id)
    assert isinstance(world.model, mujoco.MjModel)
    assert isinstance(world.data, mujoco.MjData)
    assert world.model.nv == world.model.nu == 6
    np.testing.assert_array_equal(world.model.jnt_range[:, 0], env.robot.joint_lower_limits)
    np.testing.assert_array_equal(world.model.jnt_range[:, 1], env.robot.joint_upper_limits)
    assert env._collision_events() == dict(obstacle_collision=False, self_collision=False, environment_collision=False)


def test_quaternion_frame_roundtrip_uses_stable_sign_convention(env):
    rng = np.random.default_rng(50)
    for _ in range(30):
        source = rng.normal(size=4)
        source /= np.linalg.norm(source)
        matrix = sim.getMatrixFromQuaternion(source)
        q = sim._frame_quaternion(matrix)
        np.testing.assert_allclose(sim.getMatrixFromQuaternion(q), matrix, atol=1e-14)
        trace = np.trace(np.asarray(matrix).reshape(3, 3))
        assert q[3] >= 0. if trace > 0. else q[np.argmax(np.abs(q[:3]))] >= 0.


def test_native_jacobian_matches_fk_finite_difference(env):
    q, velocity = env.robot.joint_state_exact()
    world = sim._world(env.client_id)
    body = world.link_bodies[env.robot.tool_link_id]
    jp, jr = sim.calculateJacobian(env.robot_id, env.robot.tool_link_id, [0., 0., 0.],
                                   q, np.zeros(6), np.zeros(6), physicsClientId=env.client_id)
    try:
        for column in range(6):
            plus, minus = q.copy(), q.copy()
            plus[column] += 1e-6
            minus[column] -= 1e-6
            env._set_joint_state(plus, velocity)
            world.forward()
            position_plus, rotation_plus = world.data.xpos[body].copy(), world.data.xmat[body].reshape(3, 3).copy()
            env._set_joint_state(minus, velocity)
            world.forward()
            position_minus, rotation_minus = world.data.xpos[body].copy(), world.data.xmat[body].reshape(3, 3).copy()
            np.testing.assert_allclose(jp[:, column], (position_plus-position_minus)/2e-6, atol=2e-9)
            rotation = (rotation_plus-rotation_minus)/2e-6 @ rotation_minus.T
            omega = np.array([rotation[2, 1], rotation[0, 2], rotation[1, 0]])
            np.testing.assert_allclose(jr[:, column], omega, atol=3e-6)
    finally:
        env._set_joint_state(q, velocity)


def test_marker_creation_does_not_change_native_integration_state(env):
    world = sim._world(env.client_id)
    env._set_joint_state(env.robot.joint_state_exact()[0] + .1, np.full(6, .05))
    expected = (world.data.qpos.copy(), world.data.qvel.copy(), world.data.ctrl.copy(), world.data.time)
    marker = sim.createVisualShape(sim.GEOM_SPHERE, radius=.01, physicsClientId=env.client_id)
    body = sim.createMultiBody(baseVisualShapeIndex=marker, basePosition=[0., .5, .5], physicsClientId=env.client_id)
    for actual, value in zip((world.data.qpos, world.data.qvel, world.data.ctrl, world.data.time), expected):
        np.testing.assert_array_equal(actual, value)
    assert sim.getContactPoints(bodyA=body, physicsClientId=env.client_id) == []


def test_velocity_servo_is_physical_moves_and_is_gravity_compensated(env):
    world = sim._world(env.client_id)
    q = world.data.qpos.copy()
    sim.setJointMotorControlArray(env.robot_id, env.robot.joint_ids, sim.VELOCITY_CONTROL,
        targetVelocities=[.05, 0., 0., 0., 0., 0.], forces=env.motor_forces.tolist(), physicsClientId=env.client_id)
    for _ in range(240):
        sim.stepSimulation(physicsClientId=env.client_id)
    # Not teleportation and not the immobile base/shoulder seam failure.
    assert .04 < world.data.qpos[0] - q[0] < .06
    assert world.data.qvel[0] == pytest.approx(.05, abs=2e-3)
    np.testing.assert_allclose(world.data.qpos[1:], q[1:], atol=3e-4)
    assert world.data.time == pytest.approx(1.)


def test_full_native_state_restore_repeats_the_same_transition_bitwise(env):
    sim.setJointMotorControlArray(env.robot_id, env.robot.joint_ids, sim.VELOCITY_CONTROL,
        targetVelocities=[.03, -.02, .01, .04, -.03, .02], physicsClientId=env.client_id)
    state = sim.saveState(physicsClientId=env.client_id)
    try:
        def advance():
            for _ in range(35):
                sim.stepSimulation(physicsClientId=env.client_id)
                sim.performCollisionDetection(physicsClientId=env.client_id)
            return env.robot.joint_state_exact()
        expected = advance()
        sim.restoreState(state, physicsClientId=env.client_id)
        actual = advance()
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
    finally:
        sim.removeState(state, physicsClientId=env.client_id)


def test_real_mesh_obstacle_and_plane_contacts_are_reported(env):
    world = sim._world(env.client_id)
    world.forward()
    geoms = world.geom_ids(env.robot_id, env._link_name_to_id['wrist_3_link'])
    shape = sim.createCollisionShape(sim.GEOM_BOX, halfExtents=[.03]*3, physicsClientId=env.client_id)
    obstacle = sim.createMultiBody(baseCollisionShapeIndex=shape,
        basePosition=world.data.geom_xpos[geoms[0]], physicsClientId=env.client_id)
    env._obstacle_body_ids = [obstacle]
    sim.performCollisionDetection(physicsClientId=env.client_id)
    assert env._collision_events()['obstacle_collision']
    assert min(point[8] for point in sim.getContactPoints(env.robot_id, obstacle, physicsClientId=env.client_id)) < 0.
    env._set_joint_state(np.zeros(6))
    sim.performCollisionDetection(physicsClientId=env.client_id)
    assert env._collision_events()['environment_collision']


def test_controller_cadence_and_substeps_are_unchanged(env):
    _, reward, _, terminated, truncated, info = env.step(np.array([.01, 0., 0., 0., 0., 0.]))
    assert info['executed_substeps'] == 96
    assert info['controller_updates'] == 50
    assert np.isfinite(reward)
    assert not terminated and not truncated
    assert info['simulation_backend'] == 'mujoco'
