"""Fast scene screening and clearance caches preserve physical semantics."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
import pytest
import torch

from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import OBSTACLE_CLEARANCE_SCALE_M
from rl_risk_sac.prediction.obstacle_lstm import CHECKPOINT_FORMAT, ObstacleMotionLSTM
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM

ROOT = Path(__file__).resolve().parents[1]


def config():
    cfg = load_config(ROOT/'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['horizon'] = 12
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    cfg['thesis']['static_obstacle_shape_probabilities'] = {
        'box': 1.0, 'cylinder': 0.0, 'sphere': 0.0, 'capsule': 0.0,
        'ellipsoid': 0.0, 'polyhedron_octahedron': 0.0,
        'polyhedron_prism': 0.0, 'polyhedron_beveled': 0.0,
    }
    return cfg


def legacy_prediction(env, action):
    """Independent reference: the pre-optimization full geometry route."""
    current = env._aggregate_obstacle_geometries(env._safety_geometries())
    q, qdot = env.robot.joint_state_exact()
    lower, upper = env.effective_joint_position_limits()
    target = np.clip(q + np.asarray(action, dtype=np.float64), lower, upper)
    predicted = env.motion_controller.predict_reachable_position(
        q, target, env.real_control_dt, env.controller_updates_per_policy_step,
    ) if env.bounded_joint_motion_enabled else target
    predicted = np.clip(predicted, lower, upper)
    state = p.saveState(physicsClientId=env.client_id)
    try:
        for joint_id, position, velocity in zip(env.robot.joint_ids, predicted, qdot, strict=True):
            p.resetJointState(env.robot_id, joint_id, float(position), targetVelocity=float(velocity), physicsClientId=env.client_id)
        after = env._aggregate_obstacle_geometries(env._safety_geometries())
        return ((after.distances.astype(np.float64)-current.distances.astype(np.float64))/OBSTACLE_CLEARANCE_SCALE_M).astype(np.float32)
    finally:
        p.restoreState(stateId=state, physicsClientId=env.client_id)
        p.removeState(stateUniqueId=state, physicsClientId=env.client_id)


@pytest.mark.parametrize('seed,scene', [
    (41001, 'static'), (41869, 'static'), (41001, 'none'),
    (41001, 'dynamic'), (41001, 'hybrid'),
])
def test_distance_only_prediction_matches_full_geometry_and_is_read_only(seed, scene):
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode(scene)
        env.reset(seed=seed)
        rng = np.random.default_rng(231)
        for _ in range(5):
            action = rng.uniform(-.052, .052, 6).astype(np.float32)
            q_before = env.robot.joint_state_exact()
            filter_before = env.motion_controller._state_snapshot()
            expected = legacy_prediction(env, action)
            np.testing.assert_array_equal(env.base_clearance_changes(action), expected)
            np.testing.assert_array_equal(env.base_clearance_changes(action), expected)
            for before, after in zip(q_before, env.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(before, after)
            for before, after in zip(filter_before, env.motion_controller._state_snapshot(), strict=True):
                np.testing.assert_array_equal(before, after)
            env.step(action)
    finally:
        env.close()


def test_prediction_reuses_current_observation_and_refreshes_after_state_changes():
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('static')
        env.reset(seed=41869)
        action = np.full(6, .02)
        with patch.object(env, '_distance_only_safety_clearances', wraps=env._distance_only_safety_clearances) as query:
            env.base_clearance_changes(action)
            assert query.call_count == 1  # Future only; current is cached.
            env.base_clearance_changes(action)
            assert query.call_count == 2
            # An out-of-band Bullet state change must miss the keyed cache too.
            q, _ = env.robot.joint_state_exact()
            p.resetJointState(env.robot_id, env.robot.joint_ids[1], float(q[1]+.01), physicsClientId=env.client_id)
            env.base_clearance_changes(action)
            assert query.call_count == 4  # Current + future.
            env.obstacle_positions[0, 0] += .01
            env.base_clearance_changes(action)
            assert query.call_count == 6
            env.obstacle_half_extents_all[0, 0] += .01
            env.base_clearance_changes(action)
            assert query.call_count == 8
        env.step(np.zeros(6))
        np.testing.assert_array_equal(env.base_clearance_changes(action), legacy_prediction(env, action))
        env.reset(seed=41001)
        np.testing.assert_array_equal(env.base_clearance_changes(action), legacy_prediction(env, action))
    finally:
        env.close()


def test_clearance_cache_tracks_lstm_swept_obb_at_each_timestamp(tmp_path):
    cfg = config()
    model_config = dict(input_size=7, hidden_size=8, num_layers=1, horizon_steps=3)
    model = ObstacleMotionLSTM(**model_config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head[-1].bias.copy_(torch.tensor([.01, 0., 0., .02, 0., 0., .03, 0., 0.]))
    checkpoint = tmp_path/'lstm.pt'
    torch.save(dict(
        format=CHECKPOINT_FORMAT, model_config=model_config,
        model_state_dict=model.state_dict(), history_length=10, history_hz=30.,
        horizon_times_s=[.4/3, .8/3, .4], input_scale=[1.]*7, output_scale=1.,
    ), checkpoint)
    cfg['thesis']['stage'] = 's2'
    cfg['thesis']['dynamic_prediction'].update(enabled=True, checkpoint=str(checkpoint))
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('dynamic')
        env.reset(seed=41001)
        for _ in range(3):
            action = np.full(6, .01)
            np.testing.assert_array_equal(env.base_clearance_changes(action), legacy_prediction(env, action))
            env.step(action)
    finally:
        env.close()


@pytest.mark.parametrize('bounded,terminal,scene', [
    (True, False, 'static'), (True, True, 'static'),
    (False, False, 'static'), (True, False, 'dynamic'),
])
def test_fast_validation_matches_full_physics_observation_and_decision_fields(bounded, terminal, scene):
    cfg = config()
    cfg['thesis']['joint_motion_controller']['enabled'] = bounded
    cfg['thesis']['terminate_on_collision'] = terminal
    full, fast = ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(deepcopy(cfg))
    try:
        for env in (full, fast):
            env.configure_episode(scene)
            env.reset(seed=41001)
            env.set_mesh_clearance_diagnostics(True)
        for step in range(cfg['thesis']['horizon']):
            action = np.array([.01, .04, -.03, .02, -.04, .01], dtype=np.float32)
            reference = full.step(action)
            actual = fast.step_base_validation(action)
            np.testing.assert_array_equal(reference[0][:34], actual[0][:34])
            assert reference[3:5] == actual[3:5]
            for key in ('obstacle_collision', 'self_collision', 'environment_collision',
                        'joint_limit', 'success', 'timeout', 'success_hold_count',
                        'executed_substeps', 'controller_updates', 'external_mesh_d_min'):
                assert reference[-1][key] == actual[-1][key], (step, key)
            for before, after in zip(full.robot.joint_state_exact(), fast.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(before, after)
            if bounded:
                for before, after in zip(full.motion_controller._state_snapshot(), fast.motion_controller._state_snapshot(), strict=True):
                    np.testing.assert_array_equal(before, after)
            if reference[3] or reference[4]:
                break
    finally:
        full.close(); fast.close()


def test_validation_skips_reward_and_avoidance_geometry_but_keeps_all_contact_checks():
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode('static')
        env.reset(seed=41001)
        with (
            patch.object(env, '_obstacle_geometries', side_effect=AssertionError('no avoidance features')),
            patch.object(env, '_self_geometry', side_effect=AssertionError('no diagnostic risk')),
            patch('rl_risk_sac.envs.thesis_homotopy_env_reduced_observation.compute_step_reward', side_effect=AssertionError('no reward')),
            patch.object(env, '_collision_events', wraps=env._collision_events) as contacts,
        ):
            result = env.step_base_validation(np.zeros(6))
        assert contacts.call_count == env.substeps == 96
        assert result[-1]['controller_updates'] == 50
        assert result[1:3] == (0., 0.)
    finally:
        env.close()


def test_fast_validation_keeps_new_frozen_base_plane_observation():
    cfg = config()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg['ppo']['hidden_dims'] = [16, 16]
    s0_config = deepcopy(cfg)
    s0_config['thesis']['stage'] = 's0'
    s0 = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, s0_config)
    agent = ThesisPPOAgent(130, 6, cfg)
    agent.replace_base_actor_from_s0_checkpoint(s0.state_dict())
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('static')
        env.reset(seed=41001)
        for _ in range(3):
            full = env._observe()[0]
            fast = env._observe(base_validation=True)[0]
            np.testing.assert_array_equal(agent.predict_base_actions(full[None]),
                                          agent.predict_base_actions(fast[None]))
            env.step_base_validation(agent.predict_base_actions(fast[None])[0])
    finally:
        env.close()
        torch.set_num_threads(previous_threads)


def test_validation_protocol_bypasses_only_training_info_filter_and_supports_replay():
    cfg = config()
    with ParallelThesisEnvPool(cfg, [41001], step_info_keys=('swept_clearance_queries',)) as pool:
        requests = {0: {'scene': 'static'}}
        initial = pool.reset_many(requests, seeds={0: 41001})[0][0]
        result = pool.step_base_validation_many({0: np.zeros(6)})[0]
        assert 'obstacle_collision' in result[-1]
        assert 'swept_clearance_queries' not in result[-1]
        replay = pool.reset_many(requests, seeds={0: 41001})[0][0]
        np.testing.assert_array_equal(initial, replay)
        # The ordinary PPO route still has its full physical sweep semantics.
        normal = pool.step_many({0: np.zeros(6)})[0]
        assert normal[-1] == {'swept_clearance_queries': 96}
