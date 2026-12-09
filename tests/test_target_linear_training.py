"""Single-pass physical motion and causal shifted prediction during training."""
from pathlib import Path
from copy import deepcopy
import runpy

import numpy as np
import pytest
import torch

from rl_risk_sac.envs.generalization_scenes import (
    GeneralizationSceneGenerator, SceneObject, linear_crossing_motion, motion_position, motion_velocity,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import (
    export_dynamic_branch, export_static_branch, import_static_branch, export_reset_scene, import_static_scene,
)
from rl_risk_sac.risk.rl_gate import gate_features, gate_contract, GateRewardSettings
from rl_risk_sac.utils.config import load_config, validate_config


def config():
    c = load_config('configs/experiments/paper_s2_target_linear_finetune10m.yaml')
    c['device'] = 'cpu'
    c['device_selection']['print_summary'] = False
    return c


@pytest.fixture
def env():
    torch.set_num_threads(1)
    e = ThesisHomotopyEnv(config())
    try:
        e.configure_episode('static', terminate_on_success=False)
        e.reset(seed=121007)
        motion = linear_crossing_motion([1.5, 1., 1.], [1, 0, 0], 2., .05)
        mover = SceneObject('box', np.array([.04, .04, .08]), np.array([0., 0., 0., 1.]),
                            motion_position(motion, 0.), 'test_linear', motion)
        GeneralizationSceneGenerator.install(e, [mover])
        e.contract.scene = 'hybrid'
        yield e
    finally:
        e.close()


def test_single_pass_crosses_once_and_never_reverses():
    anchor = np.array([.3, .4, .5])
    motion = linear_crossing_motion(anchor, [3., 4., 0.], 4., .05)
    np.testing.assert_allclose(motion_position(motion, 4.), anchor)
    points = np.stack([motion_position(motion, t) for t in [-.3, 0., 4., 20., 40.]])
    assert np.all(np.diff(points[:, :2], axis=0) > 0)
    for t in [-.3, 0., 40.]:
        np.testing.assert_allclose(motion_velocity(motion, t), [.03, .04, 0.])


def test_physical_substeps_and_dynamic_branch_restore_linear_time(env):
    start = env.obstacle_positions.copy()
    packet = export_dynamic_branch(env)
    action = np.zeros(6, dtype=np.float32)
    first = env.step(action)[0]
    expected = start + env.obstacle_velocities * env.control_dt
    np.testing.assert_allclose(env.obstacle_positions, expected, atol=2e-7)
    positions = env.obstacle_positions.copy()
    import_static_branch(env, packet)
    second = env.step(action)[0]
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(env.obstacle_positions, positions)


def test_dynamic_reset_transfer_preserves_history_next_step_and_query_cache(env):
    env.generalization_scene_info['dynamic_counterfactual_collision'] = True
    obs, info, *_ = env._observe()
    packet = export_reset_scene(env, (obs, info))
    query = env.robot.envelope_model.distance_query
    query.minimum_distance(env.robot.envelopes(), [1, 1, 1], [.04, .04, .08], [0, 0, 0, 1])
    query_client = query.client_id
    first = env.step(np.zeros(6, dtype=np.float32))
    history = deepcopy(env.dynamic_position_history)
    imported = import_static_scene(env, packet)
    np.testing.assert_array_equal(imported[0], obs)
    assert query.client_id == query_client
    second = env.step(np.zeros(6, dtype=np.float32))
    for a, b in zip(first[:-1], second[:-1]):
        np.testing.assert_array_equal(a, b)
    for key in ('collision', 'process_envelope_minimum_m', 'goal_error_norm'):
        assert first[-1][key] == second[-1][key]
    for left, right in zip(history, env.dynamic_position_history):
        for (ta, pa), (tb, pb) in zip(left, right):
            assert ta == tb
            np.testing.assert_array_equal(pa, pb)


def test_reference_execution_retains_observations_controller_and_contacts(env):
    env.configure_episode('static', terminate_on_success=False)
    env.reset(seed=121007)
    packet = export_static_branch(env)
    actions = [np.array([.01, -.01, .015, 0., .01, -.01], dtype=np.float32) for _ in range(4)]
    expected = []
    for action in actions:
        result = env.step(action)
        expected.append((result[0], env.robot.joint_state_exact(), deepcopy(result[-1]),
                         deepcopy(env.motion_controller._state_snapshot())))
    import_static_branch(env, packet)
    def equal(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for left, right in zip(a, b):
                equal(left, right)
        else:
            np.testing.assert_array_equal(a, b)
    for action, (obs, joints, info, controller) in zip(actions, expected):
        result = env.step_reference_validation(action)
        np.testing.assert_array_equal(obs, result[0])
        equal(joints, env.robot.joint_state_exact())
        equal(controller, env.motion_controller._state_snapshot())
        for key in ('collision', 'joint_limit', 'obstacle_collision', 'self_collision',
                    'environment_collision', 'goal_error_norm', 'orientation_error_norm',
                    'target_scene_entry_crossed', 'executed_substeps', 'controller_updates'):
            assert result[-1][key] == info[key]


def test_reference_execution_rejects_moving_scene(env):
    with pytest.raises(ValueError, match='static scene'):
        env.step_reference_validation(np.zeros(6, dtype=np.float32))


def test_position_only_read_matches_pose_and_survives_state_restore(env):
    before = env.robot.end_effector_position()
    np.testing.assert_array_equal(before, env.robot.end_effector_pose()[0])
    env._set_joint_state(env.goal_joint_positions)
    np.testing.assert_array_equal(env.robot.end_effector_position(), env.robot.end_effector_pose()[0])
    assert not np.array_equal(before, env.robot.end_effector_position())


def test_linear_fast_path_matches_legacy_motion_and_static_writes(env):
    from types import MethodType
    from rl_risk_sac.envs.generalization_scenes import SceneObject, GeneralizationSceneGenerator
    from rl_risk_sac.simulation import mujoco_backend as sim
    from rl_risk_sac.risk.dynamic_probe import existing_objects
    mover = existing_objects(env)[0]
    from dataclasses import replace
    motion = tuple(v[0].copy() for v in (env.dynamic_motion_centers, env.dynamic_motion_directions,
        env.dynamic_motion_amplitudes, env.dynamic_motion_angular_frequencies, env.dynamic_motion_phases))
    mover = replace(mover, motion=motion)
    static = SceneObject('box', np.full(3, .05), np.array([0., 0., 0., 1.]),
                         np.array([2., 2., 2.]), 'test_static')
    GeneralizationSceneGenerator.install(env, [static, mover])
    packet = export_dynamic_branch(env)
    expected = []
    for _ in range(4):
        result = env.step(np.zeros(6, dtype=np.float32))
        expected.append((result[0], env.obstacle_positions.copy(), env.robot.joint_state_exact()))
    import_static_branch(env, packet)
    def legacy_advance(e):
        if e.obstacle_id is None or not np.any(e.obstacle_dynamic_mask):
            return
        e.dynamic_motion_time += e.physics_dt
        angles = e.dynamic_motion_phases + e.dynamic_motion_angular_frequencies * e.dynamic_motion_time
        offsets = (e.dynamic_motion_directions * e.dynamic_motion_amplitudes[:, None]
                   * np.cos(angles)[:, None])
        velocity = -e.dynamic_motion_directions * (e.dynamic_motion_amplitudes
            * e.dynamic_motion_angular_frequencies * np.sin(angles))[:, None]
        positions = (e.dynamic_motion_centers + offsets).astype(np.float32)
        linear = (e.dynamic_motion_angular_frequencies == 0) & e.obstacle_dynamic_mask
        velocity[linear] = e.dynamic_motion_directions[linear]*e.dynamic_motion_amplitudes[linear, None]
        positions[linear] = e.dynamic_motion_centers[linear]+velocity[linear]*e.dynamic_motion_time
        e.obstacle_positions[e.obstacle_dynamic_mask] = positions[e.obstacle_dynamic_mask]
        e.obstacle_velocities[e.obstacle_dynamic_mask] = velocity[e.obstacle_dynamic_mask].astype(np.float32)
        e._sync_primary_obstacle()
        for body, pos, vel, quat in zip(e._obstacle_body_ids, e.obstacle_positions,
                                      e.obstacle_velocities, e.obstacle_quaternions):
            sim.resetBasePositionAndOrientation(body, pos.tolist(), quat.tolist(), physicsClientId=e.client_id)
            sim.resetBaseVelocity(body, linearVelocity=vel.tolist(), angularVelocity=[0., 0., 0.],
                                  physicsClientId=e.client_id)
        e.dynamic_history_substeps += 1
        if e.dynamic_history_substeps % e.dynamic_history_interval_substeps == 0:
            e._record_dynamic_history()
    env._advance_obstacle = MethodType(legacy_advance, env)
    try:
        for obs, positions, joints in expected:
            result = env.step(np.zeros(6, dtype=np.float32))
            np.testing.assert_array_equal(result[0], obs)
            np.testing.assert_array_equal(env.obstacle_positions, positions)
            for a, b in zip(joints, env.robot.joint_state_exact()):
                np.testing.assert_array_equal(a, b)
    finally:
        del env._advance_obstacle


def test_production_sweep_starts_at_interpolated_point_not_current_position(env, monkeypatch):
    current = np.array([.5, .4, .3])
    times = np.r_[0., env.dynamic_prediction_times]
    positions = current + times[:, None] * np.array([.05, 0., 0.])
    monkeypatch.setattr(env, '_predicted_obstacle_positions', lambda i: positions)
    _, _, selected = env._predicted_obstacle_envelope(0)
    np.testing.assert_allclose(selected[0], current + [.01, 0., 0.], atol=1e-7)
    assert len(selected) == 3
    assert selected[0, 0] > current[0]
    np.testing.assert_allclose(selected[-1], positions[-1])


def test_frozen_lstm_on_causal_linear_history_and_gate_inputs(env):
    predicted = env._predicted_obstacle_positions(0)[1:]
    expected = env.obstacle_positions[0] + env.obstacle_velocities[0] * env.dynamic_prediction_times[:, None]
    assert np.max(np.linalg.norm(predicted - expected, axis=1)) < .005
    assert all(t <= 0 for t, _ in env.dynamic_position_history[0])
    obs, *_ = env._observe()
    features = gate_features(env, obs, np.zeros(6), np.zeros(6))
    assert all(np.isfinite(v).all() for v in features.values())
    contract = gate_contract(env, 'test-policy', GateRewardSettings())
    assert contract['dynamic_observation']['prediction']['window_start_s'] == .2
    assert contract['dynamic_observation']['motion'] == 'one_way_linear'


@pytest.mark.parametrize('bad', [-.1, .5, float('nan')])
def test_invalid_prediction_window_rejected(bad):
    c = config()
    c['thesis']['dynamic_prediction']['window_start_s'] = bad
    with pytest.raises(ValueError, match='window start'):
        ThesisHomotopyEnv(c)


def test_dynamic_training_rejects_insufficient_panel_capacity():
    c = config()
    c['thesis']['observation']['obstacle_set']['max_obstacles'] = 7
    with pytest.raises(ValueError, match='needs'):
        validate_config(c)


def test_static_profile_still_rejects_hybrid_without_opt_in():
    c = config()
    c['thesis']['target_dynamic']['enabled'] = False
    c['thesis']['dynamic_motion']['mode'] = 'smooth_linear_oscillation'
    e = ThesisHomotopyEnv(c)
    try:
        with pytest.raises(ValueError, match='static episodes only'):
            e.configure_episode('hybrid')
    finally:
        e.close()


def test_gate_generation_retry_preserves_family_and_records_actual_seed():
    reset = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/core/train_static_gate.py'))['reset_gate_scenes']
    class Pool:
        calls = []
        def try_reset_many(self, requests, *, seeds):
            self.calls.append((requests, seeds))
            if len(self.calls) == 1:
                return {0: (False, None, {'sampling_retry_contract': {
                    'obstacle_sampling_spec': {'layout': 'frame'}}}, 'bounded generation failure')}
            return {0: (True, np.zeros(3), {'scene': 'hybrid'}, '')}
    pool = Pool()
    values, seeds = reset(pool, {0: {'scene': 'hybrid'}}, {0: 123}, 2)
    assert pool.calls[1][0][0] == {'scene': 'hybrid', 'obstacle_sampling_spec': {'layout': 'frame'}}
    assert seeds[0] == 100000123 and values[0][1]['scene'] == 'hybrid'
