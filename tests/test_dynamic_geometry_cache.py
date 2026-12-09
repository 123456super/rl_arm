"""Sweep reuse must preserve time-window and mutable-input semantics."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rl_risk_sac.envs import thesis_dynamic_obstacles as dynamic
from rl_risk_sac.envs.thesis_dynamic_obstacles import DynamicObstacleMixin
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.simulation import mujoco_backend as p


def environment(window=.2, *, enabled=True, moving=True):
    env = DynamicObstacleMixin()
    env.obstacle_positions = np.array([[.3, .2, .4]], dtype=np.float32)
    env.obstacle_dynamic_mask = np.array([moving])
    env.obstacle_half_extents_all = np.array([[.04, .05, .08]], dtype=np.float32)
    env.obstacle_quaternions = np.array([[0., 0., 0., 1.]], dtype=np.float32)
    env.dynamic_prediction_times = np.array([1/7.2, 2/7.2, 3/7.2], dtype=np.float32)
    env.dynamic_prediction_enabled = enabled
    env.dynamic_prediction_window_start_s = window
    env.dynamic_prediction_margin = .005
    env.dynamic_position_history = [[(0., np.array([.2, .2, .4], dtype=np.float32)),
                                     (1/30, np.array([.3, .2, .4], dtype=np.float32))]]
    env.dynamic_predictor = SimpleNamespace(predict=Mock(return_value=np.array(
        [[.31, .21, .4], [.32, .22, .4], [.33, .23, .4]], dtype=np.float32)))
    env._dynamic_prediction_cache = {}
    return env


def reference(env):
    points = env._predicted_obstacle_positions(0)
    start = env.dynamic_prediction_window_start_s
    if start > 0 and env.dynamic_prediction_enabled and env.obstacle_dynamic_mask[0]:
        times = np.r_[0., env.dynamic_prediction_times]
        boundary = np.array([np.interp(start, times, points[:, axis]) for axis in range(3)])
        points = np.vstack([boundary, points[times > start]]).astype(np.float32)
    center, half = dynamic._swept_obb_envelope(points, env.obstacle_half_extents_all[0],
                                               env.obstacle_quaternions[0])
    return center, (half + env.dynamic_prediction_margin).astype(np.float32), points


def assert_envelope_equal(env):
    actual = env._predicted_obstacle_envelope(0)
    for left, right in zip(actual, reference(env), strict=True):
        np.testing.assert_array_equal(left, right)
    return actual


@pytest.mark.parametrize('window', [0., .1, 1/7.2, .2, .416])
def test_window_cache_preserves_current_motion_and_owned_outputs(window, monkeypatch):
    env = environment(window)
    original = dynamic._swept_obb_envelope
    calls = Mock(wraps=original)
    monkeypatch.setattr(dynamic, '_swept_obb_envelope', calls)
    for step in range(6):
        env.obstacle_positions[0, 0] += .001
        values = env._predicted_obstacle_envelope(0)
        count = calls.call_count
        for left, right in zip(values, reference(env), strict=True):
            np.testing.assert_array_equal(left, right)
        # Returned metadata may be edited by diagnostics; it cannot corrupt cache.
        for value in values:
            value[...] = 999
        again = env._predicted_obstacle_envelope(0)
        assert calls.call_count == count + 1  # only reference() called the kernel
        for left, right in zip(again, reference(env), strict=True):
            np.testing.assert_array_equal(left, right)
    assert env.dynamic_predictor.predict.call_count == 1
    if window >= float(env.dynamic_prediction_times[0]):
        # One actual construction; the other twelve are explicit references.
        assert calls.call_count == 13
    else:
        assert calls.call_count == 18


@pytest.mark.parametrize('field', ['half', 'quaternion', 'margin', 'window', 'times', 'future', 'new_history'])
def test_mutated_inputs_and_restored_prediction_invalidate_sweep(field):
    env = environment()
    assert_envelope_equal(env)
    if field == 'half':
        env.obstacle_half_extents_all[0, 0] *= 2
    elif field == 'quaternion':
        env.obstacle_quaternions[0] = [0., 0., np.sin(.2), np.cos(.2)]
    elif field == 'margin':
        env.dynamic_prediction_margin = np.array([.01, .02, .03], dtype=np.float64)
    elif field == 'window':
        env.dynamic_prediction_window_start_s = .1
    elif field == 'times':
        env.dynamic_prediction_times[1] += .03
    elif field == 'future':
        env._dynamic_prediction_cache[0][1][1, 0] += .2
    else:
        # Same timestamp in another restored scene, different future trajectory.
        env._dynamic_prediction_cache = {}
        env.dynamic_predictor.predict.return_value = np.full((3, 3), .7, dtype=np.float32)
    assert_envelope_equal(env)


@pytest.mark.parametrize('enabled,moving', [(False, True), (True, False)])
def test_nonpredicted_obstacle_does_not_reuse_stale_current_pose(enabled, moving):
    env = environment(enabled=enabled, moving=moving)
    assert_envelope_equal(env)
    env.obstacle_positions[0, 0] += .2
    assert_envelope_equal(env)
    env.dynamic_predictor.predict.assert_not_called()


def test_history_cache_hit_does_not_rebuild_full_arrays_and_new_sample_repredicts():
    class CountedHistory(list):
        iterations = 0
        def __iter__(self):
            self.iterations += 1
            return super().__iter__()
    env = environment()
    history = CountedHistory(env.dynamic_position_history[0])
    env.dynamic_position_history[0] = history
    env._predicted_obstacle_positions(0)
    assert history.iterations == 2
    for _ in range(10):
        env._predicted_obstacle_positions(0)
    assert history.iterations == 2
    history.append((2/30, np.array([.31, .2, .4], dtype=np.float32)))
    env._predicted_obstacle_positions(0)
    assert history.iterations == 4
    assert env.dynamic_predictor.predict.call_count == 2


@pytest.mark.parametrize('window,reference_callback,mode,fast', [
    (.2, None, 'lstm', True), (.1, None, 'lstm', False),
    (.2, object(), 'lstm', False), (.2, None, 'oracle', False),
    (.2, None, 'current', False),
])
def test_action_scoped_sweep_checks_only_new_history_when_current_is_excluded(
        window, reference_callback, mode, fast, monkeypatch):
    env = environment(window)
    env.contract = SimpleNamespace(scene='hybrid')
    env._visualization_input_callback = None
    env._scene_reference_callback = reference_callback
    env.prediction_evaluation_mode = mode
    env.robot_id = 1
    env._obstacle_body_ids = [2]
    env._clearance_link_id_to_slots = {0: (0,)}
    env.mounting_plane_id = None
    env.mounting_plane_height = 0.
    env._mounting_plane_ignored_link_ids = set()
    env._plane_clearance_enabled = np.ones(8, dtype=bool)
    env._collision_link_ids = {0}
    env._self_link_rank = {0: 0}
    env.client_id = 0
    env.obstacle_id = 2
    env.robot = SimpleNamespace(joint_ids=list(range(6)))
    def obstacle(i):
        center, half, _ = env._predicted_obstacle_envelope(i)
        return center, half, env.obstacle_quaternions[i]
    env._policy_query_obstacle = Mock(side_effect=obstacle)
    monkeypatch.setattr(p, 'prepareMappedLinkDistances', Mock())
    monkeypatch.setattr(p, 'prepareCollisionFlags', Mock())
    seen = []
    def distances(obbs, **kwargs):
        seen.append(obbs)
        return np.zeros(8, dtype=np.float32), np.zeros(8)
    monkeypatch.setattr(p, 'nativeEnvelopeDistances', distances)
    with ThesisHomotopyEnv._prepared_process_envelopes(env, True):
        for _ in range(16):
            env.obstacle_positions[0, 0] += .001
            ThesisHomotopyEnv._distance_only_safety_clearances(env)
        assert env._policy_query_obstacle.call_count == (1 if fast else 17)
        assert env.dynamic_predictor.predict.call_count == 1
        if fast:
            assert all(v is seen[0] for v in seen)
        env.dynamic_position_history[0].append((2/30, np.full(3, .4, dtype=np.float32)))
        ThesisHomotopyEnv._distance_only_safety_clearances(env)
        assert env.dynamic_predictor.predict.call_count == 2
        if fast:
            assert env._policy_query_obstacle.call_count == 2
    assert env._process_dynamic_tokens is None


@pytest.mark.parametrize('callback,enabled', [(None, True), (object(), True), (None, False)])
def test_moving_action_reuses_only_topology_plans_and_restores_scope(callback, enabled, monkeypatch):
    env = SimpleNamespace(
        contract=SimpleNamespace(scene='hybrid'), obstacle_dynamic_mask=np.array([True, False]),
        _visualization_input_callback=callback, robot_id=1, _obstacle_body_ids=[2, 3],
        _clearance_link_id_to_slots={0: (0,)}, mounting_plane_id=4,
        _mounting_plane_ignored_link_ids=set(), _plane_clearance_enabled=np.ones(8, dtype=bool),
        _collision_link_ids={0}, _self_link_rank={0: 0}, client_id=0,
        _process_envelope_obbs='outer_obbs', _process_mesh_plan='outer_mesh',
        _process_contact_plan='outer_contacts', obstacle_id=2,
        obstacle_positions=np.zeros((2, 3)),
        _policy_query_obstacle=lambda i: (np.zeros(3), np.ones(3), np.array([0., 0., 0., 1.])))
    mesh, contacts = object(), object()
    mesh_call = Mock(return_value=mesh); contacts_call = Mock(return_value=contacts)
    monkeypatch.setattr(p, 'prepareMappedLinkDistances', mesh_call)
    monkeypatch.setattr(p, 'prepareCollisionFlags', contacts_call)
    with pytest.raises(RuntimeError, match='scope exit'):
        with ThesisHomotopyEnv._prepared_process_envelopes(env, enabled):
            if enabled and callback is None:
                assert isinstance(env._process_envelope_obbs, p.PreparedMovingEnvelopeObbs)
                assert env._process_mesh_plan is mesh
                assert env._process_contact_plan is contacts
                assert mesh_call.call_count == contacts_call.call_count == 1
            else:
                assert env._process_envelope_obbs is None
                assert env._process_mesh_plan is env._process_contact_plan is None
                mesh_call.assert_not_called(); contacts_call.assert_not_called()
            raise RuntimeError('scope exit')
    assert env._process_envelope_obbs == 'outer_obbs'
    assert env._process_mesh_plan == 'outer_mesh'
    assert env._process_contact_plan == 'outer_contacts'
