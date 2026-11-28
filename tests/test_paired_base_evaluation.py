"""Paired failures preserve the actual static goals before obstacle removal."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    'paired_base_evaluator', Path(__file__).resolve().parents[1] / 'scripts/core/evaluate_thesis_ppo.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_failure_selection_uses_final_simultaneous_pose_and_original_seed_order(tmp_path):
    p = tmp_path / 'source.csv'
    p.write_text('seed,scene,final_position_m,final_orientation_rad\n'
                 '12,static,0.005,0.05\n13,static,0.004,0.06\n'
                 '11,static,0.006,0.01\n')
    assert [int(x['seed']) for x in MODULE.failed_precision_cases(p)] == [11, 13]


def test_paired_reset_recovers_goal_then_forces_exact_same_goal_without_obstacle():
    goal = dict(goal_position=np.array([.3, .2, .4], dtype=np.float32),
                goal_quaternion=np.array([0., 0., 0., 1.], dtype=np.float32),
                goal_joint_positions=np.zeros(6, dtype=np.float32),
                goal_error_norm=.4, orientation_error_norm=0.)
    original = {7: (np.zeros(130), dict(goal, obstacle_count=1))}
    removed = {7: (np.zeros(130), dict(goal, obstacle_count=0))}
    pool = Mock()
    pool.reset_many.side_effect = [original, removed]
    requests = {7: MODULE.episode_contract('none')}
    saved_requests = deepcopy(requests)
    source = {41001: dict(initial_position_m='.4', initial_orientation_rad='0')}
    result = MODULE.reset_paired_base_cases(pool, requests, {7: 41001}, source)
    assert result is removed and requests == saved_requests
    first, second = pool.reset_many.call_args_list
    assert first.args[0] == {7: MODULE.episode_contract('static')}
    assert second.args[0][7]['scene'] == 'none'
    for key in ('goal_position', 'goal_quaternion', 'goal_joint_positions'):
        np.testing.assert_array_equal(second.args[0][7]['forced_' + key], goal[key])
    assert first.kwargs['seeds'] == second.kwargs['seeds'] == {7: 41001}


def test_changed_original_scene_is_rejected_before_comparison():
    pool = Mock()
    pool.reset_many.return_value = {0: (None, dict(goal_error_norm=.5, orientation_error_norm=0.))}
    with pytest.raises(ValueError, match='no longer reproduces'):
        MODULE.reset_paired_base_cases(pool, {0: MODULE.episode_contract('none')}, {0: 41},
                                       {41: dict(initial_position_m='.4', initial_orientation_rad='0')})
    assert pool.reset_many.call_count == 1


def test_source_with_no_failures_is_not_silently_replaced_by_random_cases(tmp_path):
    p = tmp_path / 'source.csv'
    p.write_text('seed,scene,final_position_m,final_orientation_rad\n1,static,0.001,0.01\n')
    with pytest.raises(ValueError, match='at least one'):
        MODULE.failed_precision_cases(p)
