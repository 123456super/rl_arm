"""Real servo-chain convergence, query isolation and safe handoff semantics."""
from copy import deepcopy
import threading
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from rl_risk_sac.envs.terminal_lqr import TerminalLQR, TerminalLQRSettings, controller_state
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.risk.rl_gate import GateEpisode, GateRewardSettings
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.utils.config import load_config


@pytest.fixture
def local():
    c = load_config('configs/mainline/evaluation/clutter.yaml')
    c['device'] = 'cpu'; c['device_selection']['print_summary'] = False
    env = ThesisHomotopyEnv(c)
    env.configure_episode('none', terminate_on_success=False)
    env.reset(seed=41001)
    env._set_joint_state(env.goal_joint_positions+np.array([.005, -.005, .003, .002, -.001, .001]))
    env.motion_controller.reset()
    refinement = TerminalLQR(env)
    try:
        yield env, refinement
    finally:
        refinement.close(); env.close()


def integration_state(env):
    world = sim._world(env.client_id)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(world.model, spec))
    mujoco.mj_getState(world.model, world.data, state, spec)
    return state


def successful_approach(env, lqr):
    """Start a unit test immediately after the neural arrival handoff."""
    lqr.task_success = lqr.task_completed = True
    lqr.task_hold = 1
    lqr.handoff_step = env.step_count


def test_actual_bounded_servo_lqr_converges_and_holds_tight_pose(local):
    env, lqr = local
    successful_approach(env, lqr)
    initial = lqr._errors()
    for _ in range(12):
        info = lqr.step(np.zeros(6, dtype=np.float32))[-1]
        assert info['terminal_lqr_active'], info['terminal_lqr_reason']
        assert not info['collision'] and not info['joint_limit']
        assert np.max(np.abs(info['terminal_lqr_executed_action'])) <= lqr.settings.max_joint_increment_rad
        assert env.motion_controller.position_tolerance == .0005
    assert 0 < info['terminal_lqr_pole_radius'] < 1
    assert info['goal_error_norm'] < initial[0]/10
    assert info['orientation_error_norm'] < initial[1]/10
    assert info['terminal_lqr_precision_success']
    assert info['terminal_lqr_entries'] == 1 and info['terminal_lqr_exits'] == 0


def test_design_and_preview_do_not_change_live_physics_controller_or_rng(local):
    env, lqr = local
    successful_approach(env, lqr)
    env.robot.end_effector_pose()
    before = integration_state(env)
    history = deepcopy(env.motion_controller._state_snapshot())
    rng = deepcopy(env.rng.bit_generator.state)
    lqr.select(np.zeros(6, dtype=np.float32))
    assert lqr.active
    np.testing.assert_array_equal(integration_state(env), before)
    for a, b in zip(history, env.motion_controller._state_snapshot()):
        np.testing.assert_array_equal(a, b)
    assert env.rng.bit_generator.state == rng and env.step_count == 0


def test_gui_threads_are_excluded_from_lqr_design_and_preview(local):
    env, lqr = local
    successful_approach(env, lqr)
    world = sim._world(env.client_id)
    # A Thread contains the same unpicklable lock as the passive GUI thread.
    thread = threading.Thread(target=lambda: None)
    viewer, renderer = SimpleNamespace(lock=threading.Lock()), threading.Lock()
    threads = [thread]
    before = integration_state(env)
    with patch.object(world, 'viewer', viewer), patch.object(world, 'renderer', renderer), \
            patch.object(world, 'viewer_threads', threads):
        lqr.select(np.zeros(6, dtype=np.float32))
        assert lqr.active
        branch_world = sim._world(lqr.branch.client_id)
        assert not branch_world.gui
        assert branch_world.viewer is None and branch_world.renderer is None
        assert branch_world.viewer_threads == []
        assert world.viewer is viewer and world.renderer is renderer
        assert world.viewer_threads is threads and threads == [thread]
        assert branch_world.model is not world.model and branch_world.data is not world.data
        np.testing.assert_array_equal(integration_state(env), before)


def test_fallback_execution_is_bitwise_identical_and_retains_deadband(local):
    env, lqr = local
    env.goal_position += np.array([.5, 0, 0])
    reference = lqr._sync()
    reference.motion_controller.position_tolerance = env.motion_controller.position_tolerance
    action = np.array([.01, -.01, .003, 0, .002, -.001], dtype=np.float32)
    expected = reference.step(action)
    actual = lqr.step(action)
    assert not actual[-1]['terminal_lqr_active']
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(integration_state(env), integration_state(reference))
    assert actual[1:5] == expected[1:5]


def test_collision_preview_rejects_candidate_and_does_not_resume_neural_actions(local):
    env, lqr = local
    successful_approach(env, lqr)
    lqr.goal = env.goal_joint_positions.copy()
    lqr.gain = np.zeros((6, 30))
    branch = SimpleNamespace(step=lambda action: (None, None, None, None, None,
        dict(swept_d_min=-.001, collision=True, joint_limit=False)))
    fallback = np.full(6, .003, dtype=np.float32)
    with patch.object(lqr, '_sync', return_value=branch), patch.object(lqr, '_clearance', return_value=(.1, .1, False)):
        action, reason, _ = lqr.select(fallback)
    assert reason == 'preview_rejected' and not lqr.active
    assert lqr.rejections == 1 and lqr.next_attempt > env.step_count
    np.testing.assert_array_equal(action, np.zeros(6, dtype=np.float32))


def test_large_departure_exits_refinement(local):
    env, lqr = local
    successful_approach(env, lqr)
    lqr.active = True
    env.goal_position += np.array([.1, 0, 0])
    fallback = np.full(6, -.001, dtype=np.float32)
    action, _, _ = lqr.select(fallback)
    assert not lqr.active and lqr.exits == 1
    np.testing.assert_array_equal(action, np.zeros(6, dtype=np.float32))


def test_successful_pose_entry_does_not_require_low_speed_or_fifteen_mm_gap(local):
    env, lqr = local
    successful_approach(env, lqr)
    assert lqr.settings.enter_position_m == .005
    with patch.object(lqr, '_errors', return_value=(.005, .05, .3)), \
            patch.object(lqr, '_clearance', return_value=(.010, .010, False)):
        _, reason, _ = lqr.select(np.zeros(6, dtype=np.float32))
        assert lqr.active and reason == 'lqr'
        # Those former entry guards must not cause an immediate exit either.
        lqr.select(np.zeros(6, dtype=np.float32))
        assert lqr.active and lqr.entries == 1 and lqr.exits == 0


def test_no_entry_outside_five_mm(local):
    env, lqr = local
    successful_approach(env, lqr)
    fallback = np.full(6, .001, dtype=np.float32)
    with patch.object(lqr, '_errors', return_value=(.005001, 0., 0.)), \
            patch.object(lqr, '_design') as design:
        action, reason, _ = lqr.select(fallback)
    assert not lqr.active and reason == 'outside_entry'
    design.assert_not_called()
    np.testing.assert_array_equal(action, np.zeros(6, dtype=np.float32))


@pytest.mark.parametrize('collision_source', ['current', 'history', 'obstacle', 'environment'])
def test_collision_prevents_entry_even_within_five_mm(local, collision_source):
    env, lqr = local
    successful_approach(env, lqr)
    lqr.collision_seen = collision_source == 'history'
    env.obstacle_contact_seen = collision_source == 'obstacle'
    env.environment_contact_seen = collision_source == 'environment'
    with patch.object(lqr, '_errors', return_value=(.004, 0., 0.)), \
            patch.object(lqr, '_clearance', return_value=(.1, .1, collision_source == 'current')), \
            patch.object(lqr, '_design') as design:
        lqr.select(np.zeros(6, dtype=np.float32))
    assert not lqr.active
    design.assert_not_called()


def test_first_successful_pose_hands_off_without_five_step_hold_or_timeout(local):
    env, lqr = local
    states = iter([(.004, .050001), (.005001, .04), (.005, .05)])
    action = np.full(6, .001, dtype=np.float32)
    def step(selected, **kwargs):
        np.testing.assert_array_equal(selected, action)
        env.step_count += 1
        position, orientation = next(states)
        return (np.zeros(34), 0., 0., False, False,
                dict(collision=False, joint_limit=False, goal_error_norm=position,
                     orientation_error_norm=orientation))
    with patch.object(env, 'step', side_effect=step), patch.object(lqr, '_design') as design:
        for _ in range(2):
            info = lqr.step(action)[-1]
            assert not info['terminal_lqr_task_success']
            assert not info['terminal_lqr_active']
        info = lqr.step(action)[-1]
        assert info['terminal_lqr_task_success'] and info['terminal_lqr_refining']
        assert info['terminal_lqr_task_hold'] == 1
        assert info['terminal_lqr_handoff_step'] == 3 < env.horizon
        design.assert_not_called()
    # Only the next decision uses LQR; the successful neural step is complete.
    with patch.object(lqr, '_design', side_effect=ValueError('infeasible')) as design:
        selected, reason, _ = lqr.select(action)
        design.assert_called_once()
        assert reason.startswith('design_rejected:')
        np.testing.assert_array_equal(selected, np.zeros(6, dtype=np.float32))


@pytest.mark.parametrize('failure_key', ['collision', 'joint_limit'])
def test_prior_failure_permanently_blocks_successful_handoff(local, failure_key):
    env, lqr = local
    def step(action, **kwargs):
        env.step_count += 1
        info = dict(collision=False, joint_limit=False, goal_error_norm=.001,
                    orientation_error_norm=.001)
        info[failure_key] = env.step_count == 1
        return np.zeros(34), 0., 0., False, False, info
    with patch.object(env, 'step', side_effect=step):
        lqr.step(np.zeros(6))
        info = lqr.step(np.zeros(6))[-1]
        assert lqr.failure_seen and not info['terminal_lqr_task_success']


def test_refinement_has_separate_budget_and_preserves_neural_horizon(local):
    env, lqr = local
    env._set_joint_state(env.goal_joint_positions)
    env.motion_controller.reset()
    horizon = env.horizon
    first = lqr.step(np.zeros(6))
    assert first[-1]['terminal_lqr_task_success']
    assert not first[-1]['terminal_lqr_active']
    assert lqr.handoff_step == 1
    for i in range(lqr.settings.refinement_steps):
        result = lqr.step(np.ones(6, dtype=np.float32))
        assert not result[-1]['collision']
        assert bool(result[4]) == (i == lqr.settings.refinement_steps-1)
    assert env.horizon == horizon and env.step_count == 1+lqr.settings.refinement_steps
    assert result[-1]['terminal_lqr_precision_success']


def test_external_control_invalidates_frozen_gates_previous_binary_choice():
    obs = np.zeros(34)
    info = dict(goal_error_norm=.1, orientation_error_norm=.1, collision=False, joint_limit=False)
    tracker = GateEpisode(obs, info, 100, GateRewardSettings())
    tracker.advance(obs, info, 1)
    tracker.advance(obs, info, 0, external_control=True)
    assert tracker.previous_mode is None and tracker.avoidance_steps == 1 and tracker.switches == 0


@pytest.mark.parametrize('settings', [dict(enter_position_m=.1), dict(exit_position_m=.005),
                                    dict(precision_hold_steps=1.5), dict(action_weight=float('nan'))])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError): TerminalLQRSettings(**settings)
