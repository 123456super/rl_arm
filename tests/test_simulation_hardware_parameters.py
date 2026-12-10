from copy import deepcopy
import numpy as np
import pytest

from rl_risk_sac.evaluation.hardware_parameters import apply_hardware_parameters
from rl_risk_sac.hardware.config import load_hardware_config
from rl_risk_sac.envs.terminal_lqr import TerminalLQR, TerminalLQRSettings
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.risk.common import candidate_features
from rl_risk_sac.risk.rl_gate import gate_features, load_gate_for_environment
from rl_risk_sac.utils.config import load_config


def test_hardware_limits_preserve_policy_input_scales_and_task_budget():
    config = load_config('configs/mainline/evaluation/clutter.yaml')
    original = deepcopy(config['thesis'])
    settings = apply_hardware_parameters(config, load_hardware_config(), TerminalLQRSettings())
    t = config['thesis']
    assert t['gate_input_motion_normalization'] == original['joint_motion_controller']
    assert t['qdot_observation_scale'] == original['qdot_observation_scale']
    assert t['joint_delta_limit_rad'] == original['joint_delta_limit_rad']
    assert t['residual_joint_delta_limit_rad'] == original['residual_joint_delta_limit_rad']
    np.testing.assert_allclose(t['joint_motion_controller']['joint_velocity_limits_rad_s'], np.deg2rad(5))
    np.testing.assert_allclose(t['joint_motion_controller']['joint_acceleration_limits_rad_s2'], np.deg2rad(20))
    assert settings.refinement_steps == 20
    assert settings.precision_velocity_rad_s == np.deg2rad(1)
    assert settings.precision_acceleration_rad_s2 == np.deg2rad(5)
    assert t['horizon'] == 250 and t['obstacle_speed'] == .01


def test_gate_normalization_and_lqr_handoff_do_not_reset_velocity_history():
    config = load_config('configs/mainline/evaluation/clutter.yaml')
    config['device'] = 'cpu'
    config['device_selection']['print_summary'] = False
    settings = apply_hardware_parameters(config, load_hardware_config(), TerminalLQRSettings())
    env = ThesisHomotopyEnv(config)
    lqr = TerminalLQR(env, settings)
    try:
        env.configure_episode('none', terminate_on_success=False)
        raw = env.reset(seed=41001)[0]
        c = env.motion_controller
        q, _ = env.robot.joint_state_exact()
        velocity = np.full(6, np.deg2rad(4))
        env._set_joint_state(q, velocity)
        c.reset(velocity)
        feature = candidate_features(env, raw, np.zeros(6))
        np.testing.assert_allclose(feature['state'][6:12], 4/30, rtol=1e-5)
        # The 5 -> 1 deg/s handoff keeps history and brakes with 20 deg/s^2.
        c.velocity_limits[:] = settings.precision_velocity_rad_s
        c.precision_acceleration_limits = np.full(6, settings.precision_acceleration_rad_s2)
        c.predict_reachable_position(q, q, .008, 50)
        np.testing.assert_allclose(c.acceleration_limits, np.deg2rad(20))
        np.testing.assert_allclose(c.precision_acceleration_limits, np.deg2rad(5))
        np.testing.assert_allclose(c.previous_velocity, velocity)
        c.begin_policy_step(q, q, .4)
        first = c.command(q, q, .008)
        np.testing.assert_allclose(first.velocity, np.deg2rad(3.84), rtol=1e-6)
        for _ in range(100):
            previous = c.previous_velocity.copy()
            cmd = c.command(q, q, .008)
            limit = 5 if np.max(np.abs(previous)) <= np.deg2rad(1)+1e-7 else 20
            assert np.max(np.abs(cmd.acceleration)) <= np.deg2rad(limit)+1e-6
        np.testing.assert_allclose(c.acceleration_limits, np.deg2rad(5))
        lqr.reset()
        np.testing.assert_allclose(c.velocity_limits, np.deg2rad(5))
        np.testing.assert_allclose(c.acceleration_limits, np.deg2rad(20))
        assert c.precision_acceleration_limits is None
    finally:
        lqr.close()
        env.close()


def test_partial_precision_profile_is_rejected():
    with pytest.raises(ValueError, match='set together'):
        TerminalLQRSettings(precision_velocity_rad_s=.01)


def test_extended_budget_preserves_gate_clock_reference_and_real_timeout():
    config = load_config('configs/mainline/evaluation/clutter.yaml')
    config['device'] = 'cpu'
    config['device_selection']['print_summary'] = False
    settings = apply_hardware_parameters(config, load_hardware_config(), TerminalLQRSettings(), neural_steps=250)
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode('none', terminate_on_success=False)
        raw = env.reset(seed=41001)[0]
        env.contract.scene = 'static'
        for step, remaining in [(0, 1.), (50, .5), (99, .01), (100, 0.), (249, 0.)]:
            env.step_count = step
            feature = gate_features(env, raw, np.zeros(6), np.zeros(6))
            assert feature['state'][-2] == pytest.approx(remaining)
        assert env.horizon == 250 and settings.refinement_steps == 20
        # Imported/generated reset state must retain a 250-step rollout, while
        # the frozen scene certifier retains its exact original 100-step gate.
        from rl_risk_sac.envs.scene_common import FrozenSceneReference
        reference = FrozenSceneReference(env)
        try:
            reference.env._initialize_world()
            assert reference.env.horizon == 100
            assert 'gate_input_horizon_steps' not in reference.env.config['thesis']
            load_gate_for_environment(config['thesis']['target_dynamic']['reference_gate_checkpoint'],
                reference.env, config['thesis']['scene_reference_checkpoint'])
        finally:
            reference.close()
        env.contract.scene = 'none'
        env.step_count = 99
        assert not env.step(np.zeros(6, dtype=np.float32))[4]
        env.step_count = 249
        assert env.step(np.zeros(6, dtype=np.float32))[4]
    finally:
        env.close()
