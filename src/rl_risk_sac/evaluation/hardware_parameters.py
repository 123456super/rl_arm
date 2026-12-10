"""Explicit simulation-only execution ablation using reviewed robot limits.

No transport imports or robot connections. Gate compatibility must be checked
against the original execution contract before applying these overrides.
"""
from copy import deepcopy
from dataclasses import replace
import numpy as np
from rl_risk_sac.hardware.config import TRAINING_POLICY_STEPS


def apply_hardware_parameters(config, hardware, lqr_settings, *, neural_steps=None):
    t = config['thesis']
    if not np.isclose(t['control_dt'], hardware.policy_dt_s) or t['horizon'] != TRAINING_POLICY_STEPS:
        raise ValueError('Hardware evaluation requires the saved 0.4 s / 100-step task')
    if neural_steps is None:
        neural_steps = hardware.neural_steps
    if isinstance(neural_steps, bool) or not isinstance(neural_steps, int) or neural_steps < 1:
        raise ValueError('Simulation neural step budget must be a positive integer')
    original_horizon = t['horizon']
    # Preserve the gate's first-100-step decisions. Extra evaluation time must
    # not relabel every earlier state with a different remaining-time input.
    t['gate_input_horizon_steps'] = original_horizon
    t['horizon'] = neural_steps
    motion = t['joint_motion_controller']
    if not np.isclose(motion['real_control_frequency_hz'], hardware.servo_hz):
        raise ValueError('Hardware evaluation requires 125 Hz reference updates')
    t['gate_input_motion_normalization'] = deepcopy(motion)
    motion['joint_velocity_limits_rad_s'] = [hardware.neural.velocity]*6
    motion['joint_acceleration_limits_rad_s2'] = [hardware.neural.acceleration]*6
    t['obstacle_speed'] = hardware.safety.dynamic_speed_limit_m_s
    config['simulation_hardware_parameters'] = dict(
        neural_velocity_deg_s=hardware.neural.velocity_deg_s,
        neural_acceleration_deg_s2=hardware.neural.acceleration_deg_s2,
        precision_velocity_deg_s=hardware.precision.velocity_deg_s,
        precision_acceleration_deg_s2=hardware.precision.acceleration_deg_s2,
        obstacle_speed_m_s=t['obstacle_speed'],
        gate_input_normalization='saved_training_scales',
        gate_contract='verified_before_execution_adaptation',
        neural_steps=neural_steps,
        neural_duration_s=neural_steps*hardware.policy_dt_s,
        gate_input_horizon_steps=original_horizon,
        gate_remaining_time_after_training_horizon='clamped_to_zero',
        scene_reference_horizon_steps=original_horizon,
        plant='MuJoCo; parameter transfer test, not an identified physical robot',
        hardware_watchdogs_and_visual_perception=False,
        scene_certification='archived reference policy and servo; mover speed changed to 0.01 m/s',
    )
    if lqr_settings is not None:
        lqr_settings = replace(lqr_settings,
            enter_position_m=hardware.arrival_position_m,
            enter_orientation_rad=hardware.arrival_orientation_rad,
            refinement_steps=hardware.lqr.steps,
            precision_position_m=hardware.lqr.position_m,
            precision_orientation_rad=hardware.lqr.orientation_rad,
            precision_hold_steps=hardware.lqr.hold_steps,
            max_joint_increment_rad=np.deg2rad(hardware.lqr.max_increment_deg),
            precision_velocity_rad_s=hardware.precision.velocity,
            precision_acceleration_rad_s2=hardware.precision.acceleration)
    return lqr_settings
