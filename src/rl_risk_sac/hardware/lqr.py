"""Hardware nominal-model LQR; no MuJoCo plant or saved simulator gains.

The model combines the real 125 Hz reference generator with a declared nominal
velocity lag. Actual measured TCP errors update a local joint reference through
the robot Jacobian. This is a locally constrained regulator, not a hardware
stability certificate or an identified model.
"""
import numpy as np
from rl_risk_sac.envs.joint_motion_controller import BoundedJointMotionController
from rl_risk_sac.envs.terminal_lqr import TerminalLQRSettings, local_gain


def controller_for(profile, motion):
    smoothing = motion['trajectory_smoothing']
    return BoundedJointMotionController(
        joint_velocity_limits=np.full(6, profile.velocity),
        joint_acceleration_limits=np.full(6, profile.acceleration),
        position_gain=motion['position_gain_s_inv'], position_tolerance=1e-7,
        trajectory_smoothing_enabled=smoothing['enabled'],
        butterworth_cutoff_hz=smoothing['butterworth_cutoff_hz'],
        quintic_blend_duration_s=smoothing['quintic_blend_duration_s'])


def nominal_transition(cfg, motion):
    c = controller_for(cfg.precision, motion)
    updates = round(cfg.policy_dt_s/cfg.dt)
    alpha = 1.-np.exp(-cfg.dt/cfg.lqr.nominal_velocity_lag_s)

    def transition(x, increment):
        x = np.asarray(x, dtype=float)
        q, velocity = x[:6].copy(), x[6:12].copy()
        c.reset()
        c.previous_velocity = x[12:18].copy()
        c.previous_policy_velocity = x[18:24].copy()
        c.previous_filtered_velocity = x[24:30].copy()
        target = q+increment
        c.begin_policy_step(q, target, cfg.policy_dt_s)
        for _ in range(updates):
            reference = c.command(q, target, cfg.dt).velocity.astype(float)
            velocity += alpha*(reference-velocity)
            q += cfg.dt*velocity
        return np.r_[q, velocity, c.previous_velocity,
                     c.previous_policy_velocity, c.previous_filtered_velocity]
    return transition


class HardwareLQR:
    def __init__(self, cfg, motion):
        self.cfg = cfg
        settings = TerminalLQRSettings()
        self.gain, self.radius, self.a, self.b = local_gain(nominal_transition(cfg, motion), settings)
        self.manifest = dict(model='nominal_speedJ_velocity_lag_plus_125Hz_reference_generator',
            velocity_lag_s=cfg.lqr.nominal_velocity_lag_s,
            policy_dt_s=cfg.policy_dt_s, state_dim=30, nominal_pole_radius=self.radius,
            identified_on_robot=False, simulator_gain_reused=False,
            target='local_joint_reference_from_measured_TCP_error',
            velocity_feedback_filter_hz=3.)
        self.filtered_velocity = np.zeros(6)
        self.entered = False
        self.ready = False

    def observe_velocity(self, velocity, dt):
        alpha = 1.-np.exp(-2*np.pi*3.*dt)
        self.filtered_velocity += alpha*(velocity-self.filtered_velocity)

    def enter(self, controller):
        # Do not reset velocity, acceleration, blend or filter histories.
        self.entered = True
        controller.velocity_limits[:] = self.cfg.precision.velocity
        # During deceleration into the lower speed envelope, retain the
        # normal acceleration bound. command() moves continuously from its
        # previous reference even when that reference exceeds the new limit.
        controller.acceleration_limits[:] = self.cfg.neural.acceleration
        controller.position_tolerance = 1e-7

    def update_profile(self, controller):
        self.ready = np.max(np.abs(controller.previous_velocity)) <= self.cfg.precision.velocity+1e-7
        controller.acceleration_limits[:] = (self.cfg.precision.acceleration if self.ready
                                             else self.cfg.neural.acceleration)

    def action(self, policy, feedback, measured):
        if not self.entered:
            raise RuntimeError('LQR has not received a valid neural handoff')
        if measured['position_error_m'] > self.cfg.lqr.max_position_error_m:
            raise RuntimeError('LQR left its local position region')
        jacobian = policy.env.robot.end_effector_jacobian().astype(float)
        error = np.r_[measured['position_error'], measured['orientation_error']]
        damping = self.cfg.lqr.jacobian_damping
        dq = jacobian.T@np.linalg.solve(jacobian@jacobian.T+damping**2*np.eye(6), error)
        if not np.isfinite(dq).all() or np.max(np.abs(dq)) > self.cfg.lqr.max_local_joint_displacement_rad:
            raise RuntimeError('LQR local joint reference is outside the allowed branch')
        local_goal = feedback.q+dq
        lower, upper = policy.env.effective_joint_position_limits()
        if np.any(local_goal <= lower) or np.any(local_goal >= upper):
            raise RuntimeError('LQR local reference violates joint limits')
        c = policy.controller
        state = np.r_[-dq, self.filtered_velocity, c.previous_velocity,
                      c.previous_policy_velocity, c.previous_filtered_velocity]
        bound = np.deg2rad(self.cfg.lqr.max_increment_deg)
        action = np.clip(-self.gain@state, -bound, bound)
        return np.clip(feedback.q+action, lower, upper)-feedback.q
