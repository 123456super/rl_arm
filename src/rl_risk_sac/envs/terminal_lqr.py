"""Optional deployment-only local LQR over the existing bounded servo chain.

The discrete plant is differentiated in an independent MuJoCo world. Its state
includes the actual velocity and the three velocity histories used by the
Butterworth/blending controller. Safety previews never advance the live world.
This is a local numerical design, not a global convergence/safety certificate.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import yaml
from scipy.linalg import solve_discrete_are
from scipy.spatial.transform import Rotation

from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.envs.thesis_scene_replay import _LOCAL_FIELDS


@dataclass(frozen=True)
class TerminalLQRSettings:
    enter_position_m: float = .005
    enter_orientation_rad: float = .05
    refinement_steps: int = 20
    exit_position_m: float = .020
    exit_clearance_m: float = .005
    self_clearance_m: float = .005
    max_joint_increment_rad: float = .017453292519943295
    max_ik_displacement_rad: float = .15
    ik_position_tolerance_m: float = .00005
    ik_orientation_tolerance_rad: float = .0002
    precision_position_m: float = .001
    precision_orientation_rad: float = .003490658503988659
    precision_hold_steps: int = 5
    preview_steps: int = 2
    finite_difference_rad: float = .0001
    position_weight: float = 1000.
    velocity_weight: float = 10.
    controller_weight: float = .1
    action_weight: float = 1.
    servo_position_tolerance_rad: float = 1.e-7
    retry_cooldown_steps: int = 5
    precision_velocity_rad_s: float = 0.
    precision_acceleration_rad_s2: float = 0.

    def __post_init__(self):
        integers = {'precision_hold_steps', 'preview_steps', 'retry_cooldown_steps',
                    'refinement_steps'}
        for name, value in asdict(self).items():
            if name in {'precision_velocity_rad_s', 'precision_acceleration_rad_s2'} and value == 0:
                continue
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'terminal LQR {name} must be finite and positive')
            if name in integers and not isinstance(value, (int, np.integer)):
                raise ValueError(f'terminal LQR {name} must be an integer')
        if self.exit_position_m <= self.enter_position_m:
            raise ValueError('terminal LQR exit position must exceed entry position')
        if self.precision_position_m >= self.enter_position_m:
            raise ValueError('terminal LQR precision position must be tighter than entry')
        if self.precision_orientation_rad >= self.enter_orientation_rad:
            raise ValueError('terminal LQR precision orientation must be tighter than entry')
        if self.refinement_steps < self.precision_hold_steps:
            raise ValueError('terminal LQR refinement must allow the precision hold')
        if bool(self.precision_velocity_rad_s) != bool(self.precision_acceleration_rad_s2):
            raise ValueError('precision velocity and acceleration must be set together')


def load_terminal_lqr_settings(path=None):
    if path is None:
        return TerminalLQRSettings()
    with Path(path).open(encoding='utf-8') as stream:
        return TerminalLQRSettings(**(yaml.safe_load(stream) or {}))


LQR_INFO_KEYS = (
    'terminal_lqr_active', 'terminal_lqr_reason', 'terminal_lqr_entries',
    'terminal_lqr_exits', 'terminal_lqr_rejections', 'terminal_lqr_precision_hold',
    'terminal_lqr_precision_success', 'terminal_lqr_pole_radius',
    'terminal_lqr_seconds', 'terminal_lqr_preview_clearance_m',
    'terminal_lqr_executed_action',
    'terminal_lqr_task_success', 'terminal_lqr_task_hold',
    'terminal_lqr_task_horizon', 'terminal_lqr_refining',
    'terminal_lqr_handoff_step',
)


def controller_state(env, goal):
    q, qdot = env.robot.joint_state_exact()
    c = env.motion_controller
    return np.r_[q-goal, qdot, c.previous_velocity,
                 c.previous_policy_velocity, c.previous_filtered_velocity]


def local_gain(transition, settings):
    """Central differences of the complete one-decision execution map."""
    n, m, eps = 30, 6, settings.finite_difference_rad
    zero, control = np.zeros(n), np.zeros(m)
    offset = transition(zero, control)
    if np.max(np.abs(offset)) > 1.e-5:
        raise ValueError('terminal LQR nominal state is not an equilibrium')
    a, b = np.empty((n, n)), np.empty((n, m))
    for matrix, size, is_state in ((a, n, True), (b, m, False)):
        for j in range(size):
            delta = np.zeros(size); delta[j] = eps
            plus = transition(delta, control) if is_state else transition(zero, delta)
            minus = transition(-delta, control) if is_state else transition(zero, -delta)
            matrix[:, j] = (plus-minus)/(2*eps)
    q = np.diag(np.r_[np.full(6, settings.position_weight),
                      np.full(6, settings.velocity_weight),
                      np.full(18, settings.controller_weight)])
    r = np.eye(m)*settings.action_weight
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r+b.T@p@b, b.T@p@a)
    radius = float(np.max(np.abs(np.linalg.eigvals(a-b@gain))))
    if not np.isfinite(gain).all() or radius >= 1.:
        raise ValueError('terminal LQR linear closed loop is not Schur stable')
    return gain, radius, a, b


class TerminalLQR:
    def __init__(self, env, settings=TerminalLQRSettings()):
        if env.motion_controller is None or not env.bounded_joint_motion_enabled:
            raise ValueError('terminal LQR requires the bounded joint motion controller')
        if env.config['thesis']['action_mode'] != 'joint_delta':
            raise ValueError('terminal LQR requires joint_delta actions')
        self.live, self.settings = env, settings
        self.branch = None
        self.neural_velocity_limits = env.motion_controller.velocity_limits.copy()
        self.neural_acceleration_limits = env.motion_controller.acceleration_limits.copy()
        self.reset()

    def reset(self):
        if self.settings.precision_velocity_rad_s:
            self.live.motion_controller.velocity_limits = self.neural_velocity_limits.copy()
            self.live.motion_controller.acceleration_limits = self.neural_acceleration_limits.copy()
            self.live.motion_controller.precision_acceleration_limits = None
        self.active = False
        self.goal = self.gain = None
        self.model_a = self.model_b = None
        self.entries = self.exits = self.rejections = self.hold = 0
        self.pole_radius = 0.
        self.next_attempt = 0
        self.collision_seen = False
        self.failure_seen = False
        self.task_horizon = int(self.live.horizon)
        self.task_hold = 0
        self.task_success = self.task_completed = False
        self.handoff_step = -1

    def close(self):
        if self.branch is not None:
            self.branch.close()
            self.branch = None

    def _sync(self):
        """Copy a GUI/headless live scene, including controller/dynamic history."""
        if self.branch is None:
            from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
            cfg = deepcopy(self.live.config)
            cfg['device_selection']['print_summary'] = False
            self.branch = ThesisHomotopyEnv(cfg)
        source = copy(sim._world(self.live.client_id))
        source.gui = False
        source.viewer = source.renderer = None
        # Passive viewer threads own locks and belong only to the live GUI.
        # Clearing the viewer handle alone still leaves them in the snapshot.
        source.viewer_threads = []
        source.snapshots = {}
        source.servo_configuration = None
        target = deepcopy(source)
        sim._worlds[self.branch.client_id] = target
        state = {k: v for k, v in vars(self.live).items()
                 if k not in _LOCAL_FIELDS and not k.startswith('_visualization_')}
        vars(self.branch).update(deepcopy(state))
        self.branch.contract = deepcopy(self.live.contract)
        self.branch.contract.terminate_on_success = False
        self.branch.horizon = max(self.live.horizon,
                                 self.live.step_count+self.settings.preview_steps+1)
        self.branch._scene_reference_callback = None
        self.branch.motion_controller.position_tolerance = self.settings.servo_position_tolerance_rad
        self.branch.set_training_diagnostics('full')
        # Causal constant-velocity prediction; do not use hidden future phases
        # or the scene generator's future crossing/collision timestamps.
        for i in np.flatnonzero(self.live.obstacle_dynamic_mask):
            v = self.live._tracked_obstacle_velocity(i).astype(np.float64)
            speed = float(np.linalg.norm(v))
            self.branch.dynamic_motion_angular_frequencies[i] = 0.
            self.branch.dynamic_motion_amplitudes[i] = speed
            self.branch.dynamic_motion_directions[i] = v/max(speed, 1.e-12)
            self.branch.dynamic_motion_centers[i] = (self.live.obstacle_positions[i]
                                                   -v*self.live.dynamic_motion_time)
        return self.branch

    def _errors(self):
        position, quat = self.live.robot.end_effector_pose()
        rotation = Rotation.from_quat(self.live.goal_quaternion)*Rotation.from_quat(quat).inv()
        _, v = self.live.robot.joint_state_exact()
        return (float(np.linalg.norm(position-self.live.goal_position)),
                float(np.linalg.norm(rotation.as_rotvec())), float(np.max(np.abs(v))))

    @staticmethod
    def _clearance(env):
        external = float(np.min(env._mesh_link_clearances(
            query_distance=.2, include_mounting_plane=True), initial=.2))
        self_gap = float(env._self_geometry().distance_min)
        contact = any(env._collision_events().values())
        return external, self_gap, contact

    def _design(self):
        branch = self._sync()
        if self.settings.precision_velocity_rad_s:
            # Differentiate the final precision regime, not the transient
            # braking regime copied from the live controller.
            branch.motion_controller.acceleration_limits[:] = self.settings.precision_acceleration_rad_s2
            branch.motion_controller.precision_acceleration_limits = None
        q, _ = branch.robot.joint_state_exact()
        lo, hi = branch.effective_joint_position_limits()
        goal = np.asarray(sim.calculateInverseKinematics(branch.robot_id,
            branch.robot.tool_link_id, branch.goal_position, branch.goal_quaternion,
            lowerLimits=lo, upperLimits=hi, restPoses=q, maxNumIterations=300,
            residualThreshold=1.e-8, physicsClientId=branch.client_id))
        if (not np.isfinite(goal).all() or np.max(np.abs(goal-q)) > self.settings.max_ik_displacement_rad
                or np.any(goal <= lo+1.e-4) or np.any(goal >= hi-1.e-4)):
            raise ValueError('terminal LQR IK is outside the current local branch')
        branch._set_joint_state(goal)
        position, quat = branch.robot.end_effector_pose()
        angle = (Rotation.from_quat(branch.goal_quaternion)*Rotation.from_quat(quat).inv()).magnitude()
        if (np.linalg.norm(position-branch.goal_position) > self.settings.ik_position_tolerance_m
                or angle > self.settings.ik_orientation_tolerance_rad):
            raise ValueError('terminal LQR IK did not reach the goal pose')
        # Linearize free motion at this local equilibrium. Real scene contacts
        # and distance constraints are retained in the separate action preview.
        branch.simple_reaching_mode = True
        branch.target_scenes_enabled = False
        branch.obstacle_dynamic_mask[:] = False
        branch.goal_joint_positions = goal.copy()
        world = sim._world(branch.client_id)
        world.model.geom_contype[:] = 0
        world.model.geom_conaffinity[:] = 0
        def transition(x, action):
            mujoco.mj_resetData(world.model, world.data)
            world.dirty = True
            branch._set_joint_state(goal+x[:6], x[6:12])
            branch.motion_controller.reset()
            for name, values in zip(('previous_velocity', 'previous_policy_velocity',
                                     'previous_filtered_velocity'), np.split(x[12:], 3)):
                setattr(branch.motion_controller, name, values.copy())
            branch.step_count = branch.success_hold_count = 0
            branch.step(action.astype(np.float32), _base_validation=True)
            return controller_state(branch, goal)
        gain, radius, self.model_a, self.model_b = local_gain(transition, self.settings)
        self.goal, self.gain, self.pole_radius = goal, gain, radius

    def _action(self, env):
        raw = -self.gain@controller_state(env, self.goal)
        bound = min(self.settings.max_joint_increment_rad,
                    float(env.config['thesis']['joint_delta_limit_rad']))
        action = np.clip(raw, -bound, bound)
        q, _ = env.robot.joint_state_exact()
        lo, hi = env.effective_joint_position_limits()
        return (np.clip(q+action, lo, hi)-q).astype(np.float32)

    def select(self, fallback):
        s = self.settings
        selected = np.asarray(fallback, dtype=np.float32).copy()
        if not self.task_success:
            self.active = False
            return selected, 'waiting_task_success', .2
        # Once the neural approach succeeds, its output is no longer used.
        # Rejected LQR candidates fall back to a zero increment, not the policy.
        selected.fill(0.)
        position, orientation, _ = self._errors()
        limit = 'exit' if self.active else 'enter'
        eligible = position <= getattr(s, limit+'_position_m')
        if not self.active:
            eligible = eligible and orientation <= s.enter_orientation_rad
        reason, preview_min = 'outside_entry', .2
        if (self.failure_seen or self.collision_seen or self.live.obstacle_contact_seen
                or self.live.environment_contact_seen):
            eligible = False
            reason = 'collision_history'
        if eligible and self.live.step_count >= self.next_attempt:
            _, _, contact = self._clearance(self.live)
            eligible = not contact
            reason = 'collision'
            self.collision_seen = self.collision_seen or contact
            if eligible:
                try:
                    if self.gain is None:
                        self._design()
                except (ValueError, np.linalg.LinAlgError) as error:
                    reason = 'design_rejected: '+str(error)
                    eligible = False
                if eligible:
                    branch = self._sync()
                    candidate = self._action(self.live)
                    preview_min = .2
                    for step in range(s.preview_steps):
                        result = branch.step(candidate if step == 0 else self._action(branch))
                        info = result[-1]
                        preview_min = min(preview_min, float(info['swept_d_min']))
                        _, self_gap, contact = self._clearance(branch)
                        if (contact or info['collision'] or info['joint_limit']
                                or self_gap < s.self_clearance_m
                                or preview_min < s.exit_clearance_m):
                            eligible = False
                            break
                    reason = 'lqr' if eligible else 'preview_rejected'
                    if eligible:
                        selected = candidate
                if not eligible:
                    self.rejections += 1
                    self.next_attempt = self.live.step_count+s.retry_cooldown_steps
        elif eligible:
            eligible = False
            reason = 'cooldown'
        if eligible and not self.active:
            self.entries += 1
        elif not eligible and self.active:
            self.exits += 1
            reason = 'exit_'+reason
        self.active = bool(eligible)
        return selected, reason, preview_min

    def step(self, action, **kwargs):
        started = perf_counter()
        if self.task_success and self.settings.precision_velocity_rad_s:
            c = self.live.motion_controller
            c.velocity_limits[:] = self.settings.precision_velocity_rad_s
            c.precision_acceleration_limits = np.full(6, self.settings.precision_acceleration_rad_s2)
        selected, reason, preview = self.select(action)
        selection_seconds = perf_counter()-started
        controller = self.live.motion_controller
        tolerance = controller.position_tolerance
        try:
            if self.active:
                controller.position_tolerance = self.settings.servo_position_tolerance_rad
            result = self.live.step(selected, **kwargs)
        finally:
            controller.position_tolerance = tolerance
        info = dict(result[-1])
        self.collision_seen = self.collision_seen or bool(info['collision'])
        self.failure_seen = self.failure_seen or self.collision_seen or bool(info['joint_limit'])
        observation, reward, cost, terminated, truncated, _ = result
        if not self.task_completed:
            task_pose = (not self.failure_seen
                         and info['goal_error_norm'] <= self.settings.enter_position_m
                         and info['orientation_error_norm'] <= self.settings.enter_orientation_rad)
            self.task_hold = self.task_hold+1 if task_pose else 0
            if task_pose or self.failure_seen or terminated or truncated:
                self.task_completed = True
                self.task_success = bool(task_pose)
                if self.task_success:
                    self.handoff_step = int(self.live.step_count)
        refining = bool(self.task_success and not self.failure_seen
                        and self.live.step_count < self.handoff_step+self.settings.refinement_steps)
        if refining:
            # The neural approach stops on its first successful pose. Keep
            # the original horizon for pre-handoff policy/gate features.
            terminated = truncated = False
        elif self.task_success:
            terminated = bool(self.failure_seen)
            truncated = not terminated
        pose = (self.task_success and self.live.step_count > self.handoff_step
                and not self.failure_seen
                and info['goal_error_norm'] <= self.settings.precision_position_m
                and info['orientation_error_norm'] <= self.settings.precision_orientation_rad)
        self.hold = self.hold+1 if pose else 0
        info.update(terminal_lqr_active=self.active, terminal_lqr_reason=reason,
            terminal_lqr_entries=self.entries, terminal_lqr_exits=self.exits,
            terminal_lqr_rejections=self.rejections, terminal_lqr_precision_hold=self.hold,
            terminal_lqr_precision_success=self.hold >= self.settings.precision_hold_steps,
            terminal_lqr_pole_radius=self.pole_radius, terminal_lqr_seconds=selection_seconds,
            terminal_lqr_preview_clearance_m=preview, terminal_lqr_executed_action=selected.tolist(),
            terminal_lqr_task_success=self.task_success, terminal_lqr_task_hold=self.task_hold,
            terminal_lqr_task_horizon=self.task_horizon, terminal_lqr_refining=refining,
            terminal_lqr_handoff_step=self.handoff_step)
        return observation, reward, cost, terminated, truncated, info
