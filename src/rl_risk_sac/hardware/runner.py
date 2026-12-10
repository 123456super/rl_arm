"""One live control loop and explicit task phases. No automatic robot recovery."""
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from .frames import finite_vector
from .lqr import HardwareLQR
from .policy import HardwarePolicy
from .scene import SceneSource


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class RunLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        # Never overwrite evidence from a previous hardware experiment.
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stream = (self.directory/'trace.jsonl').open('w', buffering=65536)

    def emit(self, kind, **data):
        self.stream.write(json.dumps(dict(kind=kind, **data), default=serializable, allow_nan=False)+'\n')
        if kind != 'servo':
            self.stream.flush()

    def finish(self, summary):
        try:
            (self.directory/'summary.json').write_text(json.dumps(summary, default=serializable, indent=2, allow_nan=False)+'\n')
        finally:
            self.stream.close()


class TaskPhases:
    def __init__(self, cfg):
        self.cfg = cfg
        self.phase = 'neural'
        self.neural_actions = self.lqr_actions = self.hold = 0
        self.neural_success = self.precision_success = False
        self.reason = None

    def boundary(self, position_error, orientation_error):
        c = self.cfg
        if not np.isfinite([position_error, orientation_error]).all() or min(position_error, orientation_error) < 0:
            raise ValueError('Invalid task errors')
        if self.phase == 'neural':
            pose = position_error <= c.arrival_position_m and orientation_error <= c.arrival_orientation_rad
            if self.neural_actions:
                self.hold = self.hold+1 if pose else 0
            if c.lqr.enabled and pose:
                self.neural_success = True
                self.phase, self.hold = 'lqr', 0
            elif self.neural_actions >= c.neural_steps:
                self.neural_success = self.hold >= c.final_hold_steps
                self.phase, self.reason = 'done', 'final_pose_hold' if self.neural_success else 'neural_budget'
        elif self.phase == 'lqr':
            pose = position_error <= c.lqr.position_m and orientation_error <= c.lqr.orientation_rad
            self.hold = self.hold+1 if pose else 0
            if self.hold >= c.lqr.hold_steps:
                self.precision_success = True
                self.phase, self.reason = 'done', 'precision_hold'
            elif self.lqr_actions >= c.lqr.steps:
                self.phase, self.reason = 'done', 'precision_budget'
        return self.phase

    def record_action(self):
        if self.phase == 'neural':
            self.neural_actions += 1
        elif self.phase == 'lqr':
            self.lqr_actions += 1
        else:
            raise RuntimeError('Cannot issue another action after task completion')


def feedback_log(f):
    return dict(controller_timestamp_s=f.timestamp, q_rad=f.q, qd_rad_s=f.qd,
                tcp_pose_m_rotvec_rad=f.tcp, speed_scaling=f.speed_scaling)


def run_task(cfg, mode, goal_data, scene_path, transport, log, *, execute=False, feedback=None):
    summary = dict(execute=execute, mode=mode, success=False, motion_started=False,
                   task_criterion='first_safe_pose_then_lqr' if cfg.lqr.enabled else 'final_pose_hold_at_horizon',
                   hardware_config=asdict(cfg), requested_goal=goal_data)
    policy = None
    phases = TaskPhases(cfg)
    began = None
    try:
        policy = HardwarePolicy(cfg, mode)
        source = SceneSource(scene_path, policy.frames, cfg)
        scene = source.read()
        policy.measured_scene.update(scene)
        # Gain synthesis is completed BEFORE uploading a robot program. This
        # is nominal controller design, not an offline scene rollout.
        lqr = HardwareLQR(cfg, policy.training_motion) if cfg.lqr.enabled else None
        f = transport.connect() if feedback is None else feedback
        # Loading gains and connecting may take longer than a camera frame.
        # Re-read measurements before constructing the reviewed preview.
        scene = source.read()
        policy.measured_scene.update(scene)
        initial = np.deg2rad(cfg.home_joint_deg)
        if np.max(np.abs(f.q-initial)) > np.deg2rad(cfg.safety.initial_joint_tolerance_deg):
            raise RuntimeError('Return to fixed training initial joints with the separate home command first')
        policy.set_goal(f, goal_data)
        measured = policy.inspect(f)
        summary.update(policy_manifest=policy.manifest, lqr_manifest=None if lqr is None else lqr.manifest,
            start=feedback_log(f), target_position_training_world_m=policy.goal[0],
            target_quaternion_training_world_xyzw=policy.goal[1],
            scene_mode=scene.mode, scene_topology=scene.topology)
        preview_action, preview_info = policy.decide(f, measured, 0)
        summary.update(preview_action_rad=preview_action, preview_action_deg=np.rad2deg(preview_action),
                       preview_policy=preview_info)
        log.emit('prepared', **summary)
        print(json.dumps(dict(event='prepared', execute=execute, mode=mode,
            target_m=policy.goal[0], speed_deg_s=cfg.neural.velocity_deg_s,
            acceleration_deg_s2=cfg.neural.acceleration_deg_s2,
            initial_action_deg=np.rad2deg(preview_action), lqr=cfg.lqr.enabled), default=serializable), flush=True)
        if not execute:
            summary['stop_reason'] = 'read_only_preview'
            return summary
        if feedback is not None:
            raise RuntimeError('Recorded feedback can never authorize live execution')
        # Preview must not count as an executed gate decision.
        policy.previous_mode = None
        scene = source.read()
        policy.measured_scene.update(scene)
        policy.inspect(transport.read())
        transport.arm(f.q)
        summary['motion_started'] = True
        began = time.monotonic()
        next_boundary = began
        next_scene = began
        last_tick = began
        target = f.q.copy()
        while True:
            period = transport.control.initPeriod()
            tick = time.monotonic()
            if tick-last_tick > cfg.safety.max_servo_lateness_s:
                raise RuntimeError('Servo loop stalled beyond the allowed interval')
            last_tick = tick
            if tick-next_boundary > cfg.safety.max_servo_lateness_s and tick >= next_boundary:
                raise RuntimeError('Control loop missed its policy deadline')
            f = transport.read()
            if tick >= next_scene:
                scene = source.read()
                policy.measured_scene.update(scene)
                next_scene = tick+1./30.
            measured = policy.inspect(f)
            if lqr:
                lqr.observe_velocity(f.qd, cfg.dt)
            if tick >= next_boundary:
                before = phases.phase
                phases.boundary(measured['position_error_m'], measured['orientation_error_rad'])
                if phases.phase == 'done':
                    break
                if before != phases.phase:
                    lqr.enter(policy.controller)
                    log.emit('handoff', elapsed_s=tick-began, neural_actions=phases.neural_actions,
                             position_error_m=measured['position_error_m'], orientation_error_rad=measured['orientation_error_rad'])
                if phases.phase == 'neural':
                    policy.pose_hold = phases.hold
                    action, info = policy.decide(f, measured, phases.neural_actions)
                    bound = float(policy.env.config['thesis']['joint_delta_limit_rad'])
                    if mode == 'gated':
                        bound += float(policy.env.config['thesis']['residual_joint_delta_limit_rad'])
                else:
                    action = lqr.action(policy, f, measured)
                    info = dict(gate_mode=None, gate_preference=None)
                    bound = np.deg2rad(cfg.lqr.max_increment_deg)
                action = finite_vector(action, 6, 'joint increment')
                if np.max(np.abs(action)) > bound+1e-7:
                    raise RuntimeError('Joint increment exceeds model action scale')
                lo, hi = policy.env.effective_joint_position_limits()
                target = np.clip(f.q+action, lo, hi)
                policy.controller.begin_policy_step(f.q, target, cfg.policy_dt_s)
                phases.record_action()
                log.emit('decision', elapsed_s=tick-began, phase=phases.phase,
                    neural_actions=phases.neural_actions, lqr_actions=phases.lqr_actions,
                    position_error_m=measured['position_error_m'], orientation_error_rad=measured['orientation_error_rad'],
                    action_rad=action, joint_target_rad=target, policy=info,
                    scene_sequence=scene.sequence, controller_history=policy.controller._state_snapshot())
                print(f"phase={phases.phase} actions=({phases.neural_actions},{phases.lqr_actions}) position={measured['position_error_m']*1000:.3f}mm orientation={measured['orientation_error_rad']:.5f}rad", flush=True)
                next_boundary += cfg.policy_dt_s
            if phases.phase == 'lqr':
                lqr.update_profile(policy.controller)
            command = policy.controller.command(f.q, target, cfg.dt)
            transport.send_velocity(command.velocity)
            elapsed = time.monotonic()-tick
            if elapsed > cfg.safety.max_servo_lateness_s:
                raise RuntimeError('Servo computation exceeded timing limit')
            log.emit('servo', elapsed_s=tick-began, phase=phases.phase, **feedback_log(f),
                command_velocity_rad_s=command.velocity, command_acceleration_rad_s2=command.acceleration,
                external_clearance_m=measured['external_clearance_m'], self_clearance_m=measured['self_clearance_m'],
                compute_s=elapsed)
            transport.control.waitPeriod(period)
            # A wall-clock bound remains active even if reference ticks slow.
            budget = cfg.neural_steps*cfg.policy_dt_s+(cfg.lqr.steps*cfg.policy_dt_s if lqr else 0.)
            if time.monotonic()-began > budget+cfg.safety.max_servo_lateness_s:
                raise TimeoutError('Overall live task budget exhausted')
        def braking_emit(bf, v):
            # Continue reading CURRENT obstacle measurements and checking
            # geometry while performing the planned deceleration.
            bs = source.read()
            policy.measured_scene.update(bs)
            policy.inspect(bf)
            log.emit('servo', elapsed_s=time.monotonic()-began, phase='braking',
                     **feedback_log(bf), command_velocity_rad_s=v)
        transport.brake(braking_emit)
        f = transport.read()
        measured = policy.inspect(f)
        pose = measured['position_error_m'] <= (cfg.lqr.position_m if lqr else cfg.arrival_position_m)
        pose &= measured['orientation_error_rad'] <= (cfg.lqr.orientation_rad if lqr else cfg.arrival_orientation_rad)
        summary.update(stop_reason=phases.reason, neural_success=phases.neural_success,
            precision_success=phases.precision_success,
            success=bool(pose and (phases.precision_success if lqr else phases.neural_success)),
            final_position_error_m=measured['position_error_m'], final_orientation_error_rad=measured['orientation_error_rad'],
            neural_actions=phases.neural_actions, lqr_actions=phases.lqr_actions,
            final=feedback_log(f), elapsed_s=time.monotonic()-began)
        return summary
    except BaseException as exc:
        summary.update(error=repr(exc), stop_reason='fault', neural_success=phases.neural_success,
                       precision_success=phases.precision_success, success=False)
        log.emit('fault', error=repr(exc), phase=phases.phase)
        raise
    finally:
        # Stop the real robot before shutting down inference or writing files.
        cleanup_errors = transport.close()
        if cleanup_errors:
            summary.update(cleanup_errors=cleanup_errors, success=False)
        if policy:
            policy.close()
        log.finish(summary)


def run_home(cfg, transport, log, *, execute=False, scene_path=None):
    summary = dict(execute=execute, mode='home', success=False, hardware_config=asdict(cfg))
    observer = None
    try:
        observer = HardwarePolicy(cfg, 'base')
        source = SceneSource(scene_path, observer.frames, cfg)
        scene = source.read()
        if any(o.dynamic for o in scene.obstacles):
            raise ValueError('Home uses a reviewed static workspace; dynamic task is a separate command')
        observer.measured_scene.update(scene)
        f = transport.connect()
        observer.geometry_guard(f)
        target = np.deg2rad(cfg.home_joint_deg)
        summary.update(start=feedback_log(f), target_joint_deg=list(cfg.home_joint_deg))
        log.emit('prepared_home', **summary)
        print(json.dumps(dict(target_joint_deg=list(cfg.home_joint_deg), execute=execute,
                              velocity_deg_s=cfg.home.velocity_deg_s, acceleration_deg_s2=cfg.home.acceleration_deg_s2)), flush=True)
        if not execute:
            summary['stop_reason'] = 'read_only_preview'
            return summary
        transport.arm(f.q)
        def home_emit(bf, v):
            observer.measured_scene.update(source.read())
            observer.geometry_guard(bf)
            log.emit('servo', phase='home', **feedback_log(bf))
        final = transport.home(target, home_emit)
        summary.update(success=True, stop_reason='home_reached', final=feedback_log(final))
        return summary
    except BaseException as exc:
        summary.update(error=repr(exc), stop_reason='fault')
        raise
    finally:
        errors = transport.close()
        if errors:
            summary.update(cleanup_errors=errors, success=False)
        if observer:
            observer.close()
        log.finish(summary)
