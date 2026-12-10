#!/usr/bin/env python3
"""Fixed, supervised S0 hardware trial: +20 mm Z, same orientation, <=50 decisions.

Default is read-only preview. --execute uploads the RTDE control program.
Run with the training Python and add the separate ur5 venv site-packages to
PYTHONPATH for ur_rtde; neither environment needs to be modified.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import signal
import socket
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ur5_status import dashboard_status, robot_address
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import pose_error, PLANE_CLEARANCE_SCALE_M
from rl_risk_sac.tasks.s0_reaching import build_s0_observation

CHECKPOINT = Path('outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100/s0_base.pt')
INITIAL = np.deg2rad([60., -90., 90., -90., -90., -120.])
DT, POLICY_DT, MAX_STEPS = .008, .4, 50
SPEED, ACCELERATION = np.deg2rad([5., 5.])


def primary_tcp(ip: str) -> dict:
    """Receive Cartesian Info only; send no bytes to the Primary interface."""
    def exact(sock, size):
        data = bytearray()
        while len(data) < size:
            chunk = sock.recv(size-len(data))
            if not chunk:
                raise ConnectionError('Primary interface disconnected')
            data.extend(chunk)
        return data
    with socket.create_connection((ip, 30001), timeout=3.) as sock:
        sock.settimeout(3.)
        until = time.monotonic()+4.
        while time.monotonic() < until:
            size = struct.unpack('!I', exact(sock, 4))[0]
            if not 5 <= size <= 100000:
                raise RuntimeError('Invalid Primary packet size')
            packet = exact(sock, size-4)
            if packet[0] != 16:
                continue
            offset = 1
            while offset < len(packet):
                length, kind = struct.unpack_from('!IB', packet, offset)
                if length < 5 or offset+length > len(packet):
                    raise RuntimeError('Invalid Primary subpackage')
                if kind == 4:
                    if length < 101:
                        raise RuntimeError('Cartesian Info lacks TCP offset')
                    values = struct.unpack_from('!12d', packet, offset+5)
                    return {'pose': list(values[:6]), 'offset': list(values[6:])}
                offset += length
    raise RuntimeError('No Cartesian Info received')


class CoordinateMap:
    """UR Base / active zero TCP -> training world / wrist_3_link."""
    def __init__(self):
        root = ET.parse('assets/robots/universal_robots/ur_models/ur5.urdf').getroot()
        def rotation(name):
            joint = root.find(f"joint[@name='{name}']")
            if joint is None:
                raise ValueError(f'Missing URDF transform {name}')
            origin = joint.find('origin')
            if not np.allclose([float(x) for x in origin.get('xyz', '0 0 0').split()], 0.):
                raise ValueError('Unexpected translated tool transform')
            return Rotation.from_euler('xyz', [float(x) for x in origin.get('rpy').split()])
        self.base = rotation('base_link-base_fixed_joint')
        self.tool_to_wrist = (rotation('wrist_3-flange')*rotation('flange-tool0')).inv()

    def pose(self, tcp, quaternion_reference):
        tcp = np.asarray(tcp, dtype=np.float64)
        if tcp.shape != (6,) or not np.isfinite(tcp).all():
            raise ValueError('Invalid actual TCP pose')
        position = self.base.apply(tcp[:3])
        quaternion = (self.base*Rotation.from_rotvec(tcp[3:])*self.tool_to_wrist).as_quat()
        # Match the quaternion signs the saved policy saw during training.
        if np.dot(quaternion, quaternion_reference) < 0:
            quaternion *= -1
        return position, quaternion


class BaseTrial:
    def __init__(self):
        torch.set_num_threads(1)
        payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
        cfg = deepcopy(payload['config'])
        cfg['device'] = 'cpu'
        motion = cfg['thesis']['joint_motion_controller']
        motion['joint_velocity_limits_rad_s'] = [float(SPEED)]*6
        motion['joint_acceleration_limits_rad_s2'] = [float(ACCELERATION)]*6
        if cfg['thesis']['stage'] != 's0' or cfg['thesis']['control_dt'] != POLICY_DT:
            raise ValueError('Wrong policy or decision interval')
        self.env = ThesisHomotopyEnv(cfg)
        self.env.configure_episode('none', terminate_on_success=False)
        self.env.reset(seed=41001)  # Initialise FK and plane queries; no rollout.
        self.agent = ThesisPPOAgent(29, 6, cfg)
        load_policy_for_evaluation(self.agent, payload['agent'])
        self.agent.actor.eval()
        self.frames = CoordinateMap()
        self.goal_sign = self.env.goal_quaternion.copy()
        self.goal_position = self.goal_quaternion = None
        # Warm up only the network, without any robot commands.
        self.agent.predict_base_actions(np.zeros((1, 29), dtype=np.float32))

    def observation(self, q, qd, tcp):
        self.env._set_joint_state(q, qd)
        nominal_position, nominal_quaternion = self.env.robot.end_effector_pose()
        position, quaternion = self.frames.pose(tcp, nominal_quaternion)
        if np.linalg.norm(position-nominal_position) > .008 or (Rotation.from_quat(quaternion).inv()*Rotation.from_quat(nominal_quaternion)).magnitude() > .05:
            raise RuntimeError('TCP / joint FK mismatch exceeds trial tolerance')
        if self.goal_position is None:
            self.start_position = position.copy()
            self.start_quaternion = quaternion.copy()
            self.goal_position = position+np.array([0., 0., .020])
            self.goal_quaternion = quaternion.copy()
            if np.dot(self.goal_quaternion, self.goal_sign) < 0:
                self.goal_quaternion *= -1
        pe, oe = pose_error(self.goal_position, self.goal_quaternion, position, quaternion)
        plane = self.env._plane_geometry()
        if plane is None:
            raise RuntimeError('Missing training plane features')
        if float(plane.distance_min) < .03 or float(self.env._self_geometry().distance_min) < .005 or any(self.env._collision_events().values()):
            raise RuntimeError('Robot geometry violates trial clearances')
        obs = build_s0_observation(
            q=q, ee_position=position, ee_quaternion=quaternion,
            goal_position=self.goal_position, goal_quaternion=self.goal_quaternion,
            position_error=pe, orientation_error=oe,
            plane_features=plane.distances[1:]/PLANE_CLEARANCE_SCALE_M,
            reference_point_offset_m=self.env.reference_point_offset_m,
        )
        return obs, float(np.linalg.norm(pe)), float(np.linalg.norm(oe))

    def action(self, obs):
        action = self.agent.predict_base_actions(obs[None, :])[0].astype(np.float64)
        if action.shape != (6,) or not np.isfinite(action).all() or np.max(np.abs(action)) > np.deg2rad(3.)+1e-7:
            raise RuntimeError('Invalid Base joint increment')
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trial = BaseTrial()
    receiver = control = None
    record = {'execute': args.execute, 'checkpoint': str(CHECKPOINT),
              'speed_deg_s': 5., 'acceleration_deg_s2': 5.,
              'policy_dt_s': POLICY_DT, 'servo_dt_s': DT,
              'max_decisions': MAX_STEPS, 'decisions': [], 'samples': []}
    motion_started = False
    try:
        dashboard = dashboard_status(args.ip, 3.)['responses']
        if dashboard['get robot model'] != 'UR5' or dashboard['running'] != 'Program running: false':
            raise RuntimeError('Wrong robot or another program is running')
        tcp_info = primary_tcp(args.ip)
        if not np.allclose(tcp_info['offset'], 0., atol=1e-8):
            raise RuntimeError('Trial requires the verified zero TCP offset')
        import rtde_receive
        receiver = rtde_receive.RTDEReceiveInterface(args.ip, 125.)
        timestamp = receiver.getTimestamp()
        time.sleep(.2)
        if receiver.getTimestamp() <= timestamp or receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1:
            raise RuntimeError('Robot is not ready / state is stale')
        q0 = np.asarray(receiver.getActualQ())
        if np.max(np.abs(q0-INITIAL)) > np.deg2rad(.1):
            raise RuntimeError('Robot is not at the fixed training initial joints')
        # The user confirmed small unloaded J6 dither as a known baseline.
        if np.max(np.abs(receiver.getTargetQd())) > np.deg2rad(.1):
            raise RuntimeError('Robot is receiving another motion target')
        obs, pe, oe = trial.observation(q0, receiver.getActualQd(), receiver.getActualTCPPose())
        action = trial.action(obs)
        record.update(start_q_rad=q0.tolist(), start_position=trial.start_position.tolist(),
                      start_quaternion=trial.start_quaternion.tolist(),
                      goal_position=trial.goal_position.tolist(),
                      goal_quaternion=trial.goal_quaternion.tolist(),
                      preview_action_rad=action.tolist(), tcp_info=tcp_info)
        print(json.dumps({k: v for k, v in record.items() if k not in ('samples', 'decisions')}, ensure_ascii=False), flush=True)
        if not args.execute:
            return

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        import rtde_control
        control = rtde_control.RTDEControlInterface(args.ip, 125.)
        if not control.setWatchdog(10.):
            raise RuntimeError('Could not enable controller communication watchdog')
        if np.max(np.abs(np.asarray(receiver.getActualQ())-q0)) > np.deg2rad(.1):
            raise RuntimeError('Starting joints changed before execution')
        if not np.allclose(control.getTCPOffset(), 0., atol=1e-8):
            raise RuntimeError('TCP offset changed')
        controller = trial.env.motion_controller
        controller.reset()  # Start reference velocity at zero, not noisy dither.
        begin = time.monotonic()
        next_policy = begin
        last_watchdog = begin
        last_fresh = begin
        last_timestamp = receiver.getTimestamp()
        target = q0.copy()
        count = 0
        while True:
            period = control.initPeriod()
            now = time.monotonic()
            if now-begin >= MAX_STEPS*POLICY_DT:
                record['stop_reason'] = 'time_budget'
                break
            timestamp = receiver.getTimestamp()
            if timestamp > last_timestamp:
                last_timestamp, last_fresh = timestamp, now
            if now-last_fresh > .1 or receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1:
                raise RuntimeError('Stale feedback or robot safety state changed')
            q = np.asarray(receiver.getActualQ())
            qd = np.asarray(receiver.getActualQd())
            tcp = receiver.getActualTCPPose()
            if not np.isfinite(q).all() or not np.isfinite(qd).all() or np.max(np.abs(qd)) > np.deg2rad(6.):
                raise RuntimeError('Invalid feedback / measured speed exceeds 6 deg/s')
            if np.max(np.abs(q-q0)) > np.deg2rad(8.) or np.max(np.abs(q)) > 2*np.pi-.02:
                raise RuntimeError('Joint excursion exceeds small-motion trial bounds')
            position, quat = trial.frames.pose(tcp, trial.start_quaternion)
            if np.linalg.norm(position-trial.start_position) > .05 or (Rotation.from_quat(trial.start_quaternion).inv()*Rotation.from_quat(quat)).magnitude() > .15:
                raise RuntimeError('TCP left the small-motion trial bounds')
            if now >= next_policy:
                obs, pe, oe = trial.observation(q, qd, tcp)
                if pe <= .005 and oe <= .05:
                    record['stop_reason'] = 'pose_threshold'
                    break
                if count >= MAX_STEPS:
                    record['stop_reason'] = 'decision_budget'
                    break
                action = trial.action(obs)
                target = q+action
                controller.begin_policy_step(q, target, POLICY_DT)
                count += 1
                record['decisions'].append({'step': count, 'elapsed_s': now-begin,
                    'position_error_m': pe, 'orientation_error_rad': oe,
                    'observation': obs.tolist(), 'action_rad': action.tolist(), 'joint_target_rad': target.tolist()})
                print(f'step={count}/50 t={now-begin:.2f}s position={pe*1000:.2f}mm orientation={oe:.5f}rad action_deg={np.round(np.rad2deg(action), 3).tolist()}', flush=True)
                next_policy += POLICY_DT
                if now-next_policy > POLICY_DT:
                    raise RuntimeError('Policy schedule missed a full decision interval')
            command = controller.command(q, target, DT)
            velocity = command.velocity.astype(np.float64)
            if np.max(np.abs(velocity)) > SPEED+1e-7 or np.max(np.abs(command.acceleration)) > ACCELERATION+1e-6:
                raise RuntimeError('Outgoing command violates speed / acceleration limit')
            if now-last_watchdog >= .04:
                if not control.kickWatchdog():
                    raise RuntimeError('Watchdog update rejected')
                last_watchdog = now
            motion_started = True
            if not control.speedJ(velocity.tolist(), float(ACCELERATION), DT):
                raise RuntimeError('speedJ rejected')
            record['samples'].append({'elapsed_s': now-begin, 'timestamp': timestamp,
                'q_rad': q.tolist(), 'qd_rad_s': qd.tolist(), 'tcp_pose': tcp,
                'command_velocity_rad_s': velocity.tolist(),
                'command_acceleration_rad_s2': command.acceleration.tolist()})
            control.waitPeriod(period)
        # Ramp the reference to zero while continuing watchdog updates. A
        # single blocking stop from 5 deg/s can take one second, longer than
        # the communication watchdog interval.
        braking_velocity = controller.previous_velocity.copy()
        zero_ticks = 0
        for _ in range(180):
            period = control.initPeriod()
            now = time.monotonic()
            braking_velocity = np.sign(braking_velocity)*np.maximum(0., np.abs(braking_velocity)-ACCELERATION*DT)
            if receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1:
                raise RuntimeError('Robot safety state changed during braking')
            if now-last_watchdog >= .04:
                if not control.kickWatchdog():
                    raise RuntimeError('Watchdog update rejected during braking')
                last_watchdog = now
            if not control.speedJ(braking_velocity.tolist(), float(ACCELERATION), DT):
                raise RuntimeError('Braking command rejected')
            record['samples'].append({'elapsed_s': now-begin, 'braking': True,
                'timestamp': receiver.getTimestamp(), 'q_rad': receiver.getActualQ(),
                'qd_rad_s': receiver.getActualQd(), 'tcp_pose': receiver.getActualTCPPose(),
                'command_velocity_rad_s': braking_velocity.tolist()})
            zero_ticks = zero_ticks+1 if np.max(np.abs(braking_velocity)) < 1e-8 else 0
            control.waitPeriod(period)
            if zero_ticks >= 40:
                break
        # The reference is now stationary, so the final stop is short.
        control.speedStop(float(ACCELERATION))
        motion_started = False
        control.stopScript()
        time.sleep(.4)
        q = receiver.getActualQ()
        _, pe, oe = trial.observation(q, receiver.getActualQd(), receiver.getActualTCPPose())
        record.update(final_position_error_m=pe, final_orientation_error_rad=oe,
                      final_q_deg=np.rad2deg(q).tolist(), final_tcp_pose=receiver.getActualTCPPose(),
                      success=bool(pe <= .005 and oe <= .05), elapsed_s=time.monotonic()-begin)
        print('RESULT '+json.dumps({k: v for k, v in record.items() if k not in ('samples', 'decisions')}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        record['error'] = repr(exc)
        raise
    finally:
        try:
            if control is not None:
                try:
                    if motion_started:
                        control.speedStop(float(ACCELERATION))
                finally:
                    try:
                        control.stopScript()
                    finally:
                        control.disconnect()
        finally:
            if receiver is not None:
                receiver.disconnect()
            trial.env.close()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
