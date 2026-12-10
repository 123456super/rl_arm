#!/usr/bin/env python3
"""One reviewed J1 movement; preview is read-only, --execute sends motion."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import time

from ur5_status import dashboard_status, robot_address


def main(*, training_home: bool = False) -> None:
    parser = argparse.ArgumentParser(description='Move to reviewed training home' if training_home else __doc__)
    parser.add_argument('--ip', type=robot_address, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dashboard = dashboard_status(args.ip, 3.)['responses']
    if dashboard['get robot model'] != 'UR5':
        raise RuntimeError('Expected UR5')
    if dashboard['running'] != 'Program running: false':
        raise RuntimeError('Another robot program is running')

    import rtde_receive
    receiver = rtde_receive.RTDEReceiveInterface(args.ip, 125.)
    control = None
    motion_requested = False
    completed = False
    record = {'execute': args.execute, 'motion': 'training_home' if training_home else 'j1_only',
              'speed_deg_s': 5., 'acceleration_deg_s2': 5., 'samples': []}

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        first = receiver.getTimestamp()
        time.sleep(.2)
        if receiver.getTimestamp() <= first:
            raise RuntimeError('No fresh robot state')
        if receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1:
            raise RuntimeError('Robot must be RUNNING / NORMAL')
        if max(abs(v) for v in receiver.getActualQd()) > math.radians(.1):
            raise RuntimeError('Robot is already moving')
        start = receiver.getActualQ()
        target = start.copy()
        if training_home:
            target = [math.radians(v) for v in (60., -90., 90., -90., -90., -120.)]
            if abs(start[0]-target[0]) > math.radians(.5):
                raise RuntimeError('J1 must already be at 60 degrees')
        else:
            target[0] = math.radians(60.)
            if abs(target[0]-start[0]) > math.radians(60.):
                raise RuntimeError('Start differs from the reviewed J1 path')
        if args.execute:
            plan_name = 'full_home_path_check.json' if training_home else 'j1_path_check.json'
            plan = json.loads((Path('outputs/hardware/ur5_connection') / plan_name).read_text())
            if not plan.get('passed') or max(abs(math.degrees(q)-p) for q, p in zip(start, plan['start_deg'])) > .5:
                raise RuntimeError('Current joints differ from the collision-checked path')
            if max(abs(math.degrees(q)-p) for q, p in zip(target, plan['target_deg'])) > .01:
                raise RuntimeError('Target differs from the collision-checked path')
        fixed_joints = [i for i in range(6) if abs(target[i]-start[i]) < math.radians(.1)]
        leading = max(range(6), key=lambda i: abs(target[i]-start[i]))
        record['start_rad'], record['target_rad'] = start, target
        print(json.dumps({k: v for k, v in record.items() if k != 'samples'}), flush=True)
        if not args.execute:
            return

        # Constructing this interface uploads a program: only after --execute.
        import rtde_control
        control = rtde_control.RTDEControlInterface(args.ip)
        if not control.isJointsWithinSafetyLimits(target):
            raise RuntimeError('Controller rejects target safety limits')
        if max(abs(a-b) for a, b in zip(receiver.getActualQ(), start)) > math.radians(.2):
            raise RuntimeError('Robot moved since the reviewed starting state')
        if receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1 or max(abs(v) for v in receiver.getActualQd()) > math.radians(.1):
            raise RuntimeError('Robot is no longer ready and stationary')
        motion_requested = True
        if not control.moveJ(target, math.radians(5.), math.radians(5.), True):
            raise RuntimeError('moveJ rejected')
        began = time.monotonic()
        last_timestamp = receiver.getTimestamp()
        last_fresh = began
        next_log = began
        settled = 0
        while True:
            time.sleep(.02)
            now = time.monotonic()
            timestamp = receiver.getTimestamp()
            if timestamp > last_timestamp:
                last_timestamp, last_fresh = timestamp, now
            if now-last_fresh > .5:
                raise RuntimeError('Robot state is stale')
            if receiver.getRobotMode() != 7 or receiver.getSafetyMode() != 1:
                raise RuntimeError('Robot left RUNNING / NORMAL')
            q, qd = receiver.getActualQ(), receiver.getActualQd()
            if max(abs(v) for v in qd) > math.radians(6.):
                raise RuntimeError('Measured joint speed exceeds 6 deg/s abort threshold')
            if max((abs(q[i]-start[i]) for i in fixed_joints), default=0.) > math.radians(.5):
                raise RuntimeError('An unrequested joint moved more than 0.5 degrees')
            if any(q[i] < min(start[i], target[i])-math.radians(.5) or q[i] > max(start[i], target[i])+math.radians(.5) for i in range(6)):
                raise RuntimeError('A joint left the reviewed angle interval')
            sample = {'elapsed_s': now-began, 'q_rad': q, 'qd_rad_s': qd}
            record['samples'].append(sample)
            if now >= next_log:
                print(f"t={now-began:.1f}s q_deg={[round(math.degrees(v), 2) for v in q]} max_speed={max(abs(math.degrees(v)) for v in qd):.2f}deg/s", flush=True)
                next_log = now+1.
            near = max(abs(a-b) for a, b in zip(q, target)) < math.radians(.15)
            stopped = max(abs(v) for v in qd) < math.radians(.1)
            settled = settled+1 if near and stopped else 0
            if settled >= 10:
                completed = True
                record['final_deg'] = [math.degrees(v) for v in q]
                print('COMPLETED '+json.dumps(record['final_deg']), flush=True)
                break
            if now-began > 5. and abs(q[leading]-start[leading]) < math.radians(.1) and not near:
                raise RuntimeError('No movement after 5 seconds; check pendant speed setting')
            if now-began > 60.:
                raise TimeoutError('Motion timeout')
    except BaseException as exc:
        record['error'] = repr(exc)
        raise
    finally:
        record['completed'] = completed
        try:
            if control is not None:
                try:
                    if motion_requested and not completed:
                        control.stopJ(math.radians(10.))
                finally:
                    try:
                        control.stopScript()
                    finally:
                        control.disconnect()
        finally:
            receiver.disconnect()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
