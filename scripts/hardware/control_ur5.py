#!/usr/bin/env python3
"""Unified supervised UR5 control. Defaults to read-only preview; no auto-start."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import signal
import numpy as np

from rl_risk_sac.hardware.config import ROOT, load_hardware_config
from rl_risk_sac.hardware.frames import finite_vector
from rl_risk_sac.hardware.runner import RunLog, run_task, run_home, serializable
from rl_risk_sac.hardware.transport import UR5Transport, Feedback


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preview', 'run', 'home'], nargs='?', default='preview')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/hardware/ur5.yaml')
    parser.add_argument('--mode', choices=['base', 'gated'], default='gated')
    parser.add_argument('--goal', type=Path, default=ROOT/'configs/hardware/goal_up20mm.json')
    parser.add_argument('--scene', type=Path, help='Measured static scene or fresh tracked scene packet')
    parser.add_argument('--no-lqr', action='store_true', help='Use full-horizon final-five-pose protocol')
    parser.add_argument('--execute', action='store_true', help='Upload control program and send motion; requires prior on-site authorization')
    parser.add_argument('--state-json', type=Path, help='Preview only: read a saved ur5_status JSON instead of connecting')
    parser.add_argument('--output-dir', type=Path, help='New log directory; never overwritten')
    args = parser.parse_args(argv)
    if args.execute and args.command == 'preview':
        parser.error('preview never accepts --execute; use run/home explicitly')
    if args.state_json and (args.execute or args.command == 'home'):
        parser.error('recorded state is allowed only for task preview')
    if args.mode == 'gated' and args.command != 'home' and args.scene is None:
        parser.error('gated mode requires an explicit --scene measurement file')
    return args


def main(argv=None):
    args = parse_args(argv)
    # Preserve the caller's interpretation of relative input/output paths
    # before changing cwd for checkpoint-referenced assets.
    for name in ('config', 'goal', 'scene', 'state_json', 'output_dir'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    cfg = load_hardware_config(args.config)
    if args.no_lqr:
        cfg = replace(cfg, lqr=replace(cfg.lqr, enabled=False))
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    # Resolve source-relative model assets consistently even outside repo cwd.
    import os
    os.chdir(ROOT)
    directory = args.output_dir or ROOT/'outputs/hardware'/datetime.now().astimezone().strftime('ur5_%Y%m%d_%H%M%S_%f')
    feedback = None
    goal = None
    if args.command != 'home':
        goal = json.loads(args.goal.read_text())
    if args.state_json:
        saved = json.loads(args.state_json.read_text())
        if not saved.get('read_only') or saved.get('errors'):
            raise ValueError('Invalid saved read-only status')
        s = saved['rtde']
        if not s['timestamp_advanced'] or s['robot_mode_code'] != 7 or s['safety_mode_code'] != 1:
            raise ValueError('Saved status was not ready / fresh at acquisition')
        feedback = Feedback(s['controller_timestamp_s'], finite_vector(s['joint_positions_rad'], 6, 'q'),
            finite_vector(s['joint_velocities_rad_s'], 6, 'qd'),
            finite_vector(s['tcp_pose_m_rotvec_rad'], 6, 'TCP'))
    log = RunLog(directory)
    transport = UR5Transport(cfg)
    if args.command == 'home':
        result = run_home(cfg, transport, log, execute=args.execute, scene_path=args.scene)
    else:
        result = run_task(cfg, args.mode, goal, args.scene,
                          transport, log, execute=args.execute, feedback=feedback)
    fields = ('execute', 'mode', 'success', 'stop_reason', 'neural_success', 'precision_success',
              'neural_actions', 'lqr_actions', 'final_position_error_m', 'final_orientation_error_rad', 'elapsed_s')
    print('RESULT '+json.dumps(dict(log_directory=str(directory), **{k: result[k] for k in fields if k in result}),
                              default=serializable, ensure_ascii=False), flush=True)
    return 0 if not args.execute or result['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
