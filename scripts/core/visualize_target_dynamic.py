#!/usr/bin/env python3
"""Replay an exact accepted dynamic probe with the frozen policy and gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from rl_risk_sac.risk.dynamic_probe import (
    ProbeRunner, load_recorded_case, reset_recorded_case, execute,
)
from rl_risk_sac.simulation import mujoco_backend as sim
from visualize_thesis_ppo import (
    CameraInputState, draw_goal, update_camera_from_input, keep_camera_interactive,
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,required=True,help='The evaluated *_episodes.jsonl file.')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/motion_policy.pt'))
    parser.add_argument('--rl-gate-checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/rl_gate.pt'))
    parser.add_argument('--playback-speed',type=float,default=.7)
    parser.add_argument('--wait-on-exit',action='store_true')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--output',type=Path,help='Optional replay summary JSON.')
    args=parser.parse_args()
    if not np.isfinite(args.playback_speed) or args.playback_speed<=0:
        parser.error('playback speed must be positive')
    torch.set_num_threads(1)
    row=load_recorded_case(args.cases,args.seed)
    family=row['family']
    if family not in ['clutter','frame','front_shelf','top_box','multi_shelf']:
        raise ValueError('unknown recorded scene family')
    runner=ProbeRunner(args.checkpoint,args.rl_gate_checkpoint,
        f'configs/experiments/paper_s2_target_{family}_probe.yaml',
        render_mode=None if args.headless else 'human')
    camera=CameraInputState()
    camera_options=dict(initial_distance=1.45,initial_yaw=45.,initial_pitch=-30.,
                        initial_target=(0.,.35,.35))
    try:
        env=runner.env
        observation,info=reset_recorded_case(runner,row,manifest_path=args.cases.parent/'manifest.json')
        if not args.headless:
            sim.configureDebugVisualizer(sim.COV_ENABLE_GUI,1,physicsClientId=env.client_id)
            sim.resetDebugVisualizerCamera(cameraDistance=1.45,cameraYaw=45.,cameraPitch=-30.,
                cameraTargetPosition=[0.,.35,.35],physicsClientId=env.client_id)
            draw_goal(env.client_id,env.goal_position,env.goal_quaternion)
            for body,moving in zip(env._obstacle_body_ids,env.obstacle_dynamic_mask,strict=True):
                sim.changeVisualShape(body,-1,
                    rgbaColor=[.95,.15,.10,1.] if moving else [.45,.60,.75,.60],
                    physicsClientId=env.client_id)
            env.configure_human_playback(args.playback_speed,
                input_callback=lambda:update_camera_from_input(env.client_id,camera,**camera_options))
        previous=np.asarray(env.robot.end_effector_pose()[0]).copy()
        def show_step(env,info,mode,outcome):
            nonlocal previous
            current=np.asarray(env.robot.end_effector_pose()[0])
            if not args.headless:
                sim.addUserDebugLine(previous.tolist(),current.tolist(),[0.,.8,1.],
                                     lineWidth=2.,physicsClientId=env.client_id)
            previous=current.copy()
            print(f"step={env.step_count:03d} t={env.dynamic_motion_time:.2f}s "
                  f"mode={'Base+Residual' if mode else 'Base'} "
                  f"position={1000*info['goal_error_norm']:.2f}mm "
                  f"collision={int(info['collision'])}",flush=True)
        print(f'family={family} seed={args.seed}; replaying recorded mover parameters with LSTM prediction',flush=True)
        result,_=execute(env,runner.policy,runner.gate,runner.reward,observation,info,
                         step_callback=show_step)
        expected=row['dynamic']
        matched=(result['success']==expected['success'] and result['collision']==expected['collision']
                 and result['steps']==expected['steps'] and result['switches']==expected['switches'])
        summary=dict(family=family,seed=args.seed,recorded_result=expected,replay_result=result,
                     outcome_steps_switches_match=matched)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open('x') as stream:
                stream.write(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        if not args.headless and args.wait_on_exit:
            print('回放结束，保留碰撞姿态；可拖动视角，在窗口按 X 或 Enter 关闭。',flush=True)
            keep_camera_interactive(env.client_id,camera,**camera_options,hold_seconds=None)
        if args.headless and not matched:
            raise RuntimeError('replay differs from the recorded evaluated case')
    finally:
        runner.close()


if __name__=='__main__':
    main()
