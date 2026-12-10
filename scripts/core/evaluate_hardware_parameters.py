#!/usr/bin/env python3
"""Prepare and run the ten-group, simulation-only robot-parameter evaluation."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=100, help='Episodes per group')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--concurrency', type=int, choices=(2, 4), default=4)
    parser.add_argument('--neural-steps', type=int, default=100)
    parser.add_argument('--compare-to', type=Path, help='Previous evaluation suite, recorded for comparison')
    args = parser.parse_args()
    if args.episodes < 1 or args.neural_steps < 1:
        parser.error('episodes and neural-steps must be positive')
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    if args.compare_to and not (args.compare_to/'manifest.json').is_file():
        parser.error('--compare-to must contain manifest.json')
    from rl_risk_sac.utils.config import load_config
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or Path(f'outputs/evaluations/ur5_parameters_{timestamp}')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'configs').mkdir()
    baseline = root/'outputs/base_models/s2_target_linear_structure_mix_rl_gate'
    motion, gate = baseline/'motion_policy.pt', baseline/'rl_gate.pt'
    families = ['clutter', 'frame', 'front_shelf', 'top_box', 'multi_shelf']
    for family in families:
        config = load_config(root/f'configs/mainline/evaluation/{family}.yaml')
        (out/'configs'/f'{family}.json').write_text(json.dumps(config, indent=2)+'\n')
    for source in ('configs/hardware/ur5.yaml', 'configs/controllers/terminal_lqr.yaml'):
        shutil.copy2(root/source, out/'configs'/Path(source).name)
    manifest = dict(
        started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        simulation_only=True, motion_checkpoint=str(motion), gate_checkpoint=str(gate),
        model_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (motion, gate)},
        families=families, scenes=['static', 'hybrid'], episodes_per_group=args.episodes,
        expected_groups=10, total_episodes=10*args.episodes, seed_start=41001,
        deterministic=True, same_seed_range_in_every_group=True,
        terminal_lqr_enabled=True, terminal_lqr_config=str(out/'configs/terminal_lqr.yaml'),
        hardware_config=str(out/'configs/ur5.yaml'),
        evaluation_group_configs={f'{scene}_{family}': str(out/'configs'/f'{family}.json')
                                  for scene in ['static', 'hybrid'] for family in families},
        task_success_criterion='first_safe_pose_then_lqr',
        neural_velocity_deg_s=5, neural_acceleration_deg_s2=20,
        precision_velocity_deg_s=1, precision_acceleration_deg_s2=5,
        obstacle_speed_m_s=.01, policy_dt_s=.4, servo_hz=125,
        neural_steps=args.neural_steps, lqr_steps=20, input_normalization='saved_training_scales',
        gate_input_horizon_steps=100, gate_remaining_time_after_100_steps='clamped_to_zero',
        scene_reference_horizon_steps=100,
        compare_to=str(args.compare_to.resolve()) if args.compare_to else None,
        scene_certification='archived reference policy and servo',
        comparison_note='Earlier baseline used final-five-pose success without LQR and a 0.05 m/s mover; compare with these differences explicit.',
        limitation='MuJoCo plant and simulation LQR; no physical robot, camera or hardware watchdog validation.',
    )
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'README.md').write_text(
        '# 实机运动参数的仿真评估\n\n'
        '五类场景各测静态、单向单动态障碍物混合两组。模型与归一化固定；'
        '到达/避障 5°/s、20°/s²；LQR 1°/s、5°/s²；动态障碍物 0.01 m/s。'
        f'网络 {args.neural_steps} 步（{args.neural_steps*.4:g} 秒），首次安全位姿达标交给 LQR，精调最多 20 步。'
        '门控保留原100步时钟，超过后剩余时间输入为0；场景参考仍按原100步生成，便于对照。\n\n'
        '`summary.csv` 中 task_success 是网络首次安全到达率，lqr_precision_success 是'
        '全体回合中精调达标率，collision 包含 LQR 阶段。完成时间可由各 CSV 的步数和交接步数计算。'
        '原基线为完整回合末尾连续 5 步达标、动态速度 0.05 m/s，统计口径不同。\n\n'
        '这是 MuJoCo 中的运动参数迁移评估，使用仿真局部模型设计 LQR，'
        '不代表真实 UR5 的动力学、视觉误差和硬件安全监测已通过验证。\n')
    print(f'[hardware-sim] output={out}', flush=True)
    command = [sys.executable, '-u', 'scripts/core/evaluate_target_linear_remaining.py',
               '--output-dir', str(out), '--concurrency', str(args.concurrency)]
    raise SystemExit(subprocess.call(command))


if __name__ == '__main__':
    main()
