"""Frozen Experiment B evaluation queue; no training or execution overrides.

Run once from the repository root. Outputs are deliberately separate from
training logs, and an existing evaluation directory is never overwritten.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
PYTHON = '/home/c211/anaconda3/envs/rl/bin/python'
OUT = ROOT / 'outputs/ppo/experiment_b_hard_rehearsal_evaluation'
A = ROOT / 'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
MODELS = {'source': A / 'checkpoints/step_4347584.pt', **{
    arm: ROOT / f'outputs/ppo/s1_margin30_process_B_{arm}200k_from4347584_seed11001/checkpoints/step_4548288.pt'
    for arm in ('control', 'rehearsal')
}}
HARD = [41001, 41008, 41057, 41628, 41764, 41820]
FIXED = HARD + [41027, 41275, 41379, 41072, 41207, 41873, 41943]
AUDIT = HARD + [41027, 41275]


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def native(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_new(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(native(data), stream, ensure_ascii=False, indent=2, allow_nan=False)


def fixed_trace(model):
    import numpy as np
    import torch
    from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
    from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

    torch.set_num_threads(1)
    payload = torch.load(MODELS[model], map_location='cpu', weights_only=False)
    cfg = deepcopy(payload['config'])
    cfg['device'] = 'cuda:0'
    cfg['device_selection']['print_summary'] = False
    template = ThesisHomotopyEnv(cfg)
    dim = template.observation_space.shape[0]
    template.close()
    agent = ThesisPPOAgent(dim, 6, cfg)
    load_policy_for_evaluation(agent, payload['agent'])
    cpus = cfg['train'].get('cpu_ids', [])[:8] if cfg['train'].get('cpu_affinity', False) else None
    keys = ('goal_error_norm', 'next_rho_position', 'next_rho_orientation',
            'process_envelope_minimum_m', 'endpoint_envelope_minimum_m',
            'process_envelope_below_margin_duration_s', 'distance_body',
            'obstacle_collision', 'environment_collision', 'self_collision',
            'reference_near_penalty', 'r_goal', 'reference_collision_penalty',
            'ee_position', 'joint_velocity_limiter_fraction',
            'joint_acceleration_limiter_fraction')
    traces, initial, summaries = {}, {}, {}
    with ParallelThesisEnvPool(cfg, list(range(57000, 57008)), cpu_ids=cpus, step_info_keys=keys) as pool:
        for offset in range(0, len(FIXED), 8):
            group = FIXED[offset:offset + 8]
            padded = group + [group[-1]] * (8 - len(group))
            resets = pool.reset_many({i: dict(scene='static', terminate_on_success=False) for i in range(8)},
                                     seeds=dict(enumerate(padded)))
            obs = np.stack([resets[i][0] for i in range(8)])
            for i, seed in enumerate(group):
                initial[seed] = obs[i].copy()
                traces[seed] = []
            for step in range(1, int(cfg['thesis']['horizon']) + 1):
                prepared = agent.prepare_observations(obs, pool)
                actions, _, values, policy = agent.act(prepared, deterministic=True)
                results = pool.step_many(dict(enumerate(actions)))
                for i in range(8):
                    obs[i], reward, _, terminated, truncated, info = results[i]
                    if bool(terminated or truncated) != (step == cfg['thesis']['horizon']):
                        raise RuntimeError(f'unexpected episode boundary: {model} seed={padded[i]} step={step}')
                    if i < len(group):
                        row = dict(step=step, reward=float(reward), value=float(values[i]),
                                   base=actions[i] - policy['residual_actions'][i], residual=policy['residual_actions'][i],
                                   action=actions[i], **info)
                        if step <= 8:
                            row['prepared_observation'] = prepared[i].copy()
                        traces[group[i]].append(row)
            for seed in group:
                rows = traces[seed]
                contact = lambda r: any(r[k] for k in ('obstacle_collision', 'environment_collision', 'self_collision'))
                summaries[seed] = dict(
                    collision=any(contact(r) for r in rows),
                    obstacle_collision=any(r['obstacle_collision'] for r in rows),
                    plane_collision=any(r['environment_collision'] for r in rows),
                    first_collision_step=next((r['step'] for r in rows if contact(r)), None),
                    process_min_m=min(r['process_envelope_minimum_m'] for r in rows),
                    below_margin_s=sum(r['process_envelope_below_margin_duration_s'] for r in rows),
                    return_sum=sum(r['reward'] for r in rows),
                    best_position_m=min(r['next_rho_position'] for r in rows),
                    final_position_m=rows[-1]['next_rho_position'],
                    final_orientation_rad=rows[-1]['next_rho_orientation'],
                    ever_pose5=any(r['next_rho_position'] <= .005 and r['next_rho_orientation'] <= .05 for r in rows))
            print(model, 'FIXED_GROUP', json.dumps(native({s: summaries[s] for s in group})), flush=True)
    save_new(OUT / f'{model}_fixed_traces.json', dict(
        checkpoint=str(MODELS[model]), model=model, seeds=FIXED, batch_size=8,
        horizon=cfg['thesis']['horizon'], control_dt=cfg['thesis']['control_dt'],
        residual_handoff_mode='full', initial_observations=initial,
        summary=summaries, traces=traces))


def boolean(value):
    if str(value).lower() in ('true', '1'):
        return True
    if str(value).lower() in ('false', '0'):
        return False
    raise ValueError(f'not a boolean: {value!r}')


def read_episodes(path):
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    result = {int(row['seed']): row for row in rows}
    if len(result) != len(rows) or len(rows) != 1000:
        raise ValueError(f'expected 1000 unique seeds: {path}')
    return result


def summarize(rows):
    import numpy as np
    collision = [boolean(r['collision']) for r in rows]
    return dict(episodes=len(rows), collision=sum(collision),
        obstacle_collision=sum(boolean(r['obstacle_collision']) for r in rows),
        plane_collision=sum(boolean(r['environment_collision']) for r in rows),
        self_collision=sum(boolean(r['self_collision']) for r in rows),
        margin30_satisfied=sum(float(r['process_envelope_minimum_m']) >= .03 for r in rows),
        safe_ever_pose5=sum(not c and int(r['first_pose5_step']) > 0 for c, r in zip(collision, rows)),
        ever_pose5=sum(int(r['first_pose5_step']) > 0 for r in rows),
        final_pose5=sum(float(r['final_position_m']) <= .005 and float(r['final_orientation_rad']) <= .05 for r in rows),
        final_position_median_mm=float(np.median([1000 * float(r['final_position_m']) for r in rows])),
        mean_return=float(np.mean([float(r['return']) for r in rows])))


def compare_rows(left, right):
    if left.keys() != right.keys():
        raise ValueError('evaluation seed sets differ')
    for seed in left:
        for key in ('obstacle_layout', 'obstacle_count', 'initial_position_m', 'initial_orientation_rad'):
            if left[seed][key] != right[seed][key]:
                raise ValueError(f'scene metadata mismatch: seed={seed}, key={key}')
    a = {s for s, r in left.items() if boolean(r['collision'])}
    b = {s for s, r in right.items() if boolean(r['collision'])}
    return dict(collision_to_safe=sorted(a - b), safe_to_collision=sorted(b - a),
                persistent_collision=sorted(a & b))


def final_comparison():
    report = dict(kind='experiment_b_frozen_paired_evaluation', finished=stamp(),
                  targeted_training_seeds=HARD, protocol='full Residual; 8 envs; saved checkpoint physics/reward; raw fixed-seed resets, no training scene validator',
                  original={}, independent={}, transitions={})
    for seed_base, label in ((41001, 'original'), (51001, 'independent')):
        runs = {m: read_episodes(OUT / f'{m}_seed{seed_base}_1000_full.csv') for m in ('control', 'rehearsal')}
        if seed_base == 41001:
            runs['source'] = read_episodes(A / 'deterministic_eval_step4347584_seed41001_1000_full.csv')
        for model, mapping in runs.items():
            rows = list(mapping.values())
            expected = set(range(seed_base, seed_base + 1000))
            if set(mapping) != expected:
                raise ValueError('unexpected seed range')
            entry = dict(all=summarize(rows), by_layout={layout: summarize([r for r in rows if r['obstacle_layout'] == layout])
                                                       for layout in sorted({r['obstacle_layout'] for r in rows})})
            if seed_base == 41001:
                entry.update(training6=summarize([mapping[s] for s in HARD]),
                             remaining994=summarize([r for s, r in mapping.items() if s not in HARD]))
            report[label][model] = entry
        report['transitions'][label + '_control_to_rehearsal'] = compare_rows(runs['control'], runs['rehearsal'])
        if 'source' in runs:
            for model in ('control', 'rehearsal'):
                report['transitions']['original_source_to_' + model] = compare_rows(runs['source'], runs[model])
    save_new(OUT / 'comparison.json', report)


def run_job(name, command):
    status = dict(status='running', job=name, started=stamp(), command=command)
    (OUT / 'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
    print(stamp(), 'START', name, command, flush=True)
    start = time.monotonic()
    with (OUT / f'{name}.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ,
            PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print('CHILD_PID', process.pid, flush=True)
        while True:
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(stamp(), 'RUNNING', name, 'elapsed_s', round(time.monotonic() - start), flush=True)
    print(stamp(), 'FINISHED', name, 'returncode', code, flush=True)
    if code:
        (OUT / 'status.json').write_text(json.dumps(dict(status='failed', job=name, returncode=code, log=str(OUT / f'{name}.log')), indent=2))
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-model', choices=tuple(MODELS))
    args = parser.parse_args()
    if args.fixed_model:
        fixed_trace(args.fixed_model)
        return
    OUT.mkdir(parents=True, exist_ok=False)
    import torch
    source = torch.load(MODELS['source'], map_location='cpu', weights_only=False)
    manifest = dict(started=stamp(), checkpoints={})
    for model, path in MODELS.items():
        payload = torch.load(path, map_location='cpu', weights_only=False)
        assert all(payload['config'][k] == source['config'][k] for k in ('thesis', 'robot', 'ppo'))
        assert all(torch.equal(v, payload['agent']['actor'][k]) for k, v in source['agent']['actor'].items())
        manifest['checkpoints'][model] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save_new(OUT / 'manifest.json', manifest)
    for model in MODELS:
        run_job(f'{model}_fixed', [PYTHON, '-u', str(Path(__file__).resolve()), '--fixed-model', model])
    fixed = {m: json.loads((OUT / f'{m}_fixed_traces.json').read_text()) for m in MODELS}
    assert all(fixed[m]['initial_observations'] == fixed['source']['initial_observations'] for m in MODELS)
    save_new(OUT / 'fixed_comparison.json', dict(initial_scenes_identical=True,
             note='13 diagnostic scenes only; six are targeted training scenes, not held-out generalization.',
             models={m: fixed[m]['summary'] for m in MODELS}))
    for model, checkpoint in MODELS.items():
        run_job(f'{model}_stochastic', [PYTHON, '-u', 'scripts/core/audit_thesis_ppo_fixed_scenes.py',
            '--checkpoint', str(checkpoint), '--seeds', *map(str, AUDIT), '--repeats', '48',
            '--decisions', '8', '--num-envs', '8', '--sampling-seed', '64001', '--device', 'cuda:0',
            '--output', str(OUT / f'{model}_stochastic48.json')])
    for seed in (41001, 51001):
        for model in ('control', 'rehearsal'):
            run_job(f'{model}_seed{seed}_1000', [PYTHON, '-u', 'scripts/core/evaluate_thesis_ppo.py',
                '--checkpoint', str(MODELS[model]), '--episodes', '1000', '--num-envs', '8',
                '--seed', str(seed), '--stage', 's1', '--scene', 'static', '--device', 'cuda:0',
                '--residual-handoff-mode', 'full', '--output', str(OUT / f'{model}_seed{seed}_1000_full.json')])
    final_comparison()
    (OUT / 'status.json').write_text(json.dumps(dict(status='completed', finished=stamp(), comparison=str(OUT / 'comparison.json')), indent=2))
    print(stamp(), 'ALL_EVALUATIONS_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
