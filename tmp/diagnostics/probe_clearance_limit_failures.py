"""Read-only paired trajectory replay for the clearance-limiter ablation."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import (
    base_predicted_effective_clearance, clearance_limited_residual_scale,
)
from rl_risk_sac.utils.config import load_config, deep_update

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT = ROOT / 'tmp/diagnostics/clearance_limit50_80_paired_failures_trace.json'
SEEDS = [41251, 41628, 41764, 41936, 41285, 41193, 41636, 41938]


def native(x):
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [native(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload = torch.load(RUN / 'checkpoints/step_5000000.pt', weights_only=False, map_location='cpu')
    cfg = load_config(ROOT / 'configs/experiments/paper_full.yaml')
    deep_update(cfg, deepcopy(payload['config']))
    cfg['device'] = 'cuda:0'
    cfg['seed'] = 41001
    cfg['thesis'].update(stage='s1', simple_reaching_mode=False, blocking_obstacle_mode=True)
    cfg['device_selection']['print_summary'] = False
    template = ThesisHomotopyEnv(cfg)
    dim = template.observation_space.shape[0]
    plane_mask = template._plane_clearance_enabled.copy()
    template.close()
    agent = ThesisPPOAgent(dim, 6, cfg)
    load_policy_for_evaluation(agent, payload['agent'])
    keys = ('next_rho_position', 'next_rho_orientation', 'process_envelope_minimum_m',
            'endpoint_envelope_minimum_m', 'process_envelope_below_margin_duration_s',
            'obstacle_collision', 'environment_collision', 'self_collision',
            'reference_near_penalty', 'r_goal', 'reference_collision_penalty')
    traces, summaries = {}, {}
    with ParallelThesisEnvPool(cfg, list(range(59000, 59008)),
                              cpu_ids=cfg['train']['cpu_ids'][:8], step_info_keys=keys) as pool:
        for mode in ('baseline', 'limited'):
            suffix = '' if mode == 'baseline' else '_clearance50_80_ratio025'
            source = {int(r['seed']): r for r in csv.DictReader(
                (RUN / f'deterministic_eval_step5000000_seed41001_1000_latched25{suffix}.csv').open())}
            reset = pool.reset_many({i: {'scene': 'static', 'terminate_on_success': False} for i in range(8)},
                                   seeds=dict(enumerate(SEEDS)))
            obs = np.stack([reset[i][0] for i in range(8)])
            errors = np.array([reset[i][1]['goal_error_norm'] for i in range(8)])
            latch = np.zeros(8, dtype=bool)
            traces[mode] = {s: [] for s in SEEDS}
            for step in range(1, 101):
                prepared = agent.prepare_observations(obs, pool)
                actions, _, _, policy = agent.act_for_deployment(
                    prepared, errors, residual_cutoff_position_m=.025, base_handoff_latched=latch)
                latch = policy['base_handoff_latched']
                gap = base_predicted_effective_clearance(prepared, max_obstacles=agent.max_obstacles,
                    feature_dim=agent.obstacle_feature_dim, plane_clearance_enabled=plane_mask)
                scale = clearance_limited_residual_scale(policy['base_actions'], policy['residual_actions'], gap)
                if mode == 'limited':
                    actions = policy['base_actions'] + (
                        policy['residual_authority'] * scale)[:, None] * policy['residual_actions']
                results = pool.step_many(dict(enumerate(actions)))
                for i, seed in enumerate(SEEDS):
                    row = dict(step=step, before_position_m=float(errors[i]),
                               effective_gap_m=float(gap[i]), hypothetical_limit_scale=float(scale[i]),
                               latched=bool(latch[i]), base=policy['base_actions'][i].copy(),
                               residual=policy['residual_actions'][i].copy(), action=actions[i].copy(),
                               base_delta_m=prepared[i, -8:].copy() * .2)
                    obs[i], reward, _, _, _, info = results[i]
                    row.update(info, reward=float(reward))
                    errors[i] = info['next_rho_position']
                    traces[mode][seed].append(row)
            summaries[mode] = {}
            for i, seed in enumerate(SEEDS):
                rows = traces[mode][seed]
                contact = [r['step'] for r in rows if r['obstacle_collision']]
                first = contact[0] if contact else None
                handoff = next((r['step'] for r in rows if r['latched']), None)
                end = rows[-1]
                summary = dict(final_position_mm=errors[i]*1000,
                    replay_final_difference_mm=abs(errors[i]-float(source[seed]['final_position_m']))*1000,
                    replay_final_orientation_difference=abs(end['next_rho_orientation']-float(source[seed]['final_orientation_rad'])),
                    first_collision_step=first, collision_steps=contact,
                    first_handoff_step=handoff,
                    collision_after_handoff=bool(first and handoff and first>=handoff),
                    process_gap_mm=min(r['process_envelope_minimum_m'] for r in rows)*1000,
                    near_penalty_sum=sum(r['reference_near_penalty'] for r in rows),
                    late20_gap_mm=min(r['process_envelope_minimum_m'] for r in rows[-20:])*1000,
                    late20_effective_gap_mm=np.mean([r['effective_gap_m'] for r in rows[-20:]])*1000,
                    late20_gate_scale_mean=np.mean([r['hypothetical_limit_scale'] for r in rows[-20:]]))
                summaries[mode][seed] = summary
            print(mode, json.dumps(native(summaries[mode])), flush=True)
    with OUT.open('x') as stream:
        json.dump(native(dict(seeds=SEEDS, summaries=summaries, traces=traces)), stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()
