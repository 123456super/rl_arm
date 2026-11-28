"""Replay failed cutoff25 cases, then test actual Base-only continuation.

The extra 20 decisions are a diagnostic intervention after the original
100-decision horizon, not an evaluation success-rate or deployment change.
"""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
SOURCE = RUN / 'deterministic_eval_step5000000_seed41001_1000_cutoff25.csv'
OUT = RUN / 'cutoff25_failed91_base_continuation_probe.json'


def native(v):
    if isinstance(v, dict):
        return {str(k): native(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [native(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload = torch.load(RUN / 'checkpoints/step_5000000.pt', map_location='cpu', weights_only=False)
    cfg = deepcopy(payload['config'])
    cfg['device'] = 'cuda:0'
    cfg['device_selection']['print_summary'] = False
    source = {int(r['seed']): r for r in csv.DictReader(SOURCE.open())}
    seeds = sorted(s for s, r in source.items() if
                   float(r['final_position_m']) > .005 or float(r['final_orientation_rad']) > .05)
    template = ThesisHomotopyEnv(cfg)
    dim = template.observation_space.shape[0]
    template.close()
    agent = ThesisPPOAgent(dim, 6, cfg)
    load_policy_for_evaluation(agent, payload['agent'])
    keys = ('next_rho_position', 'next_rho_orientation', 'endpoint_envelope_minimum_m',
            'process_envelope_minimum_m', 'process_envelope_below_margin_duration_s',
            'distance_body', 'obstacle_collision', 'environment_collision', 'self_collision',
            'reference_near_penalty', 'r_goal', 'reference_collision_penalty',
            'joint_velocity_limiter_fraction', 'joint_acceleration_limiter_fraction')
    traces, summaries = {}, {}
    with ParallelThesisEnvPool(cfg, list(range(58000, 58008)),
                              cpu_ids=cfg['train']['cpu_ids'][:8], step_info_keys=keys) as pool:
        for offset in range(0, len(seeds), 8):
            group = seeds[offset:offset + 8]
            padded = group + [group[-1]] * (8 - len(group))
            reset = pool.reset_many({i: dict(scene='static', terminate_on_success=False) for i in range(8)},
                                   seeds=dict(enumerate(padded)))
            obs = np.stack([reset[i][0] for i in range(8)])
            errors = np.array([reset[i][1]['goal_error_norm'] for i in range(8)])
            for seed in group:
                traces[seed] = []
            for step in range(1, 121):
                prepared = agent.prepare_observations(obs, pool)
                actions, _, _, policy = agent.act_for_deployment(prepared, errors,
                                                               residual_cutoff_position_m=.025)
                base, residual = policy['base_actions'], policy['residual_actions']
                if step > 100:
                    actions = base.copy()
                results = pool.step_many(dict(enumerate(actions)))
                for i in range(8):
                    before_error = float(errors[i])
                    obs[i], reward, _, terminated, truncated, info = results[i]
                    errors[i] = info['next_rho_position']
                    if i < len(group):
                        authority = float(policy['residual_authority'][i]) if step <= 100 else 0.
                        denom = float(np.linalg.norm(base[i]) * np.linalg.norm(residual[i]))
                        row = dict(step=step, before_position_m=before_error, reward=float(reward),
                                   base=base[i].copy(), residual_proposal=residual[i].copy(),
                                   executed_residual=(authority * residual[i]).copy(), action=actions[i].copy(),
                                   residual_authority=authority,
                                   base_residual_cosine=(float(np.dot(base[i], residual[i]) / denom)
                                                         if denom > 1.e-15 else None),
                                   base_prediction_changes_m=(prepared[i, -8:] * .2).copy(), **info)
                        traces[group[i]].append(row)
            for seed in group:
                rows = traces[seed]
                end, one, extra = rows[99], rows[100], rows[100:]
                posdiff = abs(end['next_rho_position'] - float(source[seed]['final_position_m']))
                oridiff = abs(end['next_rho_orientation'] - float(source[seed]['final_orientation_rad']))
                contact = lambda row: any(row[k] for k in ('obstacle_collision', 'environment_collision', 'self_collision'))
                late_on = [r for r in rows[80:100] if r['residual_authority'] > .5]
                late_b = np.array([r['base'] for r in late_on])
                late_r = np.array([r['executed_residual'] for r in late_on])
                late_a = np.array([r['action'] for r in late_on])
                sums = lambda arr: float(np.linalg.norm(arr, axis=-1).mean()) if len(arr) else None
                denom = (sums(late_b) + sums(late_r)) if late_on else None
                summary = dict(seed=seed, layout=source[seed]['obstacle_layout'],
                               replay_position_error_mm=1000 * posdiff, replay_orientation_error_rad=oridiff,
                               original_position_mm=1000 * end['next_rho_position'],
                               original_endpoint_gap_mm=1000 * end['endpoint_envelope_minimum_m'],
                               original_late20_process_min_mm=1000 * min(r['process_envelope_minimum_m'] for r in rows[80:100]),
                               late20_residual_on_steps=len(late_on),
                               late20_cosine=(float(np.mean([r['base_residual_cosine'] for r in late_on])) if late_on else None),
                               late20_composition_ratio=(sums(late_a) / denom if denom and denom > 0 else None),
                               late20_base_mean_abs_deg=(float(np.rad2deg(np.abs(late_b).mean())) if late_on else None),
                               late20_residual_mean_abs_deg=(float(np.rad2deg(np.abs(late_r).mean())) if late_on else None),
                               original_late20_near_penalty=sum(r['reference_near_penalty'] for r in rows[80:100]),
                               base_step_position_mm=1000 * one['next_rho_position'],
                               base_step_process_min_mm=1000 * one['process_envelope_minimum_m'],
                               base_step_endpoint_gap_mm=1000 * one['endpoint_envelope_minimum_m'],
                               base_step_reward=one['reward'], base_step_goal_reward=one['r_goal'],
                               base_step_near_penalty=one['reference_near_penalty'],
                               base_step_collision=contact(one),
                               extra20_ever5=any(r['next_rho_position'] <= .005 and r['next_rho_orientation'] <= .05 for r in extra),
                               extra20_final_position_mm=1000 * extra[-1]['next_rho_position'],
                               extra20_final_orientation_rad=extra[-1]['next_rho_orientation'],
                               extra20_process_min_mm=1000 * min(r['process_envelope_minimum_m'] for r in extra),
                               extra20_collision=any(contact(r) for r in extra))
                summaries[seed] = summary
            print('completed', min(offset + 8, len(seeds)), '/', len(seeds),
                  json.dumps(native({s: summaries[s] for s in group})), flush=True)
    report = dict(checkpoint=str(RUN / 'checkpoints/step_5000000.pt'), source=str(SOURCE),
                  protocol='Exact cutoff25 replay for 100 decisions; from its final physical/controller state execute frozen Base only for 20 extra diagnostic decisions. Original horizon/config/rewards unchanged. Extra steps are not official evaluation successes.',
                  summaries=summaries, traces=traces)
    with OUT.open('x') as stream:
        json.dump(native(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()
