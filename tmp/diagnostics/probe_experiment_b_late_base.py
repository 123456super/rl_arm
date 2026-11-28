"""Counterfactual late Base-only branch, not a proposed deployment change."""
from copy import deepcopy
import json

import numpy as np
import torch

from evaluate_experiment_b import MODELS, OUT, native, save_new
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

SEEDS = [41043, 41837, 51515, 51751, 51404, 41275, 41001, 41057]


def main():
    torch.set_num_threads(1)
    payload = torch.load(MODELS['rehearsal'], map_location='cpu', weights_only=False)
    cfg = deepcopy(payload['config'])
    cfg['device'] = 'cuda:0'
    cfg['device_selection']['print_summary'] = False
    env = ThesisHomotopyEnv(cfg)
    dim = env.observation_space.shape[0]
    env.close()
    agent = ThesisPPOAgent(dim, 6, cfg)
    load_policy_for_evaluation(agent, payload['agent'])
    keys = ('next_rho_position', 'next_rho_orientation', 'process_envelope_minimum_m',
            'obstacle_collision', 'environment_collision', 'self_collision',
            'reference_near_penalty', 'r_goal', 'reference_collision_penalty')
    traces, summaries = {}, {}
    with ParallelThesisEnvPool(cfg, list(range(58000, 58008)), cpu_ids=cfg['train']['cpu_ids'][:8], step_info_keys=keys) as pool:
        for switch in (101, 61):
            resets = pool.reset_many({i: dict(scene='static', terminate_on_success=False) for i in range(8)},
                                     seeds=dict(enumerate(SEEDS)))
            obs = np.stack([resets[i][0] for i in range(8)])
            traces[switch] = {seed: [] for seed in SEEDS}
            for step in range(1, 101):
                prepared = agent.prepare_observations(obs, pool)
                actions, _, _, policy = agent.act(prepared, deterministic=True)
                if step >= switch:
                    actions = actions - policy['residual_actions']
                results = pool.step_many(dict(enumerate(actions)))
                for i, seed in enumerate(SEEDS):
                    obs[i], reward, _, _, _, info = results[i]
                    traces[switch][seed].append(dict(step=step, reward=float(reward), **info))
            summaries[switch] = {}
            for seed, rows in traces[switch].items():
                summaries[switch][seed] = dict(
                    final_position_mm=1000 * rows[-1]['next_rho_position'],
                    final_orientation_rad=rows[-1]['next_rho_orientation'],
                    collision=any(r['obstacle_collision'] or r['environment_collision'] or r['self_collision'] for r in rows),
                    whole_process_min_mm=1000 * min(r['process_envelope_minimum_m'] for r in rows),
                    late_process_min_mm=1000 * min(r['process_envelope_minimum_m'] for r in rows[60:]),
                    late_near_penalty=sum(r['reference_near_penalty'] for r in rows[60:]),
                    return_sum=sum(r['reward'] for r in rows),
                    late_return=sum(r['reward'] for r in rows[60:]))
            print('SWITCH', switch, json.dumps(native(summaries[switch])), flush=True)
    # The first 60 decisions must be identical in the two branches.
    assert all(traces[101][s][:60] == traces[61][s][:60] for s in SEEDS)
    save_new(OUT / 'late_base_counterfactual.json', dict(
        checkpoint=str(MODELS['rehearsal']), seeds=SEEDS, protocol='Full Residual for first 60 identical decisions; then compare full Residual vs frozen Base-only for steps 61-100. Same controller, physics, reward, horizon. Diagnostic intervention only.',
        summary=summaries, traces=traces))


if __name__ == '__main__':
    main()
