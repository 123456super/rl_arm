"""Read-only, paired batch-8 replay; score both policies with process envelopes."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import clearance_margin_penalty

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'outputs/ppo/s1_single_obb_margin30_only_input58_fresh3m_seed11001'
NEW = ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
SEEDS = (41001, 41008, 41057, 41072, 41195, 41207, 41217, 41238,
         41251, 41379, 41576, 41628, 41764, 41820, 41873, 41943)
OUT = NEW/'diagnostics/collision16_comparison_step3516096.json'


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    return value


def run(checkpoint):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = deepcopy(payload['config'])
    cfg['device_selection']['print_summary'] = False
    cfg['device'] = 'cuda:0'
    cfg['thesis']['reward']['reference_clearance_process_minimum'] = True
    template = ThesisHomotopyEnv(cfg)
    obs_dim = template.observation_space.shape[0]
    template.close()
    agent = ThesisPPOAgent(obs_dim, 6, cfg)
    load_policy_for_evaluation(agent, payload['agent'])
    keys = ('next_rho_position', 'next_rho_orientation', 'r_goal', 'reference_collision_penalty',
            'reference_near_penalty', 'process_envelope_minimum_m', 'endpoint_envelope_minimum_m',
            'process_envelope_below_margin_duration_s', 'obstacle_collision', 'environment_collision',
            'self_collision', 'collision', 'distance_body', 'joint_velocity_limiter_fraction',
            'joint_acceleration_limiter_fraction', 'reference_error', 'executed_substeps', 'goal_error_norm')
    rows = {}
    with ParallelThesisEnvPool(cfg, [50000+i for i in range(8)],
        cpu_ids=cfg['train']['cpu_ids'][:8], step_info_keys=keys) as pool:
        for offset in range(0, len(SEEDS), 8):
            seeds = SEEDS[offset:offset+8]
            reset = pool.reset_many({i: dict(scene='static', terminate_on_success=False) for i in range(8)},
                                   seeds=dict(enumerate(seeds)))
            obs = np.stack([reset[i][0] for i in range(8)])
            for i, seed in enumerate(seeds):
                info = reset[i][1]
                rows[seed] = dict(seed=seed, layout=info['obstacle_layout'], goal=info['goal_position'], steps=[])
            for step in range(1, 101):
                prepared = agent.prepare_observations(obs, pool)
                actions, _, _, policy = agent.act_for_deployment(prepared, np.zeros(8, dtype=np.float32),
                                                               residual_cutoff_position_m=None)
                results = pool.step_many(dict(enumerate(actions)))
                for i, seed in enumerate(seeds):
                    next_obs, reward, _, _, _, info = results[i]
                    obs[i] = next_obs
                    d = info['endpoint_envelope_minimum_m']
                    endpoint_cost, _ = clearance_margin_penalty((d,), warning_distance=.08,
                        warning_weight=20., guard_distance=.03, guard_weight=80., warning_power=4., margin_only=True)
                    rows[seed]['steps'].append(dict(step=step,
                        p=info['next_rho_position'], orientation=info['next_rho_orientation'],
                        endpoint_gap=d, process_gap=info['process_envelope_minimum_m'],
                        violation_time=info['process_envelope_below_margin_duration_s'],
                        process_near_cost=info['reference_near_penalty'], endpoint_near_cost=endpoint_cost,
                        collision_cost=info['reference_collision_penalty'], goal_reward=info['r_goal'],
                        common_process_reward=reward,
                        old_endpoint_reward=info['r_goal']-endpoint_cost-info['reference_collision_penalty'],
                        obstacle_collision=info['obstacle_collision'], plane_collision=info['environment_collision'],
                        self_collision=info['self_collision'], collision=info['collision'],
                        base=policy['base_actions'][i], residual=policy['residual_actions'][i], action=actions[i],
                        clearances=info['distance_body'], speed_clip=info['joint_velocity_limiter_fraction'],
                        accel_clip=info['joint_acceleration_limiter_fraction']))
            print(f'{checkpoint.parent.parent.name}: finished seeds {seeds}', flush=True)
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    old = run(OLD/'checkpoints/step_3000000.pt')
    new = run(NEW/'checkpoints/step_3516096.pt')
    for seed in SEEDS:
        np.testing.assert_array_equal(old[seed]['goal'], new[seed]['goal'])
        assert old[seed]['layout'] == new[seed]['layout']
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(native(dict(seeds=SEEDS, protocol='batch8 full residual, original 100 steps; old policy process-cost rescored only',
        old=old, new=new)), indent=2), encoding='utf-8')
    print(f'saved {OUT}', flush=True)


if __name__ == '__main__':
    main()
