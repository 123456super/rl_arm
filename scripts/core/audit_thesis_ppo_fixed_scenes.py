#!/usr/bin/env python3
"""Audit early exploration and local V self-consistency at fixed static scenes.

Always uses full Residual and checkpoint execution settings. Surviving the
short window is not complete-episode success. This never updates weights.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.utils.frozen_base import add_frozen_base_arguments
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv


def summarize_samples(episodes: list[list[dict]], gamma: float, margin: float) -> dict:
    horizon = len(episodes[0])
    targets = np.array([
        sum(gamma**k * ep[k]['reward'] for k in range(horizon-1))
        + gamma**(horizon-1) * ep[-1]['value'] for ep in episodes
    ])
    values = np.array([ep[0]['value'] for ep in episodes])
    return dict(repeats=len(episodes), decisions=horizon,
        no_contact_episodes=sum(not any(x['obstacle_collision'] or x['environment_collision'] or x['self_collision'] for x in ep) for ep in episodes),
        margin_satisfied_episodes=sum(all(x['process_envelope_minimum_m']>=margin for x in ep) for ep in episodes),
        initial_value_mean=float(values.mean()), bootstrapped_target_mean=float(targets.mean()),
        target_standard_error=float(targets.std(ddof=1)/np.sqrt(len(targets))) if len(targets)>1 else None,
        bootstrap_bias_mean=float((targets-values).mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    add_frozen_base_arguments(parser)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--repeats',type=int,default=48)
    parser.add_argument('--decisions',type=int,default=8)
    parser.add_argument('--num-envs',type=int,default=8)
    parser.add_argument('--sampling-seed',type=int,default=64001)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.repeats<1 or args.decisions<2 or args.num_envs<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error('positive repeats/envs, >=2 decisions and unique seeds required')
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1);torch.manual_seed(args.sampling_seed);np.random.seed(args.sampling_seed)
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']=args.device;cfg['device_selection']['print_summary']=False
    if cfg['thesis']['stage']!='s1' or not cfg['thesis']['reward'].get('reference_clearance_process_minimum',False):
        raise ValueError('this audit requires an S1 process-minimum checkpoint')
    if args.decisions>=cfg['thesis']['horizon']:
        raise ValueError('audit window must be shorter than the task horizon')
    env=ThesisHomotopyEnv(cfg);dim=env.observation_space.shape[0];env.close()
    agent=ThesisPPOAgent(dim,6,cfg);load_policy_for_evaluation(agent,payload['agent'],
        base_actor_checkpoint=args.base_actor_checkpoint, use_checkpoint_base=args.use_checkpoint_base)
    cpus=cfg['train'].get('cpu_ids',[])[:args.num_envs] if cfg['train'].get('cpu_affinity',False) else None
    keys=('goal_error_norm','process_envelope_minimum_m','obstacle_collision','environment_collision',
          'self_collision','reference_near_penalty','r_goal','reference_collision_penalty')
    data={s:[] for s in args.seeds}
    with ParallelThesisEnvPool(cfg,[55000+i for i in range(args.num_envs)],cpu_ids=cpus,step_info_keys=keys) as pool:
        for offset in range(0,len(args.seeds),args.num_envs):
            group=args.seeds[offset:offset+args.num_envs]
            padded=group+[group[-1]]*(args.num_envs-len(group))
            for repeat in range(args.repeats):
                resets=pool.reset_many({i:dict(scene='static',terminate_on_success=False) for i in range(args.num_envs)},seeds=dict(enumerate(padded)))
                obs=np.stack([resets[i][0] for i in range(args.num_envs)]);traces={s:[] for s in group}
                for step in range(1,args.decisions+1):
                    prepared=agent.prepare_observations(obs,pool)
                    # Current resumed Experiment A/B has global episode_fraction>=1;
                    # _sample_gaussian then uses one Gaussian draw per action.
                    actions,_,values,_=agent.act(prepared,deterministic=False,episode_fraction=1.)
                    results=pool.step_many(dict(enumerate(actions)))
                    for i in range(args.num_envs):
                        obs[i],reward,_,_,_,info=results[i]
                        if i<len(group):traces[group[i]].append(dict(step=step,reward=float(reward),value=float(values[i]),**info))
                for s in group:data[s].append(traces[s])
                if (repeat+1)%8==0 or repeat+1==args.repeats:
                    print(f'seeds={group} repeats={repeat+1}/{args.repeats}',flush=True)
    margin=float(cfg['thesis']['reward']['reference_clearance_guard_distance_m'])
    report=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_step=payload.get('global_step',payload.get('step')),
        gamma=agent.gamma,margin_m=margin,residual_handoff_mode='full',sampling_seed=args.sampling_seed,
        bootstrap_steps=args.decisions-1,
        interpretation='Early-window survival only. Target includes future V, not independent true long-term return.',
        summary={s:summarize_samples(v,agent.gamma,margin) for s,v in data.items()},episodes=data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as file:json.dump(report,file,ensure_ascii=False,indent=2)
    print(json.dumps(report['summary'],ensure_ascii=False),flush=True)
    print(f'saved {args.output}',flush=True)


if __name__=='__main__':main()
