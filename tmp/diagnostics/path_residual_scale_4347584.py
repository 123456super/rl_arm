"""Offline causal check: scale Residual within its original +/-6 degree bound."""
from copy import deepcopy
from pathlib import Path
import json
import os

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT=RUN/'diagnostics/path_residual_scale_step4347584.json'
SEEDS=[41001,41008,41057,41379,41628,41764,41820]


def native(x):
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    if OUT.exists():raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']='cuda:0';cfg['device_selection']['print_summary']=False
    env=ThesisHomotopyEnv(cfg);dim=env.observation_space.shape[0];env.close()
    agent=ThesisPPOAgent(dim,6,cfg);load_policy_for_evaluation(agent,payload['agent'])
    cpus=sorted(set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids']))[1:9]
    if len(cpus)<8:cpus=None
    keys=('goal_error_norm','next_rho_orientation','process_envelope_minimum_m','obstacle_collision',
          'environment_collision','self_collision','reference_near_penalty','joint_velocity_limiter_fraction')
    data={}
    with ParallelThesisEnvPool(cfg,list(range(52000,52008)),cpu_ids=cpus,step_info_keys=keys) as pool:
        for scale in [.75,1.25,1.5]:
            seeds=SEEDS+[SEEDS[-1]]
            resets=pool.reset_many({i:dict(scene='static',terminate_on_success=False) for i in range(8)},seeds=dict(enumerate(seeds)))
            obs=np.stack([resets[i][0] for i in range(8)])
            data[scale]={s:[] for s in SEEDS}
            for step in range(1,101):
                prepared=agent.prepare_observations(obs,pool)
                _,_,_,policy=agent.act_for_deployment(prepared,np.zeros(8,dtype=np.float32),residual_cutoff_position_m=None)
                residual=np.clip(scale*policy['residual_actions'],-agent.residual_action_limit,agent.residual_action_limit)
                actions=policy['base_actions']+residual
                results=pool.step_many(dict(enumerate(actions)))
                for i in range(8):
                    obs[i],reward,_,_,_,info=results[i]
                    if i<len(SEEDS):data[scale][SEEDS[i]].append(dict(step=step,reward=reward,**info))
            print('SCALE',scale,{s:any(x['obstacle_collision'] or x['environment_collision'] for x in data[scale][s]) for s in SEEDS},flush=True)
    OUT.write_text(json.dumps(native(dict(protocol='Full residual, scale then clamp to unchanged +/-6 deg. Base, controller, reward and scenes unchanged; offline diagnostic only.',results=data))),encoding='utf-8')
    print('SAVED',OUT,flush=True)


if __name__=='__main__':main()
