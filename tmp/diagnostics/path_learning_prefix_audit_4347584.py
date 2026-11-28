"""Probe PPO credit assignment with short, fixed-prefix action interventions."""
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
OUT=RUN/'diagnostics/path_learning_prefix_audit_step4347584.json'
SEEDS=[41001,41008,41057,41628,41764,41820,41027,41275]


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
    cpus=sorted(set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids']))[:8]
    if len(cpus)<8:cpus=None
    keys=('goal_error_norm','next_rho_orientation','process_envelope_minimum_m',
          'obstacle_collision','environment_collision','self_collision','reference_near_penalty')
    results={}
    with ParallelThesisEnvPool(cfg,list(range(53000,53008)),cpu_ids=cpus,step_info_keys=keys) as pool:
        for prefix in [0,1,2,3]:
            reset=pool.reset_many({i:dict(scene='static',terminate_on_success=False) for i in range(8)},seeds=dict(enumerate(SEEDS)))
            obs=np.stack([reset[i][0] for i in range(8)])
            results[prefix]={s:[] for s in SEEDS}
            for step in range(1,101):
                prepared=agent.prepare_observations(obs,pool)
                value=agent.predict_values(prepared)
                action,_,_,policy=agent.act_for_deployment(prepared,np.zeros(8,dtype=np.float32),residual_cutoff_position_m=None)
                if step<=prefix:
                    action=policy['base_actions']+np.clip(1.25*policy['residual_actions'],-agent.residual_action_limit,agent.residual_action_limit)
                nexts=pool.step_many(dict(enumerate(action)))
                for i,s in enumerate(SEEDS):
                    obs[i],reward,_,_,_,info=nexts[i]
                    row=dict(step=step,value=float(value[i]),reward=reward,**info)
                    if step<=5:
                        row.update(prepared=prepared[i],base=policy['base_actions'][i],residual=policy['residual_actions'][i],action=action[i])
                    results[prefix][s].append(row)
            print('PREFIX',prefix,{s:dict(collision=any(x['obstacle_collision'] or x['environment_collision'] for x in results[prefix][s]),return_sum=round(sum(x['reward'] for x in results[prefix][s]),1)) for s in SEEDS},flush=True)
    OUT.write_text(json.dumps(native(dict(protocol='Scale Residual by 1.25 within unchanged +/-6deg only for the first N decisions; then follow original deterministic policy. Full episode, unchanged controller/reward/scenes.',gamma=agent.gamma,results=results))),encoding='utf-8')
    print('SAVED',OUT,flush=True)


if __name__=='__main__':main()
