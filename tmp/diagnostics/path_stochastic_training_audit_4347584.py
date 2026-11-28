"""Measure early-collision exploration at fixed scenes under the training sampler."""
from copy import deepcopy
from pathlib import Path
import json
import os
import numpy as np
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent,load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT=RUN/'diagnostics/path_stochastic_training_audit_step4347584.json'
SEEDS=[41001,41008,41057,41628,41764,41820,41027,41275]


def native(x):
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    if OUT.exists():raise FileExistsError(OUT)
    torch.set_num_threads(1);torch.manual_seed(64001);np.random.seed(64001)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']='cuda:0';cfg['device_selection']['print_summary']=False
    env=ThesisHomotopyEnv(cfg);dim=env.observation_space.shape[0];env.close()
    agent=ThesisPPOAgent(dim,6,cfg);load_policy_for_evaluation(agent,payload['agent'])
    cpus=sorted(set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids']))[:8]
    if len(cpus)<8:cpus=None
    keys=('goal_error_norm','process_envelope_minimum_m','obstacle_collision','environment_collision',
          'reference_near_penalty','r_goal','reference_collision_penalty')
    data={s:[] for s in SEEDS}
    with ParallelThesisEnvPool(cfg,list(range(54000,54008)),cpu_ids=cpus,step_info_keys=keys) as pool:
        for repeat in range(48):
            reset=pool.reset_many({i:dict(scene='static',terminate_on_success=False) for i in range(8)},seeds=dict(enumerate(SEEDS)))
            obs=np.stack([reset[i][0] for i in range(8)]);traces={s:[] for s in SEEDS}
            for step in range(1,9):
                prepared=agent.prepare_observations(obs,pool)
                actions,_,values,pi=agent.act(prepared,deterministic=False,episode_fraction=(step-1)/100)
                nexts=pool.step_many(dict(enumerate(actions)))
                for i,s in enumerate(SEEDS):
                    obs[i],reward,_,_,_,info=nexts[i]
                    traces[s].append(dict(step=step,reward=reward,value=float(values[i]),action=actions[i],std_scale=float(pi['std_scale'][i,0]),**info))
            for s in SEEDS:data[s].append(traces[s])
            if (repeat+1)%8==0:print('REPEATS',repeat+1,flush=True)
    OUT.write_text(json.dumps(native(dict(protocol='48 independent policy-noise repeats per fixed scene, first 8 decisions. Actual training action sampler, full Residual, unchanged controller. Survival is not full-episode success.',results=data))),encoding='utf-8')
    for s,episodes in data.items():
        print('SEED',s,'no_contact_first8',sum(not any(x['obstacle_collision'] or x['environment_collision'] for x in ep) for ep in episodes),'margin30_first8',sum(all(x['process_envelope_minimum_m']>=.03 for x in ep) for ep in episodes))
    print('SAVED',OUT,flush=True)


if __name__=='__main__':main()
