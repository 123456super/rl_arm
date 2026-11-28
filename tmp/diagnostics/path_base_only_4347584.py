"""Frozen-Base counterfactual on the same selected path scenes."""
from copy import deepcopy
from pathlib import Path
import json
import os

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT = RUN / 'diagnostics/path_base_only_step4347584.json'
SEEDS = [41001,41006,41007,41008,41010,41027,41030,41033,41035,41057,41184,41275,41379,41390,41628,41691,41764,41820,41886]


def native(x):
    if isinstance(x, dict): return {str(k):native(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [native(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    return x


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']='cuda:0';cfg['device_selection']['print_summary']=False
    env=ThesisHomotopyEnv(cfg);dim=env.observation_space.shape[0];env.close()
    agent=ThesisPPOAgent(dim,6,cfg);load_policy_for_evaluation(agent,payload['agent'])
    cpus=sorted(set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids']))[1:9]
    if len(cpus)<8: cpus=None
    keys=('goal_error_norm','next_rho_orientation','ee_position','process_envelope_minimum_m',
          'process_envelope_below_margin_duration_s','obstacle_collision','environment_collision',
          'self_collision','r_goal','reference_near_penalty','reference_collision_penalty')
    data={}
    with ParallelThesisEnvPool(cfg,list(range(51000,51008)),cpu_ids=cpus,step_info_keys=keys) as pool:
        for off in range(0,len(SEEDS),8):
            group=SEEDS[off:off+8];n=len(group);padded=group+[group[-1]]*(8-n)
            resets=pool.reset_many({i:dict(scene='static',terminate_on_success=False) for i in range(8)},seeds=dict(enumerate(padded)))
            obs=np.stack([resets[i][0] for i in range(8)])
            for seed in group: data[seed]=[]
            for step in range(1,101):
                actions=agent.predict_base_actions(obs)
                results=pool.step_many(dict(enumerate(actions)))
                for i in range(8):
                    obs[i],reward,_,_,_,info=results[i]
                    if i<n:
                        data[group[i]].append(dict(step=step,reward=reward,action=actions[i],**info))
            print('BASE_GROUP',group,flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(native(data)),encoding='utf-8');print('SAVED',OUT,flush=True)


if __name__=='__main__': main()
