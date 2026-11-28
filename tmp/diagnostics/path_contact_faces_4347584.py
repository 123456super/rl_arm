"""Locate the obstacle face at the first physical contact in six path failures."""
from copy import deepcopy
from pathlib import Path
import json
import os
import numpy as np
import pybullet as p
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT=RUN/'diagnostics/path_contact_faces_step4347584.json'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']='cuda:0';cfg['device_selection']['print_summary']=False
    free=set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids'])
    if free:os.sched_setaffinity(0,{min(free)})
    env=ThesisHomotopyEnv(cfg);agent=ThesisPPOAgent(env.observation_space.shape[0],6,cfg);load_policy_for_evaluation(agent,payload['agent'])
    original=env._collision_events;capture={};faces={}
    names={i:n for n,i in env._link_name_to_id.items()}
    def wrapped():
        result=original()
        for point in p.getContactPoints(bodyA=env.robot_id,physicsClientId=env.client_id):
            if point[8]>0 or int(point[2]) not in env._obstacle_body_ids:continue
            link=names.get(int(point[3]),str(point[3]))
            if link not in capture or point[8]<capture[link]['distance']:
                rotation=np.array(p.getMatrixFromQuaternion(env.obstacle_quaternion)).reshape(3,3)
                local=rotation.T@(np.array(point[6])-env.obstacle_position)
                normalized=local/env.obstacle_half_extents
                axis=int(np.argmax(np.abs(normalized)))
                capture[link]=dict(link=link,distance=float(point[8]),world_position=list(point[6]),
                    normalized_box_coordinate=normalized.tolist(),face='XYZ'[axis]+('+' if normalized[axis]>0 else '-'))
        return result
    try:
        for seed in [41001,41008,41057,41628,41764,41820]:
            env._collision_events=original
            env.configure_episode(scene='static',terminate_on_success=False);obs,_=env.reset(seed=seed)
            env._collision_events=wrapped
            for step in range(1,11):
                capture.clear()
                prepared=np.repeat(agent.prepare_observations(obs[None,:],env),8,axis=0)
                actions,_,_,_=agent.act_for_deployment(prepared,np.zeros(8,dtype=np.float32),residual_cutoff_position_m=None)
                obs,_,_,_,_,info=env.step(actions[0])
                if info['obstacle_collision']:
                    faces[seed]=dict(step=step,contacts=deepcopy(capture));break
    finally:env.close()
    OUT.write_text(json.dumps(faces),encoding='utf-8');print(json.dumps(faces));print('SAVED',OUT)


if __name__=='__main__':main()
