"""Recover full 3D obstacle orientation for the traced scenes."""
from pathlib import Path
from copy import deepcopy
import json
import os
import numpy as np
import pybullet as p
import torch
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT=RUN/'diagnostics/path_geometry_step4347584.json'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config'])
    free=set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids'])
    if free:os.sched_setaffinity(0,{min(free)})
    traces=json.loads((RUN/'diagnostics/path_success_failure_step4347584.json').read_text())['traces']
    contacts=json.loads((RUN/'diagnostics/path_contact_faces_step4347584.json').read_text())
    env=ThesisHomotopyEnv(cfg);data={}
    try:
        for seed,T in traces.items():
            env.configure_episode(scene='static',terminate_on_success=False);_,info=env.reset(seed=int(seed))
            q=env.obstacle_quaternion;rot=np.array(p.getMatrixFromQuaternion(q)).reshape(3,3)
            center=env.obstacle_position;half=env.obstacle_half_extents
            world_half=np.abs(rot)@half
            data[seed]=dict(euler_deg=np.rad2deg(p.getEulerFromQuaternion(q)).tolist(),
                quaternion=q.tolist(),world_full_size_mm=(2*world_half*1000).tolist(),
                world_bottom_top_mm=[float(center[2]-world_half[2])*1000,float(center[2]+world_half[2])*1000])
            if seed in contacts:
                for link,c in contacts[seed]['contacts'].items():
                    face=c['face'];axis='XYZ'.index(face[0]);normal=rot[:,axis]*(1 if face[1]=='+' else -1)
                    c['outward_normal_world']=normal.tolist()
                data[seed]['first_contact']=contacts[seed]
    finally:env.close()
    OUT.write_text(json.dumps(data),encoding='utf-8')
    for seed in ['41001','41027','41008','41886','41057','41691','41628','41390','41764','41275','41820','41184']:
        print(seed,json.dumps(data[seed]))


if __name__=='__main__':main()
