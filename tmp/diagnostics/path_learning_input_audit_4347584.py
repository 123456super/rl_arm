"""Check policy-input sensitivity and post-squash exploration, without updates."""
from copy import deepcopy
from pathlib import Path
import json
import os
import numpy as np
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent,load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
OUT=RUN/'diagnostics/path_learning_input_audit_step4347584.json'


def native(x):
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    if OUT.exists():raise FileExistsError(OUT)
    torch.set_num_threads(1);torch.manual_seed(63001)
    payload=torch.load(RUN/'checkpoints/step_4347584.pt',map_location='cpu',weights_only=False)
    cfg=deepcopy(payload['config']);cfg['device']='cuda:0';cfg['device_selection']['print_summary']=False
    free=set(os.sched_getaffinity(0))-set(cfg['train']['cpu_ids'])
    if free:os.sched_setaffinity(0,{min(free)})
    env=ThesisHomotopyEnv(cfg);agent=ThesisPPOAgent(env.observation_space.shape[0],6,cfg);load_policy_for_evaluation(agent,payload['agent'])
    pairs=json.loads((RUN/'diagnostics/path_success_failure_step4347584.json').read_text())['pairs']
    snapshots={}
    try:
        for seed in sorted(set(x[k] for x in pairs for k in ['failed','success'])):
            env.configure_episode(scene='static',terminate_on_success=False);obs,_=env.reset(seed=seed)
            prepared=agent.prepare_observations(obs[None,:],env)
            with torch.no_grad():
                t=torch.tensor(prepared,device=agent.device)
                base=agent.predict_base_actions(obs[None,:])[0]
                features=agent._encode_residual_observation(t,agent.actor_obstacle_encoder)
                normalized_base=torch.tensor(base,device=agent.device)/agent.action_limit
                x=torch.cat([features,normalized_base[None,:],agent._prediction_features(t)],dim=-1)
                latent=agent.residual_actor(x)
                mean=agent._squash_residual(latent)
                std=agent.actor_log_std.clamp(-5,1).exp()
                samples=agent._squash_residual(latent+std*torch.randn(100000,6,device=agent.device))
                layers=[];h=x
                for layer in agent.residual_actor:
                    h=layer(h)
                    if isinstance(layer,torch.nn.Tanh):layers.append(float((h.abs()>.99).float().mean()))
                snapshots[seed]=dict(prepared=prepared[0],residual_input=x[0].cpu().numpy(),base=base,
                    residual=mean[0].cpu().numpy(),latent=latent[0].cpu().numpy(),
                    actual_sample_std_deg=samples.std(0).cpu().numpy()*180/np.pi,
                    sample_p05_deg=torch.quantile(samples,.05,dim=0).cpu().numpy()*180/np.pi,
                    sample_p95_deg=torch.quantile(samples,.95,dim=0).cpu().numpy()*180/np.pi,
                    encoder_output=features[0,12:].cpu().numpy(),hidden_fraction_abs_gt99=layers)
        sensitivity=[]
        for pair in pairs:
            f=pair['failed'];s=pair['success'];X=np.array(snapshots[f]['residual_input']);Y=np.array(snapshots[s]['residual_input'])
            out=dict(failed=f,success=s)
            for label,lo,hi in [('pose_error',6,12),('obstacle_encoding',12,44),('base_action',44,50),('base_prediction',50,58)]:
                swapped=X.copy();swapped[lo:hi]=Y[lo:hi]
                with torch.no_grad():R=agent._squash_residual(agent.residual_actor(torch.tensor(swapped[None,:],dtype=torch.float32,device=agent.device)))[0].cpu().numpy()
                out[label]=dict(input_l2=float(np.linalg.norm(Y[lo:hi]-X[lo:hi])),
                    output_change_norm_deg=float(np.linalg.norm(R-np.array(snapshots[f]['residual']))*180/np.pi))
            sensitivity.append(out)
    finally:env.close()
    OUT.write_text(json.dumps(native(dict(snapshots=snapshots,sensitivity=sensitivity,latent_std_deg=np.exp(payload['agent']['actor_log_std'].numpy())*180/np.pi))),encoding='utf-8')
    print('SAVED',OUT)
    for x in sensitivity:print(x)


if __name__=='__main__':main()
