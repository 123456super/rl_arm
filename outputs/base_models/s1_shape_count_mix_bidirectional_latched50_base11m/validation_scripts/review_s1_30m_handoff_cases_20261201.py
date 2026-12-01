"""Read-only contact instrumentation for two deployment-policy replays."""
from pathlib import Path
import sys
import csv
import json
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/core'))
import visualize_thesis_ppo as replay
import numpy as np
import torch
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.simulation import mujoco_backend as p
from rl_risk_sac.simulation.obstacle_primitives import apply_evaluation_shape

PACKAGE = ROOT / 'outputs/base_models/s1_shape_count_mix_30m_candidate_bidirectional_latched50_base11m'
REFERENCE = ROOT / 'outputs/base_models/s1_shape_generalization_bidirectional_latched50_base11m'
ORIGINAL = ROOT / 'outputs/evaluation/s1_shape_count_30m_fixed5_20261201_131526'
PARAMETERS = dict(base_full_m=.08,base_risk_m=.03,base_min_weight=.25,base_closing_full_m=.005,
                  residual_full_m=.05,residual_limited_m=.08,residual_base_ratio=.25,
                  goal_start_m=.10,goal_full_m=.075)

class ContactTraceEnv(ThesisHomotopyEnv):
    """Read existing contacts after the original collision predicate, without a forward call."""
    recording = False

    def _collision_events(self):
        events = super()._collision_events()
        if not self.recording or not any(events.values()):
            return events
        world = p._world(self.client_id)
        labels = self._process_contact_plan.labels
        names = {v:k for k,v in self._link_name_to_id.items()}
        for contact in world.data.contact:
            ga,gb = map(int,contact.geom)
            flag = int(labels[ga,gb])
            if contact.dist > 0 or not flag:
                continue
            ba,la = world.body_and_link(ga)
            bb,lb = world.body_and_link(gb)
            key = (self.trace_decision,ga,gb)
            if key not in self.trace_contacts:
                self.trace_contacts[key] = dict(decision=self.trace_decision,
                    first_time_s=float(world.data.time),last_time_s=float(world.data.time),
                    flag=flag,body_a=ba,link_a=names.get(la,str(la)) if ba==self.robot_id else str(la),
                    body_b=bb,link_b=names.get(lb,str(lb)) if bb==self.robot_id else str(lb),
                    obstacle_a_index=(self._obstacle_body_ids.index(ba) if ba in self._obstacle_body_ids else None),
                    obstacle_b_index=(self._obstacle_body_ids.index(bb) if bb in self._obstacle_body_ids else None),
                    geom_a=world.model.geom(ga).name,geom_b=world.model.geom(gb).name,
                    minimum_distance_m=float(contact.dist),first_position=contact.pos.tolist())
            record = self.trace_contacts[key]
            record['last_time_s']=float(world.data.time)
            record['minimum_distance_m']=min(record['minimum_distance_m'],float(contact.dist))
        return events

def replay_case(checkpoint,shape,seed,output,version,batch_size=16):
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=replay.load_evaluation_config(payload,'s1',seed,'cuda:0',PACKAGE/'configs/count_5.yaml')
    apply_evaluation_shape(config['thesis'],shape)
    env=ContactTraceEnv(config)
    try:
        env.configure_episode('static',terminate_on_success=False)
        observation,reset=env.reset(seed=seed)
        agent=replay.ThesisPPOAgent(int(env.observation_space.shape[0]),int(env.action_space.shape[0]),config)
        replay.load_policy_for_evaluation(agent,payload['agent'],use_checkpoint_base=True)
        env.trace_contacts={}
        env.recording=True
        latch=np.zeros(batch_size,dtype=bool)
        error=float(reset['goal_error_norm'])
        rows=[]
        first_handoff=None
        handoff_state=None
        decision=0
        terminated=truncated=False
        while not (terminated or truncated):
            decision+=1
            env.trace_decision=decision
            prepared=agent.prepare_observations(observation[None,:],env)
            batch=np.repeat(prepared,batch_size,axis=0)
            errors=np.full(batch_size,error,dtype=np.float32)
            _,_,_,policy=agent.act_for_deployment(batch,errors,residual_cutoff_position_m=None)
            current,predicted=replay.base_predicted_envelope_clearances(batch,max_obstacles=agent.max_obstacles,
                feature_dim=agent.obstacle_feature_dim,
                plane_clearance_enabled=env._plane_clearance_enabled if agent.mounting_plane_in_safety_set else None)
            actions,weight,authority,latch=replay.compose_bidirectional_action(
                policy['base_actions'],policy['residual_actions'],current,predicted,errors,
                residual_cutoff_position_m=.05,base_handoff_latched=latch,**PARAMETERS)
            before=error
            q,_=env.robot.joint_state_exact()
            if latch[0] and first_handoff is None:
                first_handoff=decision
                handoff_state={'decision':decision,'position_error_m':before,'qpos':q.tolist(),
                    'current_envelope_clearance_m':current[0].tolist(),
                    'predicted_base_endpoint_clearance_m':predicted[0].tolist()}
            observation,reward,cost,terminated,truncated,info=env.step(actions[0].copy())
            error=float(info['goal_error_norm'])
            row=dict(step=decision,position_before_m=before,position_after_m=error,
                orientation_error_rad=float(info['orientation_error_norm']),
                base_handoff_latched=bool(latch[0]),base_weight=float(weight[0]),residual_authority=float(authority[0]),
                collision=bool(info['collision']),obstacle_collision=bool(info['obstacle_collision']),
                self_collision=bool(info['self_collision']),environment_collision=bool(info['environment_collision']),
                current_clearance_min_m=float(np.min(current[0])),
                predicted_clearance_min_m=float(np.min(predicted[0])),
                process_envelope_minimum_m=float(info['process_envelope_minimum_m']),
                d_min_m=float(info['d_min']),joint_positions_before=json.dumps(q.tolist()),
                executed_action=json.dumps(actions[0].tolist()))
            rows.append(row)
        contacts=list(env.trace_contacts.values())
        original=next(r for r in csv.DictReader((ORIGINAL/f'{shape}.csv').open()) if int(r['seed'])==seed)
        result={'version':version,'checkpoint':str(checkpoint),'checkpoint_step':int(payload['global_step']),
            'shape':shape,'seed':seed,'policy_batch_size':batch_size,'length':len(rows),
            'initial_position_m':float(reset['goal_error_norm']),'obstacle_shapes':reset.get('obstacle_shapes'),
            'goal_position':reset['goal_position'].tolist(),'first_base_handoff_step':first_handoff,
            'handoff_state':handoff_state,
            'final_position_m':error,'final_orientation_rad':float(info['orientation_error_norm']),
            'collision_steps':[r['step'] for r in rows if r['collision']],
            'collision_before_steps':[r['step'] for r in rows if r['collision'] and not r['base_handoff_latched']],
            'collision_after_steps':[r['step'] for r in rows if r['collision'] and r['base_handoff_latched']],
            'contacts':contacts,'parameters':PARAMETERS,
            'original_30m_csv_row':original if version=='30m' else None}
        if version=='30m':
            result['original_comparison']={
                'handoff_step_equal':first_handoff==int(original['first_base_handoff_step']),
                'final_position_abs_difference_m':abs(error-float(original['final_position_m'])),
                'final_orientation_abs_difference_rad':abs(float(info['orientation_error_norm'])-float(original['final_orientation_rad'])),
                'collision_before_equal':bool(result['collision_before_steps'])==(original['collision_before_base_handoff'].lower()=='true'),
                'collision_after_equal':bool(result['collision_after_steps'])==(original['collision_after_base_handoff'].lower()=='true')}
        stem=output/f'{shape}_{seed}_{version}'
        with stem.with_suffix('.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        stem.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ['version','shape','seed','first_base_handoff_step','final_position_m',
            'final_orientation_rad','collision_before_steps','collision_after_steps']},ensure_ascii=False),flush=True)
        return result
    finally:
        env.close()

def main():
    output=Path(sys.argv[1]).resolve()
    output.mkdir(parents=True)
    results=[]
    for shape,seed in [('sphere',51372),('mixed',51121)]:
        for version,path in [('30m',PACKAGE/'s1_candidate.pt'),('20m',REFERENCE/'s1_baseline.pt')]:
            results.append(replay_case(path,shape,seed,output,version))
    (output/'review_summary.json').write_text(json.dumps({'completed_at':datetime.now().astimezone().isoformat(),
        'cases':results},ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    main()
