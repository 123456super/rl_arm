"""Read-only case-matched trajectory diagnostics, no training changes."""
from copy import deepcopy
from pathlib import Path
import csv
import json
import os
import time

import numpy as np
import pybullet as bullet
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001'
CHECKPOINT = RUN / 'checkpoints/step_4347584.pt'
EVAL = RUN / 'deterministic_eval_step4347584_seed41001_1000_full.csv'
OUT = RUN / 'diagnostics/path_success_failure_step4347584.json'


def native(x):
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [native(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    config = deepcopy(payload['config'])
    config['device'] = 'cuda:0'
    config['device_selection']['print_summary'] = False
    available = set(os.sched_getaffinity(0)) - set(config['train']['cpu_ids'])
    if available:
        os.sched_setaffinity(0, {min(available)})
    rows = list(csv.DictReader(EVAL.open()))
    reference = {int(r['seed']): r for r in rows}
    failed = [int(r['seed']) for r in rows if r['obstacle_layout'] == 'suspended_path' and r['collision'] == 'True']
    successful = [int(r['seed']) for r in rows if r['obstacle_layout'] == 'suspended_path' and r['collision'] == 'False' and int(r['first_pose5_step']) > 0]
    candidates = set(failed)
    for seed in failed:
        ordered = sorted(successful, key=lambda s: abs(float(reference[s]['initial_position_m']) - float(reference[seed]['initial_position_m'])))
        candidates.update(ordered[:12])
    candidates.update([41006, 41030, 41035, 41007, 41010, 41033])
    env = ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], 6, config)
    load_policy_for_evaluation(agent, payload['agent'])
    metadata = {}
    started = time.perf_counter()
    try:
        for seed in sorted(candidates):
            env.configure_episode(scene='static', terminate_on_success=False)
            _, info = env.reset(seed=seed)
            pos = env.obstacle_position.copy()
            half = env.obstacle_half_extents.copy()
            quat = env.obstacle_quaternion.copy()
            yaw = bullet.getEulerFromQuaternion(quat)[2]
            start = np.asarray(info['ee_position'])
            goal = env.goal_position.copy()
            path = goal - start
            t = float(np.dot(pos-start, path)/np.dot(path, path))
            feature = np.concatenate((goal/.2, pos/.15, half/.06, [.5*np.cos(2*yaw), .5*np.sin(2*yaw)]))
            metadata[seed] = dict(seed=seed, layout=info['obstacle_layout'], goal=goal,
                start=start, obstacle=pos, full_size=2*half, yaw=yaw,
                initial_safety_gaps=env._distance_only_safety_clearances(),
                initial_external_mesh=info['external_mesh_d_min'],
                path_projection=t, feature=feature)
        pairs = []
        used = set()
        for seed in failed:
            options = [s for s in successful if s in metadata and s not in used]
            match = min(options, key=lambda s: np.linalg.norm(metadata[s]['feature']-metadata[seed]['feature']))
            used.add(match)
            pairs.append(dict(failed=seed, success=match,
                feature_distance=float(np.linalg.norm(metadata[match]['feature']-metadata[seed]['feature']))))
        selected = sorted(set(failed) | used | {41006, 41030, 41035, 41007, 41010, 41033})
        print('PAIRS', pairs, 'selected', selected, 'metadata_s',time.perf_counter()-started,flush=True)
        traces = {}
        original = env._collision_events
        id_to_name = {i: name for name, i in env._link_name_to_id.items()}
        contacts = dict(obstacle=set(), plane=set())
        def capture():
            result = original()
            for point in bullet.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id):
                if point[8] > 0:
                    continue
                other = int(point[2])
                if other in env._obstacle_body_ids:
                    contacts['obstacle'].add(id_to_name.get(int(point[3]), str(point[3])))
                elif other == env.mounting_plane_id:
                    contacts['plane'].add(id_to_name.get(int(point[3]), str(point[3])))
            return result
        env._collision_events = capture
        for seed in selected:
            env.configure_episode(scene='static', terminate_on_success=False)
            obs, info = env.reset(seed=seed)
            trace = []
            for step in range(1, 101):
                before_gaps = env._distance_only_safety_clearances()
                q_before, qdot_before = env.robot.joint_state_exact()
                ee_before = np.asarray(info['ee_position']).copy()
                prepared = agent.prepare_observations(obs[None, :], env)
                batch = np.repeat(prepared, 8, axis=0)
                actions, _, _, policy = agent.act_for_deployment(batch, np.zeros(8, dtype=np.float32), residual_cutoff_position_m=None)
                base = policy['base_actions'][0].copy()
                residual = policy['residual_actions'][0].copy()
                action = actions[0].copy()
                predicted_total = env.base_clearance_changes(action)*.2
                predicted_base = prepared[0, -8:]*.2
                contacts.clear()
                contacts.update(obstacle=set(), plane=set())
                obs, reward, _, terminated, truncated, info = env.step(action)
                after_gaps = env._distance_only_safety_clearances()
                q_after, qdot_after = env.robot.joint_state_exact()
                trace.append(dict(step=step, reward=reward, goal_reward=info['r_goal'],
                    near_cost=info['reference_near_penalty'], collision_cost=info['reference_collision_penalty'],
                    position=info['goal_error_norm'], orientation=info['next_rho_orientation'],
                    ee_before=ee_before, ee=info['ee_position'],
                    before_gaps=before_gaps, after_gaps=after_gaps,
                    process_gap=info['process_envelope_minimum_m'],
                    unsafe_duration=info['process_envelope_below_margin_duration_s'],
                    base=base, residual=residual, action=action,
                    q_before=q_before, q_after=q_after, qdot_before=qdot_before, qdot_after=qdot_after,
                    actual_delta=info['commanded_joint_delta'],
                    predicted_base_gap_delta=predicted_base, predicted_total_gap_delta=predicted_total,
                    speed_clip=info['joint_velocity_limiter_fraction'], accel_clip=info['joint_acceleration_limiter_fraction'],
                    obstacle_collision=info['obstacle_collision'], plane_collision=info['environment_collision'],
                    self_collision=info['self_collision'],
                    obstacle_contacts=sorted(contacts['obstacle']), plane_contacts=sorted(contacts['plane'])))
                if terminated or truncated:
                    break
            ref = reference[seed]
            traces[seed] = dict(metadata=metadata[seed], steps=trace,
                verification=dict(final_position_error_m=float(trace[-1]['position'])-float(ref['final_position_m']),
                    return_difference=sum(x['reward'] for x in trace)-float(ref['return']),
                    reference_collision=ref['collision'],
                    replay_collision=any(x['obstacle_collision'] or x['plane_collision'] or x['self_collision'] for x in trace)))
            print('TRACE',seed, traces[seed]['verification'],'elapsed',round(time.perf_counter()-started,1),flush=True)
    finally:
        env.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(native(dict(checkpoint=str(CHECKPOINT), protocol='single environment, repeated batch8 policy, full Residual, unchanged 100 steps; no counterfactual steps applied to physical environment', pairs=pairs, candidates=metadata, traces=traces)), ensure_ascii=False),encoding='utf-8')
    print('SAVED',OUT,flush=True)


if __name__ == '__main__':
    main()
