"""Paired dynamic transfer probes of a frozen static reaching system.

Static templates are sampled once and never resampled to hide mover failures.
A timed translating box is added to a successful closed-loop static route.
Its relevance is certified by executing the unchanged reference commands.
Oracle future positions are diagnostic only, never the deployed observation.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import json

import numpy as np

from rl_risk_sac.envs.generalization_scenes import (
    SceneObject, GeneralizationSceneGenerator, crossing_motion, motion_position, linear_crossing_motion,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_obstacles import _swept_obb_envelope
from rl_risk_sac.envs.thesis_scene_replay import (
    export_static_branch, export_dynamic_branch, import_static_branch,
)
from rl_risk_sac.risk.rl_gate import (
    GateEpisode, compose_gate_actions, frozen_candidates, gate_features,
    stack_gate_features, load_frozen_context, load_gate_for_environment,
)
from rl_risk_sac.risk.static_gate import checkpoint_sha256
from rl_risk_sac.simulation import mujoco_backend as sim


@dataclass(frozen=True)
class ProbeSettings:
    speed_m_s: float = .05
    half_extents_m: tuple = (.04, .04, .08)
    amplitude_range_m: tuple = (.12, .18)
    surface_gap_m: float = .02
    initial_clearance_m: float = .05
    earliest_contact_s: float = 1.2
    max_candidates: int = 48
    max_counterfactual_replays: int = 3

    def __post_init__(self):
        values=[self.speed_m_s,self.surface_gap_m,self.initial_clearance_m,self.earliest_contact_s,
                *self.half_extents_m,*self.amplitude_range_m]
        if (not np.isfinite(values).all() or min(values)<=0
                or len(self.half_extents_m)!=3 or len(self.amplitude_range_m)!=2
                or self.amplitude_range_m[0]>self.amplitude_range_m[1]
                or self.max_candidates<1 or self.max_counterfactual_replays<1):
            raise ValueError('invalid one-mover probe settings')


class DynamicProbeEnv(ThesisHomotopyEnv):
    """The oracle mode is available only in this evaluation environment."""
    prediction_evaluation_mode = 'lstm'
    prediction_window_start_s = 0.

    def set_prediction_window(self, start_s):
        start_s=float(start_s)
        if not np.isfinite(start_s) or not 0<=start_s<float(self.dynamic_prediction_times[-1]):
            raise ValueError('sweep window start must precede the last prediction timestamp')
        if start_s and self.prediction_evaluation_mode=='current':
            raise ValueError('a shifted sweep requires future predictions')
        self.prediction_window_start_s=start_s
        self._safety_clearance_cache=None
        self._dynamic_prediction_cache={}

    def _predicted_obstacle_envelope(self, obstacle_index):
        start=self.prediction_window_start_s
        if not start or not self.obstacle_dynamic_mask[obstacle_index]:
            # Keep the original full-window calculation bit for bit.
            return super()._predicted_obstacle_envelope(obstacle_index)
        positions=self._predicted_obstacle_positions(obstacle_index)
        times=np.r_[0.,self.dynamic_prediction_times]
        if len(positions)!=len(times):
            raise ValueError('windowed sweep requires all three future position predictions')
        boundary=np.array([np.interp(start,times,positions[:,axis]) for axis in range(3)])
        selected=np.vstack([boundary,positions[times>start]]).astype(np.float32)
        center,half=_swept_obb_envelope(selected,self.obstacle_half_extents_all[obstacle_index],
                                      self.obstacle_quaternions[obstacle_index])
        return center,(half+self.dynamic_prediction_margin).astype(np.float32),selected

    def _predicted_obstacle_positions(self, obstacle_index):
        if (not self.obstacle_dynamic_mask[obstacle_index]
                or self.prediction_evaluation_mode == 'lstm'):
            return super()._predicted_obstacle_positions(obstacle_index)
        if self.prediction_evaluation_mode == 'current':
            return self.obstacle_positions[obstacle_index][None].copy()
        if self.prediction_evaluation_mode != 'oracle':
            raise ValueError('unknown evaluation prediction mode')
        i = obstacle_index
        future = self.dynamic_motion_time + self.dynamic_prediction_times
        angles = self.dynamic_motion_phases[i] + self.dynamic_motion_angular_frequencies[i]*future
        positions = (self.dynamic_motion_centers[i]
            + self.dynamic_motion_amplitudes[i]*np.cos(angles)[:, None]*self.dynamic_motion_directions[i])
        return np.vstack([self.obstacle_positions[i], positions]).astype(np.float32)


def existing_objects(env):
    return [SceneObject(kind, half.copy(), quat.copy(), pos.copy(), layout)
            for kind, half, quat, pos, layout in zip(env.obstacle_kinds,
                env.obstacle_half_extents_all, env.obstacle_quaternions,
                env.obstacle_positions, env.obstacle_layouts, strict=True)]


def install_mover(env, statics, mover):
    """Compose a hybrid episode after the unchanged static template reset."""
    if env.step_count != 0 or env.contract.scene != 'static' or np.any(env.obstacle_dynamic_mask):
        raise ValueError('a target mover must be attached to an unstepped static reset')
    if len(statics)+1+int(env.mounting_plane_enabled) > env.max_obstacles:
        raise ValueError('mover exceeds observation capacity; panels must never be truncated')
    info = deepcopy(env.generalization_scene_info)
    GeneralizationSceneGenerator.install(env, [*statics, mover])
    env.contract = replace(env.contract, scene='hybrid')
    env.obstacle_layout = info['target_scene_family']
    env.generalization_scene_info = {**info, 'scene_primitive_count': len(statics)+1,
                                    'dynamic_motion_type': 'target_route_crossing'}
    env.prediction_evaluation_mode = 'lstm'
    if hasattr(env,'set_prediction_window'):
        env.set_prediction_window(0.)
    env._dynamic_prediction_cache = {}
    sim.performCollisionDetection(physicsClientId=env.client_id)
    observation, info, *_ = env._observe()
    return observation, info


def transfer_contract(env, motion, gate):
    cfg = deepcopy(env.config['thesis']['dynamic_prediction'])
    return dict(format='rl_risk_sac.swept_static_gate_transfer.v1',
        motion_sha256=checkpoint_sha256(motion), gate_sha256=checkpoint_sha256(gate),
        predictor_sha256=checkpoint_sha256(cfg['checkpoint']), prediction=cfg,
        static_scene_settings=deepcopy(env.config['thesis']['target_scenes']),
        prediction_times_s=env.dynamic_prediction_times.tolist(),
        observation_feature='eight_envelope_clearances_and_nearest_direction',
        dynamic_objects=1, stage_transfer='frozen_static_weights_zero_shot',
        physical_contact_geometry='current_real_geometry_each_physics_substep',
        oracle_future_is_diagnostic_only=True)


def exact_future_positions(env, index):
    future=env.dynamic_motion_time+env.dynamic_prediction_times
    angles=env.dynamic_motion_phases[index]+env.dynamic_motion_angular_frequencies[index]*future
    return (env.dynamic_motion_centers[index]
        +env.dynamic_motion_amplitudes[index]*np.cos(angles)[:,None]*env.dynamic_motion_directions[index])


def execute(env, policy, gate, settings, observation, info, *, collect=False, step_callback=None,
            stop_after_final_hold=False, reference_only=False):
    if reference_only and (not stop_after_final_hold or np.any(env.obstacle_dynamic_mask)):
        raise ValueError('light reference execution is only for static reset-time routes')
    step = env.step_reference_validation if reference_only else env.step
    task = GateEpisode(observation, info, env.horizon, settings)
    actions, times, joints, tcp = [], [], [], []
    waits = 0
    first_arrival = None
    dynamic_collision = False
    first_dynamic_collision_s = None
    prediction_errors = []
    moving = [body for body, active in zip(env._obstacle_body_ids, env.obstacle_dynamic_mask) if active]
    contacts = (sim.prepareCollisionFlags(env.robot_id,moving,env._collision_link_ids,
        env._self_link_rank,env.mounting_plane_id,env._mounting_plane_ignored_link_ids,
        physicsClientId=env.client_id) if moving else None)
    def capture(timestamp):
        nonlocal dynamic_collision, first_dynamic_collision_s
        if moving and not dynamic_collision:
            flags = sim.getCollisionFlags(env.robot_id, moving, env._collision_link_ids,
                env._self_link_rank, env.mounting_plane_id, env._mounting_plane_ignored_link_ids,
                physicsClientId=env.client_id,prepared=contacts)
            dynamic_collision |= bool(flags & 1)
            if flags & 1:
                first_dynamic_collision_s=float(timestamp)
    env._scene_reference_callback = capture if moving else None
    try:
        for _ in range(env.horizon):
            if moving and env.prediction_evaluation_mode=='lstm':
                index=int(np.flatnonzero(env.obstacle_dynamic_mask)[0])
                prediction_errors.extend(np.linalg.norm(
                    env._predicted_obstacle_positions(index)[1:]-exact_future_positions(env,index),axis=1).tolist())
            if collect:
                times.append(env.step_count*env.control_dt)
                joints.append(env.robot.joint_state_exact()[0])
                tcp.append(env.robot.end_effector_pose()[0])
            base, full, _ = frozen_candidates(policy, observation[None], env)
            inputs = gate_features(env, observation, base[0], full[0], task.previous_mode,
                                  task.hold, settings.final_hold_steps,
                                  swept_transfer=bool(moving))
            modes, _ = gate.select(stack_gate_features([inputs]))
            action = compose_gate_actions(base, full, modes)[0]
            if collect:
                actions.append(action.copy())
            before = env.robot.joint_state_exact()[0]
            observation, _, _, terminated, truncated, info = step(action)
            _, done, outcome = task.advance(observation, info, int(modes[0]))
            if step_callback is not None:
                step_callback(env,info,int(modes[0]),outcome)
            if outcome['final_pose'] and first_arrival is None:
                first_arrival = env.step_count*env.control_dt
            if (not outcome['final_pose'] and np.max(np.abs(env.robot.joint_state_exact()[0]-before))<.001):
                waits += 1
            # Reset-time route generation only needs a completed approach.
            # Evaluation keeps its full-horizon success definition by default.
            if stop_after_final_hold and task.hold >= settings.final_hold_steps and not outcome['failure']:
                outcome['success'] = True
                break
            if done or terminated or truncated:
                break
    finally:
        env._scene_reference_callback = None
    result = dict(success=bool(outcome['success']), collision=bool(info['collision']),
        dynamic_collision=dynamic_collision, joint_limit=bool(info['joint_limit']),
        first_dynamic_collision_s=first_dynamic_collision_s,
        final_position_m=float(info['goal_error_norm']),
        final_orientation_rad=float(info['orientation_error_norm']),
        first_arrival_s=first_arrival, waiting_time_s=waits*env.control_dt,
        switches=task.switches, avoidance_fraction=task.avoidance_steps/task.steps,
        entry_crossed=bool(info.get('target_scene_entry_crossed', False)),
        steps=task.steps, final_hold=task.hold,
        prediction_error_p95_m=float(np.percentile(prediction_errors,95)) if prediction_errors else None,
        prediction_error_max_m=max(prediction_errors) if prediction_errors else None)
    trace = dict(actions=actions, times=np.asarray(times), joints=np.asarray(joints), tcp=np.asarray(tcp)) if collect else None
    return result, trace


def counterfactual_contact(env, actions):
    moving = [body for body, active in zip(env._obstacle_body_ids, env.obstacle_dynamic_mask) if active]
    contacts=sim.prepareCollisionFlags(env.robot_id,moving,env._collision_link_ids,
        env._self_link_rank,env.mounting_plane_id,env._mounting_plane_ignored_link_ids,
        physicsClientId=env.client_id)
    first = None
    def capture(timestamp):
        nonlocal first
        if first is None:
            flags = sim.getCollisionFlags(env.robot_id, moving, env._collision_link_ids,
                env._self_link_rank, env.mounting_plane_id, env._mounting_plane_ignored_link_ids,
                physicsClientId=env.client_id,prepared=contacts)
            if flags & 1:
                first = float(timestamp)
    env._scene_reference_callback = capture
    try:
        for action in actions:
            _, _, _, terminated, truncated, _ = env.step_base_validation(action)
            if first is not None or terminated or truncated:
                break
    finally:
        env._scene_reference_callback = None
    return first


def opening_channel_indices(tcp, candidates, opening, half, gap):
    """Prefer crossings outside the aperture, away from its enclosing panels.

    This is a proposal bias only. Full-trajectory static/goal clearance and
    substep counterfactual contact remain the acceptance criteria. If the
    route has no exterior segment, retain the original candidate set.
    """
    if opening is None:
        return candidates
    normal = np.asarray(opening['inward'])
    # Maximum support over horizontal box yaw, plus proposal anchor jitter.
    support = np.linalg.norm(normal[:2]) * np.linalg.norm(half[:2]) + abs(normal[2])*half[2]
    signed = (tcp[candidates]-opening['origin']) @ normal
    exterior = candidates[signed <= -(support + gap + .015)]
    return exterior if len(exterior) else candidates


def candidate_mover(env, statics, trace, rng, settings, *, motion_mode='smooth_linear_oscillation',
                    initial_envelopes=None, goal_envelopes=None, prefer_opening_channel=False):
    times, tcp = trace['times'], trace['tcp']
    goal_distance = np.linalg.norm(tcp-env.goal_position, axis=1)
    candidates = np.flatnonzero((times >= settings.earliest_contact_s+.4)
                               & (goal_distance >= .12) & (goal_distance <= .65))
    if not len(candidates):
        return None, 'no_near_goal_reference_segment'
    if prefer_opening_channel:
        candidates = opening_channel_indices(tcp, candidates, env._target_scene_opening,
                                              np.asarray(settings.half_extents_m), settings.surface_gap_m)
    idx = int(rng.choice(candidates))
    anchor = tcp[idx].copy()
    opening = env._target_scene_opening
    if opening is not None and abs(opening['inward'][2]) < .5:
        direction = opening['tangents'][0].copy()
    else:
        before, after = max(0, idx-1), min(len(tcp)-1, idx+1)
        tangent = tcp[after]-tcp[before]
        direction = np.array([-tangent[1], tangent[0], 0.])
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([1., 0., 0.])
    angle = rng.uniform(-.08, .08) if opening is not None else rng.uniform(-.25,.25)
    c, s = np.cos(angle), np.sin(angle)
    direction = np.array([[c,-s,0],[s,c,0],[0,0,1]])@direction
    if rng.random()<.5:
        direction *= -1
    anchor += rng.uniform(-.015, .015, 3)
    amplitude = float(rng.uniform(*settings.amplitude_range_m))
    if motion_mode == 'one_way_linear':
        motion = linear_crossing_motion(anchor, direction, times[idx], settings.speed_m_s)
        duration = env.horizon * env.control_dt + float(env.dynamic_prediction_times[-1])
        endpoints = np.stack([motion_position(motion, 0.), motion_position(motion, duration)])
    elif motion_mode == 'smooth_linear_oscillation':
        motion = crossing_motion(anchor, direction, times[idx], amplitude, settings.speed_m_s)
        endpoints = np.stack([motion[0]-motion[1]*amplitude,motion[0]+motion[1]*amplitude])
    else:
        raise ValueError('unsupported target mover motion mode')
    half = np.asarray(settings.half_extents_m)
    # Align the box's sweep axis to its translation. A world-aligned enclosing
    # OBB can otherwise overlap side panels even when a yawed aperture fits it.
    yaw = np.arctan2(direction[1], direction[0])
    quat = np.array([0.,0.,np.sin(yaw/2),np.cos(yaw/2)])
    center, swept_half = _swept_obb_envelope(
        endpoints,half,quat)
    if center[2]-swept_half[2] < env.mounting_plane_height+settings.surface_gap_m:
        return None, 'plane'
    query=env.robot.envelope_model.distance_query
    if any(query.obstacle_distance(center,swept_half,quat,'box',o.position,o.half,o.quaternion,o.kind)
           < settings.surface_gap_m for o in statics):
        return None, 'static_spacing'
    initial = motion_position(motion,0.)
    if env._minimum_obstacle_clearance_for(
            env.robot.envelopes() if initial_envelopes is None else initial_envelopes,initial,half,quat,
                                         obstacle_kind='box') < settings.initial_clearance_m:
        return None, 'initial_robot'
    # Keep the completed goal pose safe over the full periodic motion. This
    # first probe studies access interference rather than an occupied goal.
    if goal_envelopes is None:
        q, v = env.robot.joint_state_exact()
        try:
            env._set_joint_state(env.goal_joint_positions)
            goal_envelopes = env.robot.envelopes()
        finally:
            env._set_joint_state(q,v)
    if env._minimum_obstacle_clearance_for(goal_envelopes,center,swept_half,quat,
                                         obstacle_kind='box') < settings.surface_gap_m:
        return None, 'goal_motion'
    return (SceneObject('box',half,quat,initial,'target_dynamic_crossing',motion),idx), None


class ProbeRunner:
    def __init__(self, motion, gate, config, settings=ProbeSettings(), *, render_mode=None):
        self.env,self.policy=load_frozen_context(motion,config,env_type=DynamicProbeEnv,
                                                render_mode=render_mode)
        self.gate,self.reward=load_gate_for_environment(gate,self.env,motion)
        self.contract=transfer_contract(self.env,motion,gate)
        self.settings=settings

    def close(self):
        self.env.close()

    def run(self, seed):
        e=self.env
        e.prediction_evaluation_mode='lstm'
        e.configure_episode('static',terminate_on_success=False)
        observation,info=e.reset(seed=seed)
        initial_packet=export_static_branch(e)
        statics=existing_objects(e)
        baseline,trace=execute(e,self.policy,self.gate,self.reward,observation,info,collect=True)
        row=dict(seed=seed,target_scene_family=info['target_scene_family'],
                 static_obstacle_count=len(statics),static=baseline,status='static_failed',
                 dynamic=None,oracle=None,current=None)
        if not baseline['success']:
            return row
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),921017]))
        rejected=Counter()
        replays=0
        for _ in range(self.settings.max_candidates):
            import_static_branch(e,initial_packet)
            candidate,reason=candidate_mover(e,statics,trace,rng,self.settings)
            if candidate is None:
                rejected[reason]+=1
                continue
            mover,index=candidate
            observation,info=install_mover(e,statics,mover)
            packet=export_dynamic_branch(e)
            contact=counterfactual_contact(e,trace['actions'])
            replays+=1
            if contact is None or contact < self.settings.earliest_contact_s:
                rejected['counterfactual_miss' if contact is None else 'early_contact']+=1
                if replays >= self.settings.max_counterfactual_replays:
                    break
                continue
            row.update(status='accepted',counterfactual_contact_s=contact,
                       reference_anchor_s=float(trace['times'][index]),
                       mover=dict(half=mover.half.tolist(),quaternion=mover.quaternion.tolist(),
                           center=mover.motion[0].tolist(),direction=mover.motion[1].tolist(),
                           amplitude=mover.motion[2],angular_frequency=mover.motion[3],phase=mover.motion[4]),
                       counterfactual_replays=replays,rejections=dict(rejected))
            import_static_branch(e,packet)
            observation,info,*_=e._observe()
            row['dynamic'],_=execute(e,self.policy,self.gate,self.reward,observation,info)
            if not row['dynamic']['success']:
                for mode in ['oracle','current']:
                    import_static_branch(e,packet)
                    e.prediction_evaluation_mode=mode
                    e._dynamic_prediction_cache={}
                    observation,info,*_=e._observe()
                    row[mode],_=execute(e,self.policy,self.gate,self.reward,observation,info)
            return row
        row.update(status='mover_unavailable',rejections=dict(rejected),counterfactual_replays=replays)
        return row


def load_recorded_case(path, seed):
    """Read the accepted mover parameters, never regenerate them from a seed."""
    with Path(path).open() as stream:
        matches=[json.loads(line) for line in stream if line.strip()]
    matches=[row for row in matches if row['seed']==seed]
    if len(matches)!=1:
        raise ValueError(f'expected exactly one recorded case for seed {seed}')
    row=matches[0]
    if row.get('status')!='accepted' or not row.get('mover'):
        raise ValueError('only accepted dynamic cases can be replayed')
    return row


def reset_recorded_case(runner, row, *, manifest_path=None):
    """Recover the static seed once, then install the exact recorded motion."""
    if manifest_path is not None:
        manifest=json.loads(Path(manifest_path).read_text())
        expected=manifest['contracts'][row['family']]
        if runner.contract!=expected:
            raise ValueError('recorded dynamic case model/predictor/scene contract mismatch')
    env=runner.env
    env.prediction_evaluation_mode='lstm'
    env.configure_episode('static',terminate_on_success=False)
    env.reset(seed=row['seed'])
    m=row['mover']
    motion=(np.asarray(m['center']),np.asarray(m['direction']),float(m['amplitude']),
            float(m['angular_frequency']),float(m['phase']))
    mover=SceneObject('box',np.asarray(m['half']),np.asarray(m['quaternion']),
                      motion_position(motion,0.),'target_dynamic_crossing',motion)
    return install_mover(env,existing_objects(env),mover)
