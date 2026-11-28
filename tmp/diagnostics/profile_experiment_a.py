"""Isolated Experiment A timing; no training files or production code changed."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import cProfile
import json
from pathlib import Path
import pstats
import time

import numpy as np
import pybullet as p
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.robots.ur5_envelopes import segment_quaternion
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp/diagnostics/experiment_a_timing_v2.json"


class Timers:
    def __init__(self):
        self.data = defaultdict(lambda: dict(calls=0, inclusive_s=0., exclusive_s=0.))
        self.stack = []

    def wrap(self, owner, name, label):
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            entry = [time.perf_counter(), 0.]
            self.stack.append(entry)
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - entry[0]
                self.stack.pop()
                item = self.data[label]
                item['calls'] += 1
                item['inclusive_s'] += elapsed
                item['exclusive_s'] += elapsed - entry[1]
                if self.stack:
                    self.stack[-1][1] += elapsed
        setattr(owner, name, measured)
        return original


def fast_quaternion(start, end):
    """Same construction, without np.cross/general-purpose clip for three scalars."""
    axis = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        return (0., 0., 0., 1.)
    axis /= length
    dot = min(1., max(-1., float(axis[2])))
    if dot <= -1. + 1e-12:
        return (1., 0., 0., 0.)
    quat = np.array([-axis[1], axis[0], 0., 1. + dot], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return tuple(float(x) for x in quat)


def distance_only_prototype(env):
    """Local prototype: retain Bullet convex distance but omit unused point arrays."""
    envelopes = env.robot.envelopes()
    rows = []
    query = env.robot.envelope_model.distance_query
    if env.obstacle_id is not None:
        for index in range(len(env.obstacle_positions)):
            position, half, quaternion = env._policy_obstacle_obb(index)
            client = query._prepare(len(envelopes) + 1)
            box = query._shape(('box', *map(float, half)))
            values = []
            for envelope in envelopes:
                shape_key = (envelope.shape, envelope.radius)
                if envelope.shape != 'sphere':
                    shape_key += (round(envelope.length, 10),)
                points = p.getClosestPoints(-1, -1, 100.,
                    collisionShapeA=query._shape(shape_key), collisionShapeB=box,
                    collisionShapePositionA=envelope.center.tolist(),
                    collisionShapeOrientationA=fast_quaternion(envelope.start, envelope.end),
                    collisionShapePositionB=np.asarray(position).tolist(),
                    collisionShapeOrientationB=list(quaternion), physicsClientId=client)
                if not points:
                    raise RuntimeError('missing convex closest point')
                values.append(min(float(point[8]) for point in points))
            rows.append(np.asarray(values, dtype=np.float32))
    if env.mounting_plane_id is not None:
        rows.append(np.where(env._plane_clearance_enabled,
                             env._plane_link_clearances(envelopes), np.inf))
    if not rows:
        return np.full(8, .2, dtype=np.float32)
    values = np.min(np.stack(rows), axis=0)
    return np.where(np.isfinite(values), values, .2).astype(np.float32)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    config = load_config(ROOT / 'configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml')
    config['device'] = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    config['device_selection']['print_summary'] = False
    checkpoint = ROOT / 'outputs/ppo/s1_single_obb_margin30_only_input58_fresh3m_seed11001/checkpoints/step_3000000.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    env = ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], 6, config)
    load_policy_for_evaluation(agent, payload['agent'])
    timers = Timers()
    timers.wrap(env, '_distance_only_safety_clearances', 'envelope_distance_total')
    timers.wrap(env.robot, 'envelopes', 'envelope_poses')
    timers.wrap(env.robot.envelope_model.distance_query, 'closest_points', 'convex_query_total')
    timers.wrap(env.robot.envelope_model.distance_query, '_envelope_geometry', 'shape_pose_conversion')
    for name, label in [('_plane_link_clearances', 'plane_distances'),
                        ('_mesh_link_clearances', 'mesh_diagnostics'),
                        ('_observe', 'endpoint_observation'), ('_collision_events', 'real_contact_check'),
                        ('_advance_obstacle', 'obstacle_update')]:
        timers.wrap(env, name, label)
    timers.wrap(env.motion_controller, 'command', 'servo_controller')
    timers.wrap(env.motion_controller, 'predict_reachable_position', 'base_controller_prediction')
    physics_original = timers.wrap(p, 'stepSimulation', 'physics_integration')
    cases, records, resets, base_times, actor_times = [], [], [], [], []
    step_timers = defaultdict(lambda: dict(calls=0, inclusive_s=0., exclusive_s=0.))
    try:
        for seed in (41001, 41057):
            env.configure_episode('static', terminate_on_success=False)
            started = time.perf_counter()
            observation = env.reset(seed=seed)[0]
            resets.append(time.perf_counter() - started)
            for _ in range(25):
                raw = np.repeat(observation[None], 16, axis=0)
                started = time.perf_counter()
                base = agent.predict_base_actions(raw)
                changes = env.base_clearance_changes(base[0])
                base_times.append(time.perf_counter() - started)
                prepared = np.concatenate([raw, np.repeat(changes[None], 16, axis=0)], axis=-1)
                started = time.perf_counter()
                actions, _, _, _ = agent.act(prepared, deterministic=True)
                actor_times.append(time.perf_counter() - started)
                timers.data.clear()
                started = time.perf_counter()
                observation, _, _, _, _, info = env.step(actions[0], base_clearance_changes=changes)
                records.append(time.perf_counter() - started)
                for label, counters in timers.data.items():
                    for key, value in counters.items():
                        step_timers[label][key] += value
                cases.append((seed, actions[0].copy(), changes.copy()))
        p.stepSimulation = physics_original
        timer_data = deepcopy(dict(step_timers))
        # Separate profiler run: profiler overhead is NOT included in wall timings.
        profile = cProfile.Profile()
        env.configure_episode('static', terminate_on_success=False)
        env.reset(seed=41001)
        profile.enable()
        for _, action, changes in cases[:15]:
            env.step(action, base_clearance_changes=changes)
        profile.disable()
        stat = pstats.Stats(profile)
        functions = sorted([
            dict(file=key[0], line=key[1], function=key[2], calls=value[1],
                 own_s=value[2], cumulative_s=value[3])
            for key, value in stat.stats.items()
        ], key=lambda item: item['own_s'], reverse=True)[:35]
    finally:
        p.stepSimulation = physics_original
        env.close()

    # Test a distance-only implementation only in disposable environments.
    timings = {}
    references = []
    for mode in ('current', 'distance_only_prototype'):
        trial = ThesisHomotopyEnv(config)
        if mode != 'current':
            trial._distance_only_safety_clearances = lambda: distance_only_prototype(trial)
        elapsed = []
        try:
            trial.configure_episode('static', terminate_on_success=False)
            trial.reset(seed=41001)
            for index, (_, action, changes) in enumerate(cases[:25]):
                before = trial._distance_only_safety_clearances()
                oracle = ThesisHomotopyEnv._distance_only_safety_clearances(trial)
                np.testing.assert_array_equal(before, oracle)
                started = time.perf_counter()
                output = trial.step(action, base_clearance_changes=changes)
                elapsed.append(time.perf_counter() - started)
                signature = (output[0], trial.robot.joint_state_exact(), output[1], output[-1]['process_envelope_minimum_m'])
                if mode == 'current':
                    references.append(signature)
                else:
                    expected = references[index]
                    np.testing.assert_array_equal(signature[0], expected[0])
                    for a, b in zip(signature[1], expected[1], strict=True):
                        np.testing.assert_array_equal(a, b)
                    assert signature[2:] == expected[2:]
            timings[mode] = dict(mean_step_s=float(np.mean(elapsed)), median_step_s=float(np.median(elapsed)))
        finally:
            trial.close()
    report = dict(config='experiment A, one static obstacle, CPU geometry, frozen policy',
        measured_steps=len(records), mean_env_step_s=float(np.mean(records)),
        mean_base_inference_plus_single_env_prediction_s=float(np.mean(base_times)),
        mean_actor_batch16_inference_s=float(np.mean(actor_times)), reset_seconds=resets,
        median_base_inference_plus_single_env_prediction_s=float(np.median(base_times)),
        median_actor_batch16_inference_s=float(np.median(actor_times)),
        nested_timers=timer_data, cprofile_top_own_time=functions,
        isolated_prototype_timings=timings,
        prototype_equal_observations_rewards_physics_and_process_minimum=True)
    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'cprofile_top_own_time'}, indent=2))


if __name__ == '__main__':
    main()
