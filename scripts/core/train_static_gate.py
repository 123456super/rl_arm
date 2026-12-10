#!/usr/bin/env python3
"""Train a reversible categorical PPO gate, keeping both motion policies frozen."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rl_risk_sac.algorithms.gate_ppo import GatePPO, GatePPOSettings, finite_horizon_gae
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.target_scene_prefetch import TargetScenePrefetch, validate_target_scene_prefetch
from rl_risk_sac.risk.rl_gate import (
    GATE_FORMAT, GATE_KEYS, GateEpisode, GateRewardSettings, checkpoint_sha256,
    compose_gate_actions, frozen_candidates, gate_contract, load_frozen_context, stack_gate_features,
)
from rl_risk_sac.utils.config import load_config


def prepare_gate_batch(policy, observations, pool, trackers, workers=None):
    workers = tuple(range(len(observations))) if workers is None else tuple(workers)
    base, full, prepared = frozen_candidates(policy, observations[list(workers)], pool, worker_indices=workers)
    features = pool.static_rl_gate_features_many({i: dict(base_action=base[row], full_action=full[row],
        previous_mode=trackers[i].previous_mode, pose_hold=trackers[i].hold,
        hold_steps=trackers[i].settings.final_hold_steps) for row, i in enumerate(workers)})
    changes = ({i: prepared[row, policy.environment_obs_dim:].copy() for row, i in enumerate(workers)}
               if policy.base_clearance_prediction_enabled else None)
    return stack_gate_features([features[i] for i in workers]), base, full, changes


def reset_gate_scenes(pool, requests, seeds, max_attempts):
    """Retry generation failures without replacing the chosen scene family."""
    pending = deepcopy(requests)
    accepted = {}
    actual_seeds = dict(seeds)
    for attempt in range(max_attempts):
        results = pool.try_reset_many(pending, seeds={i: actual_seeds[i] for i in pending})
        retry = {}
        for i, (ok, obs, info, error) in results.items():
            if ok:
                accepted[i] = (obs, info)
            else:
                retry[i] = {**pending[i], **info['sampling_retry_contract']}
                actual_seeds[i] = seeds[i] + (attempt+1)*100000000
                print(f'[gate] scene sampling retry worker={i} attempt={attempt+1}/{max_attempts} '
                      f'next_seed={actual_seeds[i]} error={error}', flush=True)
        if not retry:
            return accepted, actual_seeds
        pending = retry
    raise RuntimeError(f'gate scene sampling failed after {max_attempts} attempts: {pending}')


def initialize_gate_weights(learner, payload, contract):
    """Transfer a compatible gate to a changed motion policy with fresh PPO state."""
    # Motion weights may change during Residual fine-tuning. All geometry,
    # observations, controller settings and task semantics must still match.
    saved_contract = {k: v for k, v in payload.get('contract', {}).items()
                      if k != 'policy_sha256'}
    expected_contract = {k: v for k, v in contract.items() if k != 'policy_sha256'}
    if (payload.get('format') != GATE_FORMAT or saved_contract != expected_contract
            or payload.get('model_config') != learner.model.model_config):
        raise ValueError('initialization gate execution/task/model contract mismatch')
    weights = payload['model']
    if any(not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError('initialization gate contains nonfinite weights')
    learner.model.load_state_dict(weights, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/mainline/gate.yaml'))
    parser.add_argument('--checkpoint', type=Path, help='Frozen S1 motion policy, never updated.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, help='Additional gate environment steps, including after --resume.')
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--rollout-length', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--scene-seed-start', type=int)
    parser.add_argument('--cpu-ids', nargs='+', type=int)
    parser.add_argument('--resume', type=Path, help='RL gate checkpoint; resume on new scenes at an update boundary.')
    parser.add_argument('--initialize-from', type=Path,
                        help='Compatible gate weights, with fresh optimizer, clocks and scene allocation; '
                             'allows a newly fine-tuned motion policy.')
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error('--resume and --initialize-from are mutually exclusive')
    torch.set_num_threads(1)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    config = load_config(args.config)
    options = deepcopy(config['train']['static_gate'])
    allowed = {'frozen_checkpoint', 'steps', 'num_envs', 'rollout_length', 'save_interval',
               'seed', 'scene_seed_start', 'hidden', 'ppo', 'reward'}
    if options.keys() - allowed:
        raise ValueError('unknown static_gate training options')
    for key in ('steps', 'num_envs', 'rollout_length', 'seed', 'scene_seed_start'):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    for key in ('steps', 'num_envs', 'rollout_length', 'save_interval'):
        if isinstance(options[key], bool) or int(options[key]) != options[key] or options[key] < 1:
            raise ValueError(f'gate {key} must be a positive integer')
    if options['steps'] % options['num_envs']:
        parser.error('--steps must be divisible by --num-envs (no silent budget overshoot)')
    if args.cpu_ids and (len(args.cpu_ids) != options['num_envs']
            or len(set(args.cpu_ids)) != len(args.cpu_ids)
            or not set(args.cpu_ids) <= set(os.sched_getaffinity(0))):
        parser.error('provide one distinct available CPU per environment')
    if args.checkpoint is None and not options['frozen_checkpoint']:
        parser.error('--checkpoint must name the updated frozen motion policy')
    checkpoint = (args.checkpoint or Path(options['frozen_checkpoint'])).resolve()
    reward_settings = GateRewardSettings(**options['reward'])
    ppo_settings = GatePPOSettings(**options['ppo'])
    torch.manual_seed(options['seed'])
    template, frozen = load_frozen_context(checkpoint, args.config)
    try:
        cfg = deepcopy(template.config)
        horizon = template.horizon
        contract = gate_contract(template, checkpoint_sha256(checkpoint), reward_settings)
        model_config = dict(max_obstacles=template.max_obstacles,
                            feature_dim=template.obstacle_feature_dim, hidden=options['hidden'])
        obs_dim = template.observation_space.shape[0]
    finally:
        template.close()
    learner = GatePPO(model_config, ppo_settings, options['seed'])
    cfg['seed'] = options['seed']
    cfg['train']['num_envs'] = options['num_envs']
    worker_cpus = args.cpu_ids
    if worker_cpus is None and cfg['train'].get('cpu_affinity', False):
        worker_cpus = cfg['train']['cpu_ids'][:options['num_envs']]
    if worker_cpus is not None:
        cfg['train'].update(cpu_affinity=True, cpu_ids=worker_cpus)
    validate_target_scene_prefetch(cfg)
    prefetch = None
    payload = None
    global_step, next_scene_seed, episodes = 0, options['scene_seed_start'], 0
    if args.initialize_from:
        initialization = torch.load(args.initialize_from, map_location='cpu', weights_only=False)
        initialize_gate_weights(learner, initialization, contract)
        print(f'[gate] initialized weights from {args.initialize_from}; '
              'fresh optimizer and new motion-policy binding', flush=True)
    if args.resume:
        payload = torch.load(args.resume, map_location='cpu', weights_only=False)
        if (payload.get('format') != GATE_FORMAT or payload['contract'] != contract
                or payload['model_config'] != learner.model.model_config
                or payload['ppo_settings'] != asdict(ppo_settings)):
            raise ValueError('resume gate execution/task/PPO contract mismatch')
        learner.load_state_dict(payload['learner'])
        global_step, next_scene_seed, episodes = (int(payload[k]) for k in ('step', 'next_scene_seed', 'episodes'))
        if args.scene_seed_start is not None:
            raise ValueError('--scene-seed-start cannot override resumed scene allocation')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'checkpoints').mkdir()
    (output / 'config.json').write_text(json.dumps(dict(config=cfg, gate=options, contract=contract,
        frozen_checkpoint=str(checkpoint), resume=str(args.resume) if args.resume else None,
        initialization_checkpoint=str(args.initialize_from) if args.initialize_from else None,
        resume_environment='new scenes; no mid-episode state restoration'), indent=2)+'\n')
    start_step, target_step = global_step, global_step + options['steps']
    last_save = global_step
    n = options['num_envs']
    observations = np.empty((n, obs_dim), dtype=np.float32)
    trackers = {}
    episode_seeds = {}
    episode_scenes = {}
    recent = deque(maxlen=100)
    scene_weights = cfg['thesis']['scene_mixture']['s1']
    if not cfg['thesis'].get('target_dynamic', {}).get('enabled', False):
        scene_weights = {'static': 1.}
    scene_names = tuple(k for k, v in scene_weights.items() if v > 0)
    scene_probabilities = np.array([scene_weights[k] for k in scene_names], dtype=float)
    scene_probabilities /= scene_probabilities.sum()
    started = perf_counter()

    def save_checkpoint():
        if checkpoint_sha256(checkpoint) != contract['policy_sha256']:
            raise ValueError('frozen motion policy file changed during gate training')
        path = output / 'checkpoints' / f'step_{global_step}.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(dict(format=GATE_FORMAT, model=learner.model.state_dict(),
            model_config=learner.model.model_config, contract=contract,
            learner=learner.state_dict(), ppo_settings=asdict(ppo_settings),
            frozen_checkpoint=str(checkpoint), config=cfg, gate_settings=options,
            step=global_step, next_scene_seed=next_scene_seed, episodes=episodes,
            initialization_checkpoint=str(args.initialize_from) if args.initialize_from else None,
            scene_prefetch=None if prefetch is None else prefetch.state_dict()), temporary)
        temporary.replace(path)
        print(f'[gate] saved {path}', flush=True)

    info_keys = ('collision', 'joint_limit', 'goal_error_norm', 'orientation_error_norm',
                 'obstacle_collision', 'self_collision', 'environment_collision',
                 'process_envelope_minimum_m', 'joint_speed_peak_rad_s',
                 'joint_acceleration_peak_rad_s2', 'target_scene_entry_crossed')
    with (output / 'metrics.jsonl').open('w') as metrics_stream, (output / 'episodes.jsonl').open('w') as episode_stream:
        with ExitStack() as resources:
            pool = resources.enter_context(ParallelThesisEnvPool(
                cfg, [options['seed']+i*9973 for i in range(n)],
                cpu_ids=worker_cpus, step_info_keys=info_keys))
            pool.set_training_diagnostics(cfg['train'].get('environment_diagnostics', 'full'))
            if cfg['train'].get('target_scene_prefetch', {}).get('enabled', False):
                prefetch = TargetScenePrefetch(pool, cfg,
                    state=None if payload is None else payload.get('scene_prefetch'),
                    checkpoint_config=None if payload is None else payload.get('config'))
                resources.callback(prefetch.close)
            def reset_workers(workers):
                nonlocal next_scene_seed
                seeds = {i: next_scene_seed+j for j, i in enumerate(workers)}
                next_scene_seed += len(seeds)
                scenes = {i: (scene_names[0] if len(scene_names) == 1 else
                              str(np.random.default_rng(np.random.SeedSequence(
                                  [options['seed'], seeds[i], 772003])).choice(
                                      scene_names, p=scene_probabilities))) for i in workers}
                requests = {i: dict(scene=scenes[i], terminate_on_success=False) for i in workers}
                if prefetch is not None:
                    results = prefetch.reset_many(requests)
                    seeds = {i: info['scene_seed'] for i, (_, info) in results.items()}
                elif cfg['thesis'].get('target_dynamic', {}).get('enabled', False):
                    results, seeds = reset_gate_scenes(pool, requests, seeds,
                                                       int(cfg['train'].get('scene_reset_max_attempts', 16)))
                else:
                    results = pool.reset_many(requests, seeds=seeds)
                for i, (obs, info) in results.items():
                    observations[i] = obs
                    trackers[i] = GateEpisode(obs, info, horizon, reward_settings)
                    episode_seeds[i] = seeds[i]
                    episode_scenes[i] = {key: info.get(key) for key in (
                        'target_scene_family', 'scene_object_count',
                        'scene_primitive_count', 'target_compartment_index')}
            reset_workers(tuple(range(n)))
            bundle = prepare_gate_batch(frozen, observations, pool, trackers)
            while global_step < target_step:
                sample_started = perf_counter()
                length = min(options['rollout_length'], (target_step-global_step)//n)
                buffers = {k: [] for k in GATE_KEYS}
                action_rows, logp_rows, value_rows, reward_rows, done_rows = [], [], [], [], []
                for _ in range(length):
                    features, base, full, changes = bundle
                    modes, logp, values, _ = learner.act(features)
                    actions = compose_gate_actions(base, full, modes)
                    results = pool.step_many({i: actions[i] for i in range(n)}, base_clearance_changes=changes)
                    rewards, dones = np.empty(n, dtype=np.float32), np.empty(n, dtype=bool)
                    reset = []
                    for i, (obs, _, _, terminated, truncated, info) in results.items():
                        reward, done, task = trackers[i].advance(obs, info, int(modes[i]))
                        if (terminated or truncated) and not done:
                            raise RuntimeError('environment terminated outside the gate task contract')
                        observations[i] = obs
                        rewards[i], dones[i] = reward, done
                        if done:
                            t = trackers[i]
                            record = dict(episode=episodes, seed=episode_seeds[i],
                                **episode_scenes[i],
                                return_=t.return_, length=t.steps, success=task['success'],
                                failure=task['failure'], final_position_m=float(info['goal_error_norm']),
                                final_orientation_rad=float(info['orientation_error_norm']),
                                final_hold=task['final_hold'], switches=t.switches,
                                avoidance_fraction=t.avoidance_steps/t.steps,
                                target_scene_entry_crossed=bool(info['target_scene_entry_crossed']))
                            recent.append(record)
                            episode_stream.write(json.dumps(record)+'\n'); episode_stream.flush()
                            episodes += 1; reset.append(i)
                    for key in GATE_KEYS:
                        buffers[key].append(features[key])
                    action_rows.append(modes); logp_rows.append(logp); value_rows.append(values)
                    reward_rows.append(rewards); done_rows.append(dones)
                    global_step += n
                    # Do not create an unused new scene on the final budget step.
                    if reset and global_step < target_step:
                        reset_workers(reset)
                    # Only live states need a bootstrap. Terminal lanes can use
                    # zero; on the final budget step avoid feature reads after termination.
                    if global_step < target_step:
                        bundle = prepare_gate_batch(frozen, observations, pool, trackers)
                sample_seconds = perf_counter()-sample_started
                if global_step < target_step:
                    last_values = learner.values(bundle[0])
                else:
                    # Last rollout may end mid-episode. Read its actual controller
                    # state for bootstrap; completed lanes are masked by dones.
                    live = np.flatnonzero(~done_rows[-1])
                    last_values = np.zeros(n, dtype=np.float32)
                    if len(live):
                        bundle = prepare_gate_batch(frozen, observations, pool, trackers, workers=live)
                        last_values[live] = learner.values(bundle[0])
                advantages, returns = finite_horizon_gae(np.stack(reward_rows), np.stack(value_rows),
                    np.stack(done_rows), last_values, ppo_settings.gamma, ppo_settings.gae_lambda)
                flat_features = {key: np.concatenate(buffers[key]) for key in GATE_KEYS}
                update_started = perf_counter()
                learning = learner.update(flat_features, np.concatenate(action_rows),
                    np.concatenate(logp_rows), advantages.ravel(), returns.ravel())
                record = dict(step=global_step, run_step=global_step-start_step, update=learner.updates,
                    training_diagnostics_mode=cfg['train'].get('environment_diagnostics', 'full'),
                    episodes=episodes, return100=float(np.mean([r['return_'] for r in recent])) if recent else None,
                    success100=float(np.mean([r['success'] for r in recent])) if recent else None,
                    failure100=float(np.mean([r['failure'] for r in recent])) if recent else None,
                    switches100=float(np.mean([r['switches'] for r in recent])) if recent else None,
                    avoidance_fraction=float(np.mean(action_rows)),
                    sample_seconds=sample_seconds, update_seconds=perf_counter()-update_started,
                    steps_per_second=(global_step-start_step)/(perf_counter()-started), **learning)
                if prefetch is not None:
                    record.update(prefetch.metrics())
                metrics_stream.write(json.dumps(record)+'\n'); metrics_stream.flush()
                print(json.dumps(record), flush=True)
                if global_step-last_save >= options['save_interval'] or global_step == target_step:
                    save_checkpoint(); last_save = global_step


if __name__ == '__main__':
    main()
