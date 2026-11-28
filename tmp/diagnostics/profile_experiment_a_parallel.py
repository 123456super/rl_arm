"""One disposable real rollout/update for Experiment A; never saves training weights."""
import json
from pathlib import Path
import sys
import time
from collections import defaultdict
import os
import argparse
import hashlib
from copy import deepcopy

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/core'))
from train_thesis_ppo import BasePathSceneValidator, compute_gae, fixed_discount_factors, restore_random_state
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
import rl_risk_sac.envs.parallel_thesis_env as parallel_module
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import load_config

ORIGINAL_WORKER = parallel_module._worker


def apply_baseline_geometry():
    """Only disposable benchmark processes use the original implementation."""
    sys.path.insert(0, str(ROOT / 'tests'))
    from test_distance_only_geometry import legacy_clearances, legacy_quaternion
    import rl_risk_sac.robots.ur5_envelopes as geometry_module
    ThesisHomotopyEnv._distance_only_safety_clearances = legacy_clearances
    geometry_module.segment_quaternion = legacy_quaternion


def baseline_worker(*args):
    apply_baseline_geometry()
    ORIGINAL_WORKER(*args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--s0', action='store_true', help='Benchmark the frozen S0 Base with its saved settings.')
    parser.add_argument('--output', type=Path, default=ROOT/'tmp/diagnostics/experiment_a_parallel_timing_fast.json')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    os.environ['THESIS_PROFILE'] = '1'
    if args.baseline:
        apply_baseline_geometry()
        parallel_module._worker = baseline_worker
    checkpoint = (ROOT/'outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100/s0_base.pt'
                  if args.s0 else ROOT/'outputs/ppo/s1_single_obb_margin30_only_input58_fresh3m_seed11001/checkpoints/step_3000000.pt')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = (deepcopy(payload['config']) if args.s0 else
              load_config(ROOT / 'configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml'))
    config['device_selection']['print_summary'] = False
    template = ThesisHomotopyEnv(config)
    obs_dim = template.observation_space.shape[0]
    template.close()
    agent = ThesisPPOAgent(obs_dim, 6, config)
    agent.load_state_dict(payload['agent'])
    agent.configure_continuation_schedule()
    phases = defaultdict(float)
    step_latency, worker_step_latency = [], []
    N, T = 16, 256
    rollout = {key: [] for key in ('obs', 'actions', 'std_scale', 'logp', 'values', 'rewards', 'terminated', 'dones', 'next_obs')}
    contracts = {i: dict(scene='none' if args.s0 else 'static', terminate_on_success=False) for i in range(N)}
    startup = time.perf_counter()
    with ParallelThesisEnvPool(config, [11001 + i * 9973 for i in range(N)],
        cpu_ids=config['train']['cpu_ids'][:N],
        step_info_keys=('_profile_env_step_s', 'collision')) as pool:
        startup = time.perf_counter() - startup
        restore_random_state(payload['random_state'], pool)
        validator = BasePathSceneValidator(pool, agent, config)
        started = time.perf_counter()
        reset = validator.reset_many(contracts)
        initial_reset = time.perf_counter() - started
        obs = np.stack([reset[i][0] for i in range(N)])
        prepared = agent.prepare_observations(obs, pool)
        begin = time.perf_counter()
        for decision in range(T):
            started = time.perf_counter()
            actions, logp, values, policy = agent.act(prepared)
            phases['policy_inference_s'] += time.perf_counter() - started
            started = time.perf_counter()
            results = pool.step_many({i: actions[i] for i in range(N)})
            latency = time.perf_counter() - started
            phases['parallel_env_step_and_ipc_s'] += latency
            step_latency.append(latency)
            worker_step_latency.extend(result[-1]['_profile_env_step_s'] for result in results.values())
            next_obs = np.stack([results[i][0] for i in range(N)])
            rewards = np.array([results[i][1] for i in range(N)], dtype=np.float32)
            terminated = np.array([results[i][3] for i in range(N)], dtype=np.float32)
            dones = np.array([results[i][3] or results[i][4] for i in range(N)], dtype=np.float32)
            started = time.perf_counter()
            raw_next_prepared = agent.prepare_observations(next_obs, pool)
            phases['base_inference_prediction_ipc_s'] += time.perf_counter() - started
            rollout['obs'].append(prepared)
            rollout['actions'].append(policy['raw_actions'])
            rollout['std_scale'].append(policy['std_scale'])
            rollout['logp'].append(logp)
            rollout['values'].append(values)
            rollout['rewards'].append(rewards)
            rollout['terminated'].append(terminated)
            rollout['dones'].append(dones)
            rollout['next_obs'].append(raw_next_prepared)
            prepared = raw_next_prepared.copy()
            indices = np.flatnonzero(dones)
            if len(indices):
                started = time.perf_counter()
                reset = validator.reset_many({int(i): contracts[int(i)] for i in indices})
                phases['scene_reset_and_base_validation_s'] += time.perf_counter() - started
                next_obs[indices] = np.stack([reset[int(i)][0] for i in indices])
                started = time.perf_counter()
                prepared[indices] = agent.prepare_observations(next_obs[indices], pool, worker_indices=indices)
                phases['base_inference_prediction_ipc_s'] += time.perf_counter() - started
            if (decision + 1) % 64 == 0:
                print(f'profile rollout {decision+1}/{T}, elapsed={time.perf_counter()-begin:.2f}s', flush=True)
        elapsed_rollout = time.perf_counter() - begin
        validator_metrics = validator.metrics()
    started = time.perf_counter()
    following = np.asarray(rollout['next_obs'], dtype=np.float32)
    next_values = agent.predict_values(following.reshape(-1, agent.obs_dim)).reshape(T, N)
    rewards, values, terms, dones = [np.asarray(rollout[k], dtype=np.float32) for k in ('rewards', 'values', 'terminated', 'dones')]
    advantages, returns = compute_gae(rewards, values, next_values, terms, dones,
        fixed_discount_factors(rewards, agent.gamma), agent.gae_lambda)
    batch = dict(obs=np.asarray(rollout['obs'], dtype=np.float32).reshape(-1, agent.obs_dim),
        actions=np.asarray(rollout['actions'], dtype=np.float32).reshape(-1, 6),
        std_scale=np.asarray(rollout['std_scale'], dtype=np.float32).reshape(-1, 1),
        logp=np.asarray(rollout['logp'], dtype=np.float32).reshape(-1),
        advantages=advantages.reshape(-1), returns=returns.reshape(-1))
    gae = time.perf_counter() - started
    started = time.perf_counter()
    metrics = agent.update(batch, progress=0., diagnostic_dir=ROOT/'tmp/diagnostics/experiment_a_profile_failures')
    update = time.perf_counter() - started
    batch_hash = hashlib.sha256()
    for key, array in sorted(batch.items()):
        batch_hash.update(key.encode())
        batch_hash.update(np.ascontiguousarray(array).tobytes())
    report = dict(benchmark_only=True, baseline=args.baseline, stage='s0' if args.s0 else 's1',
        batch_sha256=batch_hash.hexdigest(),
        transitions=N*T, num_envs=N, rollout_length=T,
        epochs=agent.epochs, startup_seconds=startup, initial_validated_reset_seconds=initial_reset,
        phases=dict(phases), rollout_seconds=elapsed_rollout, gae_and_batch_seconds=gae,
        update_seconds=update, steps_per_second=N*T/(elapsed_rollout+gae+update),
        mean_parallel_step_wait_s=float(np.mean(step_latency)),
        mean_worker_step_s=float(np.mean(worker_step_latency)),
        actor_steps=metrics['optimizer_steps'], critic_steps=metrics['critic_optimizer_steps'],
        base_validation=validator_metrics)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
