#!/usr/bin/env python3
"""Collect frozen-backup static risk labels or train a separate risk estimator."""
from __future__ import annotations

import argparse
import atexit
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.generalization_scenes import validate_scene_reference_actor
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.risk.static_gate import (
    FORMAT, RiskSettings, StaticRolloutOracle, StaticRiskNetwork, StaticRiskGate,
    checkpoint_sha256, risk_contract, risk_features,
)
from rl_risk_sac.risk.training import (
    split_scene_groups, classification_metrics, validation_threshold,
    balanced_hard_loss, switch_training_pairs, require_compatible_scene_splits,
    fixed_augmented_splits,
)
from rl_risk_sac.utils.config import load_config, deep_update

DATA_FORMAT = 'rl_risk_sac.static_risk_data.v1'
_WORKER = None
_COLLECTION_RISK_GATE = None


def make_context(checkpoint, config_path):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('stage', payload['config']['thesis']['stage']) != 's1':
        raise ValueError('static risk v1 requires an S1 Base+Residual checkpoint')
    cfg = deepcopy(payload['config'])
    if config_path:
        deep_update(cfg, load_config(config_path))
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis'].update(stage='s1', simple_reaching_mode=False, blocking_obstacle_mode=True)
    env = ThesisHomotopyEnv(cfg)
    try:
        policy = ThesisPPOAgent(env.observation_space.shape[0], 6, cfg)
        policy.load_state_dict(payload['agent'])
        validate_scene_reference_actor(policy, cfg)
        for modules in (policy._actor_modules(), policy._value_modules()):
            for module in modules.values():
                module.eval().requires_grad_(False)
        return env, policy
    except Exception:
        env.close()
        raise


def initialize_collector(checkpoint, config_path, options):
    global _WORKER, _COLLECTION_RISK_GATE
    torch.set_num_threads(1)
    if options['cpu_ids']:
        # Each process uses one distinct listed CPU, independent of seed/task order.
        identity = mp.current_process()._identity
        index = (identity[-1] - 1) % len(options['cpu_ids']) if identity else 0
        os.sched_setaffinity(0, {options['cpu_ids'][index]})
    env, policy = make_context(checkpoint, config_path)
    oracle = StaticRolloutOracle(env, policy, RiskSettings(options['horizon_s']))
    _COLLECTION_RISK_GATE = None
    if options.get('risk_checkpoint'):
        if checkpoint_sha256(options['risk_checkpoint']) != options['risk_checkpoint_sha256']:
            raise ValueError('collection risk checkpoint changed after dataset setup')
        _COLLECTION_RISK_GATE = StaticRiskGate(
            env, checkpoint, RiskSettings(options['horizon_s']), mode='learned',
            risk_checkpoint=options['risk_checkpoint'])
        atexit.register(_COLLECTION_RISK_GATE.close)
    _WORKER = (env, policy, oracle, options)
    atexit.register(oracle.close)
    atexit.register(env.close)


def collect_scene(seed):
    env, policy, oracle, options = _WORKER
    env.configure_episode('static', terminate_on_success=False)
    obs, reset_info = env.reset(seed=seed)
    digest = hashlib.sha256('|'.join(env.obstacle_kinds).encode())
    for value in (env.goal_position, env.goal_quaternion, env.goal_joint_positions,
                  env.obstacle_positions, env.obstacle_half_extents_all, env.obstacle_quaternions):
        digest.update(np.asarray(value, dtype='<f8').tobytes())
    geometry_digest = digest.hexdigest()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 91837]))
    behavior = options['behavior']
    if behavior == 'mixture':
        behaviors = ('base', 'avoidance', 'oracle', 'learned') if options.get('risk_checkpoint') else (
            'base', 'avoidance', 'oracle')
        behavior = behaviors[(seed - options['seed']) % len(behaviors)]
    records = []
    previous_base_risky = False
    counters = dict(sampled_decisions=0, critical_switch_states=0, risk_entry_states=0,
                    risk_release_states=0, compared_decisions=0, disagreement_states=0,
                    false_positive_states=0, false_negative_states=0)
    for step in range(min(options['max_decisions'], env.horizon)):
        prepared = policy.prepare_observations(obs[None], env)
        backup = policy.act(prepared, deterministic=True)[0][0]
        base = policy.predict_base_actions(obs[None])[0]
        base_risk = None
        estimated_risk = None
        # Oracle behavior already checks Base on every decision. Retain risky
        # decisions as training examples instead of discarding those between
        # periodic samples. Keep the first safe decision after risk as well,
        # so the network sees when Base should resume. Base-only behavior can
        # use the same extra checks.
        sample_on_risk = options.get('sample_on_risk', False)
        sample_on_disagreement = options.get('sample_on_disagreement', False)
        if (behavior == 'oracle' or sample_on_disagreement
                or (sample_on_risk and behavior in {'base', 'learned'})):
            base_risk = oracle.assess(obs, base)
        if behavior == 'learned' or sample_on_disagreement:
            if _COLLECTION_RISK_GATE is None:
                raise ValueError('learned behavior/disagreement sampling needs a risk checkpoint')
            estimated_risk = _COLLECTION_RISK_GATE.assess(obs, base)
        disagreement = (base_risk is not None and estimated_risk is not None
                        and bool(base_risk['risky']) != bool(estimated_risk['risky']))
        if base_risk is not None and estimated_risk is not None:
            counters['compared_decisions'] += 1
            counters['disagreement_states'] += int(disagreement)
            counters['false_positive_states'] += int(disagreement and estimated_risk['risky'])
            counters['false_negative_states'] += int(disagreement and not estimated_risk['risky'])
        # Reason bits: periodic=1, risky=2, first safe after risk=4, mismatch=8.
        reason = int(step % options['sample_every'] == 0)
        if sample_on_risk and base_risk is not None:
            reason |= 2 if base_risk['risky'] else 4 if previous_base_risky else 0
        if sample_on_disagreement and disagreement:
            reason |= 8
        if reason:
            counters['sampled_decisions'] += 1
            candidates = [('base', base), ('avoidance', backup), ('hold', np.zeros(6, dtype=np.float32))]
            for index in range(options['random_actions']):
                proposal = base + rng.normal(0, np.deg2rad(options['action_noise_deg']), 6)
                candidates.append((f'perturbed_{index}', proposal.astype(np.float32)))
            candidate_labels = {}
            for kind, candidate in candidates:
                features = risk_features(env, obs, candidate)
                risk = base_risk if kind == 'base' and base_risk is not None else oracle.assess(obs, candidate)
                if kind == 'base':
                    base_risk = risk
                candidate_labels[kind] = bool(risk['risky'])
                records.append(dict(**features, label=int(risk['risky']), scene_seed=seed,
                                    decision=step, candidate_kind=kind,
                                    sample_reason=reason,
                                    base_estimated_score=(estimated_risk['score'] if estimated_risk is not None else -1.),
                                    first_failure_step=risk['first_failure_step']))
            counters['critical_switch_states'] += int(candidate_labels['base'] and not candidate_labels['avoidance'])
            counters['risk_entry_states'] += int(base_risk['risky'] and not previous_base_risky)
            counters['risk_release_states'] += int(not base_risk['risky'] and previous_base_risky)
        previous_base_risky = base_risk is not None and bool(base_risk['risky'])
        if behavior == 'base':
            action = base
        elif behavior == 'avoidance':
            action = backup
        elif behavior == 'learned':
            action = backup if estimated_risk['risky'] else base
        else:
            if base_risk is None:
                base_risk = oracle.assess(obs, base)
            action = backup if base_risk['risky'] else base
        obs, _, _, terminated, truncated, info = env.step(action)
        # Collision labels from the unsafe states already exist; don't collect
        # long post-contact solver excursions as if they were useful takeovers.
        if info['collision'] or info['joint_limit'] or terminated or truncated:
            break
    arrays = {k: np.stack([r[k] for r in records]) for k in records[0]}
    target = Path(options['output']) / f'scene_{seed}.npz'
    temporary = target.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(target)
    return dict(seed=seed, samples=len(records), risky=sum(r['label'] for r in records),
                behavior=behavior, static_obstacle_count=reset_info['static_obstacle_count'],
                static_blocker_count=reset_info.get('static_blocker_count'),
                **counters,
                scene_geometry_digest=geometry_digest)


def collect(args):
    if (args.behavior == 'learned' or args.sample_on_disagreement) and args.risk_checkpoint is None:
        raise ValueError('learned behavior/disagreement sampling requires --risk-checkpoint')
    if min(args.episodes, args.num_workers, args.sample_every, args.max_decisions) < 1:
        raise ValueError('episodes, workers, sampling interval and decisions must be positive')
    if args.random_actions < 0 or not np.isfinite(args.action_noise_deg) or args.action_noise_deg <= 0:
        raise ValueError('random-actions must be nonnegative and action-noise-deg positive')
    if args.cpu_ids and (len(args.cpu_ids) != args.num_workers or len(set(args.cpu_ids)) != len(args.cpu_ids)):
        raise ValueError('cpu-ids must contain one distinct CPU per collector worker')
    if args.cpu_ids and not set(args.cpu_ids) <= set(os.sched_getaffinity(0)):
        raise ValueError('collector CPU is unavailable')
    env, policy = make_context(args.checkpoint, args.config)
    try:
        settings = RiskSettings(args.horizon_s)
        settings.steps(env.control_dt)
        contract = risk_contract(env, checkpoint_sha256(args.checkpoint), settings)
        if args.risk_checkpoint is not None:
            gate = StaticRiskGate(env, args.checkpoint, settings, mode='learned',
                                  risk_checkpoint=args.risk_checkpoint)
            gate.close()
        cfg = env.config
    finally:
        env.close()
    output = args.output.resolve()
    options = dict(seed=args.seed, horizon_s=args.horizon_s, behavior=args.behavior,
                   sample_every=args.sample_every, max_decisions=args.max_decisions,
                   random_actions=args.random_actions, action_noise_deg=args.action_noise_deg,
                   cpu_ids=args.cpu_ids, output=str(output))
    if args.sample_on_risk:
        options['sample_on_risk'] = True
    if args.sample_on_disagreement:
        options['sample_on_disagreement'] = True
    if args.risk_checkpoint is not None:
        options['risk_checkpoint'] = str(args.risk_checkpoint.resolve())
        options['risk_checkpoint_sha256'] = checkpoint_sha256(args.risk_checkpoint)
    metadata = dict(format=DATA_FORMAT, contract=contract,
                    generation={k: v for k, v in options.items() if k not in {'cpu_ids', 'output', 'risk_checkpoint'}},
                    config=cfg, checkpoint=str(args.checkpoint.resolve()))
    if args.risk_checkpoint is not None:
        metadata['behavior_risk_checkpoint'] = str(args.risk_checkpoint.resolve())
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / 'metadata.json'
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if not args.resume or previous['contract'] != contract or previous['generation'] != metadata['generation']:
            raise ValueError('existing dataset needs --resume and identical policy/generation settings')
    elif any(output.iterdir()):
        raise ValueError('risk output directory is nonempty without dataset metadata')
    else:
        meta_path.write_text(json.dumps(metadata, indent=2) + '\n')
    seeds = [s for s in range(args.seed, args.seed + args.episodes)
             if not (output / f'scene_{s}.npz').exists()]
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    with (output / 'scenes.jsonl').open('a') as manifest:
        if args.num_workers == 1:
            initialize_collector(args.checkpoint, args.config, options)
            results = map(collect_scene, seeds)
            try:
                for result in results:
                    manifest.write(json.dumps(result) + '\n'); manifest.flush()
                    print(json.dumps(result), flush=True)
            finally:
                if _COLLECTION_RISK_GATE is not None:
                    _COLLECTION_RISK_GATE.close()
                _WORKER[2].close(); _WORKER[0].close()
        else:
            with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=mp.get_context('spawn'),
                                     initializer=initialize_collector,
                                     initargs=(args.checkpoint, args.config, options)) as executor:
                jobs = [executor.submit(collect_scene, seed) for seed in seeds]
                for job in as_completed(jobs):
                    result = job.result()
                    manifest.write(json.dumps(result) + '\n'); manifest.flush()
                    print(json.dumps(result), flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if metadata['format'] != DATA_FORMAT:
        raise ValueError('unsupported risk dataset')
    files = sorted(args.data.glob('scene_*.npz'))
    extra_dirs = getattr(args, 'extra_data', None) or []
    frozen = None
    child_parents = {}
    for directory in extra_dirs:
        extra = json.loads((directory / 'metadata.json').read_text())
        if (extra['format'] != DATA_FORMAT or extra['contract'] != metadata['contract']
                or extra.get('augmentation', {}).get('source_data') != str(args.data.resolve())):
            raise ValueError('augmentation dataset/source execution contract mismatch')
        source_hash = extra['augmentation'].get('source_metadata_sha256')
        if source_hash and source_hash != checkpoint_sha256(args.data / 'metadata.json'):
            raise ValueError('augmentation source metadata changed')
        declared = extra['augmentation']['original_split_scene_seeds']
        if frozen is not None and frozen != declared:
            raise ValueError('augmentation datasets disagree on frozen scene splits')
        frozen = declared
        new_parents = {int(k): int(v) for k, v in extra['augmentation']['child_parents'].items()}
        if child_parents.keys() & new_parents.keys():
            raise ValueError('duplicate augmentation layout IDs')
        child_parents.update(new_parents)
        extra_files = sorted(directory.glob('scene_*.npz'))
        if (len(extra_files) != len(new_parents)
                or {int(p.stem.split('_')[1]) for p in extra_files} != set(new_parents)):
            raise ValueError('augmentation is incomplete or contains unexpected shards')
        files.extend(extra_files)
    if not files:
        raise ValueError('risk dataset has no scene shards')
    columns = ('state', 'obstacles', 'mask', 'action', 'label', 'scene_seed')
    shards = []
    for path in files:
        with np.load(path, allow_pickle=False) as shard:
            item = {k: shard[k].copy() for k in columns}
            if not np.all(item['scene_seed'] == int(path.stem.split('_')[1])):
                raise ValueError('scene shard ID does not match its filename')
            scene_id = int(path.stem.split('_')[1])
            if scene_id in child_parents and ('parent_scene_seed' not in shard
                    or not np.all(shard['parent_scene_seed'] == child_parents[scene_id])):
                raise ValueError('augmentation shard parent differs from frozen provenance')
            item['decision'] = (shard['decision'].copy() if 'decision' in shard
                                else np.arange(len(item['label'])))
            item['candidate_kind'] = (shard['candidate_kind'].copy() if 'candidate_kind' in shard
                                      else np.full(len(item['label']), ''))
            shards.append(item)
    data = {k: np.concatenate([s[k] for s in shards]) for k in (*columns, 'decision', 'candidate_kind')}
    if not np.isin(data['label'], [0, 1]).all():
        raise ValueError('risk labels must be binary')
    for k in ('state', 'obstacles', 'mask', 'action'):
        if not np.isfinite(data[k]).all():
            raise ValueError(f'nonfinite risk training {k}')
    splits = (fixed_augmented_splits(data['scene_seed'], frozen, child_parents)
              if frozen is not None else split_scene_groups(data['scene_seed'], args.seed))
    for name, index in splits.items():
        labels = data['label'][index]
        if labels.sum() < args.min_risky_per_split or labels.all():
            raise ValueError(f'{name} needs both classes and >= {args.min_risky_per_split} risky labels; collect more scenes/hard actions')
    if min(args.epochs, args.batch_size, args.min_risky_per_split) < 1 or not 0 < args.lr < 1:
        raise ValueError('invalid supervised training parameters')
    loss_mode = getattr(args, 'loss', 'weighted_bce')
    selection = getattr(args, 'selection', 'bce')
    hard_fraction = getattr(args, 'hard_fraction', .25)
    hard_weight = getattr(args, 'hard_weight', .5)
    pair_weight = getattr(args, 'pair_weight', .2)
    pair_margin = getattr(args, 'pair_margin', 1.)
    pair_batch_size = getattr(args, 'pair_batch_size', 64)
    max_fnr = getattr(args, 'max_validation_fnr', 0.)
    init_checkpoint = getattr(args, 'init_checkpoint', None)
    if (loss_mode not in {'weighted_bce', 'balanced_hard'} or selection not in {'bce', 'calibrated'}
            or not 0 < hard_fraction <= 1 or not 0 <= hard_weight <= 1
            or not np.isfinite(pair_weight) or pair_weight < 0
            or not np.isfinite(pair_margin) or pair_margin <= 0 or pair_batch_size < 1
            or not np.isfinite(max_fnr) or not 0 <= max_fnr < 1):
        raise ValueError('invalid hard-mining/calibration parameters')
    scene_splits = {name: np.unique(data['scene_seed'][index]).tolist()
                    for name, index in splits.items()}
    device = torch.device(args.device)
    initial = None
    if init_checkpoint is not None:
        initial = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
        if initial.get('format') != FORMAT or initial['contract'] != metadata['contract']:
            raise ValueError('warm-start risk checkpoint contract mismatch')
        require_compatible_scene_splits(initial['split_scene_seeds'], scene_splits)
    network = (StaticRiskNetwork(**initial['model_config']) if initial is not None else
               StaticRiskNetwork(metadata['contract']['max_obstacles'], metadata['contract']['feature_dim'])).to(device)
    if initial is not None:
        network.load_state_dict(initial['model'])
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    train_index = splits['train']
    positive = float(data['label'][train_index].sum())
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train_index)-positive)/positive, device=device))
    keys = ('state', 'obstacles', 'mask', 'action')
    tensors = {k: torch.as_tensor(data[k], dtype=torch.float32, device=device) for k in (*keys, 'label')}
    pairs = switch_training_pairs(data['scene_seed'], data['decision'], data['candidate_kind'],
                                  data['label'], train_index)
    for key in ('state', 'obstacles', 'mask'):
        if len(pairs) and not np.array_equal(data[key][pairs[:, 0]], data[key][pairs[:, 1]]):
            raise ValueError('switch ranking pair does not share the same physical state')
    rng = np.random.default_rng(args.seed)
    best_key, best_state, best_epoch, history = None, None, None, []
    output = args.output.resolve()
    if output.exists() or output.with_suffix('.metrics.json').exists():
        raise FileExistsError(output)

    def evaluate_validation():
        network.eval()
        with torch.no_grad():
            index = torch.as_tensor(splits['validation'], device=device)
            logits = network(**{k: tensors[k][index] for k in keys})
            validation_loss = float(criterion(logits, tensors['label'][index]))
            scores = logits.sigmoid().cpu().numpy()
        if not np.isfinite(validation_loss):
            raise FloatingPointError('nonfinite risk validation loss')
        threshold = validation_threshold(data['label'][splits['validation']], scores, max_fnr)
        m = classification_metrics(data['label'][splits['validation']], scores, threshold)
        return dict(validation_loss=validation_loss, validation_threshold=threshold,
                    validation_safe_acceptance=m['safe_acceptance'],
                    validation_risky_recall=m['risky_recall'])

    def selection_key(row):
        if selection == 'calibrated':
            return (row['validation_safe_acceptance'], -row['validation_loss'])
        return (-row['validation_loss'],)

    initial_validation = evaluate_validation() if initial is not None else None
    if initial_validation is not None:
        best_key = selection_key(initial_validation)
        best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
        best_epoch = 0
        print(json.dumps(dict(phase='warm_start', switch_training_pairs=len(pairs),
                              **initial_validation)), flush=True)
    for epoch in range(args.epochs):
        network.train()
        losses = []
        order = rng.permutation(train_index)
        for start in range(0, len(order), args.batch_size):
            index = torch.as_tensor(order[start:start+args.batch_size], device=device)
            logits = network(**{k: tensors[k][index] for k in keys})
            loss = (balanced_hard_loss(logits, tensors['label'][index],
                                      hard_fraction=hard_fraction, hard_weight=hard_weight)
                    if loss_mode == 'balanced_hard' else criterion(logits, tensors['label'][index]))
            if loss_mode == 'balanced_hard' and pair_weight and len(pairs):
                pair_index = torch.as_tensor(pairs[rng.integers(len(pairs), size=pair_batch_size)].ravel(), device=device)
                pair_logits = network(**{k: tensors[k][pair_index] for k in keys}).reshape(-1, 2)
                ranking = torch.nn.functional.softplus(pair_margin - pair_logits[:, 0] + pair_logits[:, 1]).mean()
                loss = loss + pair_weight * ranking
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite risk loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
            optimizer.step(); losses.append(float(loss.detach()))
        validation = evaluate_validation()
        key = selection_key(validation)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
            best_epoch = epoch + 1
        row = dict(epoch=epoch+1, train_loss=float(np.mean(losses)), **validation)
        history.append(row); print(json.dumps(row), flush=True)
    network.load_state_dict(best_state); network.eval()
    with torch.no_grad():
        scores = network(**{k: tensors[k] for k in keys}).sigmoid().cpu().numpy()
    val = splits['validation']
    threshold = validation_threshold(data['label'][val], scores[val], max_fnr)
    metrics = {name: classification_metrics(data['label'][index], scores[index], threshold)
               for name, index in splits.items()}
    operating_points = [dict(max_validation_fnr=budget, threshold=t,
                             **classification_metrics(data['label'][val], scores[val], t))
                        for budget in sorted({0., .001, .005, .01, max_fnr})
                        for t in [validation_threshold(data['label'][val], scores[val], budget)]]
    training_config = dict(loss=loss_mode, selection=selection, hard_fraction=hard_fraction,
                           hard_weight=hard_weight, pair_weight=pair_weight, pair_margin=pair_margin,
                           pair_batch_size=pair_batch_size, switch_training_pairs=len(pairs),
                           epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                           init_checkpoint=str(init_checkpoint) if init_checkpoint else None,
                           init_sha256=checkpoint_sha256(init_checkpoint) if init_checkpoint else None)
    training_config['extra_data'] = [str(p.resolve()) for p in extra_dirs]
    training_config['frozen_original_splits'] = frozen is not None
    calibration = dict(max_validation_fnr=max_fnr, selection_fold='validation',
                       operating_points=operating_points, best_epoch=best_epoch)
    checkpoint = dict(format=FORMAT, contract=metadata['contract'], model_config=network.model_config,
                      model=best_state, threshold=threshold, score_is_calibrated_probability=False,
                      split_scene_seeds=scene_splits, metrics=metrics, training=training_config,
                      calibration=calibration)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save(checkpoint, temporary); temporary.replace(output)
    output.with_suffix('.metrics.json').write_text(json.dumps(dict(
        threshold=threshold, metrics=metrics, history=history, training=training_config,
        calibration=calibration, initial_validation=initial_validation), indent=2)+'\n')
    print(json.dumps(dict(checkpoint=str(output), threshold=threshold, metrics=metrics), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('collect')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/experiments/paper_s1_generalization_blocking_eval.yaml'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=500)
    p.add_argument('--seed', type=int, default=41001)
    p.add_argument('--horizon-s', type=float, default=4.)
    p.add_argument('--num-workers', type=int, default=1)
    p.add_argument('--cpu-ids', type=int, nargs='+')
    p.add_argument('--sample-every', type=int, default=5)
    p.add_argument('--sample-on-risk', action='store_true',
                   help='Retain risky Base decisions and first safe successors; check Base every step in Base/oracle/learned behavior.')
    p.add_argument('--risk-checkpoint', type=Path,
                   help='Frozen risk estimator for learned behavior; mixture then cycles Base/avoidance/oracle/learned.')
    p.add_argument('--sample-on-disagreement', action='store_true',
                   help='Check Base with the oracle every decision and retain frozen-risk-estimator mistakes; labels always come from the oracle.')
    p.add_argument('--max-decisions', type=int, default=100)
    p.add_argument('--random-actions', type=int, default=2)
    p.add_argument('--action-noise-deg', type=float, default=3.)
    p.add_argument('--behavior', choices=('mixture', 'base', 'avoidance', 'oracle', 'learned'), default='mixture')
    p.add_argument('--resume', action='store_true')
    p = sub.add_parser('train')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--extra-data', type=Path, nargs='+', help='Completed training-only augmentation datasets; preserve all original folds.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1.e-3)
    p.add_argument('--seed', type=int, default=11001)
    p.add_argument('--device', default='cpu')
    p.add_argument('--min-risky-per-split', type=int, default=20)
    p.add_argument('--init-checkpoint', type=Path, help='Warm-start risk weights; enforce unchanged scene fold membership.')
    p.add_argument('--loss', choices=('weighted_bce', 'balanced_hard'), default='weighted_bce')
    p.add_argument('--hard-fraction', type=float, default=.25)
    p.add_argument('--hard-weight', type=float, default=.5)
    p.add_argument('--pair-weight', type=float, default=.2)
    p.add_argument('--pair-margin', type=float, default=1.)
    p.add_argument('--pair-batch-size', type=int, default=64)
    p.add_argument('--selection', choices=('bce', 'calibrated'), default='bce')
    p.add_argument('--max-validation-fnr', type=float, default=0.,
                   help='Explicit validation miss budget; default 0 preserves zero missed risky examples.')
    args = parser.parse_args()
    (collect if args.command == 'collect' else train)(args)


if __name__ == '__main__':
    main()
