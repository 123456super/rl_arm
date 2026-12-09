#!/usr/bin/env python3
"""Collect local obstacle-layout perturbations around hard TRAIN states only.

Original scenes/folds remain untouched. Replay the original collection policy,
verify its stored state, translate the path blocker by 8--25 mm, then collect
short oracle-controlled windows. All labels use the unchanged 4 s oracle.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from train_static_risk import DATA_FORMAT, make_context
from rl_risk_sac.envs.generalization_scenes import SceneObject
from rl_risk_sac.envs.thesis_scene_replay import export_static_branch, import_static_branch
from rl_risk_sac.risk.static_gate import (
    FORMAT, RiskSettings, StaticRolloutOracle, StaticRiskGate, StaticRiskNetwork,
    checkpoint_sha256, risk_features,
)
from rl_risk_sac.risk.training import fixed_augmented_splits
from rl_risk_sac.simulation import mujoco_backend as sim

_CONTEXT = None


def geometry_digest(env):
    digest = hashlib.sha256('|'.join(env.obstacle_kinds).encode())
    for value in (env.goal_position, env.goal_quaternion, env.goal_joint_positions,
                  env.obstacle_positions, env.obstacle_half_extents_all, env.obstacle_quaternions):
        digest.update(np.asarray(value, dtype='<f8').tobytes())
    return digest.hexdigest()


def select_parents(candidates, count):
    """Class/count-stratified hard states; one state per distinct parent scene."""
    buckets = {}
    for item in candidates:
        buckets.setdefault((item['parent_label'], item['static_obstacle_count']), []).append(item)
    for (label, _), values in buckets.items():
        values.sort(key=lambda x: (x['score'] if label else -x['score'],
                                   x['parent_scene_seed'], x['parent_decision']))
    chosen, used = [], set()
    keys = [(label, number) for number in range(1, 6) for label in (1, 0)]
    while len(chosen) < count:
        before = len(chosen)
        for key in keys:
            pool = buckets.get(key, [])
            while pool and pool[0]['parent_scene_seed'] in used:
                pool.pop(0)
            if pool and len(chosen) < count:
                item = pool.pop(0)
                chosen.append(item)
                used.add(item['parent_scene_seed'])
        if len(chosen) == before:
            raise ValueError('not enough distinct training parents for requested layouts')
    return chosen


def build_plan(source, ranker, layouts, child_seed):
    if layouts < 2 or layouts % 2:
        raise ValueError('layouts must be an even number (two variants per parent)')
    checkpoint = torch.load(ranker, map_location='cpu', weights_only=False)
    metadata = json.loads((source / 'metadata.json').read_text())
    if checkpoint.get('format') != FORMAT or checkpoint['contract'] != metadata['contract']:
        raise ValueError('ranker/source execution contract mismatch')
    folds = checkpoint['split_scene_seeds']
    manifest = {row['seed']: row for line in (source / 'scenes.jsonl').read_text().splitlines()
                if (row := json.loads(line))}
    network = StaticRiskNetwork(**checkpoint['model_config'])
    network.load_state_dict(checkpoint['model']); network.eval().requires_grad_(False)
    candidates = []
    # Never open validation/test shards for ranking or selection.
    for seed in sorted(folds['train']):
        with np.load(source / f'scene_{seed}.npz', allow_pickle=False) as shard:
            indices = np.flatnonzero((shard['candidate_kind'] == 'base')
                                     & (shard['first_failure_step'] != 0))
            with torch.no_grad():
                scores = network(**{k: torch.as_tensor(shard[k][indices], dtype=torch.float32)
                                    for k in ('state', 'obstacles', 'mask', 'action')}).sigmoid().numpy()
            # Only the hardest decision of each class in each parent is needed.
            for label in (1, 0):
                choices = np.flatnonzero(shard['label'][indices] == label)
                if not len(choices):
                    continue
                slot = choices[np.argmin(scores[choices]) if label else np.argmax(scores[choices])]
                i = indices[slot]
                candidates.append(dict(parent_scene_seed=int(seed), parent_decision=int(shard['decision'][i]),
                    parent_label=label, score=float(scores[slot]), source_row=int(i),
                    static_obstacle_count=manifest[seed]['static_obstacle_count'],
                    behavior=manifest[seed]['behavior'], parent_geometry_digest=manifest[seed]['scene_geometry_digest']))
    parents = select_parents(candidates, layouts // 2)
    plan = []
    original = {int(s) for seeds in folds.values() for s in seeds}
    for i, parent in enumerate(parents):
        ids = [child_seed + 2*i, child_seed + 2*i + 1]
        if original.intersection(ids):
            raise ValueError('augmentation child IDs overlap original scenes')
        plan.append(dict(**parent, children=ids))
    return plan, metadata, folds


def initialize(metadata, options):
    global _CONTEXT
    torch.set_num_threads(1)
    if options['cpu_ids']:
        identity = mp.current_process()._identity
        index = (identity[-1] - 1) % len(options['cpu_ids']) if identity else 0
        os.sched_setaffinity(0, {options['cpu_ids'][index]})
    env, policy = make_context(metadata['checkpoint'], options['config'])
    settings = RiskSettings(metadata['generation']['horizon_s'])
    oracle = StaticRolloutOracle(env, policy, settings)
    if checkpoint_sha256(metadata['behavior_risk_checkpoint']) != metadata['generation']['risk_checkpoint_sha256']:
        raise ValueError('original behavior gate changed; cannot reproduce source states')
    gate = StaticRiskGate(env, metadata['checkpoint'], settings, mode='learned',
                          risk_checkpoint=metadata['behavior_risk_checkpoint'])
    _CONTEXT = env, policy, oracle, gate, metadata, options
    for instance in (env, oracle, gate):
        atexit.register(instance.close)


def actions(policy, env, obs):
    base = policy.predict_base_actions(obs[None])[0]
    backup = policy.act(policy.prepare_observations(obs[None], env), deterministic=True)[0][0]
    return base, backup


def translate_obstacle(env, index, position):
    env.obstacle_positions[index] = position
    env.dynamic_motion_centers[index] = position
    env._sync_primary_obstacle()
    env._safety_clearance_cache = None
    sim.resetBasePositionAndOrientation(env._obstacle_body_ids[index], env.obstacle_positions[index],
        env.obstacle_quaternions[index], physicsClientId=env.client_id)


def valid_perturbation(env, generator, index, position):
    objects = [SceneObject(kind, half.copy(), quat.copy(), pos.copy(), layout)
               for kind, half, quat, pos, layout in zip(env.obstacle_kinds, env.obstacle_half_extents_all,
                   env.obstacle_quaternions, env.obstacle_positions, env.obstacle_layouts)]
    obj = deepcopy(objects[index]); obj.position = np.asarray(position, dtype=np.float32)
    if not generator._pair_clear(obj, objects[:index] + objects[index+1:]):
        return False, 'spacing'
    if not generator._endpoints_clear(obj):
        return False, 'endpoints'
    # A negative exact-geometry distance at a cached actual Base pose is the
    # same blocking witness as original scene generation, not an OBB near miss.
    trace = generator.base_trace
    body = generator.env._obstacle_body_ids[0]
    fractions = trace.fractions()
    lo, hi = generator.settings['path_fraction_range']
    indices = np.flatnonzero((fractions >= lo) & (fractions <= hi))
    # Test the original blocker encounter first, then the rest of the path.
    encounter = env.generalization_scene_info['static_blocker_times_s'][0]
    indices = sorted(indices, key=lambda i: abs(trace.times[i] - encounter))
    for i in indices:
        generator.env._set_joint_state(trace.joints[i])
        if generator._distance(body) < 0:
            return True, float(trace.times[i])
    return False, 'not_blocking'


def collect_parent(parent):
    env, policy, oracle, gate, metadata, options = _CONTEXT
    started = time.monotonic()
    env.configure_episode('static', terminate_on_success=False)
    obs, _ = env.reset(seed=parent['parent_scene_seed'])
    if geometry_digest(env) != parent['parent_geometry_digest']:
        raise RuntimeError('parent reset geometry differs from source dataset')
    generator = env._generalization_generator
    for _ in range(parent['parent_decision']):
        base, backup = actions(policy, env, obs)
        behavior = parent['behavior']
        if behavior == 'base':
            action = base
        elif behavior == 'avoidance':
            action = backup
        else:
            query = oracle.assess(obs, base) if behavior == 'oracle' else gate.assess(obs, base)
            action = backup if query['risky'] else base
        obs, _, _, terminated, truncated, info = env.step(action)
        if info['collision'] or info['joint_limit'] or terminated or truncated:
            raise RuntimeError('source replay ended before selected parent state')
    base, _ = actions(policy, env, obs)
    reproduced = risk_features(env, obs, base)
    with np.load(Path(options['source']) / f"scene_{parent['parent_scene_seed']}.npz", allow_pickle=False) as shard:
        row = parent['source_row']
        max_error = max(float(np.max(np.abs(reproduced[k] - shard[k][row]))) for k in reproduced)
    if max_error > 2.e-6:
        raise RuntimeError(f'parent state failed exact replay check: {max_error}')
    if int(oracle.assess(obs, base)['risky']) != parent['parent_label']:
        raise RuntimeError('parent oracle label changed on replay')
    packet = export_static_branch(env)
    blockers = [i for i, layout in enumerate(env.obstacle_layouts) if layout.endswith('_path')]
    if len(blockers) != 1:
        raise ValueError('targeted augmentation currently requires exactly one original blocker')
    obstacle = blockers[0]
    original_position = env.obstacle_positions[obstacle].copy()
    grounded = env.obstacle_layouts[obstacle].startswith('grounded_')
    results = []
    for child in parent['children']:
        target = Path(options['output']) / f'scene_{child}.npz'
        if target.exists():
            continue
        import_static_branch(env, packet)
        rng = np.random.default_rng(np.random.SeedSequence([child, options['seed']]))
        rejected = {}
        for attempt in range(100):
            direction = rng.normal(size=3)
            if grounded:
                direction[2] = 0.
            delta = direction / np.linalg.norm(direction) * rng.uniform(.008, .025)
            position = original_position + delta
            # Suspended objects retain their existing floor/ceiling bounds.
            if not grounded:
                from rl_risk_sac.simulation.obstacle_primitives import vertical_support
                height = vertical_support(env.obstacle_kinds[obstacle], env.obstacle_half_extents_all[obstacle],
                                           sim.getMatrixFromQuaternion(env.obstacle_quaternions[obstacle]))
                if (position[2] - height < env.mounting_plane_height + env.physical_suspended_bottom_min
                        or position[2] + height > env.physical_obstacle_top_max):
                    rejected['height'] = rejected.get('height', 0) + 1
                    continue
            valid, witness = valid_perturbation(env, generator, obstacle, position)
            if not valid:
                rejected[witness] = rejected.get(witness, 0) + 1
                continue
            translate_obstacle(env, obstacle, position)
            if any(env._collision_events().values()):
                translate_obstacle(env, obstacle, original_position)
                rejected['current_contact'] = rejected.get('current_contact', 0) + 1
                continue
            break
        else:
            raise RuntimeError(f'cannot perturb parent {parent}: {rejected}')
        child_digest = geometry_digest(env)
        obs = env._observe()[0]
        # A local window may cross the old task timeout; no success termination.
        env.horizon = max(env.horizon, env.step_count + options['window_decisions'] + 1)
        records, critical, entries, releases = [], 0, 0, 0
        previous_risky = None
        for local in range(options['window_decisions']):
            base, backup = actions(policy, env, obs)
            candidates = [('base', base), ('avoidance', backup), ('hold', np.zeros(6, dtype=np.float32))]
            for i in range(2):
                candidates.append((f'perturbed_{i}', (base + rng.normal(0, np.deg2rad(3.), 6)).astype(np.float32)))
            labels = {}
            for kind, candidate in candidates:
                features = risk_features(env, obs, candidate)
                risk = oracle.assess(obs, candidate)
                labels[kind] = bool(risk['risky'])
                records.append(dict(**features, label=int(risk['risky']), scene_seed=child,
                    parent_scene_seed=parent['parent_scene_seed'], parent_decision=parent['parent_decision'],
                    decision=local, candidate_kind=kind, first_failure_step=risk['first_failure_step']))
            critical += int(labels['base'] and not labels['avoidance'])
            entries += int(labels['base'] and previous_risky is False)
            releases += int(not labels['base'] and previous_risky is True)
            previous_risky = labels['base']
            obs, _, _, terminated, truncated, info = env.step(backup if labels['base'] else base)
            if info['collision'] or info['joint_limit'] or terminated or truncated:
                break
        arrays = {k: np.stack([r[k] for r in records]) for k in records[0]}
        result = dict(seed=child, parent_scene_seed=parent['parent_scene_seed'],
            parent_decision=parent['parent_decision'], parent_label=parent['parent_label'],
            parent_score=parent['score'], parent_replay_max_error=max_error,
            samples=len(records), risky=int(arrays['label'].sum()),
            critical_switch_states=critical, risk_entry_states=entries, risk_release_states=releases,
            static_obstacle_count=parent['static_obstacle_count'], perturbed_obstacle_index=obstacle,
            perturbed_shape=env.obstacle_kinds[obstacle], translation_m=(env.obstacle_positions[obstacle]-original_position).tolist(),
            base_blocking_witness_s=witness, rejected=rejected,
            scene_geometry_digest=child_digest, behavior='oracle', local_window_decisions=len(records)//5)
        # Embed the manifest in the atomic shard so interrupted runs can recover it.
        temporary = target.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays, manifest_json=json.dumps(result))
        temporary.replace(target)
        results.append(result)
    return dict(parent=parent['parent_scene_seed'], parent_elapsed_s=round(time.monotonic()-started, 2), layouts=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--ranker', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/experiments/paper_s1_generalization_blocking_eval.yaml'))
    p.add_argument('--layouts', type=int, default=250)
    p.add_argument('--child-seed', type=int, default=71001)
    p.add_argument('--seed', type=int, default=72001)
    p.add_argument('--window-decisions', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=12)
    p.add_argument('--cpu-ids', nargs='+', type=int)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if min(args.num_workers, args.window_decisions) < 1:
        p.error('workers/window must be positive')
    if args.cpu_ids and (len(set(args.cpu_ids)) != args.num_workers
                        or len(args.cpu_ids) != args.num_workers
                        or not set(args.cpu_ids) <= set(os.sched_getaffinity(0))):
        p.error('provide one distinct available CPU per worker')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    started = time.monotonic()
    source, output = args.source.resolve(), args.output.resolve()
    plan, source_metadata, folds = build_plan(source, args.ranker, args.layouts, args.child_seed)
    child_parents = {str(child): parent['parent_scene_seed'] for parent in plan for child in parent['children']}
    # Validate complete split coverage before any simulation begins.
    fixed_augmented_splits(np.array([s for group in folds.values() for s in group] + list(map(int, child_parents))), folds, child_parents)
    options = dict(source=str(source), output=str(output), config=str(args.config.resolve()),
                   cpu_ids=args.cpu_ids, seed=args.seed, window_decisions=args.window_decisions)
    metadata = dict(format=DATA_FORMAT, contract=source_metadata['contract'], config=source_metadata['config'],
        checkpoint=source_metadata['checkpoint'], augmentation=dict(
            source_data=str(source), source_metadata_sha256=checkpoint_sha256(source / 'metadata.json'),
            ranker=str(args.ranker.resolve()), ranker_sha256=checkpoint_sha256(args.ranker),
            original_split_scene_seeds=folds, child_parents=child_parents,
            layouts=args.layouts, seed=args.seed, window_decisions=args.window_decisions,
            behavior='oracle', translation_range_m=[.008, .025],
            geometry='translate_original_path_blocker_only; fixed shape/size/orientation',
            validation='original endpoints + object spacing + actual Base path collision witness + no current contact',
            parent_policy='exact original collection behavior; verify stored features and oracle label',
            config_sha256=checkpoint_sha256(args.config), config_path=str(args.config.resolve())))
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / 'metadata.json'
    if meta_path.exists():
        if not args.resume or json.loads(meta_path.read_text()) != metadata:
            raise ValueError('existing augmentation needs --resume with identical settings/provenance')
        if json.loads((output / 'plan.json').read_text()) != plan:
            raise ValueError('augmentation parent plan changed')
    elif any(output.iterdir()):
        raise ValueError('nonempty augmentation directory without metadata')
    else:
        meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
        (output / 'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    pending = [parent for parent in plan if any(not (output / f'scene_{child}.npz').exists() for child in parent['children'])]
    completed = args.layouts - sum(not (output / f'scene_{child}.npz').exists() for child in map(int, child_parents))
    with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=mp.get_context('spawn'),
            initializer=initialize, initargs=(source_metadata, options)) as executor:
        jobs = [executor.submit(collect_parent, parent) for parent in pending]
        for job in as_completed(jobs):
            result = job.result(); completed += len(result['layouts'])
            print(json.dumps(dict(completed_layouts=completed, total=args.layouts,
                                  elapsed_s=round(time.monotonic()-started, 1), **result)), flush=True)
    rows = []
    for child in map(int, child_parents):
        with np.load(output / f'scene_{child}.npz', allow_pickle=False) as shard:
            rows.append(json.loads(str(shard['manifest_json'])))
    (output / 'scenes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary = dict(layouts=len(rows), independent_parent_scenes=len(plan),
        samples=sum(r['samples'] for r in rows), risky_samples=sum(r['risky'] for r in rows),
        critical_switch_states=sum(r['critical_switch_states'] for r in rows),
        low_score_danger_layouts=sum(r['parent_label'] for r in rows),
        high_score_safe_layouts=sum(1-r['parent_label'] for r in rows),
        counts={str(n): sum(r['static_obstacle_count']==n for r in rows) for n in range(1, 6)},
        original_folds_unchanged=True, new_layouts_training_only=True,
        parent_replay_max_error=max(r['parent_replay_max_error'] for r in rows),
        unique_geometry_digests=len({r['scene_geometry_digest'] for r in rows}),
        elapsed_s=round(time.monotonic()-started, 1))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
