#!/usr/bin/env python3
"""Publish a verified S0 checkpoint, replacing the single frozen Base slot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from rl_risk_sac.algorithms.s0_ppo import S0PPOAgent
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM, S0_POLICY_CONTRACT
from rl_risk_sac.utils.frozen_base import sha256_file

ROOT = Path(__file__).resolve().parents[2]
BASE_RELATIVE = Path('outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100')
REGISTRY_RELATIVE = Path('outputs/base_models/active_s0_base.json')


def publish(checkpoint: Path, *, replace: bool, dry_run: bool = False, root: Path = ROOT):
    root = root.resolve()
    source = checkpoint.resolve()
    destination = root / BASE_RELATIVE
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError('the canonical Base directory must not be a symlink')
    target = destination / 's0_base.pt'
    registry = root / REGISTRY_RELATIVE
    if source == target:
        raise ValueError('publish the original experiment checkpoint, not the frozen slot itself')
    if target.is_symlink() or registry.is_symlink():
        raise ValueError('the frozen Base and registry must not be symlinks')
    if target.exists() and not replace:
        raise FileExistsError('frozen Base exists; use --replace to replace its old weights')
    payload = torch.load(source, map_location='cpu', weights_only=False)
    state = payload['agent']
    if state.get('stage') != 's0' or state.get('policy_contract') != S0_POLICY_CONTRACT:
        raise ValueError('publication requires the native direct29 S0 checkpoint')
    step = int(payload.get('global_step', payload.get('step', 0)))
    if step <= 0:
        raise ValueError('S0 checkpoint must have a positive training step')
    cfg = payload['config']
    # Validate the full saved architecture/input/scaling contract before any write.
    from copy import deepcopy
    validation_cfg = deepcopy(cfg)
    validation_cfg['device'] = 'cpu'
    validation_cfg['device_selection']['print_summary'] = False
    agent = S0PPOAgent(S0_OBSERVATION_DIM, 6, validation_cfg)
    agent.load_state_dict(state)
    agent.validate_training_state()
    evaluation_name = f'deterministic_eval_step{step}_seed41001_1000'
    source_run = source.parent.parent
    evaluation = source_run / f'{evaluation_name}.json'
    episodes = source_run / f'{evaluation_name}.csv'
    summary = json.loads(evaluation.read_text(encoding='utf-8'))
    if (summary['checkpoint_step'] != step or summary['episodes'] != 1000
            or Path(summary['checkpoint']).resolve() != source):
        raise ValueError('evaluation does not belong to this checkpoint')
    if not episodes.is_file():
        raise FileNotFoundError(episodes)
    digest = sha256_file(source)
    old_digest = sha256_file(target) if target.exists() else None
    record = dict(version=1, checkpoint=str(BASE_RELATIVE / 's0_base.pt'),
                  training_steps=step, sha256=digest, source_checkpoint=str(source),
                  selected_on=datetime.now(timezone.utc).isoformat(),
                  replaced_frozen_sha256=old_digest)
    if dry_run:
        return dict(dry_run=True, **record)
    destination.mkdir(parents=True, exist_ok=True)
    # Stage all files, then atomically replace each exact validated target.
    # No directory deletion and no mutation of historical S0/S1 experiments.
    with tempfile.TemporaryDirectory(prefix='.publish_s0_', dir=destination.parent) as temporary:
        staged = Path(temporary)
        shutil.copy2(source, staged / 's0_base.pt')
        shutil.copy2(evaluation, staged / evaluation.name)
        shutil.copy2(episodes, staged / episodes.name)
        (staged / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + '\n', encoding='utf-8')
        info = dict(role='S0到达Base；S1/S2训练、评估、可视化默认从active_s0_base.json统一加载',
                    checkpoint='s0_base.pt', source_checkpoint=str(source),
                    training_steps=step, policy_contract=S0_POLICY_CONTRACT,
                    actor_input_dim=S0_OBSERVATION_DIM, critic_input_dim=S0_OBSERVATION_DIM,
                    training_config='config.json', selected_on=record['selected_on'],
                    evaluation=dict(summary=evaluation.name, episodes_csv=episodes.name,
                                    episodes=summary['episodes'], pose5_arrival=summary['pose5_arrival'],
                                    rates=summary['rates']),
                    replacement_note='旧冻结权重已被原子覆盖，不保留旧.pt副本；历史实验检查点未删除。',
                    integrity_manifest='manifest.sha256')
        (staged / 'model_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + '\n', encoding='utf-8')
        files = sorted(staged.iterdir())
        (staged / 'manifest.sha256').write_text(''.join(
            f'{sha256_file(path)}  {path.name}\n' for path in files), encoding='utf-8')
        if sha256_file(staged / 's0_base.pt') != digest:
            raise RuntimeError('staged Base differs from source')
        # Publish weights last, then registry; mismatched active files fail closed.
        for path in sorted(staged.iterdir(), key=lambda x: x.name == 's0_base.pt'):
            os.replace(path, destination / path.name)
        pointer = staged / 'active_s0_base.json'
        pointer.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(pointer, registry)
    if sha256_file(target) != digest:
        raise RuntimeError('published Base integrity check failed')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--replace', action='store_true',
                        help='Replace old frozen weights, without retaining an old .pt copy.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(publish(args.checkpoint, replace=args.replace, dry_run=args.dry_run),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
