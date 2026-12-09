import importlib.util
from pathlib import Path
import sys
import json
from argparse import Namespace

import numpy as np
import pytest

from rl_risk_sac.risk.training import fixed_augmented_splits


def test_descendants_follow_training_parent_and_original_folds_are_exact():
    original = dict(train=[1, 2], validation=[3], test=[4])
    seeds = np.array([1, 1, 2, 3, 3, 4, 10, 10, 11])
    split = fixed_augmented_splits(seeds, original, {10: 1, 11: 2})
    np.testing.assert_array_equal(split['validation'], [3, 4])
    np.testing.assert_array_equal(split['test'], [5])
    np.testing.assert_array_equal(seeds[split['train']], [1, 1, 2, 10, 10, 11])


@pytest.mark.parametrize('parent', [3, 4, 99])
def test_held_out_or_unknown_parents_cannot_be_augmented_for_training(parent):
    with pytest.raises(ValueError, match='original training fold'):
        fixed_augmented_splits(np.arange(1, 6), dict(train=[1, 2], validation=[3], test=[4]), {5: parent})


def test_missing_or_overlapping_scene_ids_are_rejected():
    original = dict(train=[1, 2], validation=[3], test=[4])
    for seeds, children, message in [([1, 2, 3, 4, 5], {}, 'missing from frozen'),
                                      ([1, 2, 3], {}, 'shard is missing'),
                                      ([1, 2, 3, 4], {2: 1}, 'overlaps original')]:
        with pytest.raises(ValueError, match=message):
            fixed_augmented_splits(np.asarray(seeds), original, children)


def test_hard_selection_balances_classes_counts_and_unique_parent_families():
    directory = Path(__file__).resolve().parents[1] / 'scripts/core'
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location('augment_static_risk_test', directory / 'augment_static_risk.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(directory))
    candidates = [dict(parent_scene_seed=100*n+10*label+i, parent_decision=i,
                       parent_label=label, static_obstacle_count=n, score=i/100)
                  for n in range(1, 6) for label in (0, 1) for i in range(5)]
    chosen = module.select_parents(candidates, 20)
    assert len({r['parent_scene_seed'] for r in chosen}) == 20
    assert sum(r['parent_label'] for r in chosen) == 10
    assert all(sum(r['static_obstacle_count'] == n for r in chosen) == 4 for n in range(1, 6))
    assert [r['score'] for r in chosen[:2]] == [0, .04]


def test_training_merges_children_without_resplitting_original_validation_test(tmp_path):
    import torch
    from scripts.core.train_static_risk import train, DATA_FORMAT
    base, extra = tmp_path / 'base', tmp_path / 'extra'
    base.mkdir(); extra.mkdir()
    folds = dict(train=list(range(1, 7)), validation=[7, 8], test=[9, 10])
    contract = dict(max_obstacles=8, feature_dim=11)
    (base / 'metadata.json').write_text(json.dumps(dict(format=DATA_FORMAT, contract=contract)))
    metadata = dict(format=DATA_FORMAT, contract=contract, augmentation=dict(
        source_data=str(base.resolve()), original_split_scene_seeds=folds, child_parents={'101': 1, '102': 2}))
    (extra / 'metadata.json').write_text(json.dumps(metadata))
    rng = np.random.default_rng(5)
    for seed in list(range(1, 11)) + [101, 102]:
        values = dict(state=rng.normal(size=(10, 56)).astype(np.float32),
                      obstacles=rng.normal(size=(10, 8, 11)).astype(np.float32),
                      mask=np.ones((10, 8), dtype=np.float32), action=np.zeros((10, 6), dtype=np.float32),
                      label=np.tile([0, 1], 5), scene_seed=np.full(10, seed))
        if seed > 100:
            values['parent_scene_seed'] = np.full(10, seed-100)
        np.savez((extra if seed > 100 else base) / f'scene_{seed}.npz', **values)
    args = Namespace(data=base, extra_data=[extra], output=tmp_path/'model.pt',
                     seed=999, device='cpu', epochs=1, batch_size=16, lr=.001, min_risky_per_split=1)
    train(args)
    saved = torch.load(args.output, map_location='cpu', weights_only=False)
    assert saved['split_scene_seeds'] == dict(train=list(range(1, 7))+[101, 102], validation=[7, 8], test=[9, 10])
    assert saved['metrics']['validation']['samples'] == saved['metrics']['test']['samples'] == 20
    assert saved['training']['frozen_original_splits']
    # Even a valid shard cannot be attached to a validation parent.
    metadata['augmentation']['child_parents']['101'] = 7
    (extra / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='parent differs from frozen provenance'):
        train(args)
