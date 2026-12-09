"""Scene-grouped supervised training utilities, independent of PPO."""
from __future__ import annotations

import numpy as np


def split_scene_groups(scene_seeds, seed=11001):
    groups = np.unique(scene_seeds)
    if len(groups) < 10:
        raise ValueError('risk training needs at least 10 independent scene seeds')
    groups = np.random.default_rng(seed).permutation(groups)
    n = max(1, int(len(groups) * .15))
    return {
        'validation': np.flatnonzero(np.isin(scene_seeds, groups[:n])),
        'test': np.flatnonzero(np.isin(scene_seeds, groups[n:2*n])),
        'train': np.flatnonzero(np.isin(scene_seeds, groups[2*n:])),
    }


def classification_metrics(labels, scores, threshold):
    truth = np.asarray(labels, dtype=bool)
    predicted = np.asarray(scores) >= threshold
    tp = int((truth & predicted).sum())
    fn = int((truth & ~predicted).sum())
    fp = int((~truth & predicted).sum())
    tn = int((~truth & ~predicted).sum())
    return dict(samples=len(truth), risky_samples=int(truth.sum()),
                true_positive=tp, false_negative=fn, false_positive=fp, true_negative=tn,
                risky_recall=tp / (tp + fn) if tp + fn else None,
                safe_acceptance=tn / (tn + fp) if tn + fp else None)


def validation_threshold(labels, scores, max_false_negative_rate=0.0):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if not labels.any() or labels.all() or not np.isfinite(scores).all():
        raise ValueError('risk validation needs finite scores and both label classes')
    if not np.isfinite(max_false_negative_rate) or not 0 <= max_false_negative_rate < 1:
        raise ValueError('maximum validation false-negative rate must be in [0, 1)')
    # Default preserves zero validation misses. A nonzero budget must be
    # explicitly supplied; it never comes from inspecting test performance.
    risky_scores = np.sort(scores[labels])
    allowed = int(np.floor(max_false_negative_rate * len(risky_scores) + 1.e-12))
    threshold = float(risky_scores[allowed])
    if not 0 < threshold < 1:
        raise ValueError('degenerate validation scores; risk threshold cannot be selected')
    # Leave a small rounding guard for CPU/GPU inference differences.
    return max(float(np.finfo(np.float32).tiny), threshold - 1.e-6)


def balanced_hard_loss(logits, labels, *, hard_fraction=.25, hard_weight=.5):
    """Class-balanced BCE plus hardest examples of each class, train only."""
    import torch
    import torch.nn.functional as F
    if not 0 < hard_fraction <= 1 or not 0 <= hard_weight <= 1:
        raise ValueError('invalid hard-mining fraction/weight')
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    groups = [losses[labels > .5], losses[labels <= .5]]
    groups = [group for group in groups if group.numel()]
    mean_loss = torch.stack([group.mean() for group in groups]).mean()
    hard_loss = torch.stack([
        group.topk(max(1, int(np.ceil(group.numel() * hard_fraction)))).values.mean()
        for group in groups
    ]).mean()
    return (1 - hard_weight) * mean_loss + hard_weight * hard_loss


def switch_training_pairs(scene_seeds, decisions, kinds, labels, train_indices):
    """Return same-state risky-Base/safe-avoidance indices from TRAIN only."""
    states = {}
    for i in train_indices:
        kind = str(kinds[i])
        if kind not in {'base', 'avoidance'}:
            continue
        key = (int(scene_seeds[i]), int(decisions[i]))
        state = states.setdefault(key, {})
        if kind in state:
            raise ValueError('duplicate candidate in a scene decision')
        state[kind] = int(i)
    pairs = [(s['base'], s['avoidance']) for s in states.values()
             if 'base' in s and 'avoidance' in s
             and labels[s['base']] == 1 and labels[s['avoidance']] == 0]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def require_compatible_scene_splits(previous, current):
    """Warm starts cannot move previously seen scenes into held-out folds."""
    old = {int(seed): name for name, seeds in previous.items() for seed in seeds}
    for name, seeds in current.items():
        if any(int(seed) in old and old[int(seed)] != name for seed in seeds):
            raise ValueError('warm-start checkpoint has incompatible scene splits')


def fixed_augmented_splits(scene_seeds, original_splits, child_parents):
    """Keep original folds and put verified TRAIN-parent descendants in TRAIN.

    Child IDs distinguish local layouts when pairing actions. Family membership
    determines the fold, so neither a held-out parent nor its descendants can be
    used for training. Unknown/overlapping IDs are errors, never random splits.
    """
    assignments = {}
    for name in ('train', 'validation', 'test'):
        for seed in original_splits[name]:
            seed = int(seed)
            if seed in assignments:
                raise ValueError('original scene splits overlap')
            assignments[seed] = name
    for child, parent in child_parents.items():
        child, parent = int(child), int(parent)
        if child in assignments:
            raise ValueError('child scene ID overlaps original scene splits')
        if parent not in set(map(int, original_splits['train'])):
            raise ValueError('augmentation parent must belong to the original training fold')
        assignments[child] = 'train'
    present = set(map(int, np.unique(scene_seeds)))
    if present - assignments.keys():
        raise ValueError('scene missing from frozen splits or augmentation provenance')
    if not set(assignments) <= present:
        raise ValueError('frozen split/augmentation scene shard is missing')
    return {name: np.flatnonzero(np.isin(scene_seeds, [s for s, fold in assignments.items() if fold == name]))
            for name in ('train', 'validation', 'test')}
