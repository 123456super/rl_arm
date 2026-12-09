import numpy as np
import pytest
import torch

from rl_risk_sac.risk.training import (
    balanced_hard_loss, switch_training_pairs, require_compatible_scene_splits,
    validation_threshold, classification_metrics,
)
from rl_risk_sac.risk.switching import ReversibleRiskSwitch


def test_hard_loss_emphasizes_misclassified_examples_of_both_classes():
    logits = torch.tensor([-3., 3., 3., -3.], requires_grad=True)
    labels = torch.tensor([1., 1., 0., 0.])
    balanced_hard_loss(logits, labels, hard_fraction=.5, hard_weight=.5).backward()
    assert logits.grad[0] < 0 and logits.grad[2] > 0
    assert abs(logits.grad[0]) > 10 * abs(logits.grad[1])
    assert abs(logits.grad[2]) > 10 * abs(logits.grad[3])


@pytest.mark.parametrize('value', [0., 1.])
def test_hard_loss_handles_one_class_minibatches(value):
    logits = torch.zeros(3, requires_grad=True)
    loss = balanced_hard_loss(logits, torch.full((3,), value))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_switch_pairs_never_use_held_out_scenes_or_other_decisions():
    seeds = np.repeat([1, 2, 3], 2)
    kinds = np.tile(['base', 'avoidance'], 3)
    pairs = switch_training_pairs(seeds, np.zeros(6), kinds, [1, 0, 1, 0, 0, 1], [0, 1, 4, 5])
    np.testing.assert_array_equal(pairs, [[0, 1]])
    assert switch_training_pairs([1, 1], [0, 1], ['base', 'avoidance'], [1, 0], [0, 1]).shape == (0, 2)


def test_pairing_rejects_duplicate_candidates():
    with pytest.raises(ValueError, match='duplicate candidate'):
        switch_training_pairs([1, 1], [0, 0], ['base', 'base'], [1, 1], [0, 1])


def test_calibration_only_allows_an_explicit_miss_budget():
    labels = [1, 1, 1, 1, 0, 0]
    scores = [.01, .1, .2, .8, .05, .3]
    strict = validation_threshold(labels, scores)
    relaxed = validation_threshold(labels, scores, .25)
    assert classification_metrics(labels, scores, strict)['false_negative'] == 0
    assert classification_metrics(labels, scores, relaxed)['false_negative'] == 1
    assert classification_metrics(labels, scores, relaxed)['safe_acceptance'] > 0
    with pytest.raises(ValueError, match='false-negative rate'):
        validation_threshold(labels, scores, -1.)


def test_warm_start_preserves_overlapping_scene_folds():
    previous = dict(train=[1, 2], validation=[3], test=[4])
    require_compatible_scene_splits(previous, dict(train=[1, 2, 5], validation=[3, 6], test=[4, 7]))
    with pytest.raises(ValueError, match='scene splits'):
        require_compatible_scene_splits(previous, dict(train=[2], validation=[3], test=[1, 4]))


def test_switch_enters_immediately_and_requires_consecutive_safe_release():
    switch = ReversibleRiskSwitch(.5, 2)
    assert not switch.update(.1, .5)
    assert switch.update(.8, .5)
    assert switch.update(.1, .5)
    assert switch.update(.4, .5)  # hysteresis band resets safe confirmations
    assert switch.update(.1, .5)
    assert not switch.update(.1, .5)
    assert switch.update(.9, .5)  # no cooldown preventing renewed avoidance
    switch.reset()
    assert not switch.update(.1, .5)


def test_switch_default_equivalence_can_be_requested():
    switch = ReversibleRiskSwitch(1., 1)
    for score in [.1, .5, .9, .49, .8, .1]:
        assert switch.update(score, .5) == (score >= .5)


@pytest.mark.parametrize('ratio,steps', [(0, 2), (1.1, 2), (float('nan'), 2), (.5, 0)])
def test_invalid_switch_settings_are_rejected(ratio, steps):
    with pytest.raises(ValueError):
        ReversibleRiskSwitch(ratio, steps)
