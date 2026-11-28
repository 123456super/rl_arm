"""Parallel evaluation changes scheduling only, not checkpoint semantics."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    'evaluate_thesis_cpu_test', Path(__file__).resolve().parents[1] / 'scripts/core/evaluate_thesis_ppo.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_affinity_override_is_independent_and_does_not_mutate_config(monkeypatch):
    monkeypatch.setattr(MODULE.os, 'sched_getaffinity', lambda _: set(range(24)))
    cfg = dict(train=dict(cpu_affinity=True, cpu_ids=list(range(8))), thesis=dict(horizon=100))
    saved = deepcopy(cfg)
    assert MODULE.evaluation_cpu_ids(cfg, 8, list(range(8, 16))) == list(range(8, 16))
    assert MODULE.evaluation_cpu_ids(cfg, 8, None) == list(range(8))
    assert cfg == saved


@pytest.mark.parametrize('ids', [[8] * 8, list(range(7)), [-1] + list(range(7)), list(range(40, 48))])
def test_invalid_cpu_override_is_explicit(monkeypatch, ids):
    monkeypatch.setattr(MODULE.os, 'sched_getaffinity', lambda _: set(range(24)))
    with pytest.raises(ValueError, match='cpu-ids'):
        MODULE.evaluation_cpu_ids({}, 8, ids)


def test_default_unpinned_or_insufficient_affinity_is_unchanged():
    assert MODULE.evaluation_cpu_ids({}, 8, None) is None
    assert MODULE.evaluation_cpu_ids(dict(train=dict(cpu_affinity=True, cpu_ids=[0])), 8, None) is None
