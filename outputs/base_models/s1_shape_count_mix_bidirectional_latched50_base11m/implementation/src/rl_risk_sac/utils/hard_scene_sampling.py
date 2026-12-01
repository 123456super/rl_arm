"""Optional on-policy rehearsal of exact, already diagnosed static scenes.

Only reset selection changes. No trajectories, actions, rewards or gradients
are replayed; the live policy collects every transition again.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Integral
from typing import Any

import numpy as np


def validate_hard_scene_rehearsal(config: dict[str, Any]) -> None:
    settings = config['train'].get('hard_scene_rehearsal', {})
    if not isinstance(settings, dict):
        raise ValueError('train.hard_scene_rehearsal must be a mapping')
    enabled = settings.get('enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError('hard_scene_rehearsal.enabled must be a boolean')
    if not enabled:
        return
    if config['thesis']['stage'] != 's1':
        raise ValueError('hard_scene_rehearsal supports S1 only')
    mixture = config['thesis']['scene_mixture']['s1']
    if float(mixture.get('static', 0.)) <= 0 or any(
        float(value) > 0 for name, value in mixture.items() if name != 'static'
    ):
        raise ValueError('hard_scene_rehearsal requires static-only S1')
    probability = settings.get('probability')
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not np.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError('hard_scene_rehearsal.probability must be in (0, 1]')
    seeds = settings.get('seeds')
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**31
        for seed in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError('hard_scene_rehearsal.seeds must be unique nonnegative integer seeds')
    weights = settings.get('seed_weights')
    if weights is not None:
        if (not isinstance(weights, list) or len(weights) != len(seeds)
                or any(isinstance(w, bool) or not isinstance(w, (int, float))
                       or not np.isfinite(w) or w <= 0 for w in weights)
                or not np.isfinite(np.sum(weights))):
            raise ValueError('hard_scene_rehearsal.seed_weights must be positive finite weights matching seeds')
    layouts = settings.get('allowed_layouts', ['suspended_path'])
    if (not isinstance(layouts, list) or not layouts
            or any(not isinstance(layout, str) or layout not in {
                'grounded_path', 'grounded_random', 'suspended_path', 'suspended_random'
            } for layout in layouts)):
        raise ValueError('hard_scene_rehearsal.allowed_layouts must contain known static physical layouts')


class HardSceneRehearsal:
    """Wrap the ordinary scene validator without changing its default path."""

    def __init__(self, pool, ordinary_sampler, config: dict[str, Any]) -> None:
        validate_hard_scene_rehearsal(config)
        settings = config['train'].get('hard_scene_rehearsal', {})
        self.enabled = settings.get('enabled', False)
        self.probability = float(settings.get('probability', .5))
        self.seeds = tuple(int(seed) for seed in settings.get('seeds', ()))
        weights = settings.get('seed_weights')
        self.seed_probabilities = None if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
        self.allowed_layouts = tuple(settings.get('allowed_layouts', ['suspended_path']))
        self.pool = pool
        self.ordinary_sampler = ordinary_sampler
        self.hard_resets = 0
        self.random_resets = 0
        self.per_seed = {seed: 0 for seed in self.seeds}

    def reset_many(self, requests: dict[int, dict]) -> dict:
        if not self.enabled:
            # Crucial for old experiments: no extra RNG draws or reset calls.
            return self.ordinary_sampler.reset_many(requests)
        if any(request.get('scene') != 'static' for request in requests.values()):
            raise ValueError('hard scene rehearsal received a non-static reset')
        hard, ordinary, seeds = {}, {}, {}
        for index, contract in requests.items():
            if float(np.random.random()) < self.probability:
                hard[index] = deepcopy(contract)
                # Preserve the historical RNG path for unweighted experiments.
                seeds[index] = int(np.random.choice(self.seeds) if self.seed_probabilities is None
                                   else np.random.choice(self.seeds, p=self.seed_probabilities))
            else:
                ordinary[index] = deepcopy(contract)
        result = {}
        if ordinary:
            resets = self.ordinary_sampler.reset_many(ordinary)
            for index, (obs, info) in resets.items():
                result[index] = (obs, {**info, 'sampling_source': 'random', 'scene_seed': None})
            self.random_resets += len(resets)
        if hard:
            # Exact diagnosed seeds only. A sampling failure remains explicit;
            # do not change the seed, force another layout or relax margins.
            # Fixed scene generation must not reseed the later ordinary-scene
            # stream; otherwise the nominal random half also repeats scenes.
            ordinary_rng = self.pool.rng_states(list(hard))
            resets = self.pool.reset_many(hard, seeds=seeds)
            self.pool.set_rng_states(ordinary_rng)
            for index, (obs, info) in resets.items():
                if info.get('obstacle_layout') not in self.allowed_layouts or int(info.get('obstacle_count', 0)) != 1:
                    raise RuntimeError(f'hard scene seed {seeds[index]} no longer reproduces a single allowed static scene')
                result[index] = (obs, {**info, 'sampling_source': 'hard_rehearsal', 'scene_seed': seeds[index]})
                self.per_seed[seeds[index]] += 1
            self.hard_resets += len(resets)
        # Keep caller order deterministic, independently of selected branch.
        return {index: result[index] for index in requests}

    def metrics(self) -> dict:
        result = self.ordinary_sampler.metrics()
        if self.enabled:
            result.update(hard_rehearsal_resets=self.hard_resets,
                          ordinary_scene_resets=self.random_resets,
                          hard_rehearsal_reset_fraction=self.hard_resets/max(1,self.hard_resets+self.random_resets),
                          hard_rehearsal_seed_counts={str(k):v for k,v in self.per_seed.items()})
        return result
