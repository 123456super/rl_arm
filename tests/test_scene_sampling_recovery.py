"""Sampling recovery must preserve categories, bounds and fatal errors."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.core.train_thesis_ppo import BasePathSceneValidator
from rl_risk_sac.envs.parallel_thesis_env import (
    ParallelThesisEnvPool, RemoteEnvironmentError, SceneSamplingResetError,
)
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.utils.config import load_config, validate_config

CONFIG = Path(__file__).resolve().parents[1] / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml'
SPEC = {'layout': 'grounded_path', 'static_obstacle_count': 1, 'physical_layout_plan': ()}


def config():
    cfg = load_config(CONFIG)
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    return cfg


def test_exhausted_candidates_redraw_shape_without_resampling_goal_or_relaxing_clearance():
    cfg = config()
    cfg['thesis'].update(scene_sample_max_attempts=1, obstacle_shape_sample_max_attempts=3,
                         static_obstacle_layout_probabilities={'suspended_path': 1.})
    env = ThesisHomotopyEnv(cfg)
    seen = set()
    def blocked(_envelopes, _position, half, quaternion, **_query):
        seen.add((tuple(half), tuple(quaternion)))
        return .04  # Below 50 mm: no attempt may accept this candidate.
    try:
        env.configure_episode('static')
        with patch.object(env, '_minimum_obstacle_clearance_for', side_effect=blocked), \
             patch.object(env, '_sample_fixed_orientation_goal_pose', wraps=env._sample_fixed_orientation_goal_pose) as goal:
            with pytest.raises(ObstacleSamplingError) as caught:
                env.reset(seed=41869)
        assert goal.call_count == 1
        assert len(seen) == 3
        assert caught.value.retry_contract['obstacle_sampling_spec']['layout'] == 'suspended_path'
        assert env.obstacle_endpoint_clearance_min == .05
    finally:
        env.close()


def test_forced_mixed_retry_preserves_count_and_per_object_plan():
    cfg = config()
    cfg['thesis']['static_obstacle_layout_probabilities'] = {'physical_mixed': 1.}
    cfg['thesis'].update(scene_sample_max_attempts=1, obstacle_shape_sample_max_attempts=1)
    env = ThesisHomotopyEnv(cfg)
    spec = {'layout': 'physical_mixed', 'static_obstacle_count': 2,
            'physical_layout_plan': ('grounded_path', 'suspended_random')}
    try:
        env.configure_episode('static', obstacle_sampling_spec=spec)
        with patch.object(env, '_create_obstacle', side_effect=ObstacleSamplingError('injected')):
            # Set counters normally owned by _create_obstacle.
            env.obstacle_sampling_proposals = 0
            env.obstacle_sampling_time_s = 0.
            with pytest.raises(ObstacleSamplingError) as caught:
                env.reset(seed=41001)
        assert caught.value.retry_contract == {'obstacle_sampling_spec': spec}
    finally:
        env.close()


def test_real_worker_survives_try_and_strict_sampling_failures():
    cfg = config()
    cfg['thesis'].update(obstacle_endpoint_clearance_min_m=2., scene_sample_max_attempts=1,
                         obstacle_shape_sample_max_attempts=1,
                         static_obstacle_layout_probabilities={'grounded_random': 1.})
    pool = ParallelThesisEnvPool(cfg, [11001])
    try:
        result = pool.try_reset_many({0: {'scene': 'static'}}, seeds={0: 41001})[0]
        ok, obs, info, error = result
        assert not ok and obs is None
        assert info['reset_seed'] == 41001
        assert info['sampling_retry_contract']['obstacle_sampling_spec']['layout'] == 'grounded_random'
        assert 'layout=grounded_random' in error
        assert pool.processes[0].is_alive()
        with pytest.raises(SceneSamplingResetError, match='seed=41001'):
            pool.reset_many({0: {'scene': 'static'}}, seeds={0: 41001})
        assert pool.processes[0].is_alive()
        assert np.isfinite(pool.reset_many({0: {'scene': 'none'}}, seeds={0: 41001})[0][0]).all()
    finally:
        pool.close()


def test_real_worker_programming_error_is_not_a_retryable_sample():
    pool = ParallelThesisEnvPool(config(), [11001])
    try:
        with pytest.raises(RemoteEnvironmentError, match='ValueError: scene must be'):
            pool.try_reset_many({0: {'scene': 'not-a-scene'}}, seeds={0: 41001})
    finally:
        pool.close()


class Agent:
    def predict_base_actions(self, obs):
        return np.zeros((len(obs), 6), dtype=np.float32)


class Pool:
    def __init__(self, fail_first=False, always_fail=False):
        self.calls = []
        self.replays = []
        self.fail_first = fail_first
        self.always_fail = always_fail

    def try_reset_many(self, requests, *, seeds=None):
        self.calls.append((deepcopy(requests), deepcopy(seeds)))
        if self.always_fail or (self.fail_first and len(self.calls) == 1):
            return {i: (False, None, {'sampling_retry_contract': {'obstacle_sampling_spec': SPEC}}, 'injected sampling failure') for i in requests}
        return {i: (True, np.zeros(3), {'path_relevant_obstacle_count': 1,
                                      'obstacle_sampling_spec': SPEC}, '') for i in requests}

    def step_many(self, actions):
        return {i: (np.zeros(3), 0., 0., False, False,
                    {'obstacle_collision': True}) for i in actions}

    def set_mesh_clearance_diagnostics(self, indices, enabled):
        pass

    def reset_many(self, requests, *, seeds=None):
        self.replays.append((deepcopy(requests), deepcopy(seeds)))
        return {i: (np.zeros(3), {}) for i in requests}


@pytest.mark.parametrize('fail_first', [False, True])
def test_validator_retries_same_category_and_replays_exact_original_contract(fail_first):
    cfg = config()
    pool = Pool(fail_first=fail_first)
    validator = BasePathSceneValidator(pool, Agent(), cfg)
    original = {0: {'scene': 'static', 'terminate_on_success': False}}
    validator.reset_many(original)
    assert original == {0: {'scene': 'static', 'terminate_on_success': False}}
    if fail_first:
        assert pool.calls[1][0][0]['obstacle_sampling_spec'] == SPEC
        assert pool.calls[1][1] != pool.calls[0][1]
    # Never insert a new forced spec into exact-seed replay of an unforced reset.
    assert pool.replays[0] == pool.calls[-1]
    assert validator.sampling_retries == int(fail_first)


def test_sampling_recovery_also_works_without_base_validation():
    cfg = config()
    cfg['thesis']['path_scene_base_validation']['enabled'] = False
    pool = Pool(fail_first=True)
    result = BasePathSceneValidator(pool, Agent(), cfg).reset_many({0: {'scene': 'static'}})
    assert 0 in result
    assert pool.calls[1][0][0]['obstacle_sampling_spec'] == SPEC
    assert not pool.replays


def test_persistent_infeasibility_stops_explicitly_without_relaxing_or_looping_forever():
    cfg = config()
    cfg['train']['scene_reset_max_attempts'] = 2
    pool = Pool(always_fail=True)
    with pytest.raises(RuntimeError, match='worker 0 after 2 reset attempts'):
        BasePathSceneValidator(pool, Agent(), cfg).reset_many({0: {'scene': 'static'}})
    assert len(pool.calls) == 2
    assert pool.calls[-1][0][0]['obstacle_sampling_spec'] == SPEC


@pytest.mark.parametrize('section,key', [('train', 'scene_reset_max_attempts'),
                                       ('thesis', 'obstacle_shape_sample_max_attempts')])
def test_retry_limits_cannot_be_disabled(section, key):
    cfg = config()
    cfg[section][key] = 0
    with pytest.raises(ValueError, match=key):
        validate_config(cfg)
