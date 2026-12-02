"""Training mixture survives scene retries without leaking held-out shapes."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.simulation.obstacle_primitives import (
    OBSTACLE_KINDS, ORIGINAL_KINDS, shape_probabilities, draw_training_shape_plan,
    apply_evaluation_shape,
)
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml'


@pytest.mark.parametrize('value', [-.1, 1.1, float('nan'), True])
def test_invalid_box_rehearsal_fraction_is_rejected(value):
    cfg = load_config(CONFIG)
    cfg['thesis']['static_obstacle_box_episode_probability'] = value
    with pytest.raises(ValueError, match='box_episode_probability'):
        ThesisHomotopyEnv(cfg)


def test_joint_sampling_distribution_and_holdout_exclusion():
    cfg = load_config(CONFIG)
    rng = np.random.default_rng(11001)
    p = shape_probabilities(cfg['thesis']['static_obstacle_shape_probabilities'])
    shapes, counts, modes = Counter(), Counter(), Counter()
    for _ in range(20000):
        count = int(rng.choice([1, 2, 3, 4, 5], p=[.05, .1, .2, .25, .4]))
        plan, mode = draw_training_shape_plan(count, p, rng, .2)
        assert len(plan) == count
        if mode == 'box_rehearsal':
            assert set(plan) == {'box'}
        shapes.update(plan)
        counts[count] += 1
        modes[mode] += 1
    assert set(shapes) == set(ORIGINAL_KINDS)
    assert modes['box_rehearsal'] / 20000 == pytest.approx(.2, abs=.012)
    for kind, probability in {'box': .4, 'cylinder': .24, 'sphere': .16, 'capsule': .2}.items():
        assert shapes[kind] / sum(shapes.values()) == pytest.approx(probability, abs=.012)
    for count, probability in enumerate([.05, .1, .2, .25, .4], 1):
        assert counts[count] / 20000 == pytest.approx(probability, abs=.012)


@pytest.mark.parametrize('group', ['cylinder', 'ellipsoid', 'polyhedron'])
def test_explicit_evaluation_group_disables_training_box_rehearsal(group):
    cfg = load_config(CONFIG)
    assert cfg['thesis']['static_obstacle_box_episode_probability'] == .2
    apply_evaluation_shape(cfg['thesis'], group)
    assert cfg['thesis']['static_obstacle_box_episode_probability'] == 0.
    assert cfg['thesis']['static_obstacle_shape_probabilities']['box'] == 0.


@pytest.mark.parametrize('probability', [0.2, 1.0])
def test_shape_plan_survives_goal_rejection_and_external_base_retry(probability):
    cfg = load_config(CONFIG)
    cfg['thesis']['static_obstacle_count_probabilities'] = {5: 1.}
    cfg['thesis']['static_obstacle_box_episode_probability'] = probability
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode('static', terminate_on_success=False)
        original = env._create_obstacle
        assignments = []

        def reject_first_goal():
            assignments.append(env._requested_shape_plan)
            if len(assignments) == 1:
                env.obstacle_sampling_proposals = 0
                env.obstacle_sampling_time_s = 0.
                raise ObstacleSamplingError('intentional first-goal rejection')
            original()

        with patch.object(env, '_create_obstacle', side_effect=reject_first_goal):
            _, first = env.reset(seed=51001)
        assert len(assignments) >= 2 and len(set(assignments)) == 1
        spec = first['obstacle_sampling_spec']
        assert first['obstacle_shapes'] == spec['shape_plan'] == assignments[0]
        env.configure_episode('static', terminate_on_success=False, obstacle_sampling_spec=spec)
        _, retried = env.reset(seed=51002)
        assert retried['obstacle_shapes'] == first['obstacle_shapes']
        assert retried['shape_sampling_mode'] == first['shape_sampling_mode']
        assert retried['obstacle_count'] == first['obstacle_count'] == 5
        assert retried['obstacle_layouts'] == first['obstacle_layouts']
        assert set(retried['obstacle_shapes']) <= set(ORIGINAL_KINDS)
        bad = dict(spec, shape_plan=('ellipsoid',) * 5, shape_sampling_mode='mixed_shapes')
        with pytest.raises(ValueError, match='shape plan'):
            env.configure_episode('static', obstacle_sampling_spec=bad)
    finally:
        env.close()
