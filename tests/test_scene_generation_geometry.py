"""Scene rejection must keep float64 distances and the exact sampling stream."""
from pathlib import Path
from types import MethodType

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.robots.ur5_envelopes import EnvelopeDistanceQuery, EnvelopeState
from rl_risk_sac.simulation import mujoco_backend as sim
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('cache_size', [12, 256])
def test_minimum_is_exact_through_mutation_eviction_and_shape_cache_reset(cache_size):
    rng = np.random.default_rng(29301)
    query, reference = EnvelopeDistanceQuery(cache_size), EnvelopeDistanceQuery()
    envelopes = [EnvelopeState(rng.normal(size=3)*.1, rng.normal(size=3)*.1,
        .04, str(i), 'link', ['sphere', 'capsule', 'cylinder'][i % 3], (1., 0., 0.))
        for i in range(8)]
    try:
        for _ in range(45):
            envelopes[0].end[0] += .01
            for _ in range(2):
                arguments = (rng.normal(size=3)*.2, rng.uniform(.02, .2, 3),
                             sim.getQuaternionFromEuler(rng.uniform(-3., 3., 3)))
                expected = min(row[3] for row in reference.closest_points(envelopes, *arguments))
                actual = query.minimum_distance(envelopes, *arguments)
                assert actual == expected
            world = sim._world(query.client_id)
            assert world.minimum_query_used <= 256
            assert len(query._minimum_geometry_cache) <= 32
            assert len(query.shapes) <= cache_size
        with pytest.raises(ValueError, match='at least one'):
            query.minimum_distance([], *arguments)
    finally:
        query.close()
        reference.close()


def test_slow_scene_and_future_physics_match_full_closest_point_queries():
    cfg = load_config(ROOT/'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    cfg['thesis']['static_obstacle_shape_probabilities'] = {
        'box': 1.0, 'cylinder': 0.0, 'sphere': 0.0, 'capsule': 0.0,
        'ellipsoid': 0.0, 'polyhedron_octahedron': 0.0,
        'polyhedron_prism': 0.0, 'polyhedron_beveled': 0.0,
    }
    instances = []
    try:
        instances = [ThesisHomotopyEnv(cfg), ThesisHomotopyEnv(cfg)]
        def original(self, envelopes, position, half_extents=None, quaternion=None, **_query):
            return min(row[3] for row in self.robot.envelope_model.distance_query.closest_points(
                envelopes, position, self.obstacle_half_extents if half_extents is None else half_extents,
                self.obstacle_quaternion if quaternion is None else quaternion))
        instances[0]._minimum_obstacle_clearance_for = MethodType(original, instances[0])
        for env in instances:
            env.configure_episode('static', terminate_on_success=False)
        resets = [env.reset(seed=1301522334) for env in instances]
        np.testing.assert_array_equal(resets[0][0], resets[1][0])
        for name in ('obstacle_positions', 'obstacle_quaternions', 'obstacle_half_extents_all',
                     'goal_joint_positions'):
            np.testing.assert_array_equal(*[getattr(env, name) for env in instances])
        assert instances[0].rng.bit_generator.state == instances[1].rng.bit_generator.state
        assert instances[0].obstacle_sampling_proposals == instances[1].obstacle_sampling_proposals
        for _ in range(3):
            a, b = [env.step(np.full(6, .02, dtype=np.float32)) for env in instances]
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:5] == b[1:5]
            for key in ('collision', 'process_envelope_minimum_m', 'swept_d_min'):
                assert a[-1][key] == b[-1][key]
    finally:
        for env in instances:
            env.close()
