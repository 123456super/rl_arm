"""Distance hot-path optimization must not change geometry or Experiment A."""
from copy import deepcopy
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.robots.ur5_envelopes import EnvelopeDistanceQuery, EnvelopeState, segment_quaternion
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def legacy_quaternion(start, end):
    axis = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        return (0., 0., 0., 1.)
    axis /= length
    dot = float(np.clip(axis[2], -1., 1.))
    if dot <= -1. + 1e-12:
        return (1., 0., 0., 0.)
    quat = np.r_[np.cross([0., 0., 1.], axis), 1. + dot]
    quat /= np.linalg.norm(quat)
    return tuple(float(value) for value in quat)


def legacy_geometry(_query, envelope):
    key = (envelope.shape, envelope.radius)
    if envelope.shape != 'sphere':
        key += (round(envelope.length, 10),)
    return key, envelope.center.tolist(), legacy_quaternion(envelope.start, envelope.end)


def legacy_clearances(self, *, joint_positions=None):
    if joint_positions is not None:
        saved = p.saveState(physicsClientId=self.client_id)
        try:
            _, velocities = self.robot.joint_state_exact()
            for link, position, velocity in zip(self.robot.joint_ids, joint_positions, velocities, strict=True):
                p.resetJointState(self.robot_id, link, position, targetVelocity=velocity,
                                 physicsClientId=self.client_id)
            return legacy_clearances(self)
        finally:
            p.restoreState(saved, physicsClientId=self.client_id)
            p.removeState(saved, physicsClientId=self.client_id)
    envelopes, rows = self.robot.envelopes(), []
    if self.obstacle_id is not None:
        for index in range(len(self.obstacle_positions)):
            position, half, quaternion = self._policy_obstacle_obb(index)
            contacts = self.robot.envelope_model.distance_query.closest_points(envelopes, position, half, quaternion)
            rows.append(np.asarray([item[3] for item in contacts], dtype=np.float32))
    if self.mounting_plane_id is not None:
        rows.append(np.where(self._plane_clearance_enabled, self._plane_link_clearances(envelopes), np.inf))
    if not rows:
        return np.full(8, .2, dtype=np.float32)
    values = np.min(np.stack(rows), axis=0)
    return np.where(np.isfinite(values), values, .2).astype(np.float32)


def test_fast_quaternion_exactly_matches_old_formula_including_degenerate_axes():
    rng = np.random.default_rng(1204)
    axes = [np.zeros(3), np.array([0., 0., 1.]), np.array([0., 0., -1.]),
            np.array([1e-7, 0., -1.]), *rng.normal(size=(1000, 3))]
    for axis in axes:
        start = rng.uniform(-1., 1., 3)
        np.testing.assert_array_equal(segment_quaternion(start, start + axis), legacy_quaternion(start, start + axis))


@pytest.mark.parametrize('shape', ['sphere', 'cylinder', 'capsule'])
def test_distance_path_matches_old_signed_distances_with_rotation_and_overlap(shape):
    rng = np.random.default_rng(5401)
    fast, old = EnvelopeDistanceQuery(), EnvelopeDistanceQuery()
    old._envelope_geometry = MethodType(legacy_geometry, old)
    try:
        gaps = []
        for _ in range(60):
            start = rng.uniform(-.2, .2, 3)
            end = start + rng.normal(size=3) * .2
            envelope = EnvelopeState(start, end, .07, 'sample', 'link', shape, (1., 0., 0.))
            arguments = (rng.uniform(-.2, .2, 3), rng.uniform(.05, .15, 3),
                         p.getQuaternionFromEuler(rng.uniform(-3., 3., 3)))
            expected = np.asarray([row[3] for row in old.closest_points([envelope], *arguments)], dtype=np.float32)
            actual = fast.closest_distances([envelope], *arguments)
            np.testing.assert_array_equal(actual, expected)
            gaps.extend(actual)
        assert min(gaps) < 0. < max(gaps)
        assert p.getNumBodies(physicsClientId=fast.client_id) == 0
    finally:
        fast.close()
        old.close()


def test_prepared_geometry_survives_query_client_cache_reset_without_recomputing():
    query = EnvelopeDistanceQuery(max_cached_shapes=12)
    envelope = EnvelopeState(np.array([.02, .03, -.1]), np.array([.05, .02, .2]),
                             .07, 'sample', 'link', 'cylinder', (1., 0., 0.))
    try:
        prepared = query.prepare_distance_geometry([envelope])
        with patch.object(query, 'prepare_distance_geometry', side_effect=AssertionError('must reuse local poses')):
            for index in range(30):
                arguments = (np.array([.1, .1, .1]), np.full(3, .01 + index * .002), [0., 0., 0., 1.])
                actual = query.closest_distances([envelope], *arguments, prepared_geometry=prepared)
                expected = np.asarray([row[3] for row in query.closest_points([envelope], *arguments)], dtype=np.float32)
                np.testing.assert_array_equal(actual, expected)
                assert len(query.shapes) <= 12
        with pytest.raises(ValueError, match='count'):
            query.closest_distances([envelope], *arguments, prepared_geometry=())
        envelope.end[0] += .1
        np.testing.assert_array_equal(query.closest_distances([envelope], *arguments),
            np.asarray([row[3] for row in query.closest_points([envelope], *arguments)], dtype=np.float32))
    finally:
        query.close()


@pytest.mark.parametrize('count', [0, 1, 2, 5, 17])
@pytest.mark.parametrize('cache_size', [12, 256])
def test_multi_obb_distances_exactly_match_rowwise_with_cache_and_capacity_growth(count, cache_size):
    rng = np.random.default_rng(622)
    query, reference = EnvelopeDistanceQuery(cache_size), EnvelopeDistanceQuery()
    envelopes = [EnvelopeState(
        rng.uniform(-.1, .1, 3), rng.uniform(-.2, .2, 3),
        .06, str(i), 'link', ['sphere', 'cylinder', 'capsule'][i % 3], (1., 0., 0.))
        for i in range(8)]
    try:
        for frame in range(4):
            # Overlap and separated poses; changing OBB sizes forces cache resets.
            obbs = [(rng.uniform(-.1, .1, 3) + (i % 2) * .4,
                     rng.uniform(.04, .12, 3),
                     p.getQuaternionFromEuler(rng.uniform(-3., 3., 3)))
                    for i in range(count)]
            actual = query.closest_distances_many(envelopes, obbs)
            expected = (np.stack([reference.closest_distances(envelopes, *obb) for obb in obbs])
                        if obbs else np.empty((0, 8), dtype=np.float32))
            np.testing.assert_array_equal(actual, expected)
            assert len(query.shapes) <= cache_size
            if count >= 2:
                assert actual.min() < 0. < actual.max()
            if query.client_id is not None:
                assert p.getNumBodies(physicsClientId=query.client_id) == 0
            envelopes[0].end[0] += .01
        with pytest.raises(ValueError, match='count'):
            query.closest_distances_many(envelopes, [], prepared_geometry=())
    finally:
        query.close()
        reference.close()


@pytest.mark.parametrize('scene,count', [('static', 1), ('static', 2), ('none', 1), ('dynamic', 1), ('hybrid', 1)])
def test_full_process_reward_prediction_controller_and_physics_match_legacy(scene, count):
    cfg = load_config(ROOT/'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml')
    cfg['device'] = 'cpu'
    cfg['device_selection']['print_summary'] = False
    cfg['thesis']['static_obstacle_count_probabilities'] = {count: 1.}
    cfg['thesis']['static_obstacle_box_episode_probability'] = 0.0
    cfg['thesis']['static_obstacle_shape_probabilities'] = {
        'box': 1.0, 'cylinder': 0.0, 'sphere': 0.0, 'capsule': 0.0,
        'ellipsoid': 0.0, 'polyhedron_octahedron': 0.0,
        'polyhedron_prism': 0.0, 'polyhedron_beveled': 0.0,
    }
    # The dynamic test exercises moving current OBBs, not an external LSTM artifact.
    cfg['thesis']['dynamic_prediction']['enabled'] = False
    envs = []
    try:
        envs = [ThesisHomotopyEnv(deepcopy(cfg)) for _ in range(2)]
        old, fast = envs
        old.robot.envelope_model.distance_query._envelope_geometry = MethodType(
            legacy_geometry, old.robot.envelope_model.distance_query)
        old._distance_only_safety_clearances = MethodType(legacy_clearances, old)
        for env in envs:
            env.configure_episode(scene, terminate_on_success=False)
        observations = [env.reset(seed=41001)[0] for env in envs]
        np.testing.assert_array_equal(*observations)
        rng = np.random.default_rng(833)
        for _ in range(5):
            base = rng.uniform(-.052, .052, 6)
            predictions = [env.base_clearance_changes(base) for env in envs]
            np.testing.assert_array_equal(*predictions)
            action = base + rng.uniform(-.104, .104, 6)
            a, b = [env.step(action, base_clearance_changes=prediction)
                    for env, prediction in zip(envs, predictions, strict=True)]
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:5] == b[1:5]
            for key in ('process_envelope_minimum_m', 'process_envelope_queries',
                        'process_envelope_below_margin_duration_s', 'endpoint_envelope_minimum_m',
                        'reference_near_penalty', 'reference_collision_penalty',
                        'executed_substeps', 'controller_updates'):
                assert a[-1][key] == b[-1][key], key
            for x, y in zip(old.robot.joint_state_exact(), fast.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(x, y)
            for x, y in zip(old.motion_controller._state_snapshot(), fast.motion_controller._state_snapshot(), strict=True):
                np.testing.assert_array_equal(x, y)
            assert old.rng.bit_generator.state == fast.rng.bit_generator.state
    finally:
        for env in envs:
            env.close()
