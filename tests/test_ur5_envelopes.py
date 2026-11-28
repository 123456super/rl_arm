from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as p
import pytest
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.robots.ur5_envelopes import (
    ENVELOPE_COUNT, EnvelopeDistanceQuery, EnvelopeState, segment_quaternion,
)
from rl_risk_sac.tasks.reference_reaching import (
    OBSTACLE_FEATURE_DIM, REFERENCE_PPO_OBSERVATION_DIM,
    REFERENCE_BASE_OBSERVATION_DIM, OBSTACLE_CLEARANCE_SCALE_M,
)
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def primitive(shape="cylinder"):
    return EnvelopeState(
        np.array([0., 0., -.1]), np.array([0., 0., .1]),
        .05, "test", "test", shape, (1., 0., 0.),
    )


def test_cylinder_cap_is_flat_not_a_capsule_end():
    query = EnvelopeDistanceQuery()
    try:
        shape = primitive()
        args = (np.array([0., 0., .14]), np.full(3, .01), [0., 0., 0., 1.])
        cylinder = query.closest_points([shape], *args)[0]
        shape.shape = "capsule"
        capsule = query.closest_points([shape], *args)[0]
        assert cylinder[3] == pytest.approx(.03, abs=1e-6)
        assert capsule[3] == pytest.approx(-.02, abs=1e-6)
        np.testing.assert_allclose(cylinder[2], [0., 0., 1.], atol=1e-6)
        assert np.isfinite(capsule[2]).all()
    finally:
        query.close()


def test_cylinder_plane_extent_and_signed_surface_distance():
    shape = primitive()
    assert shape.lowest_z() == pytest.approx(-.1)
    np.testing.assert_allclose(
        shape.point_signed_distances(np.array([[0, 0, .14], [.07, 0, 0], [0, 0, 0]])),
        [.04, .02, -.05], atol=1e-12,
    )
    shape.start = np.array([-.1, 0., 0.])
    shape.end = np.array([.1, 0., 0.])
    assert shape.lowest_z() == pytest.approx(-.05)


def test_query_cache_is_bounded_and_reset_preserves_results():
    query = EnvelopeDistanceQuery(max_cached_shapes=24)
    shape = primitive()
    try:
        for index in range(100):
            half = np.full(3, .010 + index * .0001)
            contact = query.closest_points([shape], np.array([0., 0., .2]), half, [0, 0, 0, 1])[0]
            assert contact[3] == pytest.approx(.1 - half[2], abs=1e-6)
            assert len(query.shapes) <= 24
        assert p.getNumBodies(physicsClientId=query.client_id) == 0
    finally:
        query.close()


def test_rotated_query_matches_independent_bullet_primitives():
    physical = p.connect(p.DIRECT)
    query = EnvelopeDistanceQuery()
    rng = np.random.default_rng(523)
    try:
        cylinder = p.createCollisionShape(p.GEOM_CYLINDER, radius=.05, height=.2, physicsClientId=physical)
        box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[.03, .04, .05], physicsClientId=physical)
        first = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=cylinder, physicsClientId=physical)
        second = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=box, physicsClientId=physical)
        for _ in range(30):
            center = rng.uniform(-.2, .2, 3)
            axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
            shape = primitive(); shape.start = center - .1 * axis; shape.end = center + .1 * axis
            position = rng.uniform(-.2, .2, 3)
            quaternion = p.getQuaternionFromEuler(rng.uniform(-np.pi, np.pi, 3))
            p.resetBasePositionAndOrientation(first, center, segment_quaternion(shape.start, shape.end), physicsClientId=physical)
            p.resetBasePositionAndOrientation(second, position, quaternion, physicsClientId=physical)
            expected = min(p.getClosestPoints(first, second, 100., physicsClientId=physical), key=lambda x:x[8])
            actual = query.closest_points([shape], position, [.03, .04, .05], quaternion)[0]
            assert actual[3] == pytest.approx(expected[8], abs=1e-7)
    finally:
        query.close(); p.disconnect(physical)


def test_static_scene_observation_prediction_and_step_share_eight_envelopes():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    config["device"] = "cpu"; config["device_selection"]["print_summary"] = False
    config["thesis"]["stage"] = "s1"
    config["thesis"]["simple_reaching_mode"] = False
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode("static")
        obs, _ = env.reset(seed=11001)
        assert len(env.robot.envelopes()) == ENVELOPE_COUNT
        assert OBSTACLE_FEATURE_DIM == 11
        assert obs.shape == (REFERENCE_PPO_OBSERVATION_DIM,)
        assert env._obstacle_geometries()[0].distances.shape == (8,)
        assert env._plane_link_clearances().shape == (8,)
        before = env.robot.joint_state_exact()
        context = env.base_clearance_changes(np.full(6, .01))
        for actual, expected in zip(env.robot.joint_state_exact(), before):
            np.testing.assert_array_equal(actual, expected)
        assert context.shape == (8,)
        result = env.step(np.zeros(6), base_clearance_changes=context)
        assert result[0].shape == obs.shape
        assert np.isfinite(result[1])
        assert np.asarray(result[-1]["swept_clearance_body"]).shape == (8,)
    finally:
        env.close()


def test_old_geometry_reuses_only_s0_actor_and_rejects_old_residual():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    config["device"] = "cpu"; config["device_selection"]["print_summary"] = False
    source = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, config)
    old = deepcopy(source.state_dict())
    old.update(policy_contract="old_six_link_capsules", obs_dim=114, obstacle_feature_dim=9)
    config["thesis"]["stage"] = "s1"
    target = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config)
    untouched_encoder = deepcopy(target.actor_obstacle_encoder.state_dict())
    target.initialize_from_stage_checkpoint(old, action_std=.02)
    for name, value in source.actor.state_dict().items():
        torch.testing.assert_close(target.actor.state_dict()[name], value, rtol=0, atol=0)
    for name, value in untouched_encoder.items():
        torch.testing.assert_close(target.actor_obstacle_encoder.state_dict()[name], value, rtol=0, atol=0)
    old["stage"] = "s1"
    with pytest.raises(ValueError, match="old obstacle geometry"):
        target.initialize_from_stage_checkpoint(old, action_std=.02)
    with pytest.raises(ValueError, match="eight-envelope"):
        target.load_state_dict(old)


def test_residual_omits_redundant_fields_without_changing_base_or_critic():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    config["thesis"]["stage"] = "s1"
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config)
    observation = torch.randn(4, REFERENCE_PPO_OBSERVATION_DIM)
    changed = observation.clone()
    changed[:, 6:22] += 10.0
    changed[:, 28:34] += 10.0
    compact = agent._residual_base_observation(observation)
    assert compact.shape == (4, 12)
    torch.testing.assert_close(
        compact, agent._residual_base_observation(changed), rtol=0, atol=0,
    )
    torch.testing.assert_close(compact[:, :6], observation[:, :6])
    torch.testing.assert_close(compact[:, 6:], observation[:, 22:28])
    assert agent.residual_actor[0].in_features == 50
    assert agent.actor[0].in_features == 34
    assert agent.value[0].in_features == 66
    torch.testing.assert_close(agent._base_actor_input(observation)[:, 6:22], observation[:, 6:22])
    torch.testing.assert_close(agent._base_actor_input(observation)[:, 28:34], observation[:, 28:34])
    torch.testing.assert_close(
        agent._encode_observation(observation, agent.value_obstacle_encoder)[:, 6:22],
        observation[:, 6:22],
    )
    torch.testing.assert_close(
        agent._encode_observation(observation, agent.value_obstacle_encoder)[:, 28:34],
        observation[:, 28:34],
    )


@pytest.mark.parametrize("contract", [
    "ppo_envelope8_clearance_direction_delta8_v18",
    "ppo_envelope8_clearance_direction_delta8_noqdot_v19",
    "ppo_envelope8_clearance_direction_delta8_nopose_noqdot_v20",
])
def test_previous_residual_inputs_cannot_silently_resume(contract):
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    config["thesis"]["stage"] = "s1"
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config)
    old = deepcopy(agent.state_dict())
    old["policy_contract"] = contract
    with pytest.raises(ValueError, match="no-scalar input contract"):
        agent.load_state_dict(old)
    with pytest.raises(ValueError, match="Residual-input"):
        agent.initialize_from_stage_checkpoint(old, action_std=.02)


def test_first_envelope_plane_pair_is_not_measured_or_encoded_as_contact():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode("none")
        observation, _ = env.reset(seed=11001)
        envelopes = env.robot.envelopes()
        with (
            patch.object(env.robot, "envelopes", return_value=envelopes),
            patch.object(envelopes[0], "lowest_z", side_effect=AssertionError("excluded pair measured")),
        ):
            plane = env._plane_geometry()
        assert plane.clearance_mask.tolist() == [False] + [True] * 7
        assert plane.distances[0] == pytest.approx(.20)
        assert plane.risk_per_link[0] == 0.0
        assert plane.distance_min == pytest.approx(np.min(plane.distances[1:]))
        assert observation[28] == pytest.approx(1.0)
        np.testing.assert_allclose(
            plane.distances[1:],
            [item.lowest_z() - env.mounting_plane_height for item in envelopes[1:]],
            atol=1e-7,
        )
        assert env.base_clearance_changes(np.full(6, .02))[0] == 0.0
    finally:
        env.close()


def test_ignored_plane_slot_does_not_cap_external_clearance_or_base_prediction():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode("none")
        env.reset(seed=11001)
        plane = env._plane_geometry()
        external = replace(
            plane, clearance_mask=None,
            distances=np.full(8, .4, dtype=np.float32), distance_min=.4,
        )
        predicted_distances = external.distances.copy()
        predicted_distances[0] -= .015
        predicted_external = replace(
            external, distances=predicted_distances,
            distance_min=float(predicted_distances[0]),
        )
        current = env._aggregate_obstacle_geometries([external, plane])
        assert current.distances[0] == pytest.approx(.4)
        # One external OBB plus the plane. Distance-only queries must not let
        # the excluded first plane slot cap the external 0.4 m clearance.
        env.obstacle_id = 999
        env.obstacle_positions = np.zeros((1, 3), dtype=np.float32)
        env._safety_clearance_cache = None
        distance_rows = [item.distances.copy() for item in (external, predicted_external)]
        with (
            patch.object(env, "_policy_obstacle_obb", return_value=(
                np.zeros(3), np.full(3, .1), np.array([0, 0, 0, 1]),
            )),
            patch.object(env.robot.envelope_model.distance_query, "closest_distances", side_effect=distance_rows),
        ):
            changes = env.base_clearance_changes(np.full(6, .02))
        assert changes[0] == pytest.approx(-.015 / OBSTACLE_CLEARANCE_SCALE_M, abs=1e-6)
        assert changes.shape == (8,)
    finally:
        env.close()


def test_plane_mesh_proximity_excludes_only_first_slot_and_keeps_true_contacts():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    env = ThesisHomotopyEnv(config)
    try:
        env.configure_episode("none")
        env.reset(seed=11001)
        contact = [0] * 9
        contact[1] = env.robot_id
        contact[2] = env.mounting_plane_id
        contact[3] = env._link_name_to_id["upper_arm_link"]
        contact[4] = -1
        contact[8] = -.005
        with patch.object(p, "getClosestPoints", return_value=[contact]):
            distances = env._mesh_link_clearances(include_mounting_plane=True)
        assert distances[0] == pytest.approx(.20)
        np.testing.assert_allclose(distances[1:3], -.005)
        # The same link still contributes to slot 1 for external obstacles.
        env._obstacle_body_ids = [env.mounting_plane_id + 1000]
        with patch.object(p, "getClosestPoints", return_value=[contact]):
            assert env._mesh_link_clearances(include_mounting_plane=False)[0] == pytest.approx(-.005)
        with patch.object(p, "getContactPoints", return_value=[contact]):
            assert env._collision_events()["environment_collision"]
        env._obstacle_body_ids = []
    finally:
        env.close()
