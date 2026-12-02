"""Dynamic physical shapes and swept query boxes must remain distinct."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import _synchronized_obb_separated
from rl_risk_sac.simulation.obstacle_primitives import EVALUATION_GROUPS, apply_evaluation_shape
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
def base_config():
    cfg = load_config(ROOT / "configs/experiments/paper_s2_lstm_sweep_single_intrusion.yaml")
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    return cfg


def dynamic_config(count, shape, composition):
    cfg = deepcopy(base_config())
    thesis = cfg["thesis"]
    apply_evaluation_shape(thesis, shape)
    thesis["dynamic_obstacle_count"] = count
    thesis["dynamic_active_count"] = count if composition == "all_dynamic" else 1
    thesis["dynamic_composition_pairing"] = True
    thesis["dynamic_obstacle_spacing"] = "synchronized"
    thesis["dynamic_motion"]["randomize_size"] = True
    validate_config(cfg)
    return cfg


@pytest.mark.parametrize("shape", EVALUATION_GROUPS)
def test_native_dynamic_shapes_reset_step_and_query_as_swept_boxes(shape):
    env = ThesisHomotopyEnv(dynamic_config(1, shape, "all_dynamic"))
    try:
        env.configure_episode("dynamic", terminate_on_success=False)
        observation, info = env.reset(seed=71001)
        assert info["obstacle_count"] == info["dynamic_obstacle_count"] == 1
        assert env._policy_obstacle_kind(0) == "box"
        assert len(env._policy_query_obstacle(0)) == 3
        assert env.observation_space.contains(observation)
        if shape == "capsule":
            assert env.obstacle_half_extents_all[0, 2] > env.obstacle_half_extents_all[0, 0]
        before = env.obstacle_positions.copy()
        observation, *_ = env.step(np.zeros(6, dtype=np.float32))
        assert np.linalg.norm(before - env.obstacle_positions) > 1.e-6
        assert env.observation_space.contains(observation)
    finally:
        env.close()


def test_synchronized_spacing_rejects_future_intersection_not_only_initial_overlap():
    stationary = (np.array([0., 0., 0.]), np.zeros(3), 0., 0., 0.)
    moving = (np.array([.5, 0., 0.]), np.array([1., 0., 0.]), .5, 2 * np.pi, 0.)
    h = np.full(3, .05)
    q = np.array([0., 0., 0., 1.])
    assert not _synchronized_obb_separated(stationary, h, q, moving, h, q,
                                          duration=1., clearance=0.)
    far = (np.array([0., 1., 0.]), np.array([1., 0., 0.]), .5, 2 * np.pi, 0.)
    assert _synchronized_obb_separated(stationary, h, q, far, h, q, duration=1., clearance=.1)


def test_composition_pairs_share_geometry_and_change_only_actual_motion():
    snapshots = []
    for composition in ["all_dynamic", "one_dynamic"]:
        env = ThesisHomotopyEnv(dynamic_config(2, "mixed", composition))
        try:
            env.configure_episode("dynamic", terminate_on_success=False)
            _, info = env.reset(seed=71001)
            before = env.obstacle_positions.copy()
            env.step(np.zeros(6, dtype=np.float32))
            snapshots.append((info, before, env.obstacle_positions.copy()))
        finally:
            env.close()
    all_moving, one = snapshots
    assert one[0]["scene_geometry_digest"] == all_moving[0]["scene_geometry_digest"]
    np.testing.assert_array_equal(one[1], all_moving[1])
    np.testing.assert_array_equal(one[2][0], all_moving[2][0])
    np.testing.assert_array_equal(one[2][1], one[1][1])
    assert np.linalg.norm(all_moving[2][1] - all_moving[1][1]) > 1.e-6


def test_spacing_speed_margin_covers_between_sample_collision():
    stationary = (np.zeros(3), np.zeros(3), 0., 0., 0.)
    moving = (np.array([.5, 0., 0.]), np.array([1., 0., 0.]), .5, 20 * np.pi, 0.)
    h = np.full(3, .05)
    q = np.array([0., 0., 0., 1.])
    # Sample endpoints are identical, but the moving box hits at t=.05.
    assert not _synchronized_obb_separated(stationary, h, q, moving, h, q,
                                          duration=.1, clearance=0., sample_dt=.1)


@pytest.mark.parametrize("count", [0, -1, 1.5, True, 8])
def test_invalid_dynamic_counts_are_rejected(count):
    cfg = base_config()
    cfg["thesis"]["dynamic_obstacle_count"] = count
    with pytest.raises(ValueError, match="dynamic_obstacle_count"):
        validate_config(cfg)
