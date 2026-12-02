from pathlib import Path

import numpy as np

from rl_risk_sac.envs.thesis_static_obstacles import _obb_vertical_half_extent, _sample_physical_layout_plan
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/paper_s1_shape_count_mix_resume10m.yaml"


def test_final_s1_uses_one_to_five_physical_mixed_obstacles():
    thesis = load_config(CONFIG)["thesis"]
    assert thesis["obstacle_half_extents_min_m"] == [0.05, 0.05, 0.05]
    assert thesis["obstacle_half_extents_max_m"] == [0.15, 0.15, 0.15]
    assert thesis["static_obstacle_count_probabilities"] == {
        1: 0.05, 2: 0.10, 3: 0.20, 4: 0.25, 5: 0.40,
    }
    assert thesis["static_obstacle_layout_probabilities"]["physical_mixed"] == 1.0
    assert sum(thesis["static_obstacle_layout_probabilities"].values()) == 1.0


def test_obb_vertical_extent_supports_arbitrary_attitude():
    from rl_risk_sac.simulation import mujoco_backend as p
    half = np.asarray([0.05, 0.10, 0.15], dtype=np.float32)
    identity = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert _obb_vertical_half_extent(half, identity) == np.float32(0.15)
    rotated = np.asarray(p.getQuaternionFromEuler([0.0, np.pi / 2, 0.0]))
    assert np.isclose(_obb_vertical_half_extent(half, rotated), 0.05)


def test_physical_plan_caps_path_objects_and_samples_support_independently():
    rng = np.random.default_rng(11001)
    plans = [_sample_physical_layout_plan(
        5, challenging_probability=0.8, grounded_probability=0.5,
        extra_path_probability=0.25, max_path_obstacles=2, rng=rng,
    ) for _ in range(10000)]
    path_counts = np.asarray([sum(label.endswith("_path") for label in plan) for plan in plans])
    grounded = np.asarray([label.startswith("grounded_") for plan in plans for label in plan])
    assert all(len(plan) == 5 for plan in plans)
    assert int(path_counts.max()) == 2
    assert np.isclose(np.mean(path_counts > 0), 0.8, atol=0.02)
    assert np.isclose(np.mean(grounded), 0.5, atol=0.02)
