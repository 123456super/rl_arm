"""Mixed training keeps each evaluated structure's dimensions and profile overrides."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from rl_risk_sac.envs.target_scenes import target_settings
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import deep_update, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def mixed():
    c = load_config(ROOT / "configs/mainline/residual.yaml")
    c["device"] = "cpu"
    c["device_selection"]["print_summary"] = False
    return c


@pytest.mark.parametrize("family", ["frame", "front_shelf", "top_box", "multi_shelf"])
def test_mixed_structure_retains_evaluated_dimensions_and_valid_geometry(family):
    torch.set_num_threads(1)
    c = mixed()
    reference = load_config(ROOT / f"configs/mainline/evaluation/{family}.yaml")
    actual = target_settings(c, family)
    for key in (
        "opening_width_range_m",
        "opening_height_range_m",
        "depth_range_m",
        "target_depth_range_m",
    ):
        assert actual[key] == target_settings(reference, family)[key]
    e = ThesisHomotopyEnv(c)
    try:
        spec = dict(
            layout=family,
            static_obstacle_count=1,
            shape_plan=(),
            shape_sampling_mode="structure",
            compartment=int(family == "multi_shelf"),
        )
        e.configure_episode("static", obstacle_sampling_spec=spec)
        _, info = e.reset(seed=81001)
        assert info["obstacle_sampling_spec"] == spec
        assert info["target_scene_family"] == family
        lo, hi = actual["opening_width_range_m"]
        assert lo <= info["opening_width_m"] <= hi
        lo, hi = actual["target_depth_range_m"]
        assert lo <= info["target_depth_m"] <= hi
    finally:
        e.close()


@pytest.mark.parametrize(
    "family", ["clutter", "frame", "front_shelf", "top_box", "multi_shelf"]
)
def test_single_family_evaluation_clears_checkpoint_mixture_parameters(family):
    saved = mixed()
    profile = load_config(ROOT / f"configs/mainline/evaluation/{family}.yaml")
    deep_update(saved, profile)
    validate_config(saved)
    settings = saved["thesis"]["target_scenes"]
    assert settings["families"] == profile["thesis"]["target_scenes"]["families"]
    assert (
        settings["family_parameters"]
        == profile["thesis"]["target_scenes"]["family_parameters"]
    )
    assert target_settings(saved, family) == target_settings(profile, family)


@pytest.mark.parametrize(
    "overrides",
    [
        {"clutter": {}},
        {"top_box": {"max_layout_attempts": 999}},
        {"top_box": {"opening_width_range_m": [-1.0, 1.0]}},
        {"top_box": {"depth_range_m": [0.02, 0.03]}},
    ],
)
def test_invalid_family_parameters_fail_before_workers_start(overrides):
    c = mixed()
    c["thesis"]["target_scenes"]["family_parameters"] = deepcopy(overrides)
    with pytest.raises(ValueError):
        validate_config(c)
