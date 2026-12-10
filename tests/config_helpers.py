"""Small isolated fixtures derived from the current production configurations."""

from pathlib import Path
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def load_unit_config():
    """Exercise geometry/control without expensive certified target resets."""
    c = load_config(ROOT / "configs/mainline/residual.yaml")
    t = c["thesis"]
    t["target_scenes"]["enabled"] = False
    t["target_dynamic"]["enabled"] = False
    t["dynamic_motion"]["mode"] = "smooth_linear_oscillation"
    t["dynamic_prediction"].update(enabled=False, checkpoint=None, window_start_s=0.0)
    t.update(
        obstacle_speed=0.1,
        scene_sample_max_attempts=64,
        obstacle_surface_clearance_min_m=0.1,
        static_obstacle_box_episode_probability=0.2,
    )
    t["static_obstacle_count_probabilities"] = {
        1: 0.05,
        2: 0.1,
        3: 0.2,
        4: 0.25,
        5: 0.4,
    }
    t["scene_mixture"]["s1"] = {"static": 1.0}
    c["train"]["target_scene_prefetch"]["enabled"] = False
    c["train"]["environment_diagnostics"] = "full"
    return c
