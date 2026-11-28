"""The Base continuation preserves execution and explicitly retunes learning rates."""

from copy import deepcopy
from pathlib import Path

from rl_risk_sac.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/experiments/paper_s0_cb31_10deg_horizon120_delta3_horizontal_tool_smooth5m.yaml"
ADAPTATION = ROOT / "configs/experiments/paper_s0_cb31_10deg_kp3_h100_from_old_base3m.yaml"


def test_old_base_adaptation_has_only_the_declared_config_overrides():
    source = load_config(SOURCE)
    expected = deepcopy(source)
    expected["thesis"]["horizon"] = 100
    expected["thesis"]["joint_motion_controller"]["position_gain_s_inv"] = 3.0
    expected["thesis"]["reward"]["reference_goal_reward_scale"] = 1.0
    expected["train"]["total_steps"] = 3000000
    expected["ppo"].update(actor_lr=1.e-5, actor_lr_final=3.e-6,
                           actor_lr_min=3.e-6, critic_lr=3.e-5, critic_lr_final=1.e-5)
    assert load_config(ADAPTATION) == expected
    # Loading the derived experiment must not change the existing run.
    assert load_config(SOURCE) == source


def test_old_base_adaptation_preserves_motion_and_ppo_settings():
    import numpy as np

    config = load_config(ADAPTATION)
    thesis = config["thesis"]
    motion = thesis["joint_motion_controller"]
    assert thesis["stage"] == "s0"
    assert thesis["simple_reaching_mode"] is True
    assert thesis["blocking_obstacle_mode"] is False
    assert thesis["control_dt"] == 0.4
    assert thesis["horizon"] * thesis["control_dt"] == 40.0
    np.testing.assert_allclose(np.rad2deg(thesis["joint_delta_limit_rad"]), 3.0)
    np.testing.assert_allclose(np.rad2deg(motion["joint_velocity_limits_rad_s"]), [10.0] * 6)
    np.testing.assert_allclose(np.rad2deg(motion["joint_acceleration_limits_rad_s2"]), [20.0] * 6)
    assert motion["real_control_frequency_hz"] == 125.0
    assert motion["trajectory_smoothing"] == {
        "enabled": True,
        "butterworth_cutoff_hz": 0.5,
        "quintic_blend_duration_s": 0.4,
    }
    assert thesis["reward"]["reference_self_collision_penalty"] == 10.0
    assert thesis["reward"]["reference_environment_collision_penalty"] == 10.0
    assert config["ppo"]["gamma"] == 0.99
    assert config["ppo"]["gae_lambda"] == 0.95
    assert config["train"]["num_envs"] == 16
    assert config["train"]["rollout_length"] == 256
