"""S0 reports substep plane contacts and applies existing nonterminal costs."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import load_config


@pytest.mark.parametrize("bounded_controller", [False, True])
def test_transient_plane_contact_is_reported_penalized_and_does_not_terminate(
    bounded_controller,
):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(
        root / "configs/experiments/"
        "paper_s0_cb31_10deg_horizon120_delta3_horizontal_tool_smooth5m.yaml"
    )
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    cfg["thesis"]["joint_motion_controller"]["enabled"] = bounded_controller
    cfg["thesis"]["reward"].update(
        reference_environment_collision_entry_penalty=37.0,
        reference_environment_collision_penalty=11.0,
    )
    clear = {
        "obstacle_collision": False,
        "self_collision": False,
        "environment_collision": False,
    }
    contact = {**clear, "environment_collision": True}
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode("none", terminate_on_success=False)
        env.reset(seed=41001)
        action = np.zeros(6, dtype=np.float32)
        # Contact exists only on the third physical substep, not at endpoint.
        events = [clear.copy() for _ in range(env.substeps)]
        events[2] = contact
        with patch.object(env, "_collision_events", side_effect=events) as query:
            _, _, _, terminated, truncated, info = env.step(action)
        assert query.call_count == env.substeps
        assert info["executed_substeps"] == env.substeps
        assert info["environment_collision"] is True
        assert info["collision"] is True
        assert info["self_collision"] is False
        assert info["reference_environment_collision_penalty"] == 37.0
        assert env.environment_contact_seen is True
        assert not terminated and not truncated

        # Episode history must not create a new contact on a contact-free step.
        with patch.object(env, "_collision_events", return_value=clear):
            _, _, _, terminated, truncated, info = env.step(action)
        assert info["environment_collision"] is False
        assert info["collision"] is False
        assert info["reference_environment_collision_penalty"] == 0.0
        assert env.environment_contact_seen is True
        assert not terminated and not truncated

        # Existing once-per-episode entry/continuation semantics stay intact.
        with patch.object(env, "_collision_events", return_value=contact):
            _, _, _, terminated, truncated, info = env.step(action)
        assert info["environment_collision"] is True
        assert info["reference_environment_collision_penalty"] == 11.0
        assert info["executed_substeps"] == env.substeps
        assert not terminated and not truncated

        env.reset(seed=41001)
        assert env.environment_contact_seen is False
    finally:
        env.close()
