"""Completed evaluations survive a later sampling failure."""

import csv
from pathlib import Path

import pytest

from scripts.core import evaluate_thesis_ppo as evaluate
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from config_helpers import load_unit_config
from rl_risk_sac.utils.config import load_config


def test_completed_rows_are_flushed_before_later_failure(tmp_path):
    partial = tmp_path / "evaluation.partial.csv"
    with pytest.raises(RuntimeError, match="later reset"):
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = evaluate.append_episode_progress(
                stream,
                {"episode": 2, "seed": 41002, "collision": False},
            )
            evaluate.append_episode_progress(
                stream,
                {"episode": 1, "seed": 41001, "collision": True},
                writer,
            )
            # A second reader sees the completed rows while the writer is open.
            with partial.open(newline="") as reader:
                assert [row["seed"] for row in csv.DictReader(reader)] == [
                    "41002",
                    "41001",
                ]
            raise RuntimeError("later reset failed")
    with partial.open(newline="") as reader:
        assert len(list(csv.DictReader(reader))) == 2


def test_existing_progress_is_rejected_before_checkpoint_load(tmp_path, monkeypatch):
    output = tmp_path / "evaluation.json"
    partial = output.with_suffix(".partial.csv")
    partial.write_text("existing results\n")
    monkeypatch.setattr(
        "sys.argv", ["evaluate", "--checkpoint", "missing.pt", "--output", str(output)]
    )
    with pytest.raises(FileExistsError):
        evaluate.main()
    assert partial.read_text() == "existing results\n"


def test_failed_target_reset_recovers_without_changing_obstacle_plan():
    from unittest.mock import patch

    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs/mainline/evaluation/clutter.yaml"
    )
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    env = ThesisHomotopyEnv(cfg)
    env.configure_episode("static", terminate_on_success=False)
    try:
        env.scene_sample_max_attempts = 1
        env.obstacle_sampling_proposals = 0
        env.obstacle_sampling_time_s = 0.
        with patch.object(
            env, "_create_obstacle", side_effect=ObstacleSamplingError("injected")
        ):
            with pytest.raises(ObstacleSamplingError) as error:
                env.reset(seed=41001)
        requested = error.value.retry_contract["obstacle_sampling_spec"]
        env.scene_sample_max_attempts = cfg["thesis"]["scene_sample_max_attempts"]
        env.configure_episode(
            "static", terminate_on_success=False, obstacle_sampling_spec=requested
        )
        _, info = env.reset(seed=41001)
        assert info["obstacle_sampling_spec"] == requested
        assert info["target_scene_family"] == "clutter"
        assert tuple(env.obstacle_kinds) == tuple(requested["shape_plan"])
        assert env.obstacle_endpoint_clearance_min == 0.05
    finally:
        env.close()
