"""Completed evaluations survive a later sampling failure."""
import csv
from pathlib import Path

import pytest

from scripts.core import evaluate_thesis_ppo as evaluate
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
from rl_risk_sac.utils.config import load_config


def test_completed_rows_are_flushed_before_later_failure(tmp_path):
    partial = tmp_path / "evaluation.partial.csv"
    with pytest.raises(RuntimeError, match="later reset"):
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = evaluate.append_episode_progress(
                stream, {"episode": 2, "seed": 41002, "collision": False},
            )
            evaluate.append_episode_progress(
                stream, {"episode": 1, "seed": 41001, "collision": True}, writer,
            )
            # A second reader sees the completed rows while the writer is open.
            with partial.open(newline="") as reader:
                assert [row["seed"] for row in csv.DictReader(reader)] == ["41002", "41001"]
            raise RuntimeError("later reset failed")
    with partial.open(newline="") as reader:
        assert len(list(csv.DictReader(reader))) == 2


def test_existing_progress_is_rejected_before_checkpoint_load(tmp_path, monkeypatch):
    output = tmp_path / "evaluation.json"
    partial = output.with_suffix(".partial.csv")
    partial.write_text("existing results\n")
    monkeypatch.setattr("sys.argv", ["evaluate", "--checkpoint", "missing.pt",
                                    "--output", str(output)])
    with pytest.raises(FileExistsError):
        evaluate.main()
    assert partial.read_text() == "existing results\n"


def test_reported_seed_recovers_without_changing_obstacle_plan():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/experiments/paper_s1_generalization_blocking_eval.yaml")
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    cfg["thesis"]["blocking_obstacle_mode"] = True
    env = ThesisHomotopyEnv(cfg)
    env.configure_episode("static", terminate_on_success=False)
    try:
        env.scene_sample_max_attempts = 8
        with pytest.raises(ObstacleSamplingError) as error:
            env.reset(seed=41416)
        requested = error.value.retry_contract["obstacle_sampling_spec"]
        env.scene_sample_max_attempts = cfg["thesis"]["scene_sample_max_attempts"]
        _, info = env.reset(seed=41416)
        assert 8 < info["scene_sampling_attempts"] <= env.scene_sample_max_attempts
        assert info["static_obstacle_count"] == requested["static_obstacle_count"] == 5
        assert tuple(env.obstacle_kinds) == tuple(requested["shape_plan"])
        assert tuple(env.obstacle_layouts) == tuple(requested["physical_layout_plan"])
        assert info["static_blocker_count"] == 1
        assert env.obstacle_endpoint_clearance_min == .05
    finally:
        env.close()
