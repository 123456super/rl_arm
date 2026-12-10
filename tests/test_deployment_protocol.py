"""Deployment success is conditional on LQR and independent of precision success."""

from pathlib import Path

import numpy as np
import pytest

from rl_risk_sac.deployment import DeploymentTask
from rl_risk_sac.utils.config import load_config


def info(position=0.02, orientation=0.1, **updates):
    return dict(
        goal_error_norm=position,
        orientation_error_norm=orientation,
        collision=False,
        joint_limit=False,
        **updates,
    )


def test_without_lqr_mid_episode_hold_does_not_end_task():
    task = DeploymentTask(np.zeros(6), info(), 10)
    for _ in range(5):
        _, done, result = task.advance(np.zeros(6), info(0.005, 0.05), 0)
        assert not done and not result["success"]
    for _ in range(5):
        _, done, result = task.advance(np.zeros(6), info(), 0)
    assert done and not result["success"]


def test_without_lqr_requires_last_five_and_full_horizon():
    task = DeploymentTask(np.zeros(6), info(), 10)
    for step in range(10):
        _, done, result = task.advance(
            np.zeros(6), info(0.005, 0.05) if step >= 5 else info(), 1
        )
        assert done == (step == 9)
    assert result["success"] and task.hold == 5


@pytest.mark.parametrize("failure", ["collision", "joint_limit"])
def test_failure_history_blocks_later_success(failure):
    task = DeploymentTask(np.zeros(6), info(), 10)
    failed = info()
    failed[failure] = True
    task.advance(np.zeros(6), failed, 1)
    for _ in range(9):
        _, _, result = task.advance(np.zeros(6), info(0.001, 0.001), 1)
    assert not result["success"]


def test_lqr_handoff_on_one_safe_pose_freezes_neural_task():
    task = DeploymentTask(np.zeros(6), info(), 10, lqr_enabled=True)
    ready = info(
        0.005, 0.05, terminal_lqr_task_success=True, terminal_lqr_refining=True
    )
    _, done, result = task.advance(np.zeros(6), ready, 1)
    assert result["success"] and not done and task.hold == 1
    old_return = task.return_
    for _ in range(20):
        reward, done, result = task.advance(
            np.zeros(6), ready, 0, external_control=True
        )
        assert reward == 0.0 and not done
    assert task.steps == 1 and task.return_ == old_return and task.previous_mode is None
    ready["terminal_lqr_refining"] = False
    assert task.advance(np.zeros(6), ready, 0)[1]


def test_lqr_collision_after_handoff_is_separate_from_neural_arrival():
    task = DeploymentTask(np.zeros(6), info(), 10, lqr_enabled=True)
    task.advance(
        np.zeros(6),
        info(0.005, 0.05, terminal_lqr_task_success=True, terminal_lqr_refining=True),
        1,
    )
    bad = info(terminal_lqr_task_success=True, terminal_lqr_refining=False)
    bad["collision"] = True
    _, done, result = task.advance(np.zeros(6), bad, 0, external_control=True)
    assert done and task.success and result["success"] and task.failed


def test_current_configs_have_no_retired_recipes_and_keep_reproduction_entries():
    for role in ["s0", "lstm", "residual", "gate"]:
        config = load_config(f"configs/mainline/{role}.yaml")
        assert "generalization_scenes" not in config["thesis"]
        assert "path_scene_base_validation" not in config["thesis"]
        assert "scene_prefetch" not in config["train"]
    assert not Path("configs/legacy").exists()
    assert not Path("configs/experiments").exists()
    assert Path("scripts/core/train_thesis_ppo.py").exists()
    assert Path("scripts/core/train_obstacle_lstm.py").exists()


def test_current_weight_metadata_normalization_preserves_values_and_input():
    from copy import deepcopy
    from rl_risk_sac.utils.checkpoint_config import normalize_config

    current = load_config("configs/mainline/residual.yaml")
    old = deepcopy(current)
    reference = old["thesis"].pop("scene_reference_checkpoint")
    old["thesis"]["generalization_scenes"] = dict(
        enabled=False, reference_checkpoint=reference
    )
    old["thesis"]["path_scene_base_validation"] = dict(enabled=False)
    old["train"]["scene_prefetch"] = dict(enabled=False)
    before = deepcopy(old)
    assert normalize_config(old) == current
    assert old == before
    old["thesis"]["generalization_scenes"]["enabled"] = True
    with pytest.raises(ValueError, match="removed"):
        normalize_config(old)
