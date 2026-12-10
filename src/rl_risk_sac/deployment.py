"""Shared deterministic deployment and task accounting for evaluation and replay.

Training keeps GateEpisode's original full-horizon objective. LQR handoff is
an explicitly selected deployment protocol, with a separate refinement metric.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rl_risk_sac.risk.rl_gate import (
    GateEpisode,
    GateRewardSettings,
    compose_gate_actions,
    gate_features,
    stack_gate_features,
)


def task_success_criterion(lqr_enabled):
    return "first_safe_pose_then_lqr" if lqr_enabled else "final_pose_hold_at_horizon"


class DeploymentTask(GateEpisode):
    """No LQR: final five poses. LQR: first safe pose, then freeze neural task.

    Refinement failure never retroactively erases neural arrival; complete
    system safety and precision must be reported separately.
    """

    def __init__(self, observation, info, horizon, settings=None, *, lqr_enabled=False):
        super().__init__(observation, info, horizon, settings or GateRewardSettings())
        self.lqr_enabled = bool(lqr_enabled)
        self.success = False
        self.failed = bool(
            info.get("collision", False) or info.get("joint_limit", False)
        )
        self.criterion = task_success_criterion(self.lqr_enabled)
        self.last_task = dict(
            success=False, failure=self.failed, final_pose=False, final_hold=0
        )

    def advance(self, observation, info, mode, *, external_control=False):
        self.failed |= bool(info["collision"] or info["joint_limit"])
        if self.lqr_enabled and self.success:
            if external_control:
                self.previous_mode = None
            return (
                0.0,
                not info.get("terminal_lqr_refining", False),
                self.last_task.copy(),
            )
        task_info = dict(info, collision=True) if self.failed else info
        reward, done, task = super().advance(
            observation, task_info, mode, external_control=external_control
        )
        if self.lqr_enabled:
            self.success = bool(info["terminal_lqr_task_success"] and not self.failed)
            task["success"] = self.success
            done = bool(
                (done or self.success) and not info.get("terminal_lqr_refining", False)
            )
        else:
            self.success = bool(task["success"])
        self.last_task = task.copy()
        return reward, done, task


def deterministic_policy_candidates(
    agent, observations, environment, *, worker_indices=None
):
    """Return the unchanged Base and full Base+Residual endpoints."""
    raw = np.asarray(observations, dtype=np.float32)
    prepared = agent.prepare_observations(
        raw, environment, worker_indices=worker_indices
    )
    if hasattr(agent, "deterministic_candidates"):
        full, _ = agent.deterministic_candidates(prepared)
    else:
        full = agent.act(prepared, deterministic=True)[0]
    base = agent.predict_base_actions(raw)
    return base, full


def select_gate_actions(
    gate, environment, observations, base, full, trackers, *, worker_indices=None
):
    """Identical binary gate inputs and endpoint selection for pools and GUIs."""
    if worker_indices is None:
        if len(observations) != 1 or len(trackers) != 1:
            raise ValueError(
                "single-environment selection needs one observation and task"
            )
        tracker = trackers[0]
        inputs = [
            gate_features(
                environment,
                observations[0],
                base[0],
                full[0],
                tracker.previous_mode,
                tracker.hold,
                tracker.settings.final_hold_steps,
            )
        ]
    else:
        workers = tuple(worker_indices)
        by_worker = environment.static_rl_gate_features_many(
            {
                worker: dict(
                    base_action=base[index],
                    full_action=full[index],
                    previous_mode=tracker.previous_mode,
                    pose_hold=tracker.hold,
                    hold_steps=tracker.settings.final_hold_steps,
                )
                for index, (worker, tracker) in enumerate(
                    zip(workers, trackers, strict=True)
                )
            }
        )
        inputs = [by_worker[w] for w in workers]
    modes, probabilities = gate.select(stack_gate_features(inputs))
    return compose_gate_actions(base, full, modes), modes, probabilities


def load_evaluation_config(
    payload: dict,
    stage: str,
    seed: int,
    device: str | None,
    override_config_path: Path | None = None,
) -> dict:
    """Rebuild the evaluator config and restore checkpoint-time overrides."""
    from copy import deepcopy
    from pathlib import Path
    from rl_risk_sac.utils.config import deep_update, load_config

    ROOT = Path(__file__).resolve().parents[2]
    saved_config = deepcopy(payload["config"])
    config = load_config(ROOT / "configs/mainline/s0.yaml")
    deep_update(config, saved_config)
    if override_config_path is not None:
        path = (
            override_config_path
            if override_config_path.is_absolute()
            else ROOT / override_config_path
        )
        deep_update(config, load_config(path))
    saved_motion = saved_config.get("thesis", {}).get("joint_motion_controller")
    if isinstance(saved_motion, dict) and "enabled" not in saved_motion:
        config["thesis"]["joint_motion_controller"]["enabled"] = True
    config["seed"] = seed
    if device is not None:
        config["device"] = device
    config["thesis"]["stage"] = stage
    config["thesis"]["simple_reaching_mode"] = stage == "s0"
    config["thesis"]["blocking_obstacle_mode"] = stage != "s0"
    from rl_risk_sac.utils.checkpoint_config import normalize_config
    return normalize_config(config)
