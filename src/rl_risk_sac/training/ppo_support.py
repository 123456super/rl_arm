"""PPO rollout, continuation and random-state helpers."""

from __future__ import annotations

import random
import numpy as np
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool


def compute_gae(rewards, values, next_values, terminated, dones, gammas, gae_lambda):
    """Bootstrap rollout cuts, never bootstrap task-terminal timeouts."""
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        delta = (
            rewards[t] + gammas[t] * next_values[t] * (1.0 - terminated[t]) - values[t]
        )
        last = delta + gammas[t] * gae_lambda * (1.0 - dones[t]) * last
        advantages[t] = last
    return advantages, advantages + values


def fixed_discount_factors(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Use one stationary MDP discount for every transition."""
    discount = float(gamma)
    if not np.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError("PPO gamma must be finite and in (0, 1]")
    return np.full(rewards.shape, discount, dtype=np.float32)


def policy_sampling_fraction(
    episodes: int, budget: int, horizon: int, *, minimum: float = 0.0
) -> float:
    """An explicit continuation floor preserves mature Gaussian sampling.

    Zero reproduces the existing budget-based rule. A floor of one retains
    the completed checkpoint's single-sample exploration without resetting std.
    """
    if not np.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
        raise ValueError("resume_episode_fraction_min must be in [0, 1]")
    return max(minimum, episodes / max(1.0, budget / float(horizon)))


def apply_resume_learning_rate_overrides(
    agent: ThesisPPOAgent,
    *,
    actor_lr: float | None,
    critic_lr: float | None,
) -> None:
    """Explicit CLI LRs override loaded optimizer LRs, not saved weights/std.

    With no overrides, historical continuation remains anchored to the exact
    checkpoint rates. New-objective fine tuning can deliberately choose new
    anchors without silently losing its requested LRs during optimizer load.
    """
    for optimizer, value in (
        (agent.actor_optimizer, actor_lr),
        (agent.value_optimizer, critic_lr),
    ):
        if value is not None:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "resume learning-rate overrides must be finite and positive"
                )
            for group in optimizer.param_groups:
                group["lr"] = float(value)


def capture_random_state(pool: ParallelThesisEnvPool) -> dict:
    """Capture every random stream that affects rollout generation."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
        "environments": pool.rng_states(),
    }


def restore_random_state(state: dict, pool: ParallelThesisEnvPool) -> None:
    """Restore random streams saved by :func:`capture_random_state`."""
    required = {"python", "numpy", "torch_cpu", "torch_cuda", "environments"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"checkpoint random state is incomplete: {sorted(missing)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "checkpoint CUDA RNG state count does not match visible CUDA devices"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])
    environment_states = {
        int(index): value for index, value in state["environments"].items()
    }
    if set(environment_states) != set(range(len(pool))):
        raise ValueError("checkpoint environment RNG count does not match num-envs")
    pool.set_rng_states(environment_states)


def stage_scene(stage: str, config: dict) -> str:
    probabilities = config["thesis"]["scene_mixture"][stage]
    scenes = tuple(probabilities)
    weights = np.asarray([probabilities[scene] for scene in scenes], dtype=np.float64)
    if not scenes or any(
        scene not in {"none", "static", "dynamic", "hybrid"} for scene in scenes
    ):
        raise ValueError(f"invalid scene mixture for {stage}")
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise ValueError(f"invalid scene probabilities for {stage}")
    weights /= weights.sum()
    return str(np.random.choice(scenes, p=weights))


def make_contract(stage: str, scene: str, config: dict) -> dict:
    del stage, config
    return {
        "scene": scene,
        # Keep the 100-step horizon after a threshold hit.  The dense
        # reference reward is positive near the goal, so terminating on a hit
        # would otherwise make an early success less valuable than hovering
        # just outside the threshold for the rest of the episode.
        "terminate_on_success": False,
    }
