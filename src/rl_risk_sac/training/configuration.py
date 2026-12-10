"""PPO command arguments and explicit training configuration overrides."""

from __future__ import annotations

import argparse

from rl_risk_sac.envs.target_scene_prefetch import validate_target_scene_prefetch


def parse_training_arguments(argv=None) -> argparse.Namespace:
    """Parse CLI overrides before loading a config or a checkpoint."""
    parser = argparse.ArgumentParser(description="Train thesis reaching with PPO")
    parser.add_argument("--config", default="configs/mainline/s0.yaml")
    parser.add_argument("--stage", choices=("s0", "s1", "s2"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--num-envs", type=int, default=None)
    # Controlled PPO collects 4096 transitions per update. With the default
    # sixteen parallel environments this is 256 decisions per environment.
    parser.add_argument("--rollout-length", type=int, default=None)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument(
        "--reset-scene-prefetch",
        action="store_true",
        help=(
            "When resuming with a new scene distribution, discard saved "
            "prefetched scenes and rolling episode statistics; retain model, "
            "optimizers and random states."
        ),
    )
    parser.add_argument(
        "--initialize-from-stage-checkpoint",
        dest="initialize_from_stage_checkpoint",
        help=(
            "Transfer compatible model weights into a fresh training run; "
            "do not restore clocks or optimizers."
        ),
    )
    parser.add_argument(
        "--initial-action-std",
        type=float,
        help="Gaussian action standard deviation used for fresh stage initialization.",
    )
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--actor-lr-min", type=float)
    parser.add_argument("--critic-lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--device", help="Override configured device, e.g. cpu or cuda:0"
    )
    parser.add_argument("--log-interval", type=int)
    args = parser.parse_args(argv)
    if (args.log_interval is not None and args.log_interval < 1) or (
        args.steps is not None and args.steps < 1
    ):
        parser.error("steps and log-interval must be positive")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("num-envs must be positive")
    if args.rollout_length is not None and args.rollout_length < 1:
        parser.error("rollout-length must be positive")
    if args.resume and args.initialize_from_stage_checkpoint:
        parser.error(
            "--resume and --initialize-from-stage-checkpoint are mutually exclusive"
        )
    if args.reset_scene_prefetch and not args.resume:
        parser.error("--reset-scene-prefetch requires --resume")
    if args.initial_action_std is not None and args.initial_action_std <= 0.0:
        parser.error("--initial-action-std must be positive")
    if args.actor_lr is not None and args.actor_lr <= 0.0:
        parser.error("--actor-lr must be positive")
    if args.actor_lr_min is not None and args.actor_lr_min < 0.0:
        parser.error("--actor-lr-min must be non-negative")
    if args.critic_lr is not None and args.critic_lr <= 0.0:
        parser.error("--critic-lr must be positive")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")

    return args


def configure_training(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI settings to the loaded mainline configuration in place."""
    args.stage = str(config["thesis"]["stage"]) if args.stage is None else args.stage
    args.steps = (
        int(config["train"]["total_steps"]) if args.steps is None else args.steps
    )
    args.seed = int(config["seed"]) if args.seed is None else args.seed
    args.output_dir = (
        str(config["train"]["output_dir"])
        if args.output_dir is None
        else args.output_dir
    )
    args.num_envs = (
        int(config["train"]["num_envs"]) if args.num_envs is None else args.num_envs
    )
    args.rollout_length = (
        int(config["train"]["rollout_length"])
        if args.rollout_length is None
        else args.rollout_length
    )
    args.log_interval = (
        int(config["train"]["update_log_interval"])
        if args.log_interval is None
        else args.log_interval
    )
    args.initial_action_std = (
        float(config["train"]["stage_transfer_action_std"])
        if args.initial_action_std is None
        else args.initial_action_std
    )
    config["seed"] = args.seed
    if args.device:
        config["device"] = args.device
    config["thesis"].setdefault("reward", {})["reward_mode"] = "reference_ppo"
    if args.actor_lr is not None:
        config["ppo"]["actor_lr"] = args.actor_lr
    if args.actor_lr_min is not None:
        config["ppo"]["actor_lr_min"] = args.actor_lr_min
    if args.critic_lr is not None:
        config["ppo"]["critic_lr"] = args.critic_lr
    if args.epochs is not None:
        config["ppo"]["epochs"] = args.epochs
    config["train"]["num_envs"] = args.num_envs
    config["train"]["rollout_length"] = args.rollout_length
    config["thesis"]["simple_reaching_mode"] = args.stage == "s0"
    # S1/S2 static scenes should challenge the nominal S0 path. Random free-
    # space spheres often require no avoidance and teach no useful residual.
    config["thesis"]["blocking_obstacle_mode"] = args.stage in {"s1", "s2"}
    config["thesis"]["stage"] = args.stage
    validate_target_scene_prefetch(config)
    return config
