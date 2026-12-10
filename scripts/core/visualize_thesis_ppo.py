#!/usr/bin/env python3
"""Replay one thesis PPO episode deterministically in the MuJoCo viewer."""

from __future__ import annotations
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p
import torch
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.terminal_lqr import (
    TerminalLQR,
    load_terminal_lqr_settings,
    LQR_INFO_KEYS,
)
from rl_risk_sac.risk.rl_gate import load_gate_for_environment
from rl_risk_sac.deployment import (
    load_evaluation_config,
    DeploymentTask,
    deterministic_policy_candidates,
    select_gate_actions,
    task_success_criterion,
)
from rl_risk_sac.tasks.reference_reaching import (
    composition_saturation_penalty,
    residual_action_penalty,
)
from rl_risk_sac.simulation import warn_checkpoint_engine

from rl_risk_sac.visualization.viewer import (
    CameraInputState,
    draw_goal,
    update_camera_from_input,
    keep_camera_interactive,
)

ROOT = Path(__file__).resolve().parents[2]


def vector_json(value: np.ndarray) -> str:
    return json.dumps(np.asarray(value, dtype=np.float64).tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--rl-gate-checkpoint",
        type=Path,
        help="Replay the PPO gate over frozen Base / Base+Residual.",
    )
    parser.add_argument(
        "--terminal-lqr",
        action="store_true",
        help="Enable local LQR precision refinement.",
    )
    parser.add_argument(
        "--terminal-lqr-config",
        type=Path,
        help="Terminal LQR settings YAML; enables refinement.",
    )
    parser.add_argument(
        "--allow-stage-transfer",
        action="store_true",
        help="Replay S2 using compatible S1 weights without training.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Explicit evaluation config applied after checkpoint settings; use this for controlled execution-contract ablations.",
    )
    parser.add_argument(
        "--scene", choices=("none", "static", "dynamic", "hybrid"), required=True
    )
    parser.add_argument("--seed", type=int, default=41001)
    parser.add_argument("--stage", choices=("s0", "s1", "s2"))
    parser.add_argument("--device")
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Wall-clock playback multiplier; 1.0 plays simulated time in real time.",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="Optional CSV path for the per-policy-step trace.",
    )
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--hold-seconds", type=float, default=5.0)
    parser.add_argument(
        "--wait-on-exit",
        action="store_true",
        help="Keep the GUI open until Enter is pressed after the episode.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run the same single-environment path without a GUI (for testing).",
    )
    parser.add_argument("--camera-distance", type=float, default=1.45)
    parser.add_argument("--camera-yaw", type=float, default=45.0)
    parser.add_argument("--camera-pitch", type=float, default=-30.0)
    parser.add_argument(
        "--camera-target",
        type=float,
        nargs=3,
        default=(0.0, 0.35, 0.35),
        metavar=("X", "Y", "Z"),
    )
    args = parser.parse_args()
    if args.rl_gate_checkpoint:
        if args.scene not in {"static", "hybrid"}:
            parser.error("RL gate replay requires static or target-hybrid scenes")
    if not np.isfinite(args.playback_speed) or args.playback_speed <= 0.0:
        parser.error("--playback-speed must be finite and positive")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    if not np.isfinite(args.hold_seconds) or args.hold_seconds < 0.0:
        parser.error("--hold-seconds must be finite and non-negative")
    return args


def main() -> None:
    args = parse_args()
    lqr_settings = (
        load_terminal_lqr_settings(args.terminal_lqr_config)
        if args.terminal_lqr or args.terminal_lqr_config
        else None
    )
    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    warn_checkpoint_engine(payload)
    if (
        not isinstance(payload, dict)
        or "config" not in payload
        or "agent" not in payload
    ):
        raise ValueError("checkpoint must contain config and agent state")
    saved_config = payload["config"]
    checkpoint_stage = str(
        payload.get("stage", saved_config["thesis"].get("stage", ""))
    ).lower()
    stage = args.stage or checkpoint_stage
    if stage not in {"s0", "s1", "s2"}:
        raise ValueError(f"invalid checkpoint stage {stage!r}")
    if args.rl_gate_checkpoint and stage != "s1":
        raise ValueError("RL gate v1 requires a frozen S1 checkpoint")
    if stage == "s0" and args.scene != "none":
        raise ValueError("S0 replay supports only --scene none")
    target_hybrid_gate = bool(
        args.rl_gate_checkpoint and stage == "s1" and (args.scene == "hybrid")
    )
    if (
        args.scene in {"dynamic", "hybrid"}
        and stage != "s2"
        and (not target_hybrid_gate)
    ):
        raise ValueError("dynamic and hybrid replay require an S2 checkpoint")
    config = load_evaluation_config(payload, stage, args.seed, args.device, args.config)
    if target_hybrid_gate and (
        not config["thesis"].get("target_dynamic", {}).get("enabled", False)
    ):
        raise ValueError(
            "S1 hybrid gate replay requires explicit target_dynamic configuration"
        )
    if args.scene in {"dynamic", "hybrid"}:
        prediction = config["thesis"]["dynamic_prediction"]
        if not prediction["enabled"] or not prediction["checkpoint"]:
            raise ValueError("dynamic replay requires an enabled LSTM checkpoint")
    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
        ThesisHomotopyEnv,
    )

    forced_goal: dict[str, np.ndarray] = {}
    render_mode = None if args.headless else "human"
    if args.rl_gate_checkpoint:
        config["thesis"]["terminate_on_collision"] = True
    env = ThesisHomotopyEnv(config, render_mode=render_mode)
    camera_input = CameraInputState()
    trace: list[dict[str, object]] = []
    terminal_lqr = None
    try:
        if not args.headless:
            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 1, physicsClientId=env.client_id
            )
            p.resetDebugVisualizerCamera(
                cameraDistance=args.camera_distance,
                cameraYaw=args.camera_yaw,
                cameraPitch=args.camera_pitch,
                cameraTargetPosition=list(args.camera_target),
                physicsClientId=env.client_id,
            )
            env.configure_human_playback(
                args.playback_speed,
                input_callback=lambda: update_camera_from_input(
                    env.client_id,
                    camera_input,
                    initial_distance=args.camera_distance,
                    initial_yaw=args.camera_yaw,
                    initial_pitch=args.camera_pitch,
                    initial_target=tuple(args.camera_target),
                ),
            )
        env.configure_episode(args.scene, terminate_on_success=False, **forced_goal)
        observation, reset_info = env.reset(seed=args.seed)
        if lqr_settings is not None:
            terminal_lqr = TerminalLQR(env, lqr_settings)
        rl_gate, gate_settings = (
            load_gate_for_environment(args.rl_gate_checkpoint, env, checkpoint)
            if args.rl_gate_checkpoint
            else (None, None)
        )
        task_tracker = DeploymentTask(
            observation,
            reset_info,
            env.horizon,
            gate_settings,
            lqr_enabled=lqr_settings is not None,
        )
        if not args.headless:
            draw_goal(
                env.client_id,
                np.asarray(reset_info["goal_position"], dtype=np.float64),
                np.asarray(reset_info["goal_quaternion"], dtype=np.float64),
            )
            if target_hybrid_gate:
                for body, moving in zip(
                    env._obstacle_body_ids, env.obstacle_dynamic_mask, strict=True
                ):
                    p.changeVisualShape(
                        body,
                        -1,
                        rgbaColor=(
                            [0.95, 0.15, 0.1, 1.0] if moving else [0.45, 0.6, 0.75, 0.6]
                        ),
                        physicsClientId=env.client_id,
                    )
        obs_dim = int(env.observation_space.shape[0])
        action_dim = int(env.action_space.shape[0])
        agent = ThesisPPOAgent(obs_dim, action_dim, config)
        load_policy_for_evaluation(
            agent, payload["agent"], allow_stage_transfer=args.allow_stage_transfer
        )
        reward_config = config["thesis"]["reward"]
        current_position_error = float(reset_info["goal_error_norm"])
        previous_ee_position = np.asarray(reset_info["ee_position"], dtype=np.float64)
        episode_return = 0.0
        collision_seen = {
            "collision": False,
            "obstacle_collision": False,
            "self_collision": False,
            "environment_collision": False,
        }
        print(
            f"checkpoint={checkpoint}\nstage={stage} scene={args.scene} seed={args.seed} goal_seed={None} playback_speed={args.playback_speed} residual_cutoff={None} handoff_mode={'full'}\nobstacles={reset_info.get('obstacle_count', 0)} shapes={reset_info.get('obstacle_shapes', ())} layout={reset_info.get('obstacle_layout', 'none')} layouts={reset_info.get('obstacle_layouts', ())} initial_position={1000.0 * current_position_error:.2f}mm initial_orientation={float(reset_info['orientation_error_norm']):.5f}rad\nMuJoCo camera: left-drag=rotate, right-drag=pan, wheel=zoom, arrows=rotate, W/S=target up/down, A/D=target left/right, Q/E=zoom, R=reset; after playback press X or Enter in the GUI to close",
            flush=True,
        )
        terminated = truncated = False
        while not (terminated or truncated):
            network_finished = terminal_lqr is not None and terminal_lqr.task_success
            if network_finished:
                actions = np.zeros((1, 6), dtype=np.float32)
                policy = dict(
                    base_actions=actions.copy(),
                    policy_actions=actions.copy(),
                    residual_actions=actions.copy(),
                    residual_authority=np.zeros(1),
                )
                gate_modes, gate_probabilities = (np.zeros(1, dtype=int), np.zeros(1))
            else:
                base, full = deterministic_policy_candidates(
                    agent, observation[None], env
                )
                if rl_gate is not None:
                    actions, gate_modes, gate_probabilities = select_gate_actions(
                        rl_gate, env, observation[None], base, full, [task_tracker]
                    )
                    authority = gate_modes.astype(np.float32)
                else:
                    actions, authority = (full, np.ones(1, dtype=np.float32))
                    gate_modes, gate_probabilities = (np.ones(1, dtype=int), np.ones(1))
                policy = dict(
                    base_actions=base,
                    policy_actions=full,
                    residual_actions=full - base,
                    residual_authority=authority,
                )
            executed_action = actions[0].copy()
            total_action = policy["policy_actions"][0].copy()
            residual_action = policy["residual_actions"][0].copy()
            base_action = policy["base_actions"][0].copy()
            residual_authority = float(policy["residual_authority"][0])
            residual_disabled = residual_authority <= 1e-07
            next_observation, environment_reward, _cost, terminated, truncated, info = (
                terminal_lqr.step if terminal_lqr is not None else env.step
            )(executed_action)
            if terminal_lqr is not None:
                executed_action = np.asarray(
                    info["terminal_lqr_executed_action"], dtype=np.float32
                )
                if info["terminal_lqr_active"]:
                    residual_authority = 0.0
                    residual_disabled = True
            residual_penalty, _ = residual_action_penalty(
                residual_action,
                float(info["goal_error_norm"]),
                float(info["d_min"]),
                penalty_weight=float(
                    reward_config["reference_residual_penalty_weight"]
                ),
                goal_start_m=float(
                    reward_config["reference_residual_penalty_goal_start_m"]
                ),
                goal_full_m=float(
                    reward_config["reference_residual_penalty_goal_full_m"]
                ),
                clearance_start_m=float(
                    reward_config["reference_residual_penalty_clearance_start_m"]
                ),
                clearance_full_m=float(
                    reward_config["reference_residual_penalty_clearance_full_m"]
                ),
            )
            composition_penalty, _ = composition_saturation_penalty(
                executed_action,
                float(config["thesis"]["joint_delta_limit_rad"]),
                penalty_weight=float(
                    reward_config.get("reference_composition_saturation_weight", 0.0)
                ),
            )
            reward = float(environment_reward) - residual_penalty - composition_penalty
            task_reward, task_done, task_result = task_tracker.advance(
                next_observation,
                info,
                int(gate_modes[0]),
                external_control=bool(info.get("terminal_lqr_active", False)),
            )
            if rl_gate is not None:
                reward = task_reward
            terminated = bool(terminated or task_done)
            episode_return += reward
            current_position_error = float(info["goal_error_norm"])
            ee_position = np.asarray(info["ee_position"], dtype=np.float64)
            if not args.headless:
                p.addUserDebugLine(
                    previous_ee_position.tolist(),
                    ee_position.tolist(),
                    [0.0, 0.8, 1.0],
                    lineWidth=2.0,
                    physicsClientId=env.client_id,
                )
            previous_ee_position = ee_position
            for key in collision_seen:
                collision_seen[key] = collision_seen[key] or bool(info[key])
            step = int(info.get("step", len(trace) + 1))
            trace.append(
                {
                    "step": step,
                    "reward": reward,
                    "environment_reward": float(environment_reward),
                    "residual_penalty": float(residual_penalty),
                    "return": episode_return,
                    "position_error_m": current_position_error,
                    "position_error_vector": vector_json(
                        np.asarray(info["position_error_vector"], dtype=np.float64)
                    ),
                    "orientation_error_rad": float(info["orientation_error_norm"]),
                    "ee_position": vector_json(ee_position),
                    "reference_error": float(info["reference_error"]),
                    "r_goal": float(info["r_goal"]),
                    "c_proximity": float(info["c_proximity"]),
                    "obstacle_penalty": float(info["reference_obstacle_penalty"]),
                    "d_min_m": float(info["d_min"]),
                    "swept_d_min_m": float(info.get("swept_d_min", info["d_min"])),
                    "route_lateral_min_m": float(info["route_lateral_min_m"]),
                    "route_lateral_max_m": float(info["route_lateral_max_m"]),
                    "route_vertical_deviation_min_m": float(
                        info["route_vertical_deviation_min_m"]
                    ),
                    "route_vertical_deviation_max_m": float(
                        info["route_vertical_deviation_max_m"]
                    ),
                    "selected_avoidance_route": str(info["selected_avoidance_route"]),
                    "collision": int(bool(info["collision"])),
                    "obstacle_collision": int(bool(info["obstacle_collision"])),
                    "self_collision": int(bool(info["self_collision"])),
                    "environment_collision": int(bool(info["environment_collision"])),
                    "residual_disabled": int(residual_disabled),
                    "residual_authority": residual_authority,
                    "base_action": vector_json(base_action),
                    "residual_action": vector_json(residual_action),
                    "policy_total_action": vector_json(total_action),
                    "executed_action": vector_json(executed_action),
                    "joint_speed_peak_rad_s": float(info["joint_speed_peak_rad_s"]),
                    "joint_acceleration_peak_rad_s2": float(
                        info["joint_acceleration_peak_rad_s2"]
                    ),
                    "joint_velocity_limiter_fraction": float(
                        info["joint_velocity_limiter_fraction"]
                    ),
                    "joint_acceleration_limiter_fraction": float(
                        info["joint_acceleration_limiter_fraction"]
                    ),
                }
            )
            trace[-1].update(
                task_success=task_tracker.success,
                control_source=(
                    "lqr"
                    if info.get("terminal_lqr_active", False)
                    else (
                        "lqr_zero"
                        if network_finished
                        else "rl_gate" if rl_gate is not None else "policy"
                    )
                ),
            )
            if rl_gate is not None:
                trace[-1].update(
                    rl_gate_mode=int(gate_modes[0]),
                    rl_gate_avoidance_probability=float(gate_probabilities[0]),
                    rl_gate_final_hold=task_tracker.hold,
                    rl_gate_task_success=task_result["success"],
                )
            if terminal_lqr is not None:
                trace[-1].update(
                    {
                        key: info[key]
                        for key in LQR_INFO_KEYS
                        if key != "terminal_lqr_executed_action"
                    }
                )
            if step == 1 or step % args.log_every == 0 or terminated or truncated:
                flags = "".join(
                    (
                        "O" if info["obstacle_collision"] else "-",
                        "S" if info["self_collision"] else "-",
                        "P" if info["environment_collision"] else "-",
                    )
                )
                print(
                    f"step={step:03d}/{env.horizon} reward={reward:8.3f} return={episode_return:9.2f} pos={1000.0 * current_position_error:7.2f}mm ori={float(info['orientation_error_norm']):.5f}rad dmin={1000.0 * float(info['d_min']):7.2f}mm swept={1000.0 * float(info.get('swept_d_min', info['d_min'])):7.2f}mm action=(base={np.mean(np.abs(base_action)):.4f},res={np.mean(np.abs(residual_action)):.4f},exec={np.mean(np.abs(executed_action)):.4f}) residual_authority={residual_authority:.3f} collision={flags}",
                    flush=True,
                )
            observation = next_observation
        summary = {
            "checkpoint": str(checkpoint),
            "checkpoint_step": int(payload.get("global_step", payload.get("step", 0))),
            "stage": stage,
            "scene": args.scene,
            "obstacle_shapes": reset_info.get("obstacle_shapes", ()),
            "seed": args.seed,
            "length": len(trace),
            "return": episode_return,
            "final_position_m": current_position_error,
            "final_orientation_rad": float(info["orientation_error_norm"]),
            "best_position_m": min((row["position_error_m"] for row in trace)),
            "collision": collision_seen,
            "residual_handoff_mode": (
                "terminal_lqr_over_rl_gate"
                if terminal_lqr is not None and rl_gate is not None
                else (
                    "terminal_lqr_over_policy"
                    if terminal_lqr is not None
                    else "rl_gate" if rl_gate is not None else "full"
                )
            ),
            "rl_gate_checkpoint": (
                str(args.rl_gate_checkpoint.resolve()) if rl_gate is not None else None
            ),
            "rl_gate_final_hold_success": (
                task_result["success"] if rl_gate is not None else None
            ),
            "task_success_criterion": task_success_criterion(terminal_lqr is not None),
            "terminal_lqr": (
                dict(
                    settings=asdict(lqr_settings),
                    active_steps=sum((int(r["terminal_lqr_active"]) for r in trace)),
                    entries=terminal_lqr.entries,
                    exits=terminal_lqr.exits,
                    rejections=terminal_lqr.rejections,
                    task_success=terminal_lqr.task_success,
                    task_hold=terminal_lqr.task_hold,
                    task_horizon=terminal_lqr.task_horizon,
                    handoff_step=terminal_lqr.handoff_step,
                    precision_success=bool(
                        info["terminal_lqr_precision_success"]
                        and (not any(collision_seen.values()))
                    ),
                )
                if terminal_lqr is not None
                else None
            ),
        }
        summary["task_success"] = task_tracker.success
        summary["task_final_hold"] = task_tracker.hold
        summary["safe_complete_episode"] = (
            not any(collision_seen.values()) and not task_tracker.failed
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.trace_output is not None:
            output = args.trace_output.resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() or output.with_suffix(".json").exists():
                raise FileExistsError(output)
            with output.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
                writer.writeheader()
                writer.writerows(trace)
            output.with_suffix(".json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if terminal_lqr is not None and terminal_lqr.gain is not None:
                np.savez_compressed(
                    output.with_suffix(".lqr.npz"),
                    A=terminal_lqr.model_a,
                    B=terminal_lqr.model_b,
                    K=terminal_lqr.gain,
                    goal_joint_positions=terminal_lqr.goal,
                    pole_radius=terminal_lqr.pole_radius,
                )
            print(f"saved trace: {output}", flush=True)
            print(f"saved summary: {output.with_suffix('.json')}", flush=True)
        if not args.headless:
            if args.wait_on_exit:
                print(
                    "回放完成：视角控制仍然有效；在 MuJoCo 窗口按 X 或 Enter 关闭。",
                    flush=True,
                )
                keep_camera_interactive(
                    env.client_id,
                    camera_input,
                    initial_distance=args.camera_distance,
                    initial_yaw=args.camera_yaw,
                    initial_pitch=args.camera_pitch,
                    initial_target=tuple(args.camera_target),
                    hold_seconds=None,
                )
            elif args.hold_seconds > 0.0:
                keep_camera_interactive(
                    env.client_id,
                    camera_input,
                    initial_distance=args.camera_distance,
                    initial_yaw=args.camera_yaw,
                    initial_pitch=args.camera_pitch,
                    initial_target=tuple(args.camera_target),
                    hold_seconds=args.hold_seconds,
                )
    finally:
        if terminal_lqr is not None:
            terminal_lqr.close()
        env.close()


if __name__ == "__main__":
    main()
