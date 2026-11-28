"""Read-only five-seed replay and controller/geometry command diagnostics."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pybullet as p
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import composition_saturation_penalty


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_envelope8_input58_fresh5m_seed11001"
CHECKPOINT = RUN / "checkpoints/step_5000000.pt"
OUT = RUN / "diagnostics/five_collision_input_reward_audit.json"
SEEDS = [41001, 41200, 41062, 41641, 41007]
torch.set_num_threads(1)


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def mesh_gaps(env):
    names = {link: name for name, link in env._link_name_to_id.items()}
    result = {"obstacle": {}, "plane": {}}
    bodies = [(body, "obstacle") for body in env._obstacle_body_ids]
    if env.mounting_plane_id is not None:
        bodies.append((env.mounting_plane_id, "plane"))
    for body, kind in bodies:
        for point in p.getClosestPoints(env.robot_id, body, 1.5, physicsClientId=env.client_id):
            link = int(point[3])
            if link not in env._collision_link_ids:
                continue
            if kind == "plane" and link in env._mounting_plane_ignored_link_ids:
                continue
            name = names[link]
            result[kind][name] = min(result[kind].get(name, 1.5), float(point[8]))
    return result


def counterfactuals(env, q, qdot, base, residual, authority):
    """Same controller and history; hypothetical next-period configurations only."""
    result = {}
    lo, hi = env.effective_joint_position_limits()
    sid = p.saveState(physicsClientId=env.client_id)
    try:
        for name, action in {
            "actual": base + authority * residual,
            "residual_x1p5": base + authority * 1.5 * residual,
            "residual_x2": base + authority * 2.0 * residual,
            "base_only": base,
        }.items():
            target = np.clip(q + action, lo, hi)
            raw_velocity, velocity_limited = env.motion_controller._target_velocity(q, target)
            predicted_q = env.motion_controller.predict_reachable_position(
                q, target, env.real_control_dt, env.controller_updates_per_policy_step,
            )
            env._set_joint_state(predicted_q, qdot)
            result[name] = {
                "action_deg": np.rad2deg(action),
                "pre_filter_velocity_deg_s": np.rad2deg(raw_velocity),
                "velocity_limited": velocity_limited,
                "predicted_delta_deg": np.rad2deg(predicted_q - q),
                "predicted_mesh_gaps": mesh_gaps(env),
            }
    finally:
        p.restoreState(stateId=sid, physicsClientId=env.client_id)
        p.removeState(stateUniqueId=sid, physicsClientId=env.client_id)
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    env = ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], 6, config)
    agent.load_state_dict(payload["agent"])
    result = {
        "checkpoint": str(CHECKPOINT), "batch_size": 16,
        "residual_cutoff_m": .025,
        "controller": config["thesis"]["joint_motion_controller"],
        "action_scale_rad": config["thesis"]["joint_delta_limit_rad"],
        "reward_parameters": config["thesis"]["reward"],
        "cases": [],
    }
    active = False
    ticks = []
    contacts = []
    tick_count = 0
    original_command = env.motion_controller.command
    original_collision = env._collision_events

    def traced_command(q, goal, dt):
        command = original_command(q, goal, dt)
        if active:
            ticks.append({"q": q.copy(), "velocity": command.velocity.copy()})
        return command

    def traced_collision():
        nonlocal tick_count
        events = original_collision()
        if active:
            tick_count += 1
            names = {link: name for name, link in env._link_name_to_id.items()}
            for point in p.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id):
                body, link = int(point[2]), int(point[3])
                if float(point[8]) > 0 or link not in env._collision_link_ids:
                    continue
                kind = "obstacle" if body in env._obstacle_body_ids else "plane" if body == env.mounting_plane_id else None
                if kind is not None:
                    captured = {
                        "substep": tick_count, "kind": kind, "link": names[link],
                        "distance": float(point[8]),
                        "command_velocity_deg_s": np.rad2deg(env.motion_controller.previous_velocity),
                        "measured_velocity_deg_s": np.rad2deg(env.robot.joint_state_exact()[1]),
                    }
                    if not contacts:
                        captured["first_contact_snapshot"] = {
                            "obstacle_envelope_distances_m": env._obstacle_geometries()[0].distances,
                            "plane_envelope_distances_m": env._plane_link_clearances(),
                            "mesh_gaps": mesh_gaps(env),
                            "joint_positions": env.robot.joint_state_exact()[0],
                        }
                    contacts.append(captured)
        return events

    env.motion_controller.command = traced_command
    env._collision_events = traced_collision
    try:
        for seed in SEEDS:
            env.configure_episode("static", terminate_on_success=False)
            obs, info = env.reset(seed=seed)
            case = {"seed": seed, "layout": info["obstacle_layout"],
                    "goal": env.goal_position.copy(), "obstacle_center": env.obstacle_position.copy(),
                    "half_extents": env.obstacle_half_extents.copy(),
                    "quaternion": env.obstacle_quaternion.copy(), "steps": []}
            goal_error = float(info["goal_error_norm"])
            for step in range(1, env.horizon + 1):
                batch = np.repeat(obs[None], 16, axis=0)
                base_query = agent.predict_base_actions(batch)[0]
                context = env.residual_safety_context(base_query)
                actions, _, _, policy = agent.act_for_deployment(
                    batch, np.full(16, goal_error, dtype=np.float32),
                    residual_safety_context=np.repeat(context[None], 16, axis=0),
                    residual_cutoff_position_m=.025,
                )
                base, residual = policy["base_actions"][0], policy["residual_actions"][0]
                authority = float(policy["residual_authority"][0])
                action = actions[0]
                with torch.no_grad():
                    encoded = agent._encode_residual_observation(
                        torch.as_tensor(batch, dtype=torch.float32), agent.actor_obstacle_encoder,
                    )[0].numpy()
                residual_input = np.concatenate([
                    encoded, context,
                    base_query / config["thesis"]["joint_delta_limit_rad"],
                ])
                q, qdot = env.robot.joint_state_exact()
                before_mesh = mesh_gaps(env)
                before_envelopes = env._obstacle_geometries()[0].distances.copy()
                previous_command = env.motion_controller.previous_velocity.copy()
                hypothetical = counterfactuals(env, q, qdot, base, residual, authority)
                ticks.clear(); contacts.clear(); tick_count = 0
                active = True
                try:
                    next_obs, reward, _, terminated, truncated, info = env.step(action, base_clearance_changes=context)
                finally:
                    active = False
                after_q, _ = env.robot.joint_state_exact()
                composition_penalty, _ = composition_saturation_penalty(
                    action, config["thesis"]["joint_delta_limit_rad"],
                    penalty_weight=config["thesis"]["reward"]["reference_composition_saturation_weight"],
                )
                command_matrix = np.asarray([item["velocity"] for item in ticks])
                reward_config = config["thesis"]["reward"]
                decreases_m = np.maximum(-context * .20, 0.0)
                phase = np.clip((decreases_m - reward_config["reference_base_clearance_decrease_start_m"])
                                / (reward_config["reference_base_clearance_decrease_full_m"]
                                   - reward_config["reference_base_clearance_decrease_start_m"]), 0.0, 1.0)
                gates = phase * phase * (3 - 2 * phase)
                raw_costs = np.maximum(0.0, 1 - np.maximum(0, info["swept_clearance_body"])
                                       / reward_config["reference_obstacle_threshold_m"])
                costs = gates * raw_costs * reward_config["reference_obstacle_clearance_weight"]
                np.testing.assert_allclose(costs.sum(), info["reference_obstacle_penalty"], atol=2e-6)
                row = {
                    "step": step, "position_before_m": goal_error,
                    "position_after_m": float(info["next_rho_position"]),
                    "orientation_after_rad": float(info["next_rho_orientation"]),
                    "base_deg": np.rad2deg(base), "residual_deg": np.rad2deg(residual),
                    "action_deg": np.rad2deg(action), "actual_delta_deg": np.rad2deg(after_q - q),
                    "measured_velocity_before_deg_s": np.rad2deg(qdot),
                    "command_velocity_before_deg_s": np.rad2deg(previous_command),
                    "command_first_deg_s": np.rad2deg(command_matrix[0]),
                    "command_last_deg_s": np.rad2deg(command_matrix[-1]),
                    "command_mean_deg_s": np.rad2deg(command_matrix.mean(axis=0)),
                    "command_integral_deg": np.rad2deg(command_matrix.sum(axis=0) * env.real_control_dt),
                    "command_peak_deg_s": float(np.rad2deg(np.abs(command_matrix).max())),
                    "blend_target_velocity_deg_s": np.rad2deg(env.motion_controller.blend_target_velocity),
                    "command_ticks": np.rad2deg(command_matrix),
                    "measured_peak_deg_s": float(np.rad2deg(info["joint_speed_peak_rad_s"])),
                    "base_context": context, "residual_authority": authority,
                    "observation_before": obs.copy(),
                    "residual_input_before": residual_input,
                    "clearance_gates": gates,
                    "swept_clearances_m": info["swept_clearance_body"],
                    "proximity_cost_per_slot": costs,
                    "velocity_limiter_fraction": float(info["joint_velocity_limiter_fraction"]),
                    "acceleration_limiter_fraction": float(info["joint_acceleration_limiter_fraction"]),
                    "envelope_before_m": before_envelopes, "envelope_after_m": info["distance_body"],
                    "mesh_before": before_mesh, "mesh_after": mesh_gaps(env),
                    "swept_min_m": float(info["swept_d_min"]),
                    "collision": bool(info["collision"]), "obstacle_collision": bool(info["obstacle_collision"]),
                    "plane_collision": bool(info["environment_collision"]), "contacts": deepcopy(contacts),
                    "reward": float(reward) - composition_penalty,
                    "goal_reward": float(info["r_goal"]),
                    "proximity_penalty": float(info["reference_obstacle_penalty"]),
                    "collision_penalty": float(info["reference_collision_penalty"]),
                    "composition_penalty": composition_penalty, "hypothetical": hypothetical,
                }
                case["steps"].append(row)
                obs = next_obs; goal_error = float(info["next_rho_position"])
                if terminated or truncated:
                    break
            result["cases"].append(case)
            first = next((r for r in case["steps"] if r["collision"]), None)
            print(json.dumps({
                "seed": seed, "first_collision_step": None if first is None else first["step"],
                "contact_links": [] if first is None else sorted({x["link"] for x in first["contacts"]}),
                "max_base_deg": max(float(np.abs(r["base_deg"]).max()) for r in case["steps"]),
                "max_residual_deg": max(float(np.abs(r["residual_deg"]).max()) for r in case["steps"]),
                "return": sum(r["reward"] for r in case["steps"]),
            }), flush=True)
    finally:
        env.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, default=native, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
