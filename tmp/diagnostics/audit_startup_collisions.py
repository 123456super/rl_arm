"""Trace early contacts without modifying trained policies or execution settings."""
from copy import deepcopy
import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from analyze_five_collision_commands import mesh_gaps, native

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_dualzone80_30_w5_resume_to5m_seed11001"
SOURCE = RUN / "diagnostics/external_margin_sample64_and_allcollisions_step2179072.json"
OUT = RUN / "diagnostics/startup35_action_controller_audit_step2179072.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--full-horizon", action="store_true")
    args = parser.parse_args()
    output = RUN / f"diagnostics/full_trajectory_seed{args.seed}_step2179072.json" if args.full_horizon and args.seed is not None else OUT
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    source = json.loads(SOURCE.read_text())
    selected = [c for c in source["cases"] if any(s["obstacle_collision"] and s["step"] <= 5 for s in c["steps"])]
    if args.seed is not None:
        selected = [c for c in selected if c["seed"] == args.seed]
        if not selected:
            raise ValueError("seed is not in the early collision cohort")
    payload = torch.load(RUN / "checkpoints/step_2179072.pt", map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    env, probe = ThesisHomotopyEnv(config), ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], 6, config)
    agent.load_state_dict(payload["agent"])
    cases = []
    active, ticks, first_contact, substep = False, [], None, 0
    original_command, original_collision = env.motion_controller.command, env._collision_events

    def command(q, target, dt):
        result = original_command(q, target, dt)
        if active:
            ticks.append(result.velocity.copy())
        return result

    def collision():
        nonlocal substep, first_contact
        result = original_collision()
        if active:
            substep += 1
            if result["obstacle_collision"] and first_contact is None:
                names = {i: name for name, i in env._link_name_to_id.items()}
                points = [x for x in p.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id)
                          if x[2] in env._obstacle_body_ids and x[3] in env._collision_link_ids and x[8] <= 0]
                first_contact = dict(substep=substep, time_within_step_s=substep * env.physics_dt,
                    contacts=[dict(link=names[x[3]], distance_m=float(x[8]), force_n=float(x[9]),
                                   point_on_robot=x[5], point_on_obstacle=x[6]) for x in points],
                    q=env.robot.joint_state_exact()[0],
                    measured_velocity=env.robot.joint_state_exact()[1],
                    commanded_velocity=env.motion_controller.previous_velocity.copy())
        return result

    env.motion_controller.command = command
    env._collision_events = collision

    def pose_geometry(q):
        probe._set_joint_state(q, np.zeros(6))
        distances = probe._obstacle_geometries()[0].distances.copy()
        return dict(external_m=float(distances.min()), external_by_envelope_m=distances,
                    mesh=mesh_gaps(probe))

    try:
        for source_case in selected:
            seed = source_case["seed"]
            env.configure_episode("static", terminate_on_success=False)
            probe.configure_episode("static", terminate_on_success=False)
            obs, info = env.reset(seed=seed)
            probe.reset(seed=seed)
            np.testing.assert_array_equal(env.obstacle_position, probe.obstacle_position)
            error = float(info["goal_error_norm"])
            case = dict(seed=seed, layout=info["obstacle_layout"], initial_external_m=float(info["external_d_min"]),
                        obstacle_position=env.obstacle_position.copy(), half_extents=env.obstacle_half_extents.copy(),
                        quaternion=env.obstacle_quaternion.copy(), goal_position=env.goal_position.copy(),
                        goal_quaternion=env.goal_quaternion.copy(), goal_joint_positions=env.goal_joint_positions.copy(),
                        initial_position_error=error, initial_ee_position=info["ee_position"].copy(), steps=[])
            for step in range(1, (env.horizon if args.full_horizon else 5) + 1):
                obs_batch = np.repeat(obs[None], 16, axis=0)
                base = agent.predict_base_actions(obs_batch)[0]
                context = env.residual_safety_context(base)
                actions, _, _, policy = agent.act_for_deployment(obs_batch, np.full(16, error, dtype=np.float32),
                    residual_safety_context=np.repeat(context[None], 16, axis=0), residual_cutoff_position_m=.025)
                residual, action = policy["residual_actions"][0], actions[0]
                q, qdot = env.robot.joint_state_exact()
                before = pose_geometry(q)
                h = 1e-4
                gradient = []
                for joint in range(6):
                    delta = np.zeros(6)
                    delta[joint] = h
                    plus = pose_geometry(q + delta)["external_by_envelope_m"]
                    minus = pose_geometry(q - delta)["external_by_envelope_m"]
                    gradient.append((plus - minus) / (2 * h))
                gradient = np.asarray(gradient).T
                lower, upper = env.effective_joint_position_limits()
                predicted = {}
                for name, candidate in dict(combined=action, base=base, residual=residual,
                                             residual_x2=base + 2 * residual, base_half=.5 * base + residual,
                                             zero=np.zeros(6), reverse=-action).items():
                    target = np.clip(q + candidate, lower, upper)
                    q_next = env.motion_controller.predict_reachable_position(q, target, env.real_control_dt,
                                                                             env.controller_updates_per_policy_step)
                    predicted[name] = dict(action=candidate, predicted_delta=q_next - q, geometry=pose_geometry(q_next))
                fast_controller = deepcopy(env.motion_controller)
                fast_controller.command = original_command
                # Use the class method on a plain cloned controller: never bind prediction to env.
                del fast_controller.__dict__["command"]
                fast_controller.trajectory_smoothing_enabled = False
                target = np.clip(q + action, lower, upper)
                q_next = fast_controller.predict_reachable_position(q, target, env.real_control_dt,
                                                                    env.controller_updates_per_policy_step)
                predicted["no_smoothing"] = dict(action=action, predicted_delta=q_next - q, geometry=pose_geometry(q_next))
                ticks.clear()
                first_contact, substep, active = None, 0, True
                velocity_before = env.motion_controller.previous_velocity.copy()
                try:
                    next_obs, reward, _, _, _, info = env.step(action, base_clearance_changes=context)
                finally:
                    active = False
                actual_q = env.robot.joint_state_exact()[0]
                ref = source_case["steps"][step - 1]
                record = dict(step=step, base=base, residual=residual, action=action, context=context,
                    residual_on=bool(policy["residual_authority"][0] > .5), q_before=q,
                    measured_velocity_before=qdot, controller_velocity_before=velocity_before,
                    before=before, after_external_m=float(info["external_d_min"]),
                    position_error_m=float(info["goal_error_norm"]), orientation_error_rad=float(info["orientation_error_norm"]),
                    ee_position=np.asarray(info["ee_position"]).copy(), ee_quaternion=np.asarray(info["ee_quaternion"]).copy(),
                    reference_error=float(info["reference_error"]), plane_clearances_m=env._plane_link_clearances(),
                    safety_clearances_m=np.asarray(info["distance_body"]).copy(),
                    actual_delta=actual_q - q, command_velocities=np.asarray(ticks),
                    predicted=predicted, clearance_jacobian=gradient,
                    velocity_limit_fraction=float(info["joint_velocity_limiter_fraction"]),
                    acceleration_limit_fraction=float(info["joint_acceleration_limiter_fraction"]),
                    near_penalty=float(info["reference_near_penalty"]), collision_penalty=float(info["reference_collision_penalty"]),
                    warning_penalty=float(info["reference_obstacle_penalty"]),
                    guard_penalty=float(info["reference_clearance_guard_penalty"]),
                    self_collision=bool(info["self_collision"]), plane_collision=bool(info["environment_collision"]),
                    reward=float(reward), goal_reward=float(info["r_goal"]),
                    obstacle_collision=bool(info["obstacle_collision"]), first_contact=first_contact,
                    clearance_reproduction_error=float(info["external_d_min"]) - ref["external_m"],
                    reward_reproduction_error=float(reward) - ref["reward"])
                case["steps"].append(record)
                obs, error = next_obs, float(info["goal_error_norm"])
                if info["obstacle_collision"] and not args.full_horizon:
                    break
            cases.append(case)
            print(f"startup audit {len(cases)}/{len(selected)} seed={seed} first_contact={case['steps'][-1]['step']}", flush=True)
    finally:
        env.close()
        probe.close()
    with output.open("x") as stream:
        json.dump(dict(checkpoint_step=2179072, batch_size=16,
                       note="Counterfactual geometries use ideal controller-integrated FK, not full physics rollouts.",
                       cases=cases), stream, default=native)
    print(output, flush=True)


if __name__ == "__main__":
    main()
