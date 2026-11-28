"""Read-only policy diagnosis; never changes training or reward configuration.

JSON records keep endpoint and physical-substep envelope geometry distinct.
Saved-state branches reuse identical robot/controller/RNG state.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pybullet as p
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_scene_replay import StaticSceneReplay
from rl_risk_sac.tasks.reference_reaching import clearance_margin_penalty


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_margin30_only_input58_fresh3m_seed11001"
CHECKPOINT = RUN / "checkpoints/step_3000000.pt"
OUTPUT = RUN / "diagnostics/trajectory_reward_review_step3000000_v2.json"
SEEDS = (41001, 41057, 41238, 41002, 41003)


def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    return value


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(1)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    config["device_selection"]["print_summary"] = False
    # Only extend the diagnostic continuation. First 100 actions keep the
    # original observation, action and physical/reward contracts unchanged.
    config["thesis"]["horizon"] = 200
    env = ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], env.action_space.shape[0], config)
    load_policy_for_evaluation(agent, payload["agent"])
    original_events = env._collision_events
    link_names = {v: k for k, v in env._link_name_to_id.items()}
    state_ids = []
    audit = {}

    def cost(gap):
        params = env.reward_parameters
        return clearance_margin_penalty((gap,),
            warning_distance=params["reference_obstacle_threshold"],
            warning_weight=params["reference_obstacle_clearance_weight"],
            guard_distance=params["reference_clearance_guard_distance"],
            guard_weight=params["reference_clearance_guard_weight"],
            warning_power=params["reference_obstacle_clearance_power"],
            margin_only=params.get("reference_clearance_margin_only", False))[0]

    def collision_events():
        result = original_events()
        if not audit.get("active"):
            return result
        if audit["geometry"]:
            gaps = env._distance_only_safety_clearances()
            audit["gaps"].append(float(np.min(gaps)))
        if result["obstacle_collision"] or result["environment_collision"]:
            audit["contact_substeps"] += 1
            for point in p.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id):
                if point[8] > 0:
                    continue
                other = int(point[2])
                if other in env._obstacle_body_ids and int(point[3]) in env._collision_link_ids:
                    audit["links"].add(link_names.get(int(point[3]), str(point[3])))
                elif (other == env.mounting_plane_id
                        and int(point[3]) in env._collision_link_ids
                        and int(point[3]) not in env._mounting_plane_ignored_link_ids):
                    audit["plane_links"].add(link_names.get(int(point[3]), str(point[3])))
        return result

    env._collision_events = collision_events

    def snapshot(observation):
        sid = p.saveState(physicsClientId=env.client_id)
        state_ids.append(sid)
        return dict(id=sid, python=deepcopy({k: getattr(env, k) for k in StaticSceneReplay._FIELDS}),
            controller=deepcopy(env.motion_controller._state_snapshot()),
            rng=deepcopy(env.rng.bit_generator.state), observation=observation.copy())

    def restore(snap):
        audit["active"] = False
        p.restoreState(stateId=snap["id"], physicsClientId=env.client_id)
        for k, v in deepcopy(snap["python"]).items():
            setattr(env, k, v)
        env.motion_controller._restore_state(deepcopy(snap["controller"]))
        env.rng.bit_generator.state = deepcopy(snap["rng"])
        return snap["observation"].copy()

    def step(observation, base_only=False, measure_geometry=False):
        # Match the evaluator's batch-8 matrix shapes for both Base and PPO.
        raw = np.repeat(observation[None], 8, axis=0)
        base = agent.predict_base_actions(raw)
        changes = env.base_clearance_changes(base[0])
        prepared = np.concatenate([raw, np.repeat(changes[None], 8, axis=0)], axis=-1)
        actions, _, values, policy = agent.act_for_deployment(prepared, np.zeros(8, dtype=np.float32),
            residual_cutoff_position_m=None)
        base_action = policy["base_actions"][0].copy()
        residual = policy["residual_actions"][0].copy()
        action = base_action if base_only else actions[0]
        q0, _ = env.robot.joint_state_exact()
        start_gaps = env._distance_only_safety_clearances()
        previous_command_velocity = env.motion_controller.previous_velocity.copy()
        audit.clear()
        audit.update(active=True, geometry=measure_geometry, gaps=[], links=set(),
            plane_links=set(), contact_substeps=0)
        ob, reward, _, _, _, info = env.step(action, base_clearance_changes=changes)
        audit["active"] = False
        end_gaps = env._distance_only_safety_clearances()
        process = audit["gaps"]
        cosine = float(np.dot(base_action, residual) / max(
            np.linalg.norm(base_action) * np.linalg.norm(residual), 1e-15))
        q1, _ = env.robot.joint_state_exact()
        keys = ("r_goal", "reference_error", "reference_near_penalty",
            "reference_obstacle_penalty", "reference_clearance_guard_penalty",
            "reference_collision_penalty", "reference_obstacle_collision_penalty",
            "reference_environment_collision_penalty", "reference_self_collision_penalty",
            "collision", "obstacle_collision", "self_collision", "environment_collision",
            "joint_velocity_limiter_fraction", "joint_acceleration_limiter_fraction")
        row = dict(step=env.step_count, reward=float(reward),
            value_estimate=float(values[0]),
            position_mm=float(info["next_rho_position"])*1000,
            orientation_rad=float(info["next_rho_orientation"]),
            base_deg=np.rad2deg(base_action).tolist(), residual_deg=np.rad2deg(residual).tolist(),
            final_action_deg=np.rad2deg(action).tolist(), actual_delta_deg=np.rad2deg(q1-q0).tolist(),
            cosine=cosine, start_gaps_mm=(start_gaps*1000).tolist(),
            base_predicted_delta_mm=(changes*200).tolist(),
            base_predicted_gaps_mm=((start_gaps+changes*.2)*1000).tolist(),
            previous_controller_velocity_deg_s=np.rad2deg(previous_command_velocity).tolist(),
            all_commands_inside_position_deadband=bool(np.all(
                np.abs(action)<=env.motion_controller.position_tolerance)),
            end_gaps_mm=(end_gaps*1000).tolist(),
            process_min_mm=min(process)*1000 if process else None,
            process_under30_substeps=sum(g < .03 for g in process),
            process_samples=len(process),
            process_max_near_cost=max(map(cost, process)) if process else None,
            process_mean_near_cost=float(np.mean(list(map(cost, process)))) if process else None,
            contact_substeps=audit["contact_substeps"], contact_links=sorted(audit["links"]),
            plane_contact_links=sorted(audit["plane_links"]),
            **{k: info[k] for k in keys})
        assert abs(reward-(info["r_goal"]-info["reference_near_penalty"]
            -info["reference_collision_penalty"])) < 1e-8
        return ob, row

    records = []
    try:
        for seed in SEEDS:
            start = time.perf_counter()
            env.configure_episode("static", terminate_on_success=False)
            observation, info = env.reset(seed=seed)
            record = dict(seed=seed, layout=info["obstacle_layout"],
                goal=env.goal_position.tolist(), goal_joints=env.goal_joint_positions.tolist(),
                obstacle_positions=serialize(env.obstacle_positions),
                obstacle_half_extents=serialize(env.obstacle_half_extents_all)
                if hasattr(env, "obstacle_half_extents_all") else None,
                steps=[], branches=[])
            snapshots = {}
            for decision in range(1, 201):
                observation, row = step(observation, measure_geometry=seed in (41001,41057)
                    and (decision<=25 or decision in (100,101,200)))
                record["steps"].append(row)
                if "first_pose5" not in record and row["position_mm"]<=5 and row["orientation_rad"]<=.05:
                    record["first_pose5"] = decision
                    if decision<100:
                        snapshots["base_after_first_pose5"] = snapshot(observation)
                if decision==100:
                    snapshots["base_after100"] = snapshot(observation)
                if decision%50==0:
                    print(f'seed={seed} full step={decision} p={row["position_mm"]:.3f}mm '
                          f'near={row["reference_near_penalty"]:.3f} r={row["reward"]:.3f}', flush=True)
            for name, snap in snapshots.items():
                observation = restore(snap)
                branch = dict(name=name, starts_after=env.step_count, steps=[])
                for _ in range(min(60, 200-env.step_count)):
                    observation, row = step(observation, base_only=True,
                        measure_geometry=len(branch["steps"])<15)
                    branch["steps"].append(row)
                record["branches"].append(branch)
                if name=="base_after100":
                    observation = restore(snap)
                    pulse = dict(name="one_base_step_then_full_after100", starts_after=100, steps=[])
                    for j in range(60):
                        observation, row = step(observation, base_only=j==0, measure_geometry=False)
                        pulse["steps"].append(row)
                    record["branches"].append(pulse)
            for sid in state_ids:
                p.removeState(stateUniqueId=sid, physicsClientId=env.client_id)
            state_ids.clear()
            records.append(record)
            print(f'completed seed={seed} layout={record["layout"]} '
                  f'first_pose5={record.get("first_pose5")} elapsed={time.perf_counter()-start:.1f}s', flush=True)
    finally:
        env.close()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as stream:
        json.dump(serialize(dict(checkpoint=str(CHECKPOINT),
            checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
            policy_batch_size=8, diagnostic_horizon=200,
            training_horizon=payload["config"]["thesis"]["horizon"], records=records)), stream)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
