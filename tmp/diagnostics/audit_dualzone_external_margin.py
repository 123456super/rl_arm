"""Read-only paired replay: external envelope margins, not task precision."""
from collections import Counter
from copy import deepcopy
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_dualzone80_10_input58_fresh5m_seed11001"
EVAL = RUN / "deterministic_eval_step1318912_seed41001_1000_cutoff25.csv"
OUT = RUN / "diagnostics/external_margin_paired64_step1318912.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collision-handoff", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=RUN / "checkpoints/step_1318912.pt")
    parser.add_argument("--evaluation", type=Path, default=EVAL)
    parser.add_argument("--policy-only", action="store_true")
    parser.add_argument("--include-collision-cases", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (RUN / "diagnostics/collision_handoff_all96_step1318912.json" if args.collision_handoff else OUT)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    config["thesis"]["stage"] = "s1"
    selected, counts = [], Counter()
    with args.evaluation.open() as stream:
        source_rows = list(csv.DictReader(stream))
        for row in source_rows:
            layout = row["obstacle_layout"]
            if (row["collision"] == "True") if args.collision_handoff else (counts[layout] < 16):
                selected.append(row)
                counts[layout] += 1
    stratified_seeds = [int(row["seed"]) for row in selected]
    if args.include_collision_cases:
        selected_seeds = set(stratified_seeds)
        selected.extend(row for row in source_rows if row["collision"] == "True" and int(row["seed"]) not in selected_seeds)
    modes = ("policy",) if args.collision_handoff or args.policy_only else ("policy", "base")
    jobs = [(mode, row) for mode in modes for row in selected]
    fields = ("external_d_min", "goal_error_norm", "distance_body", "collision", "obstacle_collision", "self_collision", "environment_collision", "reference_near_penalty", "reference_obstacle_penalty", "reference_clearance_guard_penalty", "reference_collision_penalty", "r_goal")
    results = []
    with ParallelThesisEnvPool(config, list(range(11001, 11017)), step_info_keys=fields) as pool:
        agent = ThesisPPOAgent(pool.observation_dim, pool.action_dim, config)
        agent.load_state_dict(payload["agent"])
        for offset in range(0, len(jobs), 16):
            batch_jobs = jobs[offset:offset + 16]
            reset = pool.reset_many(
                {i: {"scene": "static", "terminate_on_success": False} for i in range(len(batch_jobs))},
                seeds={i: int(row["seed"]) for i, (_, row) in enumerate(batch_jobs)},
            )
            obs = np.stack([reset[i][0] for i in range(len(batch_jobs))])
            errs = np.array([reset[i][1]["goal_error_norm"] for i in range(len(batch_jobs))], dtype=np.float32)
            records = [dict(mode=mode, seed=int(row["seed"]), layout=row["obstacle_layout"],
                            initial_external_m=float(reset[i][1]["external_d_min"]), steps=[])
                       for i, (mode, row) in enumerate(batch_jobs)]
            for step in range(config["thesis"]["horizon"]):
                base = agent.predict_base_actions(obs)
                contexts = pool.residual_safety_context_many({i: base[i] for i in range(len(batch_jobs))})
                context = np.stack([contexts[i] for i in range(len(batch_jobs))]).astype(np.float32)
                action, _, _, policy = agent.act_for_deployment(
                    obs, errs, residual_safety_context=context, residual_cutoff_position_m=.025,
                )
                if batch_jobs[0][0] == "base":
                    action = base
                stepped = pool.step_many({i: action[i] for i in range(len(batch_jobs))},
                                         base_clearance_changes={i: context[i] for i in range(len(batch_jobs))})
                next_obs, next_errs = [], []
                for i in range(len(batch_jobs)):
                    ob, reward, _, _, _, info = stepped[i]
                    records[i]["steps"].append(dict(
                        step=step + 1, external_m=float(info["external_d_min"]),
                        residual_on=bool(policy["residual_authority"][i] > .5) if batch_jobs[i][0] == "policy" else False,
                        obstacle_collision=bool(info["obstacle_collision"]),
                        collision=bool(info["collision"]), self_collision=bool(info["self_collision"]),
                        plane_collision=bool(info["environment_collision"]),
                        reward=float(reward), near_penalty=float(info["reference_near_penalty"]),
                        safety_clearance_body_m=np.asarray(info["distance_body"]).tolist(),
                        warning_penalty=float(info["reference_obstacle_penalty"]),
                        guard_penalty=float(info["reference_clearance_guard_penalty"]),
                        collision_penalty=float(info["reference_collision_penalty"]),
                        goal_reward=float(info["r_goal"]),
                    ))
                    next_obs.append(ob)
                    next_errs.append(info["goal_error_norm"])
                obs, errs = np.stack(next_obs), np.asarray(next_errs, dtype=np.float32)
            for record, (_, original) in zip(records, batch_jobs):
                if record["mode"] == "policy":
                    record["return_reproduction_error"] = float(sum(s["reward"] for s in record["steps"]) - float(original["return"]))
                results.append(record)
            print(f"paired replay {len(results)}/{len(jobs)}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(dict(checkpoint_step=int(payload.get("global_step", payload.get("step", 0))),
                       sample=("all collision episodes from the 1000-seed evaluation" if args.collision_handoff else "first 16 fixed seeds per layout, plus all collisions if requested"),
                       stratified_seeds=stratified_seeds, checkpoint=str(args.checkpoint.resolve()), dt=.4,
                       distance="external OBB to robot envelopes at decision endpoints; excludes plane", cases=results), stream)
    print(output, flush=True)


if __name__ == "__main__":
    main()
