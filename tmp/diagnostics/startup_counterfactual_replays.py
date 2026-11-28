"""Five-step simulation-only controls for the 35 early collision seeds."""
from copy import deepcopy
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_dualzone80_30_w5_resume_to5m_seed11001"
OUT = RUN / "diagnostics/startup35_counterfactual_physics_step2179072.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint1-diagnostic", action="store_true")
    args = parser.parse_args()
    output = RUN / "diagnostics/startup35_joint1_physics_step2179072.json" if args.joint1_diagnostic else OUT
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    source = json.loads((RUN / "diagnostics/external_margin_sample64_and_allcollisions_step2179072.json").read_text())
    selected = [c for c in source["cases"] if any(s["obstacle_collision"] and s["step"] <= 5 for s in c["steps"])]
    payload = torch.load(RUN / "checkpoints/step_2179072.pt", map_location="cpu", weights_only=False)
    saved = deepcopy(payload["config"])
    saved["device"] = "cpu"
    saved["device_selection"]["print_summary"] = False
    fields = ("external_d_min", "goal_error_norm", "obstacle_collision", "environment_collision", "reference_near_penalty")
    results = []
    mode_groups = [("hold_joint1", "reverse_joint1", "residual_x2_joint1")] if args.joint1_diagnostic else [("policy", "residual_x2", "base_half", "zero"), ("no_smoothing",)]
    total_jobs = sum(len(modes) for modes in mode_groups) * len(selected)
    for modes in mode_groups:
        config = deepcopy(saved)
        if modes == ("no_smoothing",):
            config["thesis"]["joint_motion_controller"]["trajectory_smoothing"]["enabled"] = False
        jobs = [(mode, c) for mode in modes for c in selected]
        with ParallelThesisEnvPool(config, list(range(11001, 11017)), step_info_keys=fields) as pool:
            agent = ThesisPPOAgent(pool.observation_dim, pool.action_dim, config)
            agent.load_state_dict(payload["agent"])
            for offset in range(0, len(jobs), 16):
                batch = jobs[offset:offset + 16]
                count = len(batch)
                resets = pool.reset_many({i: dict(scene="static", terminate_on_success=False) for i in range(count)},
                                        seeds={i: c["seed"] for i, (_, c) in enumerate(batch)})
                obs = np.stack([resets[i][0] for i in range(count)])
                errors = np.asarray([resets[i][1]["goal_error_norm"] for i in range(count)], dtype=np.float32)
                records = [dict(mode=mode, seed=c["seed"], steps=[]) for mode, c in batch]
                def pad(a):
                    return a if count == 16 else np.concatenate([a, np.repeat(a[-1:], 16 - count, axis=0)])
                for step in range(1, 6):
                    base = agent.predict_base_actions(pad(obs))[:count]
                    contexts = pool.residual_safety_context_many({i: base[i] for i in range(count)})
                    context = np.stack([contexts[i] for i in range(count)]).astype(np.float32)
                    actions, _, _, policy = agent.act_for_deployment(pad(obs), pad(errors),
                        residual_safety_context=pad(context), residual_cutoff_position_m=.025)
                    actions = actions[:count].copy()
                    for i, (mode, _) in enumerate(batch):
                        if mode == "residual_x2":
                            actions[i] += policy["residual_authority"][i] * policy["residual_actions"][i]
                        elif mode == "base_half":
                            actions[i] -= .5 * policy["base_actions"][i]
                        elif mode == "zero":
                            actions[i] = 0.
                        elif mode == "hold_joint1":
                            actions[i, 0] = 0.
                        elif mode == "reverse_joint1":
                            actions[i, 0] = -actions[i, 0]
                        elif mode == "residual_x2_joint1":
                            actions[i, 0] += policy["residual_authority"][i] * policy["residual_actions"][i, 0]
                    stepped = pool.step_many({i: actions[i] for i in range(count)},
                                            base_clearance_changes={i: context[i] for i in range(count)})
                    next_obs, next_errors = [], []
                    for i in range(count):
                        ob, reward, _, _, _, info = stepped[i]
                        record = dict(step=step, external_m=float(info["external_d_min"]),
                                      obstacle_collision=bool(info["obstacle_collision"]),
                                      plane_collision=bool(info["environment_collision"]), reward=float(reward))
                        if batch[i][0] == "policy":
                            record["reference_reward_error"] = float(reward) - batch[i][1]["steps"][step - 1]["reward"]
                        records[i]["steps"].append(record)
                        next_obs.append(ob)
                        next_errors.append(info["goal_error_norm"])
                    obs, errors = np.stack(next_obs), np.asarray(next_errors, dtype=np.float32)
                results.extend(records)
                print(f"startup physics replay {len(results)}/{total_jobs}", flush=True)
    with output.open("x") as stream:
        json.dump(dict(checkpoint_step=2179072, horizon_steps=5, dt=.4,
                       note="Diagnostic only; all cases retain 10 deg/s speed and 20 deg/s^2 acceleration limits. No training changes.",
                       cases=results), stream)
    print(output, flush=True)


if __name__ == "__main__":
    main()
