"""Full-horizon physical continuation tests after identical collision prefixes."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_dualzone80_30_w5_resume_to5m_seed11001"
OUT = RUN / "diagnostics/full_continuation_branches_seed41869_step2179072.json"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload = torch.load(RUN / "checkpoints/step_2179072.pt", map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    jobs = [("policy", 120, 1.), ("base_after12", 12, 0.), ("base_after20", 20, 0.),
            ("base_after30", 30, 0.), ("base_after60", 60, 0.),
            ("half_residual_after30", 30, .5), ("hold_after30", 30, None)]
    count = len(jobs)
    fields = ("goal_error_norm", "orientation_error_norm", "external_d_min", "distance_body", "ee_position",
              "r_goal", "reference_error", "reference_near_penalty", "reference_obstacle_penalty",
              "reference_clearance_guard_penalty", "reference_collision_penalty", "collision",
              "obstacle_collision", "environment_collision", "self_collision")
    records = [dict(mode=name, switch_after_step=switch, residual_scale=scale, steps=[]) for name, switch, scale in jobs]
    with ParallelThesisEnvPool(config, list(range(11001, 11001 + count)), step_info_keys=fields) as pool:
        agent = ThesisPPOAgent(pool.observation_dim, pool.action_dim, config)
        agent.load_state_dict(payload["agent"])
        resets = pool.reset_many({i: dict(scene="static", terminate_on_success=False) for i in range(count)},
                                seeds={i: 41869 for i in range(count)})
        obs = np.stack([resets[i][0] for i in range(count)])
        errors = np.asarray([resets[i][1]["goal_error_norm"] for i in range(count)], dtype=np.float32)
        def pad(a):
            return np.concatenate([a, np.repeat(a[-1:], 16 - count, axis=0)])
        for step in range(1, config["thesis"]["horizon"] + 1):
            base = agent.predict_base_actions(pad(obs))[:count]
            contexts = pool.residual_safety_context_many({i: base[i] for i in range(count)})
            context = np.stack([contexts[i] for i in range(count)]).astype(np.float32)
            action, _, _, policy = agent.act_for_deployment(pad(obs), pad(errors),
                residual_safety_context=pad(context), residual_cutoff_position_m=.025)
            action = action[:count].copy()
            for i, (_, switch, scale) in enumerate(jobs):
                if step > switch:
                    if scale is None:
                        action[i] = 0.
                    else:
                        action[i] = base[i] + scale * policy["residual_authority"][i] * policy["residual_actions"][i]
            results = pool.step_many({i: action[i] for i in range(count)},
                                    base_clearance_changes={i: context[i] for i in range(count)})
            next_obs, next_errors = [], []
            for i in range(count):
                ob, reward, _, _, _, info = results[i]
                converted = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
                records[i]["steps"].append(dict(step=step, reward=float(reward),
                    base=base[i].tolist(), residual=policy["residual_actions"][i].tolist(), action=action[i].tolist(),
                    actual_delta=(ob[:6] - obs[i, :6]).tolist(), residual_authority=float(policy["residual_authority"][i]),
                    **converted))
                next_obs.append(ob)
                next_errors.append(info["goal_error_norm"])
            obs, errors = np.stack(next_obs), np.asarray(next_errors, dtype=np.float32)
            if step % 20 == 0:
                print(f"seed41869 physical branches {step}/{config['thesis']['horizon']}", flush=True)
    with OUT.open("x") as stream:
        json.dump(dict(seed=41869, checkpoint_step=2179072, gamma=config["ppo"]["gamma"],
                       note="Same original prefix and controller, branch actions changed only after the indicated step. Diagnostic only.",
                       cases=records), stream)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
