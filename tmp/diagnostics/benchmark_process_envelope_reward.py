"""Read-only frozen-policy reward/physics comparison and local step benchmark."""
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.reference_reaching import clearance_margin_penalty
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/ppo/s1_single_obb_margin30_only_input58_fresh3m_seed11001"
OUT = RUN / "diagnostics/process_envelope_reward_validation.json"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    payload = torch.load(RUN / "checkpoints/step_3000000.pt", map_location="cpu", weights_only=False)
    old = deepcopy(payload["config"])
    old["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    old["device_selection"]["print_summary"] = False
    current = deepcopy(old)
    current["thesis"]["reward"]["reference_clearance_process_minimum"] = True
    intended = load_config(ROOT / "configs/experiments/paper_s1_single_obb_margin30_process_finetune2m.yaml")
    assert intended["thesis"] == current["thesis"]
    envs = [ThesisHomotopyEnv(cfg) for cfg in (old, current)]
    agent = ThesisPPOAgent(envs[0].observation_space.shape[0], 6, current)
    load_policy_for_evaluation(agent, payload["agent"])
    optimizer_lrs = {
        name: payload["agent"][name]["param_groups"][0]["lr"]
        for name in ("actor_optimizer", "value_optimizer")
    }
    rows = []
    timings = [[], []]
    try:
        for seed in (41001, 41057):
            for env in envs:
                env.configure_episode("static", terminate_on_success=False)
            observations = [env.reset(seed=seed)[0] for env in envs]
            for decision in range(1, 26):
                np.testing.assert_array_equal(*observations)
                batch = np.repeat(observations[0][None], 8, axis=0)
                base = agent.predict_base_actions(batch)
                prediction = envs[0].base_clearance_changes(base[0])
                policy_obs = np.concatenate([batch, np.repeat(prediction[None], 8, axis=0)], axis=-1)
                actions, _, _, _ = agent.act(policy_obs, deterministic=True)
                results = []
                for index, env in enumerate(envs):
                    started = time.perf_counter()
                    results.append(env.step(actions[0], base_clearance_changes=prediction))
                    timings[index].append(time.perf_counter() - started)
                for a, b in zip(envs[0].robot.joint_state_exact(), envs[1].robot.joint_state_exact(), strict=True):
                    np.testing.assert_array_equal(a, b)
                observations = [result[0] for result in results]
                before, after = [result[-1] for result in results]
                minimum = after["process_envelope_minimum_m"]
                expected, _ = clearance_margin_penalty((minimum,), warning_distance=.08,
                    warning_weight=20., guard_distance=.03, guard_weight=80.,
                    warning_power=4., margin_only=True)
                assert np.isclose(after["reference_near_penalty"], expected)
                assert np.isclose(results[1][1], after["r_goal"] - expected - after["reference_collision_penalty"])
                assert after["controller_updates"] == 50 and after["executed_substeps"] == 96
                rows.append(dict(seed=seed, step=decision,
                    endpoint_gap_m=after["endpoint_envelope_minimum_m"], process_gap_m=minimum,
                    old_near=before["reference_near_penalty"], new_near=expected,
                    old_reward=results[0][1], new_reward=results[1][1],
                    below_margin_duration_s=after["process_envelope_below_margin_duration_s"]))
        report = dict(checkpoint=str(RUN / "checkpoints/step_3000000.pt"),
            steps_per_mode=len(rows), physics_and_observations_identical=True,
            source_optimizer_lrs=optimizer_lrs,
            mean_step_seconds=dict(endpoint=float(np.mean(timings[0])), process=float(np.mean(timings[1]))),
            median_step_seconds=dict(endpoint=float(np.median(timings[0])), process=float(np.median(timings[1]))),
            rows=rows)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    main()
