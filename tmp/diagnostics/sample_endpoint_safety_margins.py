"""Read-only scene sampling to calibrate a proposed persistent safety penalty."""
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import torch

from analyze_five_collision_commands import CHECKPOINT, RUN, native
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv


def margins(env):
    external = env._obstacle_geometries()
    plane = env._plane_geometry()
    return {
        "external_min_m": float(min(np.min(g.distances[g.clearance_mask]) if g.clearance_mask is not None
                                      else np.min(g.distances) for g in external)),
        "external_slots_m": external[0].distances.copy(),
        "plane_min_m": float(np.min(plane.distances[plane.clearance_mask])),
        "plane_slots_m": plane.distances.copy(),
    }


def main():
    destination = RUN / "diagnostics/endpoint_safety_margins_100.json"
    if destination.exists():
        raise FileExistsError(destination)
    config = deepcopy(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["config"])
    config["device"] = "cpu"; config["device_selection"]["print_summary"] = False
    env = ThesisHomotopyEnv(config)
    rows = []
    try:
        for seed in range(41001, 41101):
            env.configure_episode("static", terminate_on_success=False)
            _, info = env.reset(seed=seed)
            initial = margins(env)
            env._set_joint_state(env.goal_joint_positions)
            goal = margins(env)
            rows.append({"seed": seed, "layout": info["obstacle_layout"],
                         "initial": initial, "goal_sampled_ik": goal})
            if len(rows) % 20 == 0:
                print("sampled", len(rows), flush=True)
    finally:
        env.close()
    stats = {"layouts": dict(Counter(row["layout"] for row in rows))}
    for state in ("initial", "goal_sampled_ik"):
        for kind in ("external_min_m", "plane_min_m"):
            values = np.array([row[state][kind] for row in rows])
            stats[f"{state}_{kind}"] = {"min_m": values.min(), "median_m": np.median(values),
                "p05_m": np.quantile(values, .05),
                "counts_below_mm": {str(mm): int((values < mm / 1000).sum()) for mm in (10, 20, 30, 50, 80)}}
    destination.write_text(json.dumps({"note": "100 env.reset scenes; goal is sampled IK, not the trained Base's terminal configuration; no Base-path scene rejection in this diagnostic",
        "stats": stats, "rows": rows}, default=native, indent=2), encoding="utf-8")
    print(json.dumps(stats, default=native, indent=2), flush=True)
    print("saved", destination)


if __name__ == "__main__":
    main()
