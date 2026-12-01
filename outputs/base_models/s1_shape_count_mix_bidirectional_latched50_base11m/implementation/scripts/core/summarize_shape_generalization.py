"""Summarize final-pose and collision outcomes, independent of strict env success."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

GROUPS = ("box", "cylinder", "sphere", "capsule", "mixed", "ellipsoid", "polyhedron")
POLYHEDRA = {"polyhedron_octahedron", "polyhedron_prism", "polyhedron_beveled"}


def summarize(directory: Path, groups=None) -> dict:
    result = {}
    for kind in (groups or [name for name in GROUPS if (directory / f"{name}.csv").exists()]):
        with (directory / f"{kind}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or any(int(row["obstacle_count"]) != 5 for row in rows):
            raise ValueError(f"{kind}: expected non-empty fixed-five-obstacle evaluation")
        expected = ({"box", "cylinder", "sphere", "capsule"} if kind == "mixed"
                    else POLYHEDRA if kind == "polyhedron" else {kind})
        for row in rows:
            shapes = row["obstacle_shapes"].split("|")
            if len(shapes) != 5 or not set(shapes) <= expected:
                raise ValueError(f"{kind}: unexpected native obstacle shapes {shapes}")
        final = [float(row["final_position_m"]) <= .005
                 and float(row["final_orientation_rad"]) <= .05 for row in rows]
        collision = [row["collision"].lower() in {"true", "1"} for row in rows]
        result[kind] = {
            "episodes": len(rows),
            "final_pose_pass": sum(final),
            "safe_final_pose_pass": sum(ok and not hit for ok, hit in zip(final, collision)),
            "collision": sum(collision),
            "collision_before_base_handoff": sum(row["collision_before_base_handoff"].lower() in {"true", "1"} for row in rows),
            "collision_after_base_handoff": sum(row["collision_after_base_handoff"].lower() in {"true", "1"} for row in rows),
            "mean_scene_sampling_time_s": sum(float(row["obstacle_sampling_time_s"]) for row in rows) / len(rows)
                if "obstacle_sampling_time_s" in rows[0] else None,
        }
        for name in ("final_pose_pass", "safe_final_pose_pass", "collision"):
            result[kind][f"{name}_rate"] = result[kind][name] / len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--groups", nargs="+", choices=GROUPS)
    args = parser.parse_args()
    report = summarize(args.directory, args.groups)
    if not report:
        parser.error("no completed shape evaluation groups found")
    output = args.directory / "summary.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"criteria": {"final_position_m_max": .005, "final_orientation_rad_max": .05,
                                "safe_requires_no_collision_in_entire_episode": True},
                   "groups": report}, stream, ensure_ascii=False, indent=2)
    print("shape       episodes  final pose   safe final   collision")
    for kind, row in report.items():
        print(f"{kind:10s} {row['episodes']:8d}  {row['final_pose_pass_rate']:9.1%}  "
              f"{row['safe_final_pose_pass_rate']:9.1%}  {row['collision_rate']:9.1%}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
