#!/usr/bin/env python3
"""Finish an existing fixed-seed suite using disjoint evaluation/producer CPUs."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SLOTS = [
    ([0, 6, 12, 18, 1, 7, 13, 19], [4, 10, 16, 22]),
    ([2, 8, 14, 20, 3, 9, 15, 21], [5, 11, 17, 23]),
    ([24, 30, 36, 42], [28, 34]),
    ([26, 32, 38, 44], [29, 35]),
]


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if stat[0] == "Z" else stat[19]
    except FileNotFoundError:
        return None


def command(out, manifest, scene, family, slot):
    foreground, background = SLOTS[slot]
    result = [
        sys.executable,
        "-u",
        "scripts/core/evaluate_thesis_ppo.py",
        "--checkpoint",
        manifest["motion_checkpoint"],
        "--rl-gate-checkpoint",
        manifest["gate_checkpoint"],
        "--config",
        manifest.get("evaluation_group_configs", {}).get(
            f"{scene}_{family}",
            (
                f"configs/mainline/evaluation/{family}.yaml"
                if family
                in {"clutter", "frame", "front_shelf", "top_box", "multi_shelf"}
                else f"outputs/base_models/s2_target_linear_structure_mix_rl_gate/configs/{family}.json"
            ),
        ),
        "--stage",
        "s1",
        "--scene",
        scene,
        "--episodes",
        str(manifest["episodes_per_group"]),
        "--num-envs",
        str(len(foreground)),
        "--cpu-ids",
        *map(str, foreground),
        "--reset-prefetch-cpu-ids",
        *map(str, background),
        "--reset-prefetch-capacity",
        str(24 if slot < 2 else 8),
        "--seed",
        str(manifest["seed_start"]),
        "--device",
        "cpu",
        "--progress-every",
        "100",
        "--output",
        str(out / f"{scene}_{family}.json"),
    ]
    if manifest.get("terminal_lqr_enabled", False):
        result.extend(["--terminal-lqr-config", manifest["terminal_lqr_config"]])
    if manifest.get('hardware_config'):
        result.extend(['--hardware-config', manifest['hardware_config']])
        result.extend(['--neural-steps', str(manifest.get('neural_steps', 100))])
    return result


def summarize(out, manifest):
    rows = []
    for scene in manifest["scenes"]:
        for family in manifest["families"]:
            path = out / f"{scene}_{family}.json"
            row = dict(scene=scene, family=family, completed=path.exists())
            if path.exists():
                report = json.loads(path.read_text())
                if report["episodes"] != manifest["episodes_per_group"] or report[
                    "episode_seeds"
                ] != list(
                    range(
                        manifest["seed_start"],
                        manifest["seed_start"] + manifest["episodes_per_group"],
                    )
                ):
                    raise ValueError(
                        f"completed report cohort differs from manifest: {path}"
                    )
                row.update(
                    episodes=report["episodes"],
                    task_success=report.get("task", {}).get(
                        "success_rate", report["rl_gate"]["final_hold_success_rate"]
                    ),
                    task_success_criterion=report.get("task", {}).get(
                        "success_criterion", "final_pose_hold_at_horizon"
                    ),
                    lqr_precision_success=(
                        report["terminal_lqr"]["precision_success_rate"]
                        if report.get("terminal_lqr")
                        else None
                    ),
                    collision=report["rates"]["collision"],
                    safe_final_5mm_005rad=report["rates"][
                        "safe_final_pose_5mm_0.05rad"
                    ],
                    safe_final_10mm_01rad=report["rates"][
                        "safe_final_pose_10mm_0.1rad"
                    ],
                    final_position_p95_m=report["metrics"]["final_position_m"][
                        "percentiles"
                    ]["95"],
                    final_orientation_p95_rad=report["metrics"][
                        "final_orientation_rad"
                    ]["percentiles"]["95"],
                    elapsed_s=report["elapsed_s"],
                )
            rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = out / "summary.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / "summary.csv")
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(rows, indent=2) + "\n")
    temporary.replace(out / "summary.json")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, choices=(2, 4), default=2)
    parser.add_argument(
        "--adopt-json",
        type=Path,
        help="Monitor existing evaluators without restarting their episodes.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    out = args.output_dir.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    tasks = [
        (scene, family)
        for scene in manifest["scenes"]
        for family in manifest["families"]
    ]
    if args.dry_run:
        print(
            json.dumps(
                [
                    dict(
                        scene=s,
                        family=f,
                        completed=(out / f"{s}_{f}.json").exists(),
                        command=command(out, manifest, s, f, 0),
                    )
                    for s, f in tasks
                ],
                indent=2,
            )
        )
        return
    cpus = [
        cpu for slot in SLOTS[: args.concurrency] for group in slot for cpu in group
    ]
    if len(set(cpus)) != len(cpus) or not set(cpus) <= set(os.sched_getaffinity(0)):
        parser.error("evaluation slots need distinct available logical CPU IDs")
    with (out / "remaining.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.wait_for_pid:
            identity = process_identity(args.wait_for_pid)
            print(
                f"[remaining] waiting for existing evaluator {args.wait_for_pid}",
                flush=True,
            )
            while (
                identity is not None and process_identity(args.wait_for_pid) == identity
            ):
                time.sleep(5)
        active, failures = {}, []
        if args.adopt_json:
            for item in json.loads(args.adopt_json.read_text())["groups"]:
                slot, pid = int(item["slot"]), int(item["pid"])
                scene, family = item["scene"], item["family"]
                if (
                    slot in active
                    or not 0 <= slot < args.concurrency
                    or (scene, family) not in tasks
                ):
                    raise ValueError("invalid adopted evaluation slot/group")
                expected = str(out / f"{scene}_{family}.json")
                cmdline = (
                    Path(f"/proc/{pid}/cmdline")
                    .read_bytes()
                    .replace(b"\0", b" ")
                    .decode()
                )
                if expected not in cmdline or "evaluate_thesis_ppo.py" not in cmdline:
                    raise ValueError(f"adopted PID {pid} does not match {expected}")
                active[slot] = AdoptedProcess(pid, Path(expected)), None, scene, family
                print(
                    f"[remaining] adopted {scene}_{family} pid={pid} slot={slot}",
                    flush=True,
                )
        adopted = {(scene, family) for _, _, scene, family in active.values()}
        queue, blocked = [], []
        for scene, family in tasks:
            if (scene, family) in adopted:
                continue
            path = out / f"{scene}_{family}.json"
            if path.exists():
                continue
            if (
                path.with_suffix(".partial.csv").exists()
                or path.with_suffix(".csv").exists()
            ):
                blocked.append(f"{scene}_{family}")
                continue  # Never overwrite a partially completed cohort.
            queue.append((scene, family))
        env = {
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        print(
            f"[remaining] pending={len(queue)} blocked_partials={blocked}", flush=True
        )
        try:
            while queue or active:
                for slot in range(args.concurrency):
                    if slot in active or not queue:
                        continue
                    scene, family = queue.pop(0)
                    log = (out / f"{scene}_{family}.optimized.log").open("x")
                    try:
                        process = subprocess.Popen(
                            command(out, manifest, scene, family, slot),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=env,
                        )
                    except BaseException:
                        log.close()
                        raise
                    active[slot] = process, log, scene, family
                    print(
                        f"[remaining] started {scene}_{family} pid={process.pid} slot={slot}",
                        flush=True,
                    )
                for slot, (process, log, scene, family) in list(active.items()):
                    status = process.poll()
                    if status is None:
                        continue
                    if log is not None:
                        log.close()
                    del active[slot]
                    if status:
                        failures.append(f"{scene}_{family}")
                    summarize(out, manifest)
                    print(
                        f"[remaining] finished {scene}_{family} exit={status}",
                        flush=True,
                    )
                if active:
                    time.sleep(5)
        finally:
            # On runner failure retain worker output; stop only its own evaluators.
            for process, log, _, _ in active.values():
                if isinstance(process, AdoptedProcess):
                    continue
                process.terminate()
                process.wait()
                log.close()
        summarize(out, manifest)
        print(
            f"[remaining] finished; failed={failures}; blocked_partials={blocked}",
            flush=True,
        )
        if failures or blocked:
            raise SystemExit(1)


class AdoptedProcess:
    """Non-child evaluator retained across a coordinator handoff."""

    def __init__(self, pid, output):
        self.pid, self.output = pid, output
        self.identity = process_identity(pid)

    def poll(self):
        if self.identity is not None and process_identity(self.pid) == self.identity:
            return None
        return 0 if self.output.exists() else 1


if __name__ == "__main__":
    main()
