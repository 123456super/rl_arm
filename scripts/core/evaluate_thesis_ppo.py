#!/usr/bin/env python3
"""Deterministically evaluate an S0, S1, or S2 thesis PPO checkpoint."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import json
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.parallel_thesis_env import ParallelThesisEnvPool
from rl_risk_sac.envs.generalization_scenes import SCENE_INFO_FIELDS, validate_scene_reference_actor
from rl_risk_sac.risk.switching import ReversibleRiskSwitch
from rl_risk_sac.risk.rl_gate import (
    GateEpisode, compose_gate_actions, load_gate_for_environment, stack_gate_features,
)
from rl_risk_sac.tasks.reference_reaching import (
    RESIDUAL_HANDOFF_CLEARANCE_BASE_M,
    RESIDUAL_HANDOFF_CLEARANCE_FULL_M,
    RESIDUAL_HANDOFF_GOAL_BASE_M,
    RESIDUAL_HANDOFF_GOAL_FULL_M,
    composition_saturation_penalty,
    residual_action_penalty,
    residual_handoff_authority,
    base_predicted_effective_clearance,
    base_predicted_envelope_clearances,
    compose_bidirectional_action,
    clearance_limited_residual_scale,
)
from rl_risk_sac.utils.config import deep_update, load_config
from rl_risk_sac.simulation.obstacle_primitives import (
    EVALUATION_GROUPS, OBSTACLE_KINDS, apply_evaluation_shape,
)
from rl_risk_sac.simulation import simulation_metadata, warn_checkpoint_engine


ROOT = Path(__file__).resolve().parents[2]


def load_evaluation_checkpoint(agent: ThesisPPOAgent, state: dict, **kwargs) -> str:
    """Load the stage's explicit policy/input contract without silent migration."""
    return load_policy_for_evaluation(agent, state, **kwargs)


def episode_contract(scene: str) -> dict[str, object]:
    return {"scene": scene, "terminate_on_success": False}


def append_episode_progress(stream, row: dict, writer=None):
    """Persist completed episodes even if a later reset or rollout fails."""
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    stream.flush()
    return writer


def failed_precision_cases(path: Path) -> list[dict[str, str]]:
    """Select the same final-pose failures, not a new random goal sample."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({int(row['seed']) for row in rows}) != len(rows):
        raise ValueError("paired evaluation requires nonempty unique source seeds")
    for row in rows:
        errors = [float(row['final_position_m']), float(row['final_orientation_rad'])]
        if not np.isfinite(errors).all() or min(errors) < 0:
            raise ValueError("paired source pose errors must be finite and nonnegative")
    failed = [row for row in rows if float(row['final_position_m']) > .005
              or float(row['final_orientation_rad']) > .05]
    if not failed or any(row['scene'] != 'static' for row in failed):
        raise ValueError("paired failures require at least one static-scene pose failure")
    return sorted(failed, key=lambda row: int(row['seed']))


def reset_paired_base_cases(pool, requests: dict, seeds: dict,
                            source_by_seed: dict) -> dict:
    """Recover each original static goal, then remove obstacles without resampling it."""
    original = pool.reset_many({i: episode_contract('static') for i in requests}, seeds=seeds)
    forced = {}
    goal_fields = ('goal_position', 'goal_quaternion', 'goal_joint_positions')
    for worker, (_, info) in original.items():
        source = source_by_seed[seeds[worker]]
        for current, archived in (('goal_error_norm', 'initial_position_m'),
                                  ('orientation_error_norm', 'initial_orientation_rad')):
            if not np.isclose(float(info[current]), float(source[archived]), atol=1.e-6, rtol=0):
                raise ValueError(f"source scene no longer reproduces seed {seeds[worker]}")
        forced[worker] = {**requests[worker], **{
            f'forced_{name}': np.asarray(info[name]).copy() for name in goal_fields}}
    resets = pool.reset_many(forced, seeds=seeds)
    for worker, (_, info) in resets.items():
        if int(info['obstacle_count']) != 0:
            raise RuntimeError("paired Base evaluation still contains external obstacles")
        for name in goal_fields:
            if not np.array_equal(info[name], original[worker][1][name]):
                raise RuntimeError(f"paired reset changed {name}")
    return resets


def evaluation_cpu_ids(config: dict, num_envs: int, override: list[int] | None) -> list[int] | None:
    """Choose worker affinity only; never modify saved physics/policy settings."""
    if override is not None:
        if len(override) != num_envs or len(set(override)) != num_envs:
            raise ValueError('--cpu-ids must contain one distinct CPU per environment')
        available = set(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
        if any(cpu < 0 or (available is not None and cpu not in available) for cpu in override):
            raise ValueError('--cpu-ids contains an unavailable CPU')
        return list(override)
    if config.get('train', {}).get('cpu_affinity', False):
        configured = config['train'].get('cpu_ids')
        if configured is not None and len(configured) >= num_envs:
            return [int(value) for value in configured[:num_envs]]
    return None


def scene_schedule(
    config: dict, stage: str, selection: str, episodes: int, seed: int,
) -> list[str]:
    if selection != "mixture":
        return [selection] * episodes
    probabilities = config["thesis"]["scene_mixture"][stage]
    scenes = tuple(probabilities)
    weights = np.asarray([probabilities[item] for item in scenes], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    return [str(item) for item in rng.choice(scenes, size=episodes, p=weights)]


def new_stats(info: dict) -> dict[str, object]:
    reference_error = float(
        0.5 * np.asarray(info["reference_point_distances"], dtype=np.float64).sum()
        + 0.25 * float(info["orientation_error_norm"])
    )
    return {
        "return": 0.0,
        **{key: info.get(key) for key in SCENE_INFO_FIELDS},
        "length": 0,
        "obstacle_count": int(info.get("obstacle_count", 0)),
        "dynamic_obstacle_count": int(info.get("dynamic_obstacle_count", 0)),
        "static_obstacle_count": int(info.get("static_obstacle_count", 0)),
        "obstacle_layout": str(info.get("obstacle_layout", "none")),
        "obstacle_shapes": "|".join(info.get("obstacle_shapes", ())),
        "scene_geometry_digest": str(info.get("scene_geometry_digest", "")),
        **{f"{kind}_obstacle_count": sum(item == kind for item in info.get("obstacle_shapes", ()))
           for kind in OBSTACLE_KINDS},
        "obstacle_sampling_time_s": float(info.get("obstacle_sampling_time_s", 0.)),
        "obstacle_sampling_proposals": int(info.get("obstacle_sampling_proposals", 0)),
        "scene_sampling_attempts": int(info.get("scene_sampling_attempts", 0)),
        "collision_before_base_handoff": False,
        "collision_after_base_handoff": False,
        "first_goal50_step": 0,
        "collision_after_goal50": False,
        "residual_active_after_goal50": False,
        "grounded_obstacle_count": int(info.get("grounded_obstacle_count", 0)),
        "suspended_obstacle_count": int(info.get("suspended_obstacle_count", 0)),
        "path_relevant_obstacle_count": int(
            info.get("path_relevant_obstacle_count", 0)
        ),
        "primary_obstacle_route_shape": str(
            info.get("primary_obstacle_route_shape", "none")
        ),
        "success": False,
        "collision": False,
        "obstacle_collision": False,
        "self_collision": False,
        "environment_collision": False,
        "joint_limit": False,
        "initial_position_m": float(info["goal_error_norm"]),
        "initial_orientation_rad": float(info["orientation_error_norm"]),
        "best_position_m": float(info["goal_error_norm"]),
        "best_orientation_rad": float(info["orientation_error_norm"]),
        "best_reference_error": reference_error,
        "first_pose5_step": 0,
        "first_base_handoff_step": 0,
        "residual_reactivation_count": 0,
        "_previous_residual_disabled": False,
        "position_at_best_reference_m": float(info["goal_error_norm"]),
        "orientation_at_best_reference_rad": float(info["orientation_error_norm"]),
        "action_abs_sum": 0.0,
        "action_abs_max": 0.0,
        "residual_penalty_sum": 0.0,
        "composition_penalty_sum": 0.0,
        "swept_d_min": float("inf"),
        "process_envelope_minimum_m": None,
        "endpoint_envelope_minimum_m": None,
        "process_envelope_violating_decisions": 0,
        "process_envelope_below_margin_duration_s": 0.0,
        "executed_substeps_min": 10**9,
        "joint_speed_peak_rad_s": 0.0,
        "joint_acceleration_peak_rad_s2": 0.0,
        "joint_jerk_peak_rad_s3": 0.0,
        "commanded_joint_jerk_peak_rad_s3": 0.0,
        "joint_jerk_rms_rad_s3_square_sum": 0.0,
        "commanded_joint_jerk_rms_rad_s3_square_sum": 0.0,
        "tcp_linear_speed_peak_m_s": 0.0,
        "tcp_angular_speed_peak_rad_s": 0.0,
        "joint_velocity_limiter_fraction_sum": 0.0,
        "joint_acceleration_limiter_fraction_sum": 0.0,
        "tcp_velocity_limiter_fraction_sum": 0.0,
        "joint_position_clip_fraction_sum": 0.0,
        "joint_position_clip_max_rad": 0.0,
        "residual_disabled_steps": 0,
        "residual_partial_steps": 0,
        "residual_authority_sum": 0.0,
        "tcp_path_penalty_sum": 0.0,
        "tcp_path_length_m": 0.0,
        "joint_path_length_rad": 0.0,
        "direct_tcp_distance_m": 0.0,
        "tcp_path_efficiency_ratio": 0.0,
        "route_lateral_min_m": 0.0,
        "route_lateral_max_m": 0.0,
        "route_vertical_deviation_min_m": 0.0,
        "route_vertical_deviation_max_m": 0.0,
        "selected_avoidance_route": "none",
    }


def metric(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "percentiles": {
            str(q): float(np.percentile(array, q))
            for q in (0, 5, 10, 25, 50, 75, 90, 95, 100)
        },
    }


def rates(rows: list[dict[str, object]]) -> dict[str, float]:
    collision = np.asarray([bool(row["collision"]) for row in rows], dtype=bool)
    pose10 = np.asarray([
        float(row["position_at_best_reference_m"]) <= 0.01
        and float(row["orientation_at_best_reference_rad"]) <= 0.10
        for row in rows
    ])
    pose5 = np.asarray([
        float(row["position_at_best_reference_m"]) <= 0.005
        and float(row["orientation_at_best_reference_rad"]) <= 0.05
        for row in rows
    ])
    final5 = np.asarray([float(row['final_position_m']) <= .005
                         and float(row['final_orientation_rad']) <= .05 for row in rows])
    final10 = np.asarray([float(row['final_position_m']) <= .01
                          and float(row['final_orientation_rad']) <= .10 for row in rows])
    return {
        "success": float(np.mean([bool(row["success"]) for row in rows])),
        "collision": float(collision.mean()),
        "obstacle_collision": float(np.mean([
            bool(row["obstacle_collision"]) for row in rows
        ])),
        "self_collision": float(np.mean([
            bool(row["self_collision"]) for row in rows
        ])),
        "environment_collision": float(np.mean([
            bool(row["environment_collision"]) for row in rows
        ])),
        "joint_limit": float(np.mean([bool(row["joint_limit"]) for row in rows])),
        "collision_free": float((~collision).mean()),
        "best_pose_10mm_0.1rad": float(pose10.mean()),
        "best_pose_5mm_0.05rad": float(pose5.mean()),
        "safe_pose_10mm_0.1rad": float((pose10 & ~collision).mean()),
        "safe_pose_5mm_0.05rad": float((pose5 & ~collision).mean()),
        'safe_final_pose_5mm_0.05rad': float((final5 & ~collision).mean()),
        'safe_final_pose_10mm_0.1rad': float((final10 & ~collision).mean()),
    }


def grouped_report(rows: list[dict[str, object]], key: str) -> dict[str, object]:
    result = {}
    for value in sorted({str(row[key]) for row in rows}):
        selected = [row for row in rows if str(row[key]) == value]
        result[value] = {
            "episodes": len(selected),
            "return": metric([float(row["return"]) for row in selected]),
            "best_position_m": metric([
                float(row["best_position_m"]) for row in selected
            ]),
            "best_orientation_rad": metric([
                float(row["best_orientation_rad"]) for row in selected
            ]),
            "tcp_path_efficiency_ratio": metric([
                float(row["tcp_path_efficiency_ratio"]) for row in selected
            ]),
            "rates": rates(selected),
        }
    return result


def bidirectional_parameters(args: argparse.Namespace) -> dict[str, float]:
    """One set of explicit evaluation settings for execution and provenance."""
    return dict(
        base_full_m=args.bidirectional_base_full_m,
        base_risk_m=args.bidirectional_base_risk_m,
        base_min_weight=args.bidirectional_base_min_weight,
        base_closing_full_m=args.bidirectional_base_closing_full_m,
        residual_full_m=args.clearance_residual_full_m,
        residual_limited_m=args.clearance_residual_limited_m,
        residual_base_ratio=args.clearance_residual_base_ratio,
        goal_start_m=args.clearance_residual_goal_start_m,
        goal_full_m=args.clearance_residual_goal_full_m,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument('--allow-stage-transfer', action='store_true',
                        help='Explicitly initialize S2 evaluation from compatible S1 weights; no training.')
    parser.add_argument(
        "--config", type=Path,
        help=(
            "Optional evaluation configuration applied after the checkpoint "
            "configuration; intended for controlled execution-layer ablations."
        ),
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print completed episode counts at this interval; 0 disables progress logs.")
    parser.add_argument('--cpu-ids', type=int, nargs='+',
                        help='Execution-only worker CPU affinity override, one CPU per environment.')
    parser.add_argument('--reset-prefetch-cpu-ids', type=int, nargs='+',
                        help='Independent background CPUs for exact fixed-seed target scene generation.')
    parser.add_argument('--reset-prefetch-capacity', type=int, default=24)
    parser.add_argument("--seed", type=int, default=41001)
    parser.add_argument("--stage", choices=("s0", "s1", "s2"))
    parser.add_argument(
        "--scene", choices=("mixture", "none", "static", "dynamic", "hybrid"),
        default="mixture",
    )
    parser.add_argument("--device")
    parser.add_argument("--static-obstacle-shape", choices=EVALUATION_GROUPS,
                        help="Native geometry; mixed retains the original four kinds; polyhedron samples three convex families. Static scenes only.")
    parser.add_argument('--base-only', action='store_true',
                        help='Execute only this checkpoint\'s frozen Base; never evaluate Residual.')
    parser.add_argument('--risk-mode', choices=('oracle', 'learned'),
                        help='Static reversible Base/complete-avoidance gate; replaces goal handoff.')
    parser.add_argument('--risk-horizon-s', type=float, default=4.0,
                        help='Total candidate-plus-frozen-backup label horizon.')
    parser.add_argument('--risk-checkpoint', type=Path,
                        help='Supervised risk estimator required by --risk-mode learned.')
    parser.add_argument('--risk-stability', action='store_true',
                        help='Immediate avoidance entry; consecutive safe release votes with optional hysteresis.')
    parser.add_argument('--risk-release-ratio', type=float, default=1.)
    parser.add_argument('--risk-release-safe-steps', type=int, default=2)
    parser.add_argument('--paired-failures-from', type=Path,
                        help='Select final 5mm/0.05rad failures from a static evaluation CSV, '
                             'reconstruct their exact goals, and test Base without obstacles.')
    parser.add_argument(
        "--residual-handoff-mode",
        choices=("full", "cutoff25", "latched25", "smooth", "bidirectional", "bidirectional_latched"),
        default="latched25",
        help=(
            "Residual control rule: full authority, reversible hard cutoff, "
            "one-way latched cutoff until episode reset, or "
            "the smooth goal-distance plus whole-arm-clearance handoff, or "
            "reversible prediction-aware bidirectional weights, optionally followed "
            "by a one-way pure-Base handoff (bidirectional_latched)."
        ),
    )
    parser.add_argument(
        "--residual-cutoff-position-m",
        type=float,
        default=0.025,
        help=(
            "Evaluation-only handoff to the frozen Base action whenever the "
            "current end-effector position error is at or below this distance "
            "(default: 0.025 m)."
        ),
    )
    parser.add_argument(
        "--no-residual-cutoff",
        action="store_const",
        const="full",
        dest="residual_handoff_mode",
        help="Disable the default 25 mm residual cutoff for an ablation run.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--clearance-residual-limit', action='store_true',
                        help='Evaluation-only Base-relative Residual cap in obstacle-clear states.')
    parser.add_argument('--clearance-residual-full-m', type=float, default=.05)
    parser.add_argument('--clearance-residual-limited-m', type=float, default=.08)
    parser.add_argument('--clearance-residual-base-ratio', type=float, default=.25)
    parser.add_argument('--clearance-residual-scope', choices=('global', 'near_goal'), default='global',
                        help='global reproduces the original ablation; near_goal limits only convergence.')
    parser.add_argument('--clearance-residual-goal-start-m', type=float, default=.10,
                        help='near_goal: no attenuation at or above this goal distance.')
    parser.add_argument('--clearance-residual-goal-full-m', type=float, default=.075,
                        help='near_goal: full clearance-based attenuation at or below this goal distance.')
    parser.add_argument('--bidirectional-base-full-m', type=float, default=.08,
                        help='bidirectional: no Base reduction when its predicted gaps are >= this distance.')
    parser.add_argument('--bidirectional-base-risk-m', type=float, default=.03,
                        help='bidirectional: maximum proximity weight at/below this predicted gap.')
    parser.add_argument('--bidirectional-base-min-weight', type=float, default=.25,
                        help='bidirectional: nonzero minimum Base weight.')
    parser.add_argument('--bidirectional-base-closing-full-m', type=float, default=.005,
                        help='bidirectional: maximum closing weight when Base shrinks a gap by this amount.')
    parser.add_argument('--rl-gate-checkpoint', type=Path,
                        help='Deterministic PPO gate: pure Base or full Base+Residual; replaces legacy handoffs.')
    parser.add_argument('--terminal-lqr', action='store_true',
                        help='Enable local LQR precision refinement after policy/gate selection.')
    parser.add_argument('--terminal-lqr-config', type=Path,
                        help='TerminalLQRSettings YAML; supplying it enables refinement.')
    args = parser.parse_args()
    from dataclasses import asdict
    from rl_risk_sac.envs.terminal_lqr import load_terminal_lqr_settings, LQR_INFO_KEYS
    lqr_settings = (load_terminal_lqr_settings(args.terminal_lqr_config)
                    if args.terminal_lqr or args.terminal_lqr_config else None)
    if args.reset_prefetch_cpu_ids:
        if (args.paired_failures_from or args.risk_mode or args.scene not in {'static', 'hybrid'}
                or args.reset_prefetch_capacity < max(args.num_envs, len(args.reset_prefetch_cpu_ids))):
            parser.error('reset prefetch requires static/hybrid target scenes, no paired/risk resets, '
                         'and capacity >= foreground/background worker counts')
    if args.rl_gate_checkpoint:
        if (args.risk_mode or args.risk_checkpoint or args.risk_stability or args.base_only
                or args.clearance_residual_limit or args.residual_handoff_mode not in {'latched25', 'full'}):
            parser.error('RL gate replaces risk classification and other handoff/composition mechanisms')
        args.residual_handoff_mode = 'full'
    if args.risk_stability:
        if args.risk_mode != 'learned':
            parser.error('--risk-stability requires --risk-mode learned')
        try:
            ReversibleRiskSwitch(args.risk_release_ratio, args.risk_release_safe_steps)
        except ValueError as error:
            parser.error(str(error))
    if args.risk_mode:
        if (args.base_only or args.clearance_residual_limit
                or args.residual_handoff_mode not in {'latched25', 'full'}):
            parser.error('risk mode replaces other action-composition/handoff mechanisms')
        if args.risk_mode == 'learned' and args.risk_checkpoint is None:
            parser.error('learned risk requires --risk-checkpoint')
        args.residual_handoff_mode = 'full'
    elif args.risk_checkpoint is not None:
        parser.error('--risk-checkpoint requires --risk-mode learned')
    bidirectional_latched = args.residual_handoff_mode == 'bidirectional_latched'
    bidirectional = args.residual_handoff_mode in {'bidirectional', 'bidirectional_latched'}
    if bidirectional:
        if args.base_only:
            parser.error('bidirectional mode requires Base + Residual, not --base-only')
        try:
            compose_bidirectional_action(
                np.zeros((1, 6)), np.zeros((1, 6)),
                np.full((1, 8), .2), np.full((1, 8), .2), np.array([.2]),
                residual_cutoff_position_m=(args.residual_cutoff_position_m
                                            if bidirectional_latched else None),
                **bidirectional_parameters(args),
            )
        except ValueError as error:
            parser.error(str(error))
    if args.clearance_residual_limit:
        if args.base_only or args.residual_handoff_mode != 'latched25':
            parser.error('--clearance-residual-limit requires latched25 and not --base-only')
        thresholds = [args.clearance_residual_full_m, args.clearance_residual_limited_m,
                      args.clearance_residual_base_ratio]
        if (not np.isfinite(thresholds).all() or not 0 <= thresholds[0] < thresholds[1]
                or not 0 <= thresholds[2] < 1):
            parser.error('clearance limiter requires 0 <= full < limited and 0 <= ratio < 1')
        if args.clearance_residual_scope == 'near_goal':
            goal_thresholds = [args.clearance_residual_goal_full_m, args.clearance_residual_goal_start_m]
            if (not np.isfinite(goal_thresholds).all()
                    or not args.residual_cutoff_position_m < goal_thresholds[0] < goal_thresholds[1]):
                parser.error('near_goal limiter requires cutoff < goal-full < goal-start')
    if args.episodes < 1 or args.num_envs < 1:
        parser.error("episodes and num-envs must be positive")
    if args.progress_every < 0:
        parser.error("progress-every must be non-negative")
    if args.paired_failures_from and (not args.base_only or args.scene != 'none'):
        parser.error('--paired-failures-from requires --base-only --scene none')
    if (
        args.residual_cutoff_position_m is not None
        and args.residual_cutoff_position_m <= 0.0
    ):
        parser.error("residual-cutoff-position-m must be positive")

    output = args.output.resolve()
    partial_output = output.with_suffix(".partial.csv")
    for existing in (output, output.with_suffix(".csv"), partial_output):
        if existing.exists():
            raise FileExistsError(existing)
    output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    warn_checkpoint_engine(payload)
    if not isinstance(payload, dict) or "config" not in payload:
        raise ValueError("checkpoint must contain its training config")
    saved_config = deepcopy(payload["config"])
    checkpoint_stage = str(
        payload.get("stage", saved_config["thesis"].get("stage", ""))
    ).lower()
    stage = args.stage or checkpoint_stage
    if stage not in {"s0", "s1", "s2"}:
        raise ValueError(f"invalid checkpoint stage {stage!r}")
    if args.risk_mode and (stage != 's1' or args.scene != 'static' or args.paired_failures_from):
        parser.error('risk gate v1 requires --stage s1 --scene static')
    if args.rl_gate_checkpoint and (stage != 's1' or args.paired_failures_from):
        parser.error('RL gate requires --stage s1 without paired-failure reconstruction')
    if bidirectional and stage == 's0':
        parser.error('bidirectional mode requires an S1/S2 Residual checkpoint')
    paired_cases = []
    if args.paired_failures_from is not None:
        if stage != 's1':
            parser.error('paired static failure reconstruction requires the original S1 checkpoint')
        paired_cases = failed_precision_cases(args.paired_failures_from.resolve())
        args.episodes = len(paired_cases)
        print(f'Paired Base-only evaluation: {args.episodes} failed cases; exact original goals; '
              'no external obstacles; original controller/horizon unchanged', flush=True)
    episode_seeds = ([int(row['seed']) for row in paired_cases] if paired_cases
                     else list(range(args.seed, args.seed + args.episodes)))
    source_by_seed = {int(row['seed']): row for row in paired_cases}
    # Every stage uses the central schema; experiment values come from the
    # checkpoint, including its LSTM configuration for S2.
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    deep_update(config, saved_config)
    if args.config is not None:
        deep_update(config, load_config(args.config.resolve()))
    if (args.rl_gate_checkpoint and args.scene != 'static'
            and not config['thesis'].get('target_dynamic', {}).get('enabled', False)):
        parser.error('dynamic RL gate evaluation requires the explicit target_dynamic configuration')
    if args.device:
        config["device"] = args.device
    config["seed"] = args.seed
    if args.static_obstacle_shape is not None:
        if args.scene != "static" or stage == "s0":
            parser.error("--static-obstacle-shape requires an S1/S2 --scene static evaluation")
        apply_evaluation_shape(config["thesis"], args.static_obstacle_shape)
    config["thesis"]["stage"] = stage
    config["thesis"]["simple_reaching_mode"] = stage == "s0"
    config["thesis"]["blocking_obstacle_mode"] = stage != "s0"
    scheduled_scenes = scene_schedule(
        config, stage, args.scene, args.episodes, args.seed
    )
    if args.reset_prefetch_cpu_ids:
        if not config['thesis'].get('target_scenes', {}).get('enabled', False):
            parser.error('reset prefetch requires target_scenes')
        background_cpus = args.reset_prefetch_cpu_ids
        if (len(set(background_cpus)) != len(background_cpus)
                or not set(background_cpus) <= set(os.sched_getaffinity(0))):
            parser.error('background CPU IDs must be distinct and available')
    if stage == "s0" and any(scene != "none" for scene in scheduled_scenes):
        raise ValueError("S0 evaluation supports only obstacle-free scenes")
    if any(scene in {"dynamic", "hybrid"} for scene in scheduled_scenes):
        prediction = config["thesis"]["dynamic_prediction"]
        if not prediction["enabled"] or not prediction["checkpoint"]:
            raise ValueError("dynamic evaluation requires an enabled LSTM checkpoint")

    from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
        ThesisHomotopyEnv,
    )

    if args.rl_gate_checkpoint:
        config['thesis']['terminate_on_collision'] = True
    template = ThesisHomotopyEnv(config)
    obs_dim = int(template.observation_space.shape[0])
    action_dim = int(template.action_space.shape[0])
    prediction_times = template.dynamic_prediction_times.tolist()
    plane_clearance_enabled = template._plane_clearance_enabled.copy()
    rl_gate, rl_gate_settings = (load_gate_for_environment(args.rl_gate_checkpoint, template, checkpoint)
                                 if args.rl_gate_checkpoint else (None, None))
    task_horizon = template.horizon
    template.close()
    agent = ThesisPPOAgent(obs_dim, action_dim, config)
    checkpoint_load_mode = load_evaluation_checkpoint(
        agent, payload["agent"] if "agent" in payload else payload,
        allow_stage_transfer=args.allow_stage_transfer,
    )
    checkpoint_step = int(payload.get('global_step', payload.get('step', 0)))
    # Training checkpoints also contain queued scenes and optimizer state.
    # The copied policy and the small report metadata are all evaluation needs.
    del payload
    import gc
    gc.collect()
    if os.name == 'posix':
        import ctypes
        trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
        if trim is not None:
            trim(0)
    validate_scene_reference_actor(agent, config)
    if (args.clearance_residual_limit or bidirectional) and not getattr(agent, 'base_clearance_prediction_enabled', False):
        parser.error('clearance weighting requires an S1/S2 checkpoint with eight Base predictions')

    cpu_ids = evaluation_cpu_ids(config, args.num_envs, args.cpu_ids)
    if args.reset_prefetch_cpu_ids and (cpu_ids is None or set(cpu_ids) & set(args.reset_prefetch_cpu_ids)):
        parser.error('prefetch needs explicit foreground CPUs disjoint from background CPUs')
    worker_seeds = [args.seed + index * 9973 for index in range(args.num_envs)]
    info_keys = (
        "collision", "obstacle_collision", "self_collision",
        "environment_collision", "joint_limit", "success",
        "obstacle_count", "obstacle_layout", "reference_error",
        "target_scene_entry_crossed",
        "next_rho_position", "next_rho_orientation", "timeout",
        "termination_reason", "d_min", "swept_d_min",
        "swept_clearance_queries", "goal_error_norm", "orientation_error_norm", "executed_substeps",
        "process_envelope_minimum_m", "endpoint_envelope_minimum_m",
        "process_envelope_below_margin_duration_s",
        "joint_speed_peak_rad_s", "joint_acceleration_peak_rad_s2",
        "joint_jerk_peak_rad_s3", "commanded_joint_jerk_peak_rad_s3",
        "joint_jerk_rms_rad_s3", "commanded_joint_jerk_rms_rad_s3",
        "tcp_linear_speed_peak_m_s", "tcp_angular_speed_peak_rad_s",
        "joint_velocity_limiter_fraction",
        "joint_acceleration_limiter_fraction",
        "tcp_velocity_limiter_fraction",
        "joint_position_clip_fraction", "joint_position_clip_max_rad",
        "reference_tcp_path_penalty", "tcp_path_length_m",
        "joint_path_length_rad", "direct_tcp_distance_m",
        "tcp_path_efficiency_ratio",
        "route_lateral_min_m", "route_lateral_max_m",
        "route_vertical_deviation_min_m",
        "route_vertical_deviation_max_m", "selected_avoidance_route",
    )
    rows: list[dict[str, object]] = []
    if lqr_settings is not None:
        info_keys += LQR_INFO_KEYS
    next_episode_id = 0
    active_episode_ids: dict[int, int] = {}
    observations = np.zeros((args.num_envs, obs_dim), dtype=np.float32)
    current_position_errors = np.full(args.num_envs, np.inf, dtype=np.float32)
    current_obstacle_clearances = np.full(args.num_envs, np.inf, dtype=np.float32)
    base_handoff_latched = np.zeros(args.num_envs, dtype=bool)
    risk_switches = [ReversibleRiskSwitch(args.risk_release_ratio, args.risk_release_safe_steps)
                     if args.risk_stability else None for _ in range(args.num_envs)]
    stats: dict[int, dict[str, object]] = {}
    rl_gate_episodes = {}
    reward_config = config["thesis"]["reward"]
    started = perf_counter()
    progress_writer = None
    print(f"[eval] completed episodes will be saved to {partial_output}", flush=True)
    prefetch_metrics = None
    with ExitStack() as stack:
        progress_stream = stack.enter_context(partial_output.open("x", newline="", encoding="utf-8"))
        pool = stack.enter_context(ParallelThesisEnvPool(
            config, worker_seeds, cpu_ids=cpu_ids, step_info_keys=info_keys))
        if lqr_settings is not None:
            pool.configure_terminal_lqr(asdict(lqr_settings))
        reset_pool = pool
        if args.reset_prefetch_cpu_ids:
            from rl_risk_sac.envs.evaluation_scene_prefetch import EvaluationScenePrefetch
            reset_pool = EvaluationScenePrefetch(pool, config, zip(scheduled_scenes, episode_seeds),
                cpu_ids=args.reset_prefetch_cpu_ids, capacity=args.reset_prefetch_capacity)
            stack.callback(reset_pool.close)
        risk_gate_contract = None
        if args.risk_mode:
            risk_gate_contract = pool.configure_static_risk(
                checkpoint, mode=args.risk_mode, horizon_s=args.risk_horizon_s,
                risk_checkpoint=args.risk_checkpoint.resolve() if args.risk_checkpoint else None,
            )
        requests = {}
        reset_seeds = {}
        initial_workers = min(args.num_envs, args.episodes)
        for worker in range(initial_workers):
            active_episode_ids[worker] = next_episode_id
            requests[worker] = episode_contract(scheduled_scenes[next_episode_id])
            reset_seeds[worker] = episode_seeds[next_episode_id]
            next_episode_id += 1
        resets = (reset_paired_base_cases(pool, requests, reset_seeds, source_by_seed)
                  if paired_cases else reset_pool.reset_many(requests, seeds=reset_seeds))
        for worker, (observation, info) in resets.items():
            observations[worker] = observation
            current_position_errors[worker] = float(info["goal_error_norm"])
            current_obstacle_clearances[worker] = float(info["d_min"])
            stats[worker] = new_stats(info)
            if rl_gate is not None:
                rl_gate_episodes[worker] = GateEpisode(observation, info, task_horizon, rl_gate_settings)

        while len(rows) < args.episodes:
            workers = tuple(active_episode_ids)
            batch_observations = observations[list(workers)]
            if not args.base_only:
                batch_observations = agent.prepare_observations(
                    batch_observations, pool, worker_indices=workers,
                )
            if args.base_only:
                actions = agent.predict_base_actions(batch_observations)
                policy = {'residual_actions': np.zeros_like(actions)}
                residual_authority = np.zeros(len(workers), dtype=np.float32)
            elif args.residual_handoff_mode in {"cutoff25", "latched25", "bidirectional", "bidirectional_latched"}:
                actions, _logp, _values, policy = agent.act_for_deployment(
                    batch_observations,
                    current_position_errors[list(workers)],
                    residual_cutoff_position_m=(None if bidirectional else args.residual_cutoff_position_m),
                    base_handoff_latched=(base_handoff_latched[list(workers)]
                                          if args.residual_handoff_mode == "latched25" else None),
                )
                residual_authority = policy["residual_authority"]
                if args.residual_handoff_mode == "latched25":
                    base_handoff_latched[list(workers)] = policy["base_handoff_latched"]
            elif args.residual_handoff_mode == 'full' and hasattr(agent, 'deterministic_candidates'):
                actions, policy = agent.deterministic_candidates(batch_observations)
            else:
                actions, _logp, _values, policy = agent.act(
                    batch_observations,
                    deterministic=True,
                )
            if not args.base_only and args.residual_handoff_mode == "full":
                residual_authority = np.ones(len(workers), dtype=np.float32)
            elif not args.base_only and args.residual_handoff_mode == "smooth":
                residual_authority = np.asarray([
                    residual_handoff_authority(
                        current_position_errors[worker],
                        current_obstacle_clearances[worker],
                    )
                    for worker in workers
                ], dtype=np.float32)
            if bidirectional:
                current_gaps, predicted_gaps = base_predicted_envelope_clearances(
                    batch_observations, max_obstacles=agent.max_obstacles,
                    feature_dim=agent.obstacle_feature_dim,
                    plane_clearance_enabled=(plane_clearance_enabled
                        if agent.mounting_plane_in_safety_set else None),
                )
                actions, base_weight, residual_authority, weighted_latch = compose_bidirectional_action(
                    policy['base_actions'], policy['residual_actions'],
                    current_gaps, predicted_gaps, current_position_errors[list(workers)],
                    residual_cutoff_position_m=(args.residual_cutoff_position_m
                                                if bidirectional_latched else None),
                    base_handoff_latched=(base_handoff_latched[list(workers)]
                                          if bidirectional_latched else None),
                    **bidirectional_parameters(args),
                )
                if bidirectional_latched:
                    base_handoff_latched[list(workers)] = weighted_latch
                for index, worker in enumerate(workers):
                    stat = stats[worker]
                    stat['base_weight_sum'] = stat.get('base_weight_sum', 0.) + float(base_weight[index])
                    stat['base_weight_min'] = min(stat.get('base_weight_min', 1.), float(base_weight[index]))
                    stat['base_limited_steps'] = stat.get('base_limited_steps', 0) + int(base_weight[index] < 1. - 1.e-7)
                    stat['bidirectional_effective_gap_min_m'] = min(
                        stat.get('bidirectional_effective_gap_min_m', float('inf')),
                        float(np.min(np.minimum(current_gaps[index], predicted_gaps[index]))),
                    )
            residual_disabled = residual_authority <= 1.0e-7
            residual_partial = (
                (residual_authority > 1.0e-7)
                & (residual_authority < 1.0 - 1.0e-7)
            )
            if args.residual_handoff_mode not in {"cutoff25", "latched25", "bidirectional", "bidirectional_latched"}:
                # Full and smooth are research ablations.  The deployment
                # contract above already composed the hard-cutoff actions.
                actions = actions.copy()
                actions -= (
                    (1.0 - residual_authority[:, None])
                    * policy["residual_actions"]
                )
            # Goal-handoff state was updated above, before risk attenuation.
            # A zero risk-limited Residual must never latch the goal handoff.
            if args.clearance_residual_limit:
                effective_gap = base_predicted_effective_clearance(
                    batch_observations, max_obstacles=agent.max_obstacles,
                    feature_dim=agent.obstacle_feature_dim,
                    plane_clearance_enabled=(plane_clearance_enabled
                        if agent.mounting_plane_in_safety_set else None),
                )
                gate_scale = clearance_limited_residual_scale(
                    policy['base_actions'], policy['residual_actions'], effective_gap,
                    full_m=args.clearance_residual_full_m,
                    limited_m=args.clearance_residual_limited_m,
                    safe_base_ratio=args.clearance_residual_base_ratio,
                    goal_distance_m=(current_position_errors[list(workers)]
                        if args.clearance_residual_scope == 'near_goal' else None),
                    goal_start_m=args.clearance_residual_goal_start_m,
                    goal_full_m=args.clearance_residual_goal_full_m,
                )
                actions = (policy['base_actions']
                           + (residual_authority * gate_scale)[:, None] * policy['residual_actions'])
                # Keep handoff counters separate from general attenuation.
                for index, worker in enumerate(workers):
                    stat = stats[worker]
                    stat.setdefault('clearance_limited_steps', 0)
                    stat.setdefault('clearance_scale_sum', 0.)
                    stat.setdefault('effective_clearance_min_m', float('inf'))
                    stat.setdefault('clearance_limited_goal_max_m', 0.)
                    stat['clearance_limited_steps'] += int(gate_scale[index] < 1. - 1.e-7
                                                           and not residual_disabled[index])
                    if gate_scale[index] < 1. - 1.e-7 and not residual_disabled[index]:
                        stat['clearance_limited_goal_max_m'] = max(
                            stat['clearance_limited_goal_max_m'], float(current_position_errors[worker]))
                    stat['clearance_scale_sum'] += float(gate_scale[index])
                    stat['effective_clearance_min_m'] = min(
                        stat['effective_clearance_min_m'], float(effective_gap[index]))
            risk_results = None
            if args.risk_mode:
                base_actions = agent.predict_base_actions(observations[list(workers)])
                risk_results = pool.assess_static_risk_many({
                    worker: base_actions[index] for index, worker in enumerate(workers)
                })
                for worker in workers:
                    risk = risk_results[worker]
                    risk['raw_risky'] = bool(risk['risky'])
                    if args.risk_stability:
                        risk['risky'] = risk_switches[worker].update(risk['score'], risk['threshold'])
                unsafe = {worker: actions[index] for index, worker in enumerate(workers)
                          if risk_results[worker]['risky']}
                backup_risks = pool.assess_static_risk_many(unsafe) if unsafe else {}
                for worker in workers:
                    risk_results[worker]['backup_risky'] = bool(backup_risks.get(worker, {}).get('risky', False))
                    risk_results[worker]['seconds'] += float(backup_risks.get(worker, {}).get('seconds', 0.))
                residual_authority = np.asarray([
                    float(risk_results[worker]['risky']) for worker in workers
                ], dtype=np.float32)
                actions = np.where(residual_authority[:, None] > 0, actions, base_actions)
                residual_disabled = residual_authority == 0
                residual_partial = np.zeros(len(workers), dtype=bool)
            if rl_gate is not None:
                base_actions = policy.get('base_actions')
                if base_actions is None:
                    base_actions = agent.predict_base_actions(observations[list(workers)])
                gate_inputs = pool.static_rl_gate_features_many({worker: dict(
                    base_action=base_actions[index], full_action=actions[index],
                    previous_mode=rl_gate_episodes[worker].previous_mode,
                    pose_hold=rl_gate_episodes[worker].hold, hold_steps=rl_gate_settings.final_hold_steps)
                    for index, worker in enumerate(workers)})
                gate_modes, gate_probabilities = rl_gate.select(stack_gate_features([gate_inputs[w] for w in workers]))
                actions = compose_gate_actions(base_actions, actions, gate_modes)
                residual_authority = gate_modes.astype(np.float32)
                residual_disabled = gate_modes == 0
                residual_partial = np.zeros(len(workers), dtype=bool)
            results = pool.step_many(
                {
                    worker: actions[index]
                    for index, worker in enumerate(workers)
                },
            )
            reset_requests = {}
            reset_seeds = {}
            for index, worker in enumerate(workers):
                observation, reward, _cost, terminated, truncated, info = results[worker]
                if lqr_settings is not None:
                    actions[index] = info['terminal_lqr_executed_action']
                    if info['terminal_lqr_active']:
                        residual_authority[index] = 0.
                        residual_disabled[index] = True
                error_before_step = float(current_position_errors[worker])
                observations[worker] = observation
                current_position_errors[worker] = float(info["goal_error_norm"])
                current_obstacle_clearances[worker] = float(info["d_min"])
                residual_penalty, _ = residual_action_penalty(
                    policy["residual_actions"][index] * (residual_authority[index] if args.risk_mode else 1.0),
                    float(info["goal_error_norm"]),
                    float(info["d_min"]),
                    penalty_weight=float(reward_config["reference_residual_penalty_weight"]),
                    goal_start_m=float(reward_config["reference_residual_penalty_goal_start_m"]),
                    goal_full_m=float(reward_config["reference_residual_penalty_goal_full_m"]),
                    clearance_start_m=float(reward_config["reference_residual_penalty_clearance_start_m"]),
                    clearance_full_m=float(reward_config["reference_residual_penalty_clearance_full_m"]),
                )
                composition_penalty, _ = composition_saturation_penalty(
                    actions[index],
                    float(config["thesis"]["joint_delta_limit_rad"]),
                    penalty_weight=float(reward_config.get(
                        "reference_composition_saturation_weight", 0.0
                    )),
                )
                adjusted_reward = (
                    float(reward) - residual_penalty - composition_penalty
                )
                stat = stats[worker]
                if lqr_settings is not None:
                    stat['terminal_lqr_steps'] = stat.get('terminal_lqr_steps', 0)+int(info['terminal_lqr_active'])
                    stat['terminal_lqr_total_seconds'] = stat.get('terminal_lqr_total_seconds', 0.)+info['terminal_lqr_seconds']
                if stat.get('target_scene_family') is not None:
                    stat['target_scene_entry_crossed'] = bool(info.get('target_scene_entry_crossed', False))
                if rl_gate is not None:
                    adjusted_reward, gate_done, gate_task = rl_gate_episodes[worker].advance(
                        observation, info, int(gate_modes[index]),
                        external_control=bool(info.get('terminal_lqr_active', False)))
                    terminated = bool(terminated or gate_done)
                    if gate_task['failure']:
                        info = {**info, 'termination_reason': 'rl_gate_failure'}
                    tracker = rl_gate_episodes[worker]
                    stat['rl_gate_switches'] = tracker.switches
                    stat['rl_gate_final_hold'] = tracker.hold
                    stat['rl_gate_task_success'] = gate_task['success']
                    stat['rl_gate_probability_sum'] = stat.get('rl_gate_probability_sum', 0.) + float(gate_probabilities[index])
                if risk_results is not None:
                    risk = risk_results[worker]
                    backup = bool(risk['risky'])
                    previous = stat.get('_risk_previous_backup')
                    stat['risk_switches'] = stat.get('risk_switches', 0) + int(previous is not None and previous != backup)
                    stat['_risk_previous_backup'] = backup
                    stat['risk_backup_steps'] = stat.get('risk_backup_steps', 0) + int(backup)
                    stat['risk_base_steps'] = stat.get('risk_base_steps', 0) + int(not backup)
                    stat['risk_score_sum'] = stat.get('risk_score_sum', 0.) + float(risk['score'])
                    stat['risk_query_seconds'] = stat.get('risk_query_seconds', 0.) + float(risk['seconds'])
                    stat['risk_both_risky_steps'] = stat.get('risk_both_risky_steps', 0) + int(risk['raw_risky'] and risk['backup_risky'])
                    stat['risk_raw_base_risky_steps'] = stat.get('risk_raw_base_risky_steps', 0) + int(risk['raw_risky'])
                    stat['risk_stability_hold_steps'] = stat.get('risk_stability_hold_steps', 0) + int(backup and not risk['raw_risky'])
                stat["return"] = float(stat["return"]) + adjusted_reward
                stat["length"] = int(stat["length"]) + 1
                # Same position threshold for both modes, independent of their latch behavior.
                if error_before_step <= .05 and not stat['first_goal50_step']:
                    stat['first_goal50_step'] = int(stat['length'])
                if stat['first_goal50_step']:
                    stat['collision_after_goal50'] |= bool(info['collision'])
                    stat['residual_active_after_goal50'] |= bool(residual_authority[index] > 1.e-7)
                handoff_now = (bool(base_handoff_latched[worker]) if bidirectional_latched
                               else not bidirectional and bool(residual_disabled[index]))
                if info["collision"]:
                    stat["collision_after_base_handoff" if handoff_now else "collision_before_base_handoff"] = True
                if handoff_now and not stat["first_base_handoff_step"]:
                    stat["first_base_handoff_step"] = int(stat["length"])
                if stat["_previous_residual_disabled"] and not residual_disabled[index]:
                    stat["residual_reactivation_count"] += 1
                stat["_previous_residual_disabled"] = bool(residual_disabled[index])
                stat["residual_disabled_steps"] = (
                    int(stat["residual_disabled_steps"])
                    + int(residual_disabled[index])
                )
                stat["residual_partial_steps"] = (
                    int(stat["residual_partial_steps"])
                    + int(residual_partial[index])
                )
                stat["residual_authority_sum"] = (
                    float(stat["residual_authority_sum"])
                    + float(residual_authority[index])
                )
                stat["residual_penalty_sum"] = (
                    float(stat["residual_penalty_sum"]) + residual_penalty
                )
                stat["composition_penalty_sum"] = (
                    float(stat["composition_penalty_sum"])
                    + composition_penalty
                )
                stat["swept_d_min"] = min(
                    float(stat["swept_d_min"]),
                    float(info.get("swept_d_min", np.inf)),
                )
                for key in ("process_envelope_minimum_m", "endpoint_envelope_minimum_m"):
                    value = info.get(key)
                    if value is not None:
                        previous = stat[key]
                        stat[key] = float(value) if previous is None else min(float(previous), float(value))
                process_gap = info.get("process_envelope_minimum_m")
                stat["process_envelope_violating_decisions"] = (
                    int(stat["process_envelope_violating_decisions"]) + int(
                        process_gap is not None and process_gap < float(reward_config["reference_clearance_guard_distance_m"])
                    )
                )
                stat["process_envelope_below_margin_duration_s"] = (
                    float(stat["process_envelope_below_margin_duration_s"])
                    + float(info.get("process_envelope_below_margin_duration_s", 0.0))
                )
                stat["tcp_path_penalty_sum"] = (
                    float(stat["tcp_path_penalty_sum"])
                    + float(info.get("reference_tcp_path_penalty", 0.0))
                )
                for key in (
                    "tcp_path_length_m", "joint_path_length_rad",
                    "direct_tcp_distance_m", "tcp_path_efficiency_ratio",
                    "route_lateral_min_m", "route_lateral_max_m",
                    "route_vertical_deviation_min_m",
                    "route_vertical_deviation_max_m",
                ):
                    stat[key] = float(info.get(key, stat[key]))
                stat["selected_avoidance_route"] = str(info.get(
                    "selected_avoidance_route",
                    stat["selected_avoidance_route"],
                ))
                stat["executed_substeps_min"] = min(
                    int(stat["executed_substeps_min"]), int(info["executed_substeps"])
                )
                for key in (
                    "joint_speed_peak_rad_s",
                    "joint_acceleration_peak_rad_s2",
                    "joint_jerk_peak_rad_s3",
                    "commanded_joint_jerk_peak_rad_s3",
                    "tcp_linear_speed_peak_m_s",
                    "tcp_angular_speed_peak_rad_s",
                ):
                    stat[key] = max(float(stat[key]), float(info[key]))
                for key in (
                    "joint_jerk_rms_rad_s3",
                    "commanded_joint_jerk_rms_rad_s3",
                ):
                    stat[f"{key}_square_sum"] = (
                        float(stat[f"{key}_square_sum"])
                        + float(info[key]) ** 2
                    )
                for key in (
                    "joint_velocity_limiter_fraction",
                    "joint_acceleration_limiter_fraction",
                    "tcp_velocity_limiter_fraction",
                    "joint_position_clip_fraction",
                ):
                    stat[f"{key}_sum"] = float(stat[f"{key}_sum"]) + float(info[key])
                stat["joint_position_clip_max_rad"] = max(
                    float(stat["joint_position_clip_max_rad"]),
                    float(info["joint_position_clip_max_rad"]),
                )
                for key in (
                    "collision", "obstacle_collision", "self_collision",
                    "environment_collision", "joint_limit", "success",
                ):
                    stat[key] = bool(stat[key]) or bool(info[key])
                position = float(info["next_rho_position"])
                orientation = float(info["next_rho_orientation"])
                reference = float(info["reference_error"])
                if (
                    int(stat["first_pose5_step"]) == 0
                    and position <= 0.005
                    and orientation <= 0.05
                ):
                    stat["first_pose5_step"] = int(stat["length"])
                stat["best_position_m"] = min(float(stat["best_position_m"]), position)
                stat["best_orientation_rad"] = min(
                    float(stat["best_orientation_rad"]), orientation
                )
                if reference < float(stat["best_reference_error"]):
                    stat["best_reference_error"] = reference
                    stat["position_at_best_reference_m"] = position
                    stat["orientation_at_best_reference_rad"] = orientation
                stat["action_abs_sum"] = float(stat["action_abs_sum"]) + float(
                    np.mean(np.abs(actions[index]))
                )
                stat["action_abs_max"] = max(
                    float(stat["action_abs_max"]),
                    float(np.max(np.abs(actions[index]))),
                )
                if terminated or truncated:
                    episode_id = active_episode_ids.pop(worker)
                    for key in (
                        "joint_jerk_rms_rad_s3",
                        "commanded_joint_jerk_rms_rad_s3",
                    ):
                        stat[key] = float(np.sqrt(
                            float(stat.pop(f"{key}_square_sum"))
                            / int(stat["length"])
                        ))
                    first_pose5_step = int(stat["first_pose5_step"])
                    stat["first_pose5_time_s"] = (
                        first_pose5_step * float(config["thesis"]["control_dt"])
                        if first_pose5_step > 0 else ""
                    )
                    for key in (
                        "joint_velocity_limiter_fraction",
                        "joint_acceleration_limiter_fraction",
                        "tcp_velocity_limiter_fraction",
                        "joint_position_clip_fraction",
                    ):
                        stat[key] = float(stat.pop(f"{key}_sum")) / int(stat["length"])
                    stat["residual_disabled_fraction"] = (
                        int(stat.pop("residual_disabled_steps"))
                        / int(stat["length"])
                    )
                    stat["residual_partial_fraction"] = (
                        int(stat.pop("residual_partial_steps"))
                        / int(stat["length"])
                    )
                    stat["residual_authority_mean"] = (
                        float(stat.pop("residual_authority_sum"))
                        / int(stat["length"])
                    )
                    if bidirectional:
                        stat['base_weight_mean'] = stat.pop('base_weight_sum') / int(stat['length'])
                        stat['base_limited_fraction'] = stat.pop('base_limited_steps') / int(stat['length'])
                    if rl_gate is not None:
                        stat['rl_gate_avoidance_probability_mean'] = stat.pop('rl_gate_probability_sum') / int(stat['length'])
                    if lqr_settings is not None:
                        stat.update({key: info[key] for key in LQR_INFO_KEYS
                                     if key != 'terminal_lqr_executed_action'})
                        stat['terminal_lqr_precision_success'] = bool(
                            info['terminal_lqr_precision_success'] and not stat['collision']
                            and not stat['joint_limit'])
                    stat.pop("_previous_residual_disabled")
                    stat.pop('_risk_previous_backup', None)
                    rows.append({
                        "episode": episode_id + 1,
                        "seed": episode_seeds[episode_id],
                        "scene": scheduled_scenes[episode_id],
                        **stat,
                        "mean_abs_action": float(stat["action_abs_sum"]) / int(stat["length"]),
                        "final_position_m": position,
                        "final_orientation_rad": orientation,
                        "final_reference_error": reference,
                        "termination_reason": info["termination_reason"],
                        **({
                            'paired_source_layout': paired_cases[episode_id]['obstacle_layout'],
                            'paired_source_final_position_m': float(paired_cases[episode_id]['final_position_m']),
                            'paired_source_final_orientation_rad': float(paired_cases[episode_id]['final_orientation_rad']),
                            'paired_source_collision': paired_cases[episode_id]['collision'] == 'True',
                        } if paired_cases else {}),
                    })
                    progress_writer = append_episode_progress(
                        progress_stream, rows[-1], progress_writer,
                    )
                    if args.progress_every and (len(rows) % args.progress_every == 0 or len(rows) == args.episodes):
                        safe_count = sum(
                            float(row["final_position_m"]) <= .005
                            and float(row["final_orientation_rad"]) <= .05
                            and not bool(row["collision"]) for row in rows)
                        print(f"[eval] completed={len(rows)}/{args.episodes} "
                              f"safe_final={safe_count}/{len(rows)} "
                              f"elapsed_s={perf_counter() - started:.1f}", flush=True)
                    if next_episode_id < args.episodes:
                        active_episode_ids[worker] = next_episode_id
                        reset_requests[worker] = episode_contract(
                            scheduled_scenes[next_episode_id]
                        )
                        reset_seeds[worker] = episode_seeds[next_episode_id]
                        next_episode_id += 1
            if reset_requests:
                resets = (reset_paired_base_cases(pool, reset_requests, reset_seeds, source_by_seed)
                          if paired_cases else reset_pool.reset_many(reset_requests, seeds=reset_seeds))
                for worker, (observation, info) in resets.items():
                    observations[worker] = observation
                    current_position_errors[worker] = float(info["goal_error_norm"])
                    current_obstacle_clearances[worker] = float(info["d_min"])
                    stats[worker] = new_stats(info)
                    if rl_gate is not None:
                        rl_gate_episodes[worker] = GateEpisode(observation, info, task_horizon, rl_gate_settings)
                    base_handoff_latched[worker] = False
                    if risk_switches[worker] is not None:
                        risk_switches[worker].reset()

        if args.reset_prefetch_cpu_ids:
            prefetch_metrics = reset_pool.metrics()

    rows.sort(key=lambda row: int(row["episode"]))
    numeric_columns = (
        "return", "initial_position_m", "initial_orientation_rad",
        "best_position_m", "best_orientation_rad", "best_reference_error",
        "position_at_best_reference_m", "orientation_at_best_reference_rad",
        "final_position_m", "final_orientation_rad", "final_reference_error",
        "mean_abs_action", "action_abs_max", "residual_penalty_sum",
        "composition_penalty_sum",
        "swept_d_min",
        "tcp_path_penalty_sum", "tcp_path_length_m",
        "joint_path_length_rad", "direct_tcp_distance_m",
        "tcp_path_efficiency_ratio",
        "route_lateral_min_m", "route_lateral_max_m",
        "route_vertical_deviation_min_m",
        "route_vertical_deviation_max_m",
        "executed_substeps_min",
        "joint_speed_peak_rad_s", "joint_acceleration_peak_rad_s2",
        "joint_jerk_peak_rad_s3", "commanded_joint_jerk_peak_rad_s3",
        "joint_jerk_rms_rad_s3", "commanded_joint_jerk_rms_rad_s3",
        "tcp_linear_speed_peak_m_s", "tcp_angular_speed_peak_rad_s",
        "joint_velocity_limiter_fraction",
        "joint_acceleration_limiter_fraction",
        "tcp_velocity_limiter_fraction",
        "joint_position_clip_fraction", "joint_position_clip_max_rad",
        "residual_disabled_fraction",
        "residual_partial_fraction", "residual_authority_mean",
        "first_base_handoff_step", "residual_reactivation_count",
    )
    if reward_config.get("reference_clearance_process_minimum", False):
        numeric_columns += (
            "process_envelope_minimum_m", "endpoint_envelope_minimum_m",
            "process_envelope_violating_decisions", "process_envelope_below_margin_duration_s",
        )
    if args.clearance_residual_limit:
        numeric_columns += ('clearance_limited_steps', 'clearance_scale_sum',
                            'effective_clearance_min_m', 'clearance_limited_goal_max_m')
    if rl_gate is not None:
        numeric_columns += ('rl_gate_switches', 'rl_gate_final_hold', 'rl_gate_avoidance_probability_mean')
    if bidirectional:
        numeric_columns += ('base_weight_mean', 'base_weight_min', 'base_limited_fraction',
                            'bidirectional_effective_gap_min_m')
    pose5_arrival_times = [
        float(row["first_pose5_time_s"])
        for row in rows if int(row["first_pose5_step"]) > 0
    ]
    report = {
        "kind": "deterministic_thesis_ppo_evaluation",
        "terminal_lqr": (dict(settings=asdict(lqr_settings),
            mode='local_numerical_lqr_with_causal_constant_velocity_preview',
            precision_success_rate=float(np.mean([r['terminal_lqr_precision_success'] for r in rows])))
            if lqr_settings is not None else None,
        "simulation": simulation_metadata(config),
        "stage": stage,
        "scene_selection": args.scene,
        "episodes": args.episodes,
        "elapsed_s": perf_counter() - started,
        "evaluation_execution": dict(cpu_ids=cpu_ids,
            reset_prefetch_cpu_ids=args.reset_prefetch_cpu_ids,
            reset_prefetch=prefetch_metrics,
            deterministic_actor_only=(not args.base_only and args.residual_handoff_mode == 'full'
                                      and hasattr(agent, 'deterministic_candidates'))),
        "seed_base": args.seed,
        "episode_seeds": episode_seeds,
        "base_only": args.base_only,
        "paired_failures_from": str(args.paired_failures_from.resolve()) if paired_cases else None,
        "paired_goal_reconstruction": bool(paired_cases),
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step,
        "checkpoint_load_mode": checkpoint_load_mode,
        "dynamic_prediction": {
            'enabled': bool(config['thesis']['dynamic_prediction']['enabled']),
            'checkpoint': config['thesis']['dynamic_prediction']['checkpoint'],
            'horizon_times_s': prediction_times,
            'margin_m': config['thesis']['dynamic_prediction']['margin_m'],
            'obstacle_speed_m_s': config['thesis']['obstacle_speed'],
            'endpoint_clearance_scope': config['thesis'].get('dynamic_endpoint_clearance_scope', 'full_path'),
        },
        "goal50_phase": {
            'entered_episodes': sum(bool(row['first_goal50_step']) for row in rows),
            'collision_after_entering_episodes': sum(bool(row['collision_after_goal50']) for row in rows),
            'residual_active_after_entering_episodes': sum(bool(row['residual_active_after_goal50']) for row in rows),
        },
        "network_type": type(agent).__name__,
        "environment_observation_dim": agent.environment_obs_dim,
        "actor_input_dim": agent.actor[0].in_features,
        "critic_input_dim": agent.value[0].in_features,
        "residual_handoff_mode": ('rl_gate' if rl_gate is not None else 'risk_' + args.risk_mode if args.risk_mode else
                                  'base_only' if args.base_only else args.residual_handoff_mode),
        "rl_gate": dict(checkpoint=str(args.rl_gate_checkpoint.resolve()),
                        contract=rl_gate.payload['contract'], deterministic=True,
                        preference_is_risk_probability=False, permanent_handoff=False,
                        final_hold_success_rate=float(np.mean([r['rl_gate_task_success'] for r in rows])))
                        if rl_gate is not None else None,
        "risk_gate": dict(mode=args.risk_mode, checkpoint=str(args.risk_checkpoint) if args.risk_checkpoint else None,
                          contract=risk_gate_contract, permanent_handoff=False,
                          stability=dict(enabled=args.risk_stability,
                                         release_ratio=args.risk_release_ratio,
                                         release_safe_steps=args.risk_release_safe_steps),
                          safety_guarantee=False) if args.risk_mode else None,
        "base_handoff_until_episode_end": not args.base_only and args.residual_handoff_mode in {"latched25", "bidirectional_latched"},
        "residual_cutoff_position_m": (None if args.rl_gate_checkpoint or args.risk_mode or (bidirectional and not bidirectional_latched)
                                       else args.residual_cutoff_position_m),
        "bidirectional_action_weighting": {
            "enabled": bidirectional,
            **(bidirectional_parameters(args) if bidirectional else {}),
            "reversible": bidirectional and not bidirectional_latched,
            "reversible_before_handoff": bidirectional,
            "permanent_goal_handoff": bidirectional_latched,
            "base_weight_after_handoff": 1.0 if bidirectional_latched else None,
            "distance_source": "current_and_original_base_controller_reachable_endpoint_per_envelope",
            "swept_safety_guarantee": False,
        },
        "clearance_residual_limit": {
            "enabled": args.clearance_residual_limit,
            "scope": args.clearance_residual_scope,
            "goal_start_m": (args.clearance_residual_goal_start_m
                             if args.clearance_residual_scope == 'near_goal' else None),
            "goal_full_m": (args.clearance_residual_goal_full_m
                            if args.clearance_residual_scope == 'near_goal' else None),
            "full_m": args.clearance_residual_full_m,
            "limited_m": args.clearance_residual_limited_m,
            "safe_base_l2_ratio": args.clearance_residual_base_ratio,
            "distance_source": "min_current_and_controller_reachable_base_endpoint",
            "swept_safety_guarantee": False,
        },
        "residual_handoff_thresholds_m": {
            "goal_base": RESIDUAL_HANDOFF_GOAL_BASE_M,
            "goal_full": RESIDUAL_HANDOFF_GOAL_FULL_M,
            "clearance_full": RESIDUAL_HANDOFF_CLEARANCE_FULL_M,
            "clearance_base": RESIDUAL_HANDOFF_CLEARANCE_BASE_M,
        },
        "scene_mixture": config["thesis"]["scene_mixture"][stage],
        "obstacle_shape_probabilities": config["thesis"].get("static_obstacle_shape_probabilities", {"box": 1.0}),
        "obstacle_geometry_source": "native_convex_geometry",
        "polyhedron_catalogue": {
            "families": ["octahedron", "hexagonal_prism", "beveled_box"],
            "half_extents_grid_m": [.06, .10, .14], "mesh_count": 81,
            "compiler_mesh_frame_applied": True,
        } if args.static_obstacle_shape == "polyhedron" else None,
        "collision_by_handoff": {
            "before": sum(bool(row["collision_before_base_handoff"]) for row in rows),
            "after": sum(bool(row["collision_after_base_handoff"]) for row in rows),
        },
        "metrics": {
            name: metric([float(row[name]) for row in rows])
            for name in numeric_columns
        },
        "pose5_arrival": {
            "reached_episodes": len(pose5_arrival_times),
            "reached_rate": len(pose5_arrival_times) / len(rows),
            "time_s": metric(pose5_arrival_times)
            if pose5_arrival_times else None,
        },
        "rates": rates(rows),
        "by_scene": grouped_report(rows, "scene"),
        "by_obstacle_count": grouped_report(rows, "obstacle_count"),
        "by_dynamic_obstacle_count": grouped_report(
            rows, "dynamic_obstacle_count"
        ),
        "by_static_obstacle_count": grouped_report(rows, "static_obstacle_count"),
        "by_static_blocker_count": grouped_report(rows, "static_blocker_count"),
        "by_dynamic_motion_type": grouped_report(rows, "dynamic_motion_type"),
        "by_dynamic_reference_route": grouped_report(rows, "dynamic_reference_route"),
        "by_grounded_obstacle_count": grouped_report(
            rows, "grounded_obstacle_count"
        ),
        "by_suspended_obstacle_count": grouped_report(
            rows, "suspended_obstacle_count"
        ),
        "by_path_relevant_obstacle_count": grouped_report(
            rows, "path_relevant_obstacle_count"
        ),
        "by_obstacle_layout": grouped_report(rows, "obstacle_layout"),
        "by_target_scene_family": grouped_report(rows, "target_scene_family"),
        "by_scene_object_count": grouped_report(rows, "scene_object_count"),
        "by_target_compartment": grouped_report(rows, "target_compartment_index"),
        "by_primary_obstacle_route_shape": grouped_report(
            rows, "primary_obstacle_route_shape"
        ),
        "by_selected_avoidance_route": grouped_report(
            rows, "selected_avoidance_route"
        ),
    }
    if reward_config.get("reference_clearance_process_minimum", False):
        report["process_envelope_safety"] = {
            "margin_m": float(reward_config["reference_clearance_guard_distance_m"]),
            "violating_episodes": sum(int(row["process_envelope_violating_decisions"]) > 0 for row in rows),
            "violation_rate": float(np.mean([
                int(row["process_envelope_violating_decisions"]) > 0 for row in rows
            ])),
            "distance_source": "envelope_process_minimum",
        }
    if args.risk_mode:
        decisions = sum(int(row['length']) for row in rows)
        report['risk_gate_statistics'] = dict(
            base_fraction=sum(int(row['risk_base_steps']) for row in rows) / decisions,
            backup_fraction=sum(int(row['risk_backup_steps']) for row in rows) / decisions,
            total_switches=sum(int(row['risk_switches']) for row in rows),
            both_candidates_risky_steps=sum(int(row['risk_both_risky_steps']) for row in rows),
            stability_hold_steps=sum(int(row['risk_stability_hold_steps']) for row in rows),
            raw_base_risky_steps=sum(int(row['risk_raw_base_risky_steps']) for row in rows),
            summed_worker_query_seconds=sum(float(row['risk_query_seconds']) for row in rows),
        )
    if output.exists() or output.with_suffix(".csv").exists():
        raise FileExistsError(output)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial_output.unlink()
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"saved summary: {output}", flush=True)
    print(f"saved episodes: {output.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
