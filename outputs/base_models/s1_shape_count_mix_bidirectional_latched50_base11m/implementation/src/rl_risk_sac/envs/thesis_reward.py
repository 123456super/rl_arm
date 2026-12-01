"""Reward and safety-cost calculation for one thesis environment transition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from rl_risk_sac.tasks.reference_reaching import (
    clearance_guard_penalty,
    clearance_margin_penalty,
    clearance_progress_reward,
    dual_zone_clearance_penalty,
    reference_ppo_reward,
)


@dataclass(frozen=True)
class StepReward:
    reward: float
    fields: dict[str, float]
    cost: float
    self_collision_step_penalty: float


def compute_step_reward(
    *,
    reference_error: float,
    obstacle_collision: bool,
    obstacle_first_contact: bool,
    self_collision: bool,
    environment_collision: bool,
    obstacle_clearances: Sequence[float],
    swept_obstacle_clearances: Sequence[float] = (),
    process_envelope_clearances: Sequence[float] = (),
    obstacle_clearance_gates: Sequence[float] | None = None,
    clearance_progress_before: Sequence[float] = (),
    clearance_progress_after: Sequence[float] = (),
    parameters: Mapping[str, float],
    obstacle_risk: float,
    self_risk: float,
    obstacle_distance: float,
    self_distance: float,
    obstacle_safe_distance: float,
    self_safe_distance: float,
    tcp_path_increment_m: float = 0.0,
    environment_first_contact: bool = False,
    proximity_mode: str = "legacy_base_gated",
) -> StepReward:
    if proximity_mode not in {"legacy_base_gated", "dual_zone_envelope", "clearance_margin_envelope"}:
        raise ValueError(f"unknown reference proximity mode: {proximity_mode!r}")
    dual_zone = proximity_mode == "dual_zone_envelope"
    margin = proximity_mode == "clearance_margin_envelope"
    envelope_proximity = dual_zone or margin
    if envelope_proximity:
        if dual_zone and parameters["reference_obstacle_clearance_power"] != 2.0:
            raise ValueError("dual-zone proximity requires clearance power 2")
        if any(parameters.get(key, 0.0) != 0.0 for key in (
            "reference_clearance_improvement_weight",
            "reference_clearance_degradation_weight",
        )):
            raise ValueError("dual-zone proximity replaces clearance-progress shaping")
    endpoint_clearances = tuple(float(value) for value in obstacle_clearances)
    process_minimum = parameters.get("reference_clearance_process_minimum", False)
    if not isinstance(process_minimum, bool):
        raise ValueError("reference_clearance_process_minimum must be a boolean")
    if process_minimum and not margin:
        raise ValueError("process envelope penalty requires clearance-margin mode")
    process_clearances = tuple(float(value) for value in process_envelope_clearances)
    if process_minimum and not process_clearances:
        raise ValueError("process envelope penalty requires measured process clearances")
    swept_clearances = tuple(float(value) for value in swept_obstacle_clearances)
    safety_clearances = swept_clearances or endpoint_clearances
    first_contact = bool(obstacle_collision and obstacle_first_contact)
    obstacle_collision_penalty = (
        parameters["reference_obstacle_collision_entry_penalty"]
        if first_contact
        else parameters["reference_obstacle_collision_penalty"]
    )
    first_environment_contact = bool(
        environment_collision and environment_first_contact
    )
    environment_collision_penalty = (
        parameters.get(
            "reference_environment_collision_entry_penalty",
            parameters["reference_environment_collision_penalty"],
        )
        if first_environment_contact
        else parameters["reference_environment_collision_penalty"]
    )
    reward, fields = reference_ppo_reward(
        reference_error=reference_error,
        goal_reward_scale=parameters.get("reference_goal_reward_scale", 1.0),
        obstacle_collision=obstacle_collision,
        self_collision=self_collision,
        environment_collision=environment_collision,
        # Legacy mesh mode uses swept native mesh clearances. Envelope modes compute
        # their whole proximity cost below, using explicitly selected envelopes.
        obstacle_clearances=() if envelope_proximity else safety_clearances,
        obstacle_clearance_gates=(
            None
            if envelope_proximity or obstacle_clearance_gates is None
            else tuple(float(value) for value in obstacle_clearance_gates)
        ),
        obstacle_threshold=parameters["reference_obstacle_threshold"],
        obstacle_clearance_weight=parameters["reference_obstacle_clearance_weight"],
        obstacle_clearance_power=parameters["reference_obstacle_clearance_power"],
        obstacle_collision_penalty=obstacle_collision_penalty,
        self_collision_penalty=parameters["reference_self_collision_penalty"],
        environment_collision_penalty=environment_collision_penalty,
    )
    progress_reward, progress_fields = clearance_progress_reward(
        tuple(float(value) for value in clearance_progress_before),
        tuple(float(value) for value in clearance_progress_after),
        safety_distance=parameters["reference_obstacle_threshold"],
        improvement_weight=parameters.get(
            "reference_clearance_improvement_weight", 0.0
        ),
        degradation_weight=parameters.get(
            "reference_clearance_degradation_weight", 0.0
        ),
        normalized_risk_cap=parameters.get(
            "reference_clearance_risk_cap", 2.0
        ),
    )
    reward += progress_reward
    fields.update(progress_fields)
    if envelope_proximity:
        proximity_function = clearance_margin_penalty if margin else dual_zone_clearance_penalty
        extra = {
            "warning_power": parameters["reference_obstacle_clearance_power"],
            "margin_only": parameters.get("reference_clearance_margin_only", False),
        } if margin else {}
        near_penalty, near_fields = proximity_function(
            process_clearances if process_minimum else endpoint_clearances,
            warning_distance=parameters["reference_obstacle_threshold"],
            warning_weight=parameters["reference_obstacle_clearance_weight"],
            guard_distance=parameters["reference_clearance_guard_distance"],
            guard_weight=parameters["reference_clearance_guard_weight"],
            **extra,
        )
        reward -= near_penalty
        fields.update(near_fields)
    else:
        guard_penalty, guard_fields = clearance_guard_penalty(
            safety_clearances,
            guard_distance=parameters.get(
                "reference_clearance_guard_distance", 0.01
            ),
            penalty_weight=parameters.get(
                "reference_clearance_guard_weight", 0.0
            ),
        )
        reward -= guard_penalty
        fields.update(guard_fields)
        fields["reference_near_penalty"] = (
            fields["reference_obstacle_penalty"] + guard_penalty
        )
    fields["swept_clearance_minimum_m"] = float(
        min(swept_clearances) if swept_clearances else float("inf")
    )
    path_weight = float(parameters.get("reference_tcp_path_length_weight", 0.0))
    path_increment = float(tcp_path_increment_m)
    if path_weight < 0.0 or path_increment < 0.0:
        raise ValueError("TCP path weight and increment must be non-negative")
    path_cost = path_weight * path_increment
    reward -= path_cost
    fields["reference_tcp_path_penalty"] = float(path_cost)
    fields["tcp_path_increment_m"] = path_increment
    any_collision = obstacle_collision or self_collision or environment_collision
    fields["reference_obstacle_collision_entry_penalty"] = float(
        obstacle_collision_penalty if first_contact else 0.0
    )
    fields["reference_obstacle_collision_continuation_penalty"] = float(
        obstacle_collision_penalty
        if obstacle_collision and not first_contact
        else 0.0
    )
    fields["obstacle_first_contact"] = float(first_contact)
    fields["reference_environment_collision_entry_penalty"] = float(
        environment_collision_penalty if first_environment_contact else 0.0
    )
    fields["reference_environment_collision_continuation_penalty"] = float(
        environment_collision_penalty
        if environment_collision and not first_environment_contact
        else 0.0
    )
    fields["environment_first_contact"] = float(first_environment_contact)
    cost = float(
        obstacle_risk
        + self_risk
        + 3.0 * (obstacle_distance < obstacle_safe_distance)
        + 3.0 * (self_distance < self_safe_distance)
        + 8.0 * any_collision
    )
    return StepReward(
        reward=float(reward),
        fields=fields,
        cost=cost,
        self_collision_step_penalty=-fields["reference_self_collision_penalty"],
    )
