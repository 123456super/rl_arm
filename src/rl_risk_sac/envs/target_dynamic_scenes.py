"""One single-pass mover crossing a frozen static policy's actual route.

Reference execution and collision replay are private reset-time work. Policy
observations use only causal LSTM predictions; the known motion law is used
only for physical simulation and layout certification.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np


def validate_target_dynamic_scenes(config):
    t = config.get("thesis", {})
    settings = t.get("target_dynamic", {})
    if not isinstance(settings, dict) or not isinstance(
        settings.get("enabled", False), bool
    ):
        raise ValueError("target_dynamic must be a mapping with boolean enabled")
    if not settings.get("enabled", False):
        if t.get("dynamic_motion", {}).get("mode") == "one_way_linear":
            raise ValueError("one_way_linear requires target_dynamic.enabled")
        return
    required = {
        "enabled",
        "reference_gate_checkpoint",
        "half_extents_m",
        "surface_gap_m",
        "initial_clearance_m",
        "earliest_contact_s",
        "max_candidates",
        "max_counterfactual_replays",
    }
    if set(settings) != required:
        raise ValueError(f"target_dynamic fields must be {sorted(required)}")
    if (
        not t.get("target_scenes", {}).get("enabled", False)
        or t.get("dynamic_motion", {}).get("mode") != "one_way_linear"
        or not t.get("dynamic_prediction", {}).get("enabled", False)
    ):
        raise ValueError(
            "target_dynamic requires target scenes, one_way_linear motion and LSTM prediction"
        )
    if t.get("dynamic_obstacle_count", 1) != 1 or t.get("dynamic_active_count", 1) != 1:
        raise ValueError("target_dynamic supports exactly one mover")
    if not settings["reference_gate_checkpoint"]:
        raise ValueError("target_dynamic requires the frozen static reference gate")
    from rl_risk_sac.envs.dynamic_scene_generation import DynamicSceneSettings

    DynamicSceneSettings(
        speed_m_s=t["obstacle_speed"],
        **{
            k: v
            for k, v in settings.items()
            if k not in {"enabled", "reference_gate_checkpoint"}
        },
    )
    for key in ("max_candidates", "max_counterfactual_replays"):
        value = settings[key]
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"target_dynamic.{key} must be an integer")
    for stage, mixture in t.get("scene_mixture", {}).items():
        if stage == t.get("stage") and any(
            weight > 0 and scene not in {"static", "hybrid"}
            for scene, weight in mixture.items()
        ):
            raise ValueError("target_dynamic training supports static/hybrid episodes")


class TargetDynamicSceneGenerator:
    def __init__(self, owner):
        from rl_risk_sac.envs.scene_common import FrozenSceneReference
        from rl_risk_sac.envs.dynamic_scene_generation import DynamicSceneSettings
        from rl_risk_sac.risk.rl_gate import load_gate_for_environment

        self.owner = owner
        s = owner.config["thesis"]["target_dynamic"]
        self.settings = DynamicSceneSettings(
            speed_m_s=owner.obstacle_speed,
            **{
                k: v
                for k, v in s.items()
                if k not in {"enabled", "reference_gate_checkpoint"}
            },
        )
        self.reference = FrozenSceneReference(owner)
        try:
            checkpoint = owner.config["thesis"]["scene_reference_checkpoint"]
            self.gate, self.reward = load_gate_for_environment(
                s["reference_gate_checkpoint"], self.reference.env, checkpoint
            )
        except BaseException:
            self.reference.close()
            raise

    def close(self):
        self.reference.close()

    def _reset_reference(self, statics):
        e, owner = self.reference.env, self.owner
        self.reference.reset_reference(statics)
        e.contract = replace(e.contract, scene="static")
        e._target_scene_opening = deepcopy(owner._target_scene_opening)
        e._target_scene_previous_tcp = owner.episode_start_ee_position.copy()
        e.generalization_scene_info = deepcopy(owner.generalization_scene_info)
        e.obstacle_layout = owner.obstacle_layout
        obs, info, *_ = e._observe()
        return obs, info

    def attach(self):
        from rl_risk_sac.envs.scene_common import FrozenSceneReference
        from rl_risk_sac.envs.thesis_scene_replay import (
            export_static_branch,
            import_static_branch,
        )
        from rl_risk_sac.envs.thesis_static_obstacles import ObstacleSamplingError
        from rl_risk_sac.envs.dynamic_scene_generation import (
            existing_objects,
            execute_static_reference,
            candidate_mover,
            counterfactual_contact,
        )

        owner, e = self.owner, self.reference.env
        statics = existing_objects(owner)
        metadata = deepcopy(owner.generalization_scene_info)
        layout = owner.obstacle_layout
        obs, info = self._reset_reference(statics)
        # Candidate screening is read-only. Cache both endpoint poses before
        # stepping the reference, rather than switching joints per proposal.
        initial_envelopes = deepcopy(e.robot.envelopes())
        goal_envelopes = deepcopy(owner._target_scene_endpoint_envelopes[1])
        initial = export_static_branch(e)
        baseline, trace = execute_static_reference(
            e, self.reference.agent, self.gate, self.reward, obs, info
        )
        if not baseline["success"]:
            raise ObstacleSamplingError(
                "frozen static reference did not solve the target template"
            )
        rejections = Counter()
        replays = 0
        needs_restore = True
        for _ in range(self.settings.max_candidates):
            if needs_restore:
                import_static_branch(e, initial)
                needs_restore = False
            candidate, reason = candidate_mover(
                e,
                statics,
                trace,
                owner.rng,
                self.settings,
                motion_mode="one_way_linear",
                initial_envelopes=initial_envelopes,
                goal_envelopes=goal_envelopes,
                prefer_opening_channel=True,
            )
            if candidate is None:
                rejections[reason] += 1
                continue
            mover, index = candidate
            FrozenSceneReference.install(e, [*statics, mover])
            e.contract = replace(e.contract, scene="hybrid")
            contact = counterfactual_contact(e, trace["actions"])
            needs_restore = True
            replays += 1
            if contact is None or contact < self.settings.earliest_contact_s:
                rejections[
                    "counterfactual_miss" if contact is None else "early_contact"
                ] += 1
                if replays >= self.settings.max_counterfactual_replays:
                    break
                continue
            FrozenSceneReference.install(owner, [*statics, mover])
            owner.obstacle_layout = layout
            owner.generalization_scene_info = dict(
                metadata,
                scene_generation_version=7,
                scene_primitive_count=len(statics) + 1,
                dynamic_motion_type="one_way_linear",
                dynamic_conflict_time_s=float(trace["times"][index]),
                dynamic_counterfactual_collision=True,
                dynamic_reference_route="frozen_static_motion_and_rl_gate",
                dynamic_counterfactual_contact_s=contact,
                dynamic_generation_rejections=dict(rejections),
                dynamic_generation_replays=replays,
            )
            return
        raise ObstacleSamplingError(
            f"could not place a single-pass blocking mover: {dict(rejections)}"
        )
