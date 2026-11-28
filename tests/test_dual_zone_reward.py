"""Persistent endpoint-envelope proximity reward and historical replay contracts."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_reward import compute_step_reward
from rl_risk_sac.tasks.reference_reaching import dual_zone_clearance_penalty
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml"


def penalty(clearances, *, warning_weight=1., guard_distance=.01):
    return dual_zone_clearance_penalty(
        tuple(clearances), warning_distance=.08, warning_weight=warning_weight,
        guard_distance=guard_distance, guard_weight=20.,
    )


@pytest.mark.parametrize("distance,expected", [
    (.10, 0.), (.08, 0.), (.05, .140625), (.03, .390625),
    (.02, .5625), (.01, .765625), (.005, 5.87890625),
    (.003, 10.72640625), (.001, 17.17515625), (0., 21.), (-.01, 21.),
])
def test_dual_zone_numerical_table(distance, expected):
    cost, fields = penalty([.2, distance, .15])
    assert cost == pytest.approx(expected)
    assert fields["reference_near_penalty"] == pytest.approx(cost)
    assert fields["reference_obstacle_penalty"] + fields["reference_clearance_guard_penalty"] == pytest.approx(cost)
    assert fields["reference_safety_clearance_penalty"] == pytest.approx(cost)


@pytest.mark.parametrize("distance,expected", [
    (.10, 0.), (.08, 0.), (.06, .3125), (.05, .703125),
    (.04, 1.25), (.03, 1.953125), (.02, 5.034722222222222),
    (.01, 12.71701388888889), (.005, 18.28342013888889),
    (.003, 20.83203125), (0., 25.), (-.01, 25.),
])
def test_stronger_warning_and_30mm_guard_numerical_table(distance, expected):
    cost, fields = penalty([.2, distance], warning_weight=5., guard_distance=.03)
    assert cost == pytest.approx(expected)
    assert cost == pytest.approx(
        fields["reference_obstacle_penalty"] + fields["reference_clearance_guard_penalty"]
    )


def test_30mm_guard_is_persistent_continuous_monotone_and_bounded():
    def current(values):
        return penalty(values, warning_weight=5., guard_distance=.03)[0]

    costs = [current([d]) for d in np.linspace(-.02, .10, 400)]
    assert np.all(np.diff(costs) <= 1e-12)
    assert min(costs) == 0.
    assert max(costs) == 25.
    assert current([.02]) == pytest.approx(current([.02] * 8))
    assert sum(current([.02]) for _ in range(10)) == pytest.approx(50.34722222222222)
    for boundary in (.03, .08):
        assert abs(current([boundary - 1e-9]) - current([boundary + 1e-9])) < 1e-5


def test_cost_is_persistent_bounded_monotone_and_invariant_to_duplicate_slots():
    costs = [penalty([d])[0] for d in np.linspace(-.02, .10, 400)]
    assert np.all(np.diff(costs) <= 1e-12)
    assert min(costs) == 0.
    assert max(costs) == 21.
    expected = penalty([.003])[0]
    assert penalty([.003] * 40)[0] == expected
    assert penalty([.10, .003, .2])[0] == expected
    assert penalty([.2, .003, .10])[0] == expected
    assert sum(penalty([.003])[0] for _ in range(10)) == pytest.approx(10 * expected)
    assert penalty([])[0] == 0.
    # Both hinges are continuous at their region boundaries.
    for boundary in (.01, .08):
        assert abs(penalty([boundary - 1e-9])[0] - penalty([boundary + 1e-9])[0]) < 1e-5


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [-np.inf], [[.01, .02]]])
def test_invalid_clearances_are_not_silently_accepted(values):
    with pytest.raises(ValueError):
        penalty(values)


def step_reward(**overrides):
    kwargs = dict(
        reference_error=.01,
        obstacle_collision=False, obstacle_first_contact=False,
        self_collision=False, environment_collision=False,
        obstacle_clearances=(.2, .003),
        swept_obstacle_clearances=(-.01, -.01),
        obstacle_clearance_gates=(0., 0.),
        parameters={
            "reference_obstacle_threshold": .08,
            "reference_obstacle_clearance_weight": 1.,
            "reference_obstacle_clearance_power": 2.,
            "reference_clearance_guard_distance": .01,
            "reference_clearance_guard_weight": 20.,
            "reference_obstacle_collision_entry_penalty": 100.,
            "reference_obstacle_collision_penalty": 20.,
            "reference_environment_collision_entry_penalty": 100.,
            "reference_environment_collision_penalty": 20.,
            "reference_self_collision_penalty": 10.,
        },
        obstacle_risk=0., self_risk=0., obstacle_distance=.003,
        self_distance=.2, obstacle_safe_distance=.05, self_safe_distance=.005,
        proximity_mode="dual_zone_envelope",
    )
    kwargs.update(overrides)
    return compute_step_reward(**kwargs)


def test_dual_zone_ignores_base_gate_and_mesh_but_deducts_near_cost_exactly_once():
    baseline = step_reward()
    changed = step_reward(
        obstacle_clearance_gates=(1., 1.), swept_obstacle_clearances=(.2, .2),
    )
    assert baseline.reward == changed.reward
    assert baseline.fields["reference_near_penalty"] == pytest.approx(10.72640625)
    assert baseline.fields["swept_clearance_minimum_m"] == -.01
    assert baseline.reward == pytest.approx(baseline.fields["r_goal"] - 10.72640625)
    assert baseline.reward < 0.


def test_collisions_still_stack_and_keep_first_and_continuation_costs():
    first = step_reward(
        obstacle_collision=True, obstacle_first_contact=True,
        environment_collision=True, environment_first_contact=True,
        self_collision=True,
    )
    continued = step_reward(
        obstacle_collision=True, environment_collision=True, self_collision=True,
    )
    assert first.fields["reference_collision_penalty"] == 210.
    assert continued.fields["reference_collision_penalty"] == 50.
    for item in (first, continued):
        assert item.reward == pytest.approx(
            item.fields["r_goal"] - item.fields["reference_near_penalty"]
            - item.fields["reference_collision_penalty"]
        )


@pytest.mark.parametrize("key,value", [
    ("reference_proximity_mode", "typo"),
    ("reference_clearance_guard_distance_m", .08),
    ("reference_clearance_guard_distance_m", 0.),
    ("reference_clearance_guard_weight", -1.),
    ("reference_clearance_guard_weight", np.nan),
    ("reference_obstacle_clearance_power", 1.),
    ("reference_clearance_improvement_weight", 1.),
])
def test_config_rejects_conflicting_dual_zone_parameters(key, value):
    config = load_config(CONFIG)
    config["thesis"]["reward"].update(
        reference_proximity_mode="dual_zone_envelope",
        reference_clearance_margin_only=False,
        reference_obstacle_clearance_power=2.,
        reference_obstacle_clearance_weight=5.,
        reference_clearance_guard_distance_m=.01,
        reference_clearance_guard_weight=20.,
    )
    config["thesis"]["reward"][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_current_config_enables_only_agreed_reward_changes():
    config = load_config(CONFIG)
    reward = config["thesis"]["reward"]
    assert reward["reference_proximity_mode"] == "clearance_margin_envelope"
    assert reward["reference_clearance_margin_only"] is True
    assert reward["reference_obstacle_threshold_m"] == .08
    assert reward["reference_obstacle_clearance_weight"] == 20.
    assert reward["reference_obstacle_clearance_power"] == 4.
    assert reward["reference_clearance_guard_distance_m"] == .03
    assert reward["reference_clearance_guard_weight"] == 80.
    assert reward["reference_composition_saturation_weight"] == 0.
    assert reward["reference_residual_penalty_weight"] == 0.
    assert reward["reference_clearance_improvement_weight"] == 0.
    assert reward["reference_clearance_degradation_weight"] == 0.
    assert [reward[key] for key in (
        "reference_obstacle_collision_entry_penalty", "reference_obstacle_collision_penalty",
        "reference_environment_collision_entry_penalty", "reference_environment_collision_penalty",
        "reference_self_collision_penalty",
    )] == [100., 20., 100., 20., 10.]


@pytest.fixture
def env():
    config = load_config(CONFIG)
    # Historical dual-zone replay must not silently adopt the new curve.
    config["thesis"]["reward"].update(
        reference_proximity_mode="dual_zone_envelope",
        reference_clearance_margin_only=False,
        reference_obstacle_clearance_power=2.,
        reference_obstacle_clearance_weight=5.,
        reference_clearance_guard_distance_m=.01,
        reference_clearance_guard_weight=20.,
    )
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    instance = ThesisHomotopyEnv(config)
    instance.configure_episode("static", terminate_on_success=False)
    instance.reset(seed=41001)
    yield instance
    instance.close()


def test_real_step_uses_observation_envelopes_not_swept_bullet_distances(env):
    # Artificially tiny Bullet-query distances must remain diagnostics only;
    # actual substep contact detection is left untouched.
    with patch.object(env, "_mesh_link_clearances", return_value=np.full(8, -.02, dtype=np.float32)):
        obs, reward, _, _, _, info = env.step(np.zeros(6), base_clearance_changes=np.zeros(8))
    geometry = env._aggregate_obstacle_geometries(env._safety_geometries())
    valid = geometry.distances[geometry.clearance_mask]
    expected, _ = penalty(
        valid,
        warning_weight=env.reward_parameters["reference_obstacle_clearance_weight"],
        guard_distance=env.reward_parameters["reference_clearance_guard_distance"],
    )
    assert info["near_clearance_source"] == "envelope_endpoint"
    assert info["reference_proximity_mode"] == "dual_zone_envelope"
    assert info["near_clearance_minimum_m"] == pytest.approx(valid.min())
    assert info["reference_near_penalty"] == pytest.approx(expected)
    assert info["swept_d_min"] == pytest.approx(-.02)
    assert reward == pytest.approx(info["r_goal"] - expected - info["reference_collision_penalty"])
    assert obs.shape == env.observation_space.shape
    assert not hasattr(env, 'residual_safety_context')
    assert info["controller_updates"] == 50
    assert info["executed_substeps"] == 96


def test_plane_exclusion_does_not_hide_external_risk_in_first_envelope(env):
    plane = env._plane_geometry()
    distances = np.full(8, .2, dtype=np.float32)
    distances[0] = -.1  # An invalid plane pair must never define reward minimum.
    plane = replace(plane, distances=distances, distance_min=.2)
    aggregated = env._aggregate_obstacle_geometries([plane])
    assert penalty(aggregated.distances[aggregated.clearance_mask])[0] == 0.
    external = replace(plane, clearance_mask=None, distances=np.full(8, .15, dtype=np.float32))
    external.distances[0] = .003
    aggregated = env._aggregate_obstacle_geometries([plane, external])
    assert penalty(aggregated.distances[aggregated.clearance_mask])[0] == pytest.approx(10.72640625)


def test_old_checkpoint_without_mode_keeps_historical_gate_semantics():
    config = load_config(ROOT / "configs/experiments/paper_full.yaml")
    config["thesis"]["reward"].pop("reference_proximity_mode")
    instance = ThesisHomotopyEnv(deepcopy(config))
    try:
        assert instance.reference_proximity_mode == "legacy_base_gated"
    finally:
        instance.close()
