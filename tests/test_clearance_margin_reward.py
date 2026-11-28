"""30 mm margin curve, historical compatibility and unchanged execution."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_reward import compute_step_reward
from rl_risk_sac.tasks.reference_reaching import clearance_margin_penalty, reference_ppo_reward
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/paper_s1_single_obb_smooth_10deg_delta3_horizon120_2m.yaml"


def penalty(values, **changes):
    settings = dict(warning_distance=.08, warning_weight=20., guard_distance=.03,
                    guard_weight=80., warning_power=4., margin_only=True)
    settings.update(changes)
    return clearance_margin_penalty(tuple(values), **settings)


@pytest.mark.parametrize("distance,expected", [
    (.10, 0.), (.08, 0.), (.07, 0.), (.06, 0.), (.05, 0.),
    (.04, 0.), (.035, 0.), (.03, 0.),
    (.029, 21.68888888888889), (.025, 30.22222222222222),
    (.02, 44.888888888888886), (.01, 87.55555555555556),
    (0., 148.), (-.01, 226.22222222222223),
])
def test_numerical_table(distance, expected):
    cost, fields = penalty([.2, distance])
    assert cost == pytest.approx(expected)
    assert cost == pytest.approx(fields["reference_near_penalty"])
    assert cost == pytest.approx(fields["reference_obstacle_penalty"]
                                 + fields["reference_clearance_guard_penalty"])
    assert fields["reference_clearance_guard_penalty"] == pytest.approx(
        fields["reference_clearance_guard_linear_penalty"]
        + fields["reference_clearance_guard_quadratic_penalty"])


def test_margin_only_has_exact_zero_boundary_and_immediate_entry_cost():
    assert penalty([.03])[0] == 0.
    assert penalty([np.nextafter(.03, np.inf)])[0] == 0.
    assert penalty([np.nextafter(.03, -np.inf)])[0] == pytest.approx(20.)
    for distance in np.linspace(.03, .2, 100):
        cost, fields = penalty([distance])
        assert cost == 0.
        assert fields["reference_obstacle_penalty"] == 0.
        assert fields["reference_clearance_guard_penalty"] == 0.


def test_archived_margin_without_flag_keeps_original_continuous_curve():
    assert clearance_margin_penalty((.04,), warning_distance=.08,
        warning_weight=20.,guard_distance=.03,guard_weight=80.,warning_power=4.)[0] == pytest.approx(8.192)
    for boundary in (.03, .08):
        h = 1e-8
        left, at, right = [penalty([x], margin_only=False)[0]
                           for x in (boundary-h, boundary, boundary+h)]
        assert abs(left-right) < 4e-5
        assert (at-left)/h == pytest.approx((right-at)/h, abs=.01)


def test_margin_is_monotone_persistent_and_not_saturated_at_contact():
    values = [penalty([d])[0] for d in np.linspace(-.05, .12, 1000)]
    assert np.all(np.diff(values) <= 1e-10)
    assert penalty([-.01])[0] > penalty([0.])[0]
    assert penalty([.02])[0] == penalty([.02]*8)[0]
    assert penalty([.1, .02])[0] == penalty([.02, .1])[0]
    assert penalty([])[0] == 0.
    assert sum(penalty([.02])[0] for _ in range(10)) == pytest.approx(448.8888888888889)


def test_every_margin_violation_costs_more_than_maximum_goal_reward():
    maximum_goal, _ = reference_ppo_reward(reference_error=0.)
    for distance in np.linspace(-.1, np.nextafter(.03, -np.inf), 100):
        assert penalty([distance])[0] >= 20. - 1e-12 > maximum_goal


@pytest.mark.parametrize("values,changes", [
    ([np.nan], {}), ([np.inf], {}), ([[.01]], {}),
    ([.01], {"warning_distance": .03}), ([.01], {"guard_distance": 0.}),
    ([.01], {"warning_weight": -1.}), ([.01], {"guard_weight": np.nan}),
    ([.01], {"warning_power": 1.}), ([.01], {"warning_power": np.inf}),
    ([.01], {"margin_only": "false"}),
])
def test_invalid_values_and_parameters(values, changes):
    with pytest.raises(ValueError):
        penalty(values, **changes)


@pytest.mark.parametrize("key,value", [
    ("reference_clearance_guard_distance_m", .08),
    ("reference_clearance_guard_weight", -1.),
    ("reference_obstacle_clearance_power", 1.),
    ("reference_obstacle_clearance_power", np.nan),
    ("reference_clearance_improvement_weight", 1.),
    ("reference_clearance_margin_only", "false"),
    ("reference_proximity_mode", "dual_zone_envelope"),
])
def test_config_validation(key, value):
    cfg = load_config(CONFIG)
    cfg["thesis"]["reward"][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize("distance,near", [
    (.1, 0.), (.05, 0.), (.03, 0.),
    (.029, 21.68888888888889), (.02, 44.888888888888886),
])
def test_margin_is_deducted_once_and_keeps_collision_costs(distance, near):
    config = load_config(CONFIG)
    reward_config = config["thesis"]["reward"]
    parameters = dict(reward_config)
    # Runtime parameter names omit the physical-unit suffix.
    parameters["reference_obstacle_threshold"] = parameters.pop("reference_obstacle_threshold_m")
    parameters["reference_clearance_guard_distance"] = parameters.pop("reference_clearance_guard_distance_m")
    result = compute_step_reward(
        reference_error=.01, obstacle_collision=True, obstacle_first_contact=True,
        self_collision=False, environment_collision=False,
        obstacle_clearances=(.2,distance), swept_obstacle_clearances=(-.1,),
        obstacle_clearance_gates=(0.,0.),
        parameters=parameters, obstacle_risk=0., self_risk=0.,
        obstacle_distance=distance, self_distance=.2,
        obstacle_safe_distance=.05, self_safe_distance=.005,
        proximity_mode="clearance_margin_envelope")
    assert result.fields["reference_near_penalty"] == pytest.approx(near)
    assert result.fields["reference_collision_penalty"] == 100.
    assert result.reward == pytest.approx(result.fields["r_goal"]-near-100.)


def test_environment_routes_curve_without_changing_physics_or_observations():
    cfg = load_config(CONFIG)
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    old = deepcopy(cfg)
    old["thesis"]["reward"].update(reference_proximity_mode="dual_zone_envelope",
        reference_clearance_margin_only=False,
        reference_obstacle_clearance_weight=5., reference_obstacle_clearance_power=2.,
        reference_clearance_guard_distance_m=.01, reference_clearance_guard_weight=20.)
    envs = []
    try:
        envs = [ThesisHomotopyEnv(c) for c in (old, cfg)]
        initial = []
        for env in envs:
            env.configure_episode("static", terminate_on_success=False)
            initial.append(env.reset(seed=41001)[0])
        np.testing.assert_array_equal(*initial)
        rng = np.random.default_rng(11)
        for _ in range(3):
            action = rng.uniform(-.08,.08,6).astype(np.float32)
            old_result, new_result = [env.step(action, base_clearance_changes=np.zeros(8)) for env in envs]
            np.testing.assert_array_equal(old_result[0], new_result[0])
            for a,b in zip(envs[0].robot.joint_state_exact(), envs[1].robot.joint_state_exact()):
                np.testing.assert_array_equal(a,b)
            info = new_result[-1]
            geometry = envs[1]._aggregate_obstacle_geometries(envs[1]._safety_geometries())
            cost,_ = penalty(geometry.distances[geometry.clearance_mask])
            assert info["near_clearance_source"] == "envelope_endpoint"
            assert info["reference_proximity_mode"] == "clearance_margin_envelope"
            assert info["reference_near_penalty"] == pytest.approx(cost)
            assert new_result[1] == pytest.approx(info["r_goal"]-cost-info["reference_collision_penalty"])
            assert info["controller_updates"] == 50
            assert info["executed_substeps"] == 96
    finally:
        for env in envs:
            env.close()
