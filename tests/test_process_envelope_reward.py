"""Experiment A: physical-substep envelope minima replace endpoint costs."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.envs.thesis_reward import compute_step_reward
from rl_risk_sac.tasks.reference_reaching import clearance_margin_penalty
from rl_risk_sac.utils.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/paper_s1_shape_count_mix_resume10m.yaml"


def config():
    cfg = load_config(CONFIG)
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    return cfg


def result(endpoint, process=(), *, enabled=True, bullet=(-.1,), collision=False):
    parameters = dict(config()["thesis"]["reward"])
    parameters["reference_obstacle_threshold"] = parameters.pop("reference_obstacle_threshold_m")
    parameters["reference_clearance_guard_distance"] = parameters.pop("reference_clearance_guard_distance_m")
    if enabled is None:
        parameters.pop("reference_clearance_process_minimum")
    else:
        parameters["reference_clearance_process_minimum"] = enabled
    return compute_step_reward(
        reference_error=.01, obstacle_collision=collision, obstacle_first_contact=collision,
        self_collision=False, environment_collision=False,
        obstacle_clearances=endpoint, swept_obstacle_clearances=bullet,
        process_envelope_clearances=process, parameters=parameters,
        obstacle_risk=0., self_risk=0., obstacle_distance=.1, self_distance=.2,
        obstacle_safe_distance=.05, self_safe_distance=.005,
        proximity_mode="clearance_margin_envelope",
    )


@pytest.mark.parametrize("gap,expected", [
    (.05, 0.), (.03, 0.), (.029, 21.68888888888889),
    (.02, 44.888888888888886), (0., 148.), (-.01, 226.22222222222223),
])
def test_process_minimum_replaces_endpoint_and_is_deducted_once(gap, expected):
    actual = result((.08,) * 8, (.2, gap), collision=True)
    assert actual.fields["reference_near_penalty"] == pytest.approx(expected)
    assert actual.reward == pytest.approx(actual.fields["r_goal"] - expected - 100.)
    # Duplicating slots does not multiply the cost; Bullet mesh values are not used.
    assert result((.001,), (gap,) * 96, bullet=(-1.,)).reward == pytest.approx(
        result((.001,), (gap,), bullet=(1.,)).reward)


@pytest.mark.parametrize("enabled", [False, None])
def test_archived_or_disabled_mode_remains_endpoint_only(enabled):
    actual = result((.05,), (-.01,), enabled=enabled)
    assert actual.fields["reference_near_penalty"] == 0.
    assert actual.reward == pytest.approx(actual.fields["r_goal"])


def test_missing_or_nonfinite_process_measurement_is_not_silently_ignored():
    with pytest.raises(ValueError, match="measured process"):
        result((.05,))
    with pytest.raises(ValueError):
        result((.05,), (np.nan,))


@pytest.mark.parametrize("section,key,value", [
    ("reward", "reference_clearance_process_minimum", "false"),
    ("reward", "reference_proximity_mode", "dual_zone_envelope"),
    ("thesis", "simple_reaching_mode", True),
])
def test_bad_process_configuration_fails(section, key, value):
    cfg = config()
    (cfg["thesis"]["reward"] if section == "reward" else cfg["thesis"])[key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)
    with pytest.raises(ValueError):
        ThesisHomotopyEnv(cfg)


def test_substep_measurement_uses_same_masked_envelopes_and_preserves_execution():
    cfg = config()
    old = deepcopy(cfg)
    old["thesis"]["reward"].pop("reference_clearance_process_minimum")
    envs = []
    try:
        envs = [ThesisHomotopyEnv(c) for c in (old, cfg)]
        for env in envs:
            env.configure_episode("static", terminate_on_success=False)
        before = [env.reset(seed=41001)[0] for env in envs]
        np.testing.assert_array_equal(*before)
        current = envs[1]
        original = current._distance_only_safety_clearances
        samples = []

        def audited_clearances():
            values = original()
            # Check against full observation geometry, including plane exclusion.
            geometry = current._aggregate_obstacle_geometries(current._safety_geometries())
            expected = np.where(geometry.clearance_mask, geometry.distances, .2)
            # Native site frames avoid endpoint/quaternion roundtrips. The
            # equivalent convex query may differ by float32 rounding, well
            # below one micrometre; masks and substep counts stay exact.
            np.testing.assert_allclose(values, expected, atol=1.e-7, rtol=0.)
            samples.append(values.copy())
            return values

        current._distance_only_safety_clearances = audited_clearances
        for _ in range(3):
            samples.clear()
            action = np.array([.01, -.07, .04, -.03, .02, -.01], dtype=np.float32)
            previous, actual = [env.step(action, base_clearance_changes=np.zeros(8)) for env in envs]
            info = actual[-1]
            np.testing.assert_array_equal(previous[0], actual[0])
            for a, b in zip(envs[0].robot.joint_state_exact(), current.robot.joint_state_exact(), strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(envs[0].motion_controller._state_snapshot(),
                            current.motion_controller._state_snapshot(), strict=True):
                np.testing.assert_array_equal(a, b)
            assert envs[0].rng.bit_generator.state == current.rng.bit_generator.state
            assert len(samples) == info["process_envelope_queries"] == 97
            assert info["executed_substeps"] == 96
            assert info["controller_updates"] == 50
            minimum = float(np.min(samples))
            assert info["process_envelope_minimum_m"] == minimum
            assert info["near_clearance_minimum_m"] == minimum
            assert info["near_clearance_source"] == "envelope_process_minimum"
            assert previous[-1]["process_envelope_minimum_m"] is None
            cost, _ = clearance_margin_penalty((minimum,), warning_distance=.08,
                warning_weight=20., guard_distance=.03, guard_weight=80.,
                warning_power=4., margin_only=True)
            assert info["reference_near_penalty"] == pytest.approx(cost)
            assert actual[1] == pytest.approx(info["r_goal"] - cost - info["reference_collision_penalty"])
            violating = sum(np.min(sample) < .03 for sample in samples[1:])
            assert info["process_envelope_below_margin_substeps"] == violating
            assert info["process_envelope_below_margin_duration_s"] == pytest.approx(violating / 240.)
    finally:
        for env in envs:
            env.close()


def test_base_scene_validation_does_not_compute_training_only_process_reward():
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode("static")
        env.reset(seed=41001)

        def forbidden():
            raise AssertionError("Base scene validation must not evaluate process shaping")

        env._distance_only_safety_clearances = forbidden
        assert env.step_base_validation(np.zeros(6))[1] == 0.
    finally:
        env.close()


def test_initial_gap_is_included_without_inventing_substep_exposure():
    env = ThesisHomotopyEnv(config())
    try:
        env.configure_episode("static", terminate_on_success=False)
        env.reset(seed=41001)
        calls = 0

        def synthetic_clearances():
            nonlocal calls
            calls += 1
            return np.full(8, .01 if calls == 1 else .10, dtype=np.float32)

        env._distance_only_safety_clearances = synthetic_clearances
        info = env.step(np.zeros(6), base_clearance_changes=np.zeros(8))[-1]
        assert calls == 97
        assert info["process_envelope_minimum_m"] == pytest.approx(.01)
        assert info["reference_near_penalty"] == pytest.approx(87.55555556, abs=1e-5)
        assert info["process_envelope_below_margin_duration_s"] == 0.
    finally:
        env.close()


def test_explicit_terminal_contact_only_samples_executed_substeps():
    cfg = config()
    cfg["thesis"]["terminate_on_collision"] = True
    env = ThesisHomotopyEnv(cfg)
    try:
        env.configure_episode("static", terminate_on_success=False)
        env.reset(seed=41001)
        env._collision_events = lambda: dict(obstacle_collision=True, self_collision=False,
                                            environment_collision=False)
        result = env.step(np.zeros(6), base_clearance_changes=np.zeros(8))
        assert result[3] is True
        assert result[-1]["executed_substeps"] == 1
        assert result[-1]["process_envelope_queries"] == 2
    finally:
        env.close()
