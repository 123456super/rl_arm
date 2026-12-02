"""S0 and avoidance keep independent networks with one explicit Base contract."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_risk_sac.algorithms.avoidance_ppo import AvoidancePPOAgent
from rl_risk_sac.algorithms.s0_ppo import S0PPOAgent
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM, S0_POLICY_CONTRACT, S0_STATE_DIM, s0_state_from_reference
from rl_risk_sac.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(stage):
    path = (ROOT / "configs/experiments/paper_full.yaml" if stage == "s0" else
            ROOT / "configs/experiments/paper_s1_shape_count_mix_resume10m.yaml")
    cfg = load_config(path)
    cfg["device"] = "cpu"
    cfg["device_selection"]["print_summary"] = False
    cfg["thesis"]["stage"] = stage
    cfg["ppo"].update(hidden_dims=[16, 16], epochs=1, minibatch_size=8)
    return cfg


def test_s0_has_only_direct_reaching_actor_and_value():
    agent = ThesisPPOAgent(S0_OBSERVATION_DIM, 6, config("s0"))
    assert isinstance(agent, S0PPOAgent)
    assert S0_OBSERVATION_DIM == 29 and S0_STATE_DIM == 22
    assert agent.actor[0].in_features == agent.value[0].in_features == 29
    for name in ("residual_actor", "actor_obstacle_encoder", "value_obstacle_encoder"):
        assert not hasattr(agent, name)
        assert name not in agent.state_dict()


def test_avoidance_imports_only_the_current_s0_base_contract():
    s0 = S0PPOAgent(S0_OBSERVATION_DIM, 6, config("s0"))
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config("s1"))
    assert isinstance(avoidance, AvoidancePPOAgent)
    residual_before = deepcopy(avoidance.residual_actor.state_dict())
    avoidance.initialize_from_stage_checkpoint(s0.state_dict(), action_std=0.03)
    assert avoidance.state_dict()["base_input_contract"] == S0_POLICY_CONTRACT
    assert not any(parameter.requires_grad for parameter in avoidance.actor.parameters())
    for key, weight in residual_before.items():
        torch.testing.assert_close(avoidance.residual_actor.state_dict()[key], weight, rtol=0, atol=0)


def test_base_uses_only_reference_state_and_final_plane_row():
    s0 = S0PPOAgent(S0_OBSERVATION_DIM, 6, config("s0"))
    avoidance = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config("s1"))
    avoidance.replace_base_actor_from_s0_checkpoint(s0.state_dict())
    obs = torch.randn(4, avoidance.environment_obs_dim)
    start = 34
    end = start + avoidance.max_obstacles * avoidance.obstacle_feature_dim
    rows = obs[:, start:end].reshape(4, avoidance.max_obstacles, avoidance.obstacle_feature_dim)
    mask = obs[:, end:end + avoidance.max_obstacles]
    mask.zero_()
    mask[:, :3] = 1
    expected = torch.cat([s0_state_from_reference(obs), rows[:, 2, 1:8]], dim=-1)
    torch.testing.assert_close(avoidance._base_actor_input(obs), s0._base_actor_input(expected))


def test_obsolete_base_contract_is_rejected_without_mutating_model():
    agent = ThesisPPOAgent(REFERENCE_PPO_OBSERVATION_DIM, 6, config("s1"))
    state = deepcopy(agent.state_dict())
    state["base_input_contract"] = "legacy_state34"
    before = deepcopy(agent.actor.state_dict())
    with pytest.raises(ValueError, match="direct 29-D"):
        load_policy_for_evaluation(agent, state)
    for key, weight in before.items():
        torch.testing.assert_close(agent.actor.state_dict()[key], weight, rtol=0, atol=0)


def test_s0_roundtrip_preserves_deterministic_actions():
    agent = S0PPOAgent(S0_OBSERVATION_DIM, 6, config("s0"))
    obs = np.random.default_rng(1).normal(0, 0.1, (8, S0_OBSERVATION_DIM)).astype(np.float32)
    restored = S0PPOAgent(S0_OBSERVATION_DIM, 6, config("s0"))
    restored.load_state_dict(agent.state_dict())
    np.testing.assert_array_equal(agent.act(obs, deterministic=True)[0], restored.act(obs, deterministic=True)[0])
