"""New S0 checkpoints load fully; obsolete Base input contracts are rejected."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts.core.evaluate_thesis_ppo import load_evaluation_checkpoint
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.tasks.reference_reaching import REFERENCE_PPO_OBSERVATION_DIM
from rl_risk_sac.tasks.s0_reaching import S0_OBSERVATION_DIM
from rl_risk_sac.utils.config import load_config


def make_agent(stage="s0"):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/experiments/paper_full.yaml")
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    config["thesis"]["stage"] = stage
    config["ppo"]["hidden_dims"] = [16, 16]
    return ThesisPPOAgent(S0_OBSERVATION_DIM if stage == 's0' else REFERENCE_PPO_OBSERVATION_DIM, 6, config)


def test_old_s0_is_not_silently_evaluated_under_new_inputs():
    state = deepcopy(make_agent().state_dict())
    state.update(policy_contract="legacy_s0_contract", obs_dim=114)
    state["actor"]["0.weight"] = torch.zeros(16, 66)
    state.pop("actor_plane_encoder")
    with pytest.raises(ValueError, match="incompatible S0 checkpoint"):
        load_evaluation_checkpoint(make_agent(), state)


def test_current_evaluation_still_loads_full_state():
    source, target = make_agent(), make_agent()
    assert load_evaluation_checkpoint(target, deepcopy(source.state_dict())) == "full_state"
    for name in ("actor", "value", "actor_plane_encoder", "value_plane_encoder"):
        for key, value in getattr(source, name).state_dict().items():
            torch.testing.assert_close(getattr(target, name).state_dict()[key], value, rtol=0, atol=0)


def test_old_s1_contract_is_not_bypassed():
    state = deepcopy(make_agent("s1").state_dict())
    state["policy_contract"] = "legacy_s1_contract"
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        load_evaluation_checkpoint(make_agent("s1"), state)


def test_old_s0_cannot_initialize_new_training():
    state = deepcopy(make_agent().state_dict())
    state["policy_contract"] = "legacy_s0_contract"
    with pytest.raises(ValueError, match="old Base migration is unsupported"):
        make_agent().initialize_from_stage_checkpoint(state, action_std=.03)
