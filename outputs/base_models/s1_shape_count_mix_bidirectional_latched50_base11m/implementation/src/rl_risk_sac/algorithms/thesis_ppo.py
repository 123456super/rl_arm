"""Stage dispatch only; reaching and avoidance have independent networks."""
from rl_risk_sac.algorithms.ppo_core import PPONumericalError, _cpu_copy, _require_finite
from rl_risk_sac.algorithms.s0_ppo import S0PPOAgent
from rl_risk_sac.algorithms.avoidance_ppo import AvoidancePPOAgent


def ThesisPPOAgent(obs_dim, action_dim, config):
    """Keep the public constructor while selecting an independent stage agent."""
    stage = str(config["thesis"]["stage"]).lower()
    if stage == "s0":
        return S0PPOAgent(obs_dim, action_dim, config)
    if stage in {"s1", "s2"}:
        return AvoidancePPOAgent(obs_dim, action_dim, config)
    raise ValueError(f"invalid PPO stage: {stage!r}")


def load_policy_for_evaluation(agent, state, *, base_actor_checkpoint=None, use_checkpoint_base=False):
    """Shared loader for evaluation, GUI replay and trajectory diagnostics."""
    if agent.stage == "s0":
        if base_actor_checkpoint is not None:
            raise ValueError('Base override is only valid for S1/S2')
        return agent.load_for_evaluation(state)
    agent.load_state_dict(state)
    from rl_risk_sac.utils.frozen_base import apply_frozen_base
    provenance = apply_frozen_base(agent, checkpoint=base_actor_checkpoint,
                                   use_checkpoint_base=use_checkpoint_base)
    if provenance is not None and not use_checkpoint_base:
        return 'full_state+frozen_base_override'
    return "full_state"
