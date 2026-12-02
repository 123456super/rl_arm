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


def load_policy_for_evaluation(agent, state, *, allow_stage_transfer=False):
    """Shared loader for evaluation, GUI replay and trajectory diagnostics."""
    if agent.stage == "s0":
        return agent.load_for_evaluation(state)
    transferred = state.get('stage', agent.stage) != agent.stage
    if transferred and allow_stage_transfer:
        if state.get('stage') != 's1' or agent.stage != 's2':
            raise ValueError('evaluation stage transfer supports only S1 to S2')
        agent.initialize_from_stage_checkpoint(state, action_std=agent.action_std_init)
        # Evaluation preserves exploration metadata too, although actions are deterministic.
        import torch
        with torch.no_grad():
            agent.actor_log_std.copy_(state['actor_log_std'].to(agent.device))
    else:
        agent.load_state_dict(state)
    return 'stage_transfer' if transferred else 'full_state'
