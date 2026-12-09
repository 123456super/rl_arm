"""Categorical PPO for the gate only; frozen motion policies never enter it."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from rl_risk_sac.risk.rl_gate import GATE_KEYS, GateActorCritic


@dataclass(frozen=True)
class GatePPOSettings:
    actor_lr: float = 1.e-4
    critic_lr: float = 3.e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip_ratio: float = .20
    entropy_coef: float = .01
    target_kl: float = .02
    max_grad_norm: float = .5
    epochs: int = 4
    batch_size: int = 256

    def __post_init__(self):
        if any(not np.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError('gate PPO parameters must be finite and nonnegative')
        if (not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1
                or not 0 < self.clip_ratio < 1
                or min(self.actor_lr, self.critic_lr, self.target_kl, self.max_grad_norm) <= 0
                or any(isinstance(v, bool) or int(v) != v or v < 1 for v in (self.epochs, self.batch_size))):
            raise ValueError('invalid gate PPO settings')


def finite_horizon_gae(rewards, values, dones, last_values, gamma, gae_lambda):
    """Task timeout is terminal: its remaining-time input reaches zero.

    Nonterminal rollout boundaries bootstrap; episode boundaries never carry
    an advantage or a value from the next scene back into the previous one.
    """
    rewards, values = np.asarray(rewards), np.asarray(values)
    dones, last_values = np.asarray(dones), np.asarray(last_values)
    if (rewards.ndim != 2 or values.shape != rewards.shape or dones.shape != rewards.shape
            or last_values.shape != rewards.shape[1:] or not np.isin(dones, [0, 1]).all()
            or any(not np.isfinite(a).all() for a in (rewards, values, last_values))):
        raise ValueError('invalid gate rollout arrays')
    advantages = np.zeros_like(rewards, dtype=np.float32)
    carry = np.zeros_like(last_values, dtype=np.float32)
    for t in reversed(range(len(rewards))):
        live = 1. - dones[t]
        next_value = last_values if t == len(rewards)-1 else values[t+1]
        delta = rewards[t] + gamma * live * next_value - values[t]
        carry = delta + gamma * gae_lambda * live * carry
        advantages[t] = carry
    return advantages, advantages + values


class GatePPO:
    def __init__(self, model_config, settings: GatePPOSettings, seed=11001):
        self.settings = settings
        self.model = GateActorCritic(**model_config)
        self.actor_optimizer = torch.optim.Adam(self.model.actor.parameters(), lr=settings.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.model.critic.parameters(), lr=settings.critic_lr)
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    @staticmethod
    def tensors(features):
        return {k: torch.as_tensor(features[k], dtype=torch.float32) for k in GATE_KEYS}

    @torch.no_grad()
    def act(self, features):
        tensors = self.tensors(features)
        distribution = self.model.distribution(tensors)
        actions = distribution.sample()
        return (actions.numpy(), distribution.log_prob(actions).numpy(),
                self.model.value(tensors).numpy(), distribution.probs[:, 1].numpy())

    @torch.no_grad()
    def values(self, features):
        return self.model.value(self.tensors(features)).numpy()

    @staticmethod
    def _optimize(loss, optimizer, parameters, max_norm):
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite gate PPO loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite gate PPO gradient')
        optimizer.step()

    def update(self, features, actions, old_logp, advantages, returns):
        inputs = self.tensors(features)
        action = torch.as_tensor(actions, dtype=torch.long)
        logp_old = torch.as_tensor(old_logp, dtype=torch.float32)
        adv = torch.as_tensor(advantages, dtype=torch.float32)
        target = torch.as_tensor(returns, dtype=torch.float32)
        n = len(action)
        if (not n or action.shape != (n,) or not torch.isin(action, torch.tensor([0, 1])).all()
                or any(a.shape != (n,) or not torch.isfinite(a).all() for a in (logp_old, adv, target))
                or any(len(a) != n or not torch.isfinite(a).all() for a in inputs.values())):
            raise ValueError('invalid gate PPO minibatch data')
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1.e-8)
        s = self.settings
        actor_losses, value_losses, entropies, kls = [], [], [], []
        stopped, actor_steps, critic_steps = False, 0, 0
        for _ in range(s.epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, s.batch_size):
                index = torch.as_tensor(order[start:start+s.batch_size])
                x = {key: value[index] for key, value in inputs.items()}
                if not stopped:
                    dist = self.model.distribution(x)
                    log_ratio = dist.log_prob(action[index]) - logp_old[index]
                    ratio = log_ratio.exp()
                    kl = ((ratio - 1.) - log_ratio).mean()
                    if not torch.isfinite(kl):
                        raise FloatingPointError('nonfinite gate PPO KL')
                    kls.append(float(kl.detach()))
                    if float(kl.detach()) > s.target_kl:
                        stopped = True
                    else:
                        entropy = dist.entropy().mean()
                        surrogate = torch.minimum(ratio * adv[index],
                            ratio.clamp(1-s.clip_ratio, 1+s.clip_ratio) * adv[index])
                        actor_loss = -surrogate.mean() - s.entropy_coef * entropy
                        self._optimize(actor_loss, self.actor_optimizer,
                                       self.model.actor.parameters(), s.max_grad_norm)
                        actor_losses.append(float(actor_loss.detach()))
                        entropies.append(float(entropy.detach()))
                        actor_steps += 1
                value_loss = .5 * (self.model.value(x) - target[index]).square().mean()
                self._optimize(value_loss, self.critic_optimizer,
                               self.model.critic.parameters(), s.max_grad_norm)
                value_losses.append(float(value_loss.detach()))
                critic_steps += 1
        self.updates += 1
        with torch.no_grad():
            new_logp = self.model.distribution(inputs).log_prob(action)
            ratio = (new_logp - logp_old).exp()
            final_kl = float(((ratio-1.)-(new_logp-logp_old)).mean())
        return dict(actor_loss=float(np.mean(actor_losses)) if actor_losses else 0.,
                    value_loss=float(np.mean(value_losses)), entropy=float(np.mean(entropies)) if entropies else 0.,
                    kl=final_kl, kl_max=max(kls, default=0.), actor_early_stop=stopped,
                    actor_steps=actor_steps, critic_steps=critic_steps)

    def state_dict(self):
        return dict(model=self.model.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
                    critic_optimizer=self.critic_optimizer.state_dict(), updates=self.updates,
                    numpy_rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state())

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.updates = int(state['updates'])
        self.rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
