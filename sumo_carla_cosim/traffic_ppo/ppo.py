"""Shared single-worker PPO optimizer and the masked categorical baseline."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

from .history import Observation
from .network import ActorCritic, joint_policy


@dataclass(frozen=True)
class Transition:
    obs: Observation
    action: int
    log_prob: float
    value: float
    reward: float
    active: bool
    # None within an episode, 0 at a terminal, V(final observation) at truncation.
    bootstrap: Optional[float]


def advantages(rows, last_value, gamma, lam):
    result = np.empty(len(rows), np.float32)
    carry = 0.
    for i in reversed(range(len(rows))):
        row = rows[i]
        if row.bootstrap is not None:
            last_value, carry = row.bootstrap, 0.
        delta = row.reward + gamma * last_value - row.value
        carry = delta + gamma * lam * carry
        result[i] = carry
        last_value = row.value
    return result


class PPOBase:
    """Subclasses supply the policy distribution, stored samples and GAE boundaries."""
    def __init__(self, model, *, device='cpu', lr=3e-4,
                 gamma=.99, lam=.95, clip=.2, entropy_coef=.01, value_coef=.5,
                 max_grad_norm=.5, epochs=4, batch_size=64):
        if not (epochs > 0 and batch_size > 0 and 0 <= gamma <= 1 and 0 <= lam <= 1
                and 0 < clip < 1 and lr > 0 and max_grad_norm > 0):
            raise ValueError('Invalid PPO parameters')
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.max_grad_norm, self.epochs, self.batch_size = max_grad_norm, epochs, batch_size

    def _batch(self, observations):
        return (torch.as_tensor(np.stack([o.tracks for o in observations]), device=self.device),
                torch.as_tensor(np.stack([o.valid for o in observations]), device=self.device))

    @torch.no_grad()
    def value(self, obs):
        return self.model(*self._batch([obs]))[-1].item()

    def update(self, rows, last_value):
        # Keep gaps in the GAE time axis. Never optimize rejected or padded commands.
        indices = [i for i, row in enumerate(rows) if row.active]
        stats = dict(samples=len(rows), active=len(indices), optimizer_steps=0)
        if not indices:
            return stats
        raw = self._advantages(rows, last_value, self.gamma, self.lam)[indices]
        used = [rows[i] for i in indices]
        inputs = self._batch([row.obs for row in used])
        actions = self._actions(used)
        old = torch.tensor([row.log_prob for row in used], device=self.device)
        adv = torch.as_tensor(raw, device=self.device)
        returns = adv + torch.tensor([row.value for row in used], device=self.device)
        if len(used) > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        totals = []
        for _ in range(self.epochs):
            for idx in torch.randperm(len(used), device=self.device).split(self.batch_size):
                policy, value = self._evaluate(*(x[idx] for x in inputs))
                log_ratio = policy.log_prob(actions[idx]) - old[idx]
                ratio = log_ratio.exp()
                if not totals:
                    stats['initial_ratio_error'] = (ratio - 1).abs().max().item()
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                actor = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                critic = (value - returns[idx]).square().mean()
                entropy = policy.entropy().mean()
                loss = actor + self.value_coef * critic - self.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite PPO loss')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm,
                                                error_if_nonfinite=True)
                self.optimizer.step()
                stats['optimizer_steps'] += 1
                with torch.no_grad():
                    kl = (ratio - 1 - log_ratio).mean()
                    totals.append(torch.stack((actor, critic, entropy, kl, norm)).detach())
        means = torch.stack(totals).mean(0).tolist()
        stats.update(zip(('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'grad_norm'), means))
        return stats


class PPO(PPOBase):
    _advantages = staticmethod(advantages)

    def __init__(self, *, width, heads, layers, actions, **kwargs):
        if actions < 2:
            raise ValueError('Invalid PPO parameters')
        super().__init__(ActorCritic(width, heads, layers, actions), **kwargs)

    def _actions(self, rows):
        return torch.tensor([row.action for row in rows], device=self.device)

    def _evaluate(self, x, valid):
        scores, acceleration, value = self.model(x, valid)
        return joint_policy(scores, acceleration, valid[:, 1:, -1]), value

    @torch.no_grad()
    def select(self, obs, deterministic=False):
        policy, value = self._evaluate(*self._batch([obs]))
        action = policy.probs.argmax(1) if deterministic else policy.sample()
        return action.item(), policy.log_prob(action).item(), value.item()
