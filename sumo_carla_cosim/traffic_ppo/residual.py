"""Shared task-conditioned policy for one longitudinal SUMO acceleration residual."""
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus

from .history import Observation
from .network import TrafficEncoder
from .ppo import PPOBase
from .scenario import MISSIONS, STYLES


CONDITION_FEATURES = (tuple('style_' + style for style in STYLES)
                      + tuple('mission_' + mission for mission in MISSIONS)
                      + ('intensity', 'active', 'previous_action', 'baseline_div_5', 'baseline_valid'))
WEAKNESSES = ('gap_selection', 'yield_decision', 'braking_response')
SEMANTIC_FEATURES = (CONDITION_FEATURES[:-5] + tuple('target_' + w for w in WEAKNESSES)
                     + CONDITION_FEATURES[-5:])


@dataclass(frozen=True)
class ResidualObservation(Observation):
    actor_id: int
    slot: int          # Index in this frame's actor_ids. Never reused across frames.
    context: np.ndarray


def condition(traffic, actor_id, style, mission, intensity, active, previous_action, baseline,
              target_weakness=None):
    """Resolve the real ID to its current token, keeping arbitrary ID numbers out of the MLP."""
    slots = np.flatnonzero(traffic.actor_ids == actor_id)
    if actor_id < 0 or len(slots) != 1 or not traffic.valid[slots[0] + 1, -1]:
        raise ValueError('Controlled vehicle must be present exactly once')
    if not (0 <= intensity <= 1 and -1 <= previous_action <= 1):
        raise ValueError('Invalid interaction intensity or previous action')
    features = SEMANTIC_FEATURES if target_weakness is not None else CONDITION_FEATURES
    context = np.zeros(len(features), np.float32)
    context[STYLES.index(style)] = 1.
    context[len(STYLES) + MISSIONS.index(mission)] = 1.
    if target_weakness is not None:
        context[len(STYLES) + len(MISSIONS) + WEAKNESSES.index(target_weakness)] = 1.
    context[-5:] = (intensity, active, previous_action,
                    0. if baseline is None else baseline / 5., baseline is not None)
    if not np.isfinite(context).all():
        raise ValueError('Nonfinite residual policy input')
    return ResidualObservation(traffic.tracks, traffic.valid, traffic.actor_ids,
                               int(actor_id), int(slots[0]), context)


@dataclass(frozen=True)
class ResidualTransition:
    obs: Optional[ResidualObservation]
    action: float      # Applied policy output u = tanh(latent), before simulator constraints
    log_prob: float
    value: float
    latent: float      # Pre-tanh sample, retained even when float32 tanh rounds to +/-1
    reward: float
    active: bool       # Accepted command
    bootstrap: Optional[float]  # None for continuation, 0 for end, V(next) for timeout
    event_id: int
    frame: int         # Source physics tick


def residual_advantages(rows, last_value, gamma, lam):
    """GAE in chronological order for a single active controller at each tick."""
    result = np.zeros(len(rows), np.float32)
    carry = 0.
    for i in reversed(range(len(rows))):
        row = rows[i]
        if not row.active:
            # A rejected command or idle tick cannot supply a value or policy credit.
            last_value = carry = 0.
            continue
        if row.bootstrap is not None:
            last_value, carry = row.bootstrap, 0.
        elif i + 1 < len(rows):
            nxt = rows[i + 1]
            if (not nxt.active or nxt.frame != row.frame + 1 or nxt.event_id != row.event_id
                    or nxt.obs.actor_id != row.obs.actor_id):
                last_value = carry = 0.
        delta = row.reward + gamma * last_value - row.value
        carry = delta + gamma * lam * carry
        result[i] = carry
        last_value = row.value
    return result


class ResidualActorCritic(TrafficEncoder):
    def __init__(self, width=64, heads=4, layers=2, semantic=False):
        super().__init__(width, heads, layers)
        features = 2 * width + len(SEMANTIC_FEATURES if semantic else CONDITION_FEATURES)
        self.actor = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, 1))
        self.log_std = nn.Parameter(torch.tensor(-.5))

    def forward(self, tracks, valid, slots, context):
        scene = super().forward(tracks, valid)
        selected = scene[torch.arange(len(scene), device=scene.device), slots + 1]
        x = torch.cat((scene[:, 0], selected, context), dim=-1)
        return self.actor(x).squeeze(-1), self.log_std.clamp(-5., 1.).exp(), self.critic(x).squeeze(-1)


class SquashedNormal:
    """Density on u in (-1,1), evaluated from stored pre-tanh samples z."""
    def __init__(self, mean, std):
        self.base = Normal(mean, std)

    @staticmethod
    def _log_jacobian(z):
        # log(1 - tanh(z)^2), including the saturated tails without atanh or clipping.
        return 2. * (math.log(2.) - z - softplus(-2. * z))

    def log_prob(self, z):
        return self.base.log_prob(z) - self._log_jacobian(z)

    def entropy(self):
        # H(tanh Z) = H(Z) + E[log |du/dz|]. Reparameterize the expectation.
        return self.base.entropy() + self._log_jacobian(self.base.rsample())


class ResidualPPO(PPOBase):
    _advantages = staticmethod(residual_advantages)

    def __init__(self, *, width=64, heads=4, layers=2, semantic=False, **kwargs):
        super().__init__(ResidualActorCritic(width, heads, layers, semantic), **kwargs)

    def _batch(self, observations):
        slots = torch.tensor([obs.slot for obs in observations], device=self.device)
        context = torch.as_tensor(np.stack([obs.context for obs in observations]), device=self.device)
        return (*super()._batch(observations), slots, context)

    def _actions(self, rows):
        return torch.tensor([row.latent for row in rows], dtype=torch.float32, device=self.device)

    def _evaluate(self, *inputs):
        mean, std, value = self.model(*inputs)
        return SquashedNormal(mean, std), value

    @torch.no_grad()
    def select_many(self, observations, deterministic=False):
        """One policy call for any number of independent actor conditions."""
        if not observations:
            return []
        policy, value = self._evaluate(*self._batch(observations))
        z = policy.base.mean if deterministic else policy.base.sample()
        return list(zip(z.tanh().tolist(), policy.log_prob(z).tolist(), value.tolist(), z.tolist()))

    def select(self, obs, deterministic=False):
        return self.select_many([obs], deterministic)[0]
