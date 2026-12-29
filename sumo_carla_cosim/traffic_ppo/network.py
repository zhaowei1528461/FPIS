"""Shared temporal encoder, ego-to-traffic attention and joint actor/critic."""
import torch
from torch import nn
from torch.distributions import Categorical

from .history import FEATURES, HISTORY


def joint_policy(scores, acceleration, eligible):
    """Index i*A + j denotes vehicle i, acceleration j. K*A is empty-scene no-op."""
    empty = ~eligible.any(dim=1, keepdim=True)
    masked = scores.masked_fill(~eligible, -torch.inf)
    # Include a no-op before normalizing to avoid softmax over only -inf.
    noop = torch.zeros_like(scores[:, :1]).masked_fill(~empty, -torch.inf)
    vehicle_logp = torch.cat((masked, noop), dim=1).log_softmax(dim=1)
    joint = vehicle_logp[:, :-1, None] + acceleration.log_softmax(dim=-1)
    return Categorical(logits=torch.cat((joint.flatten(1), vehicle_logp[:, -1:]), dim=1))


class TrafficEncoder(nn.Module):
    def __init__(self, width=64, heads=4, layers=2):
        super().__init__()
        self.project = nn.Linear(len(FEATURES), width)
        self.position = nn.Parameter(torch.randn(1, HISTORY, width) * .02)
        # No dropout: identical observations must have identical on-policy log probabilities.
        temporal = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.,
                                              activation='gelu', batch_first=True)
        self.temporal = nn.TransformerEncoder(temporal, layers, enable_nested_tensor=False)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.interaction = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.,
                                                     activation='gelu', batch_first=True)

    def forward(self, tracks, valid):
        batch, count, steps, features = tracks.shape
        x = tracks.masked_fill(~valid.unsqueeze(-1), 0.).reshape(-1, steps, features)
        padding = ~valid.reshape(-1, steps)
        # Fully padded tracks get one harmless token, removed before spatial attention.
        padding[:, -1] = False
        encoded = self.temporal(self.project(x) + self.position, src_key_padding_mask=padding)
        present = valid[:, :, -1]
        tokens = encoded[:, -1].reshape(batch, count, -1).masked_fill(~present[..., None], 0.)
        ego, cars = tokens[:, :1], tokens[:, 1:]
        missing = ~present[:, 1:]
        empty = missing.all(dim=1)
        missing[empty, 0] = False
        context, _ = self.cross(ego, cars, cars, key_padding_mask=missing, need_weights=False)
        ego = self.norm(ego + context.masked_fill(empty[:, None, None], 0.))
        return self.interaction(torch.cat((ego, cars), dim=1), src_key_padding_mask=~present)


class ActorCritic(TrafficEncoder):
    """Inherit the encoder so legacy checkpoint parameter names stay unchanged."""
    def __init__(self, width=64, heads=4, layers=2, actions=4):
        super().__init__(width, heads, layers)
        self.actor = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, actions + 1))
        self.critic = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, tracks, valid):
        scene = super().forward(tracks, valid)
        ego, cars = scene[:, :1], scene[:, 1:]
        logits = self.actor(torch.cat((cars, ego.expand_as(cars)), dim=-1))
        return logits[..., 0], logits[..., 1:], self.critic(ego[:, 0]).squeeze(-1)
