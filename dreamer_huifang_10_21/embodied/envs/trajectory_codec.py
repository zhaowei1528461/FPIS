"""Optional interval-velocity diffusion; public outputs stay normalized x/y."""
import math

import torch
from torch import nn


class TrajectoryCodec(nn.Module):
    def __init__(self, space='position', dt=None, normalizer=None):
        super().__init__()
        if space not in ('position', 'velocity'):
            raise ValueError('Unknown trajectory space')
        self.space, self.dt = space, dt
        if space == 'position':
            return
        if dt is None or not math.isfinite(float(dt)) or float(dt) <= 0:
            raise ValueError('Velocity trajectory space requires a positive finite dt')
        self.dt = float(dt)
        if not isinstance(normalizer, dict) or normalizer.get('coordinate_frame') != 'ego-centric':
            raise ValueError('Velocity trajectory space requires the frozen ego-centric normalizer')
        mean = torch.as_tensor(normalizer.get('mean', []), dtype=torch.float32)
        std = torch.as_tensor(normalizer.get('std', []), dtype=torch.float32)
        if mean.shape != (8,) or std.shape != (8,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Invalid frozen normalizer for trajectory codec')
        self.register_buffer('position_std', std[:2].clone())
        self.register_buffer('velocity_mean', mean[2:4].clone())
        self.register_buffer('velocity_std', std[2:4].clone())

    @staticmethod
    def _anchor(condition, batch):
        history, mask = condition.get('target_history'), condition.get('target_mask')
        if (not torch.is_tensor(history) or history.ndim != 3 or history.shape[0] != batch
                or history.shape[1] < 1 or history.shape[2] != 8 or not torch.is_tensor(mask)
                or tuple(mask.shape) != tuple(history.shape[:-1]) or not mask[:, -1].bool().all()
                or not torch.isfinite(history[:, -1, :2]).all()):
            raise ValueError('Velocity trajectory space requires a finite recorded target anchor')
        return history[:, -1, :2]

    def encode_future(self, positions, condition):
        if self.space == 'position':
            return positions
        if positions.ndim != 3 or positions.shape[-1] != 2 or positions.shape[1] < 1 or not torch.isfinite(positions).all():
            raise ValueError('Expected finite complete future positions[B,F,2]')
        anchor = self._anchor(condition, len(positions))
        previous = torch.cat((anchor[:, None], positions[:, :-1]), dim=1)
        # Position means cancel in the difference. Avoid adding/subtracting a
        # large map offset before differencing nearby points.
        velocity = (positions-previous)*self.position_std/self.dt
        return (velocity-self.velocity_mean)/self.velocity_std

    def decode_samples(self, samples, condition):
        if self.space == 'position':
            return samples
        if samples.ndim != 4 or samples.shape[-1] != 2 or min(samples.shape[1:3]) < 1:
            raise ValueError('Expected velocity samples[B,K,F,2]')
        anchor = self._anchor(condition, len(samples))
        velocity = samples*self.velocity_std+self.velocity_mean
        increments = velocity*self.dt/self.position_std
        return anchor[:, None, None]+torch.cumsum(increments, dim=-2)
