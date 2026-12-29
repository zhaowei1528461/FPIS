"""Actor-aligned rolling observations in the latest ego's right-handed frame."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

HISTORY = 21
FEATURES = ('x', 'y', 'vx', 'vy', 'ax', 'ay', 'sin_yaw', 'cos_yaw',
            'yaw_rate', 'length', 'width')
SCALE = np.array([100., 100., 10., 10., 5., 5., 1., 1., 1., 5., 2.], np.float32)


@dataclass(frozen=True)
class Observation:
    tracks: np.ndarray     # [1 + K, T, F], ego first
    valid: np.ndarray      # [1 + K, T], True for a measured state
    actor_ids: np.ndarray  # [K], local slot -> simulator ID, -1 for padding

    def scene(self):
        """Export only the pre-action measurement in SI units, never future labels."""
        rows = [dict(zip(FEATURES, (round(float(v), 4) for v in row)))
                for row in self.tracks[:, -1] * SCALE]
        vehicles = [dict(vehicle_id=int(actor), **state)
                    for actor, state in zip(self.actor_ids, rows[1:]) if actor >= 0]
        return dict(ego=rows[0], vehicles=vehicles)


def _snapshot(vehicle, ego=False):
    vehicle.validate()
    if ego:
        vx, vy, ax, ay = vehicle.vx, vehicle.vy, vehicle.ax, vehicle.ay
    else:
        vx, vy, ax, ay = vehicle.speed, 0., vehicle.acceleration, 0.
    return (vehicle.x, vehicle.y, vehicle.yaw, vx, vy, ax, ay,
            vehicle.yaw_rate, vehicle.length, vehicle.width)


class TrafficHistory:
    def __init__(self, candidates):
        if candidates < 1:
            raise ValueError('At least one candidate slot is required')
        self.candidates = candidates
        self.frames = deque(maxlen=HISTORY)

    def reset(self):
        self.frames.clear()

    def push(self, frame, controllable=None, *, retain=()):
        if self.frames and frame.frame != self.frames[-1][0] + 1:
            raise ValueError('History requires one sample per physics tick and reset per episode')
        ego = _snapshot(frame.ego, ego=True)
        others = {o.id: _snapshot(o) for o in frame.obstacles}
        if len(others) != len(frame.obstacles) or any(i < 0 for i in others):
            raise ValueError('Expected unique nonnegative actor IDs')
        self.frames.append((frame.frame, ego, others))
        x, y, yaw = ego[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        eligible = others.keys() if controllable is None else others.keys() & controllable
        ids = sorted(eligible, key=lambda i: ((others[i][0] - x)**2 + (others[i][1] - y)**2, i))
        chosen = ids[:self.candidates]
        if retain:
            # Keep scheduled vehicles even if another car overtakes them in distance rank.
            # Preserve distance ordering and never synthesize an absent/expired ID.
            pinned = set(retain).intersection(ids)
            nearest = [i for i in ids if i not in pinned][:max(0, self.candidates - len(pinned))]
            keep = pinned.union(nearest)
            chosen = [i for i in ids if i in keep][:self.candidates]
        actor_ids = np.full(self.candidates, -1, np.int64)
        actor_ids[:len(chosen)] = chosen
        tracks = np.zeros((1 + self.candidates, HISTORY, len(FEATURES)), np.float32)
        valid = np.zeros(tracks.shape[:2], bool)
        for t, (_, origin, vehicles) in enumerate(self.frames, HISTORY - len(self.frames)):
            for slot, state in enumerate([origin] + [vehicles.get(i) for i in chosen]):
                if state is None:
                    continue
                px, py, h, vx, vy, ax, ay, rate, length, width = state
                dx, dy = px - x, py - y
                ch, sh = math.cos(h - yaw), math.sin(h - yaw)
                tracks[slot, t] = (c*dx + s*dy, -s*dx + c*dy, ch*vx - sh*vy, sh*vx + ch*vy,
                                   ch*ax - sh*ay, sh*ax + ch*ay, sh, ch, rate, length, width)
                valid[slot, t] = True
        tracks /= SCALE
        if not np.isfinite(tracks).all():
            raise ValueError('Nonfinite traffic history')
        return Observation(tracks, valid, actor_ids)
