"""Bridge the background policy to NanhuCosimEnv's one-tick callback pair."""
import math

from python_onsite.geometry import Box, overlap, six_point_distance
from python_onsite.risk_prediction import ctra_pose

from .history import TrafficHistory
from .ppo import Transition


def proximity(ego, npc):
    """Short-horizon proximity of this pair, distinct from contact and global cost."""
    def box_at(car, speed, acc, t):
        x, y, yaw, _ = ctra_pose(car.x, car.y, car.yaw, speed, acc, car.yaw_rate, t)
        return Box(x, y, car.length, car.width, yaw)

    gap = math.inf
    for t in (0., .5, 1., 1.5, 2.):
        a = box_at(ego, ego.vx, ego.ax, t)
        b = box_at(npc, npc.speed, npc.acceleration, t)
        if overlap(a, b):
            return 1.
        gap = min(gap, six_point_distance(a, b))
    return math.exp(-gap / 10.)


class TrafficController:
    def __init__(self, policy, candidates, accelerations, deterministic=False):
        if not all(math.isfinite(a) for a in accelerations) or not min(accelerations) < 0 < max(accelerations):
            raise ValueError('Provide finite acceleration levels of both signs')
        self.history = TrafficHistory(candidates)
        self.policy, self.accelerations = policy, tuple(accelerations)
        self.deterministic = deterministic
        self.reset()

    def reset(self):
        self.history.reset()
        self.current = self.pending = None

    def observe(self, frame, session):
        eligible = session.controllable_ids() if hasattr(session, 'controllable_ids') else None
        return self.history.push(frame, eligible)

    def before_step(self, frame, session):
        if self.pending is not None:
            raise RuntimeError('Finish each PPO transition before the next tick. Set action_repeat=1.')
        if self.current is None:
            self.current = self.observe(frame, session)
        action, logp, value = self.policy.select(self.current, self.deterministic)
        self.pending = self.current, action, logp, value
        slot, level = divmod(action, len(self.accelerations))
        self.actor = self.requested = None
        self.slot = None
        if slot < len(self.current.actor_ids):
            actor = int(self.current.actor_ids[slot])
            if actor < 0:
                raise RuntimeError('Policy selected a padded vehicle')
            self.requested = self.accelerations[level]
            self.slot = slot
            if session.command_background_acceleration(actor, self.requested):
                self.actor = actor
        return self.actor

    def after_step(self, frame, session, done):
        self.current = self.observe(frame, session)
        selected = next((o for o in frame.obstacles if o.id == self.actor), None)
        self.measured = selected.acceleration if selected is not None else None
        self.risk = proximity(frame.ego, selected) if selected is not None else 0.
        self.contact = bool(self.actor is not None and frame.collision
                            and session.background_contact(self.actor, frame))
        self.reward = .5 * self.risk + 20. * self.contact

    def finish(self, terminal, truncated):
        # The legacy after_step hook only has 'done'. Use both flags from env.step here.
        bootstrap = 0. if terminal else self.policy.value(self.current) if truncated else None
        row = Transition(*self.pending, self.reward, self.actor is not None, bootstrap)
        self.pending = None
        return row
