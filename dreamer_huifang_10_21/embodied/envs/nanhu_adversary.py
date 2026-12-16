"""GA2AD background-vehicle policy adapter for the Nanhu co-simulation."""
import json
import math
from pathlib import Path

import numpy as np


CANDIDATES = 6
FEATURES = 8
STATE_SIZE = 1 + CANDIDATES * FEATURES
ACCELERATIONS = (-1.5, -.5, .5, 1.)


def load_cases(*paths):
    cases = {}
    for path in paths:
        with Path(path).open(encoding='utf-8-sig') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('reason') != 'collision' or row.get('stage') == 'warmup':
                    continue
                if row.get('backend', 'carla') != 'carla' or int(row['scene_id']) == 0:
                    continue
                cases[int(row['scene_id']), int(row['seed'])] = None
    if not cases:
        raise ValueError('No collision scenes with SUMO traffic were found in the episode logs')
    return list(cases)


def episode_assignment(cases, index, ppo_episodes):
    cycle, offset = divmod(index, ppo_episodes + 2)
    if offset < ppo_episodes:
        return 'ppo', cases[(cycle + offset) % len(cases)]
    return ('natural' if offset == ppo_episodes else 'adversarial'), cases[cycle % len(cases)]


def _interaction(ego, npc):
    cosine, sine = math.cos(ego.yaw), math.sin(ego.yaw)
    dx, dy = npc.x - ego.x, npc.y - ego.y
    x, y = cosine * dx + sine * dy, -sine * dx + cosine * dy
    heading = math.atan2(math.sin(npc.yaw - ego.yaw), math.cos(npc.yaw - ego.yaw))
    forward, lateral = math.cos(heading), math.sin(heading)
    vx, vy = npc.speed * forward - ego.vx, npc.speed * lateral
    speed_sq = vx * vx + vy * vy
    time = min(2., max(0., -(x * vx + y * vy) / speed_sq)) if speed_sq > 1e-6 else 0.
    half_length = (ego.length + abs(forward) * npc.length + abs(lateral) * npc.width) / 2
    half_width = (ego.width + abs(lateral) * npc.length + abs(forward) * npc.width) / 2
    gap_x = max(0., abs(x + vx * time) - half_length)
    gap_y = max(0., abs(y + vy * time) - half_width)
    risk = math.exp(-.5 * ((gap_x / 3.) ** 2 + (gap_y / 1.5) ** 2))
    return (x / 20., y / 10., vx / 10., vy / 10., heading / math.pi,
            npc.acceleration / 4., risk, 1.)


class BackgroundAdversary:
    def __init__(self, ppo, activation_value, activation_flag, *, decision_interval_s=0.):
        if not math.isfinite(decision_interval_s) or decision_interval_s < 0:
            raise ValueError('The PPO decision interval must be finite and nonnegative')
        self.ppo = ppo
        self.activation_value = activation_value
        self.activation_flag = activation_flag
        self.decision_interval_s = decision_interval_s

    def begin_episode(self, train):
        self.training = train
        self.active_steps = 0
        self.decisions = 0
        self.active_decisions = 0
        self.credited_contacts = 0
        self.return_ = 0.
        self._decision = None

    def _start_decision(self, frame):
        ego = frame.ego
        candidates = sorted(frame.obstacles,
                            key=lambda npc: ((npc.x - ego.x) ** 2 + (npc.y - ego.y) ** 2, npc.id))[:CANDIDATES]
        state = np.zeros(STATE_SIZE, np.float32)
        state[0] = ego.vx / 10.
        features = state[1:].reshape(CANDIDATES, FEATURES)
        for row, npc in zip(features, candidates):
            row[:] = _interaction(ego, npc)
        action, logprob, value = self.ppo.select_action(state)
        slot, maneuver = map(int, action)
        self._selected_actor = None
        if slot < len(candidates):
            risk = features[slot, -2]
            gate = self.activation_value(risk, features[:, -2].max())
            if self.activation_flag(gate):
                self._selected_actor = candidates[slot].id
        self._acceleration = ACCELERATIONS[maneuver]
        self._decision = state, action, logprob, value
        self._deadline = frame.sim_time + self.decision_interval_s if self.decision_interval_s else 0.
        self._decision_reward = 0.
        self._decision_active = False
        self.decisions += 1

    def before_step(self, frame, session):
        if self._decision is None:
            self._start_decision(frame)
        self._active_actor = None
        actor = self._selected_actor
        if actor is not None and session.command_background_acceleration(actor, self._acceleration):
            self._active_actor = actor
        return self._active_actor

    def after_step(self, frame, session, done):
        actor = self._active_actor
        active = actor is not None
        contact = bool(active and frame.collision and session.background_contact(actor, frame))
        risk = next((_interaction(frame.ego, npc)[-2] for npc in frame.obstacles if npc.id == actor), 0.)
        reward = 20. * contact + .5 * risk
        self.active_steps += int(active)
        self.credited_contacts += int(contact)
        self.return_ += reward
        self._decision_reward += reward
        self._decision_active |= active
        if done or not self.decision_interval_s or frame.sim_time + 1e-6 >= self._deadline:
            if self.training:
                self.ppo.record(*self._decision, self._decision_reward, done,
                                active=self._decision_active)
            self.active_decisions += int(self._decision_active)
            self._decision = None
