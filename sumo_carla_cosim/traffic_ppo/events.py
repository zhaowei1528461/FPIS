"""Ordered, latched events on the simulation clock. No model calls here."""
from collections import Counter, deque
from dataclasses import dataclass
import math

from .scenario import Actor


def merge_stations(reference, road_map):
    """Route stations at which two or more directed lanes feed the same lane."""
    incoming = Counter(dest for edges in road_map.successors.values() for dest in edges)
    previous = None
    stations = []
    for point in reference.points:
        key = point['lane_key']
        if previous != key and incoming[key] > 1:
            stations.append(float(point['s']))
        previous = key
    return stations


def triggered(trigger, ego, car, previous_ax, merge_distance):
    if trigger == 'immediate':
        return True
    if trigger == 'ego_approaching_merge':
        return merge_distance is not None and 0 <= merge_distance <= 25.
    if trigger == 'ego_entering_merge':
        return merge_distance is not None and abs(merge_distance) <= 4.
    if trigger == 'ego_start_acceleration':
        return previous_ax is not None and previous_ax < .3 <= ego.ax
    if trigger == 'ego_braking':
        return ego.ax <= -.5
    if trigger == 'close_gap':
        return math.hypot(ego.x - car.x, ego.y - car.y) <= 15.
    raise ValueError('Unknown event trigger: ' + str(trigger))


@dataclass
class Event:
    number: int
    actor: Actor
    waited: int = 0
    elapsed: int = 0


class EventQueue:
    def __init__(self, dynamic=False):
        self.events = deque()
        self.count = 0
        self.dynamic = dynamic
        self.completed = set()

    def install(self, plan, session, styles):
        if self.events:
            raise RuntimeError('Cannot replace a running event')
        self.completed.clear()
        unavailable = []
        for actor in plan.actors:
            if not session.set_background_style(actor.vehicle_id, actor.style):
                unavailable.append(actor.vehicle_id)
                continue
            styles[actor.vehicle_id] = actor.style
            if actor.ppo_control:
                self.count += 1
                self.events.append(Event(self.count, actor))
        return unavailable

    def finish(self, success):
        event = self.events.popleft()
        if success:
            self.completed.add(event.actor.vehicle_id)

    def select(self, frame, available, previous_ax, merge_distance):
        """Never preempt a latched event. In dynamic mode check independent tasks in priority order."""
        cars = {npc.id: npc for npc in frame.obstacles}
        skipped = []
        pending = set(self.retained_ids())
        for event in list(self.events):
            actor = event.actor
            prior = getattr(actor, 'after_vehicle_id', None)
            if actor.vehicle_id not in available or actor.vehicle_id not in cars:
                skipped.append((event.number, 'absent'))
            elif prior is not None and prior not in self.completed:
                if prior in pending:
                    continue
                skipped.append((event.number, 'dependency_failed'))
            elif event.elapsed or triggered(actor.trigger, frame.ego, cars[actor.vehicle_id],
                                            previous_ax, merge_distance):
                if event is not self.events[0]:
                    self.events.remove(event)
                    self.events.appendleft(event)
                return event, skipped
            elif event.waited < actor.wait_steps:
                event.waited += 1
                if not self.dynamic:
                    return None, skipped
                continue
            else:
                skipped.append((event.number, 'expired'))
            pending.discard(actor.vehicle_id)
            self.events.remove(event)
        return None, skipped

    def retained_ids(self):
        return [e.actor.vehicle_id for e in self.events]
