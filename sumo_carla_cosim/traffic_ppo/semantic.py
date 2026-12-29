"""Observable pairwise reward signals. No predicted states are used as outcomes."""
import math

from python_onsite.background_driving import STYLE_PARAMETERS


def _clamp(x):
    return max(0., min(1., x))


def _ahead(follower, leader):
    """Bumper gap for similarly oriented vehicles in the same local corridor."""
    dx, dy = leader.x - follower.x, leader.y - follower.y
    c, s = math.cos(follower.yaw), math.sin(follower.yaw)
    along, lateral = c*dx+s*dy, c*dy-s*dx
    if (not 0 < along <= 40. or abs(lateral) > .5*(follower.width+leader.width)
            or math.cos(leader.yaw-follower.yaw) < .9):
        return None
    return along - .5*(leader.length+follower.length)


def _leader(frame, car):
    candidates = [(frame.ego, frame.ego.vx)]
    candidates.extend((o, o.speed) for o in frame.obstacles if o.id != car.id)
    pairs = [(_ahead(car, other), speed) for other, speed in candidates]
    return min((pair for pair in pairs if pair[0] is not None), default=(None, None))


def _intersection(route, station, car):
    """First forward intersection of the current heading ray and ego reference.

    Require transverse motion. Parallel and ambiguous merges get no crossing credit.
    """
    if not hasattr(route, 'at'):
        return None
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    end = min(route.length, station + 30.)
    start = station
    a = route.at(start)
    while start < end:
        stop = min(start + 1., end)
        b = route.at(stop)
        dx, dy = b['x']-a['x'], b['y']-a['y']
        det = dx*s - dy*c
        if abs(det) > .34 * math.hypot(dx, dy):
            u = ((car.x-a['x'])*s - (car.y-a['y'])*c) / det
            if 0. <= u <= 1.:
                x, y = a['x']+u*dx, a['y']+u*dy
                if 0. < (x-car.x)*c + (y-car.y)*s <= 30.:
                    return start+u*(stop-start), x, y, c, s
        start, a = stop, b
    return None


def planning_evidence(frame, ids, route, station):
    """Pre-action geometry hints, recomputed at activation for the actual reward."""
    hints = {}
    for car in frame.obstacles:
        if car.id not in ids:
            continue
        crossing = _intersection(route, station, car)
        gap, _ = _leader(frame, car)
        hints[car.id] = dict(
            crossing_ahead_m=round(crossing[0]-station, 2) if crossing else None,
            leader_gap_m=round(gap, 2) if gap is not None else None,
            ahead_of_ego=_ahead(frame.ego, car) is not None,
            following_ego=_ahead(car, frame.ego) is not None)
    return hints


class EventObjective:
    """One spatial anchor and at most one observed crossing order per event."""
    def __init__(self):
        self.anchor = None
        self.resolved = False

    def _crossing(self, route, start, end, old, car, ego):
        if self.resolved:
            return None
        if self.anchor is None:
            self.anchor = _intersection(route, start, old)
        if self.anchor is None:
            return None
        station, x, y, c, s = self.anchor
        along = (x-car.x)*c + (y-car.y)*s
        lateral = (y-car.y)*c - (x-car.x)*s
        if (abs(lateral) > 2. or c*math.cos(car.yaw) + s*math.sin(car.yaw) < .85
                or start > station):
            self.anchor = None
            return None
        left = station-end
        eta_ego = max(0., left)/max(ego.vx, .5)
        eta_car = max(0., along)/max(car.speed, .5)
        order = None
        if along <= 0. or left <= 0.:
            self.resolved = True
            # No sub-tick order is inferred when both centers cross on one tick.
            order = ('tie' if along <= 0. and left <= 0. else
                     'background_first' if along <= 0. else 'ego_first')
        return station, eta_ego, eta_car, order

    def observe(self, actor, target, before, after, route, start, end, dt, baseline):
        score = dict(mission=0., style=0., weakness=0., unrealistic=0.,
                     mission_available=False, weakness_available=False, order=None)
        old = next((o for o in before.obstacles if o.id == actor.vehicle_id), None)
        car = next((o for o in after.obstacles if o.id == actor.vehicle_id), None)
        if old is None or car is None:
            return score
        ego = after.ego
        tau, sigma = STYLE_PARAMETERS[actor.style]
        gap, leader_speed = _leader(after, car)
        # Use measured, not requested, longitudinal motion. A style with more
        # SUMO randomness permits larger deviations from its natural baseline.
        agreement = math.exp(-abs(car.acceleration-baseline)/(.5+sigma))
        spacing = None
        if gap is not None:
            desired = 2. + tau*car.speed
            spacing = math.exp(-abs(gap-desired)/max(desired, 2.)) if gap > 0. else 0.
            score.update(leader_gap_m=gap, desired_gap_m=desired)
        score['style'] = agreement if spacing is None else .5*(agreement+spacing)
        jerk = abs(car.acceleration-old.acceleration)/dt
        score['jerk_mps3'] = jerk
        score['unrealistic'] = _clamp(max((jerk-5.)/15., (abs(car.acceleration)-3.)/3.,
                                          0. if gap is None else 1.-gap))
        cross = self._crossing(route, start, end, old, car, ego)
        ahead = _ahead(ego, car)
        behind = _ahead(car, ego)
        response = _clamp(-ego.ax/3.)
        if cross:
            station, te, tb, order = cross
            score.update(conflict_station_m=station, ego_eta_s=te, actor_eta_s=tb, order=order)
            # ETA is only dense shaping. Completed order is paid once and
            # requires a separation of at least one second for full credit.
            margin = te-tb
            urgency = _clamp((6.-min(te,tb))/3.)
            contest = math.exp(-abs(margin)/1.5)*urgency*_clamp(min(ego.vx, car.speed))
            if actor.mission in ('pass_first', 'yield'):
                direction = 1. if actor.mission == 'pass_first' else -1.
                progress = .25*math.tanh(margin/1.5)*urgency
                if order:
                    progress = max(-1., min(1., margin))
                score.update(mission_available=True, mission=direction*progress)
            elif actor.mission == 'compete_for_gap':
                score.update(mission_available=True, mission=contest)
            if target == 'gap_selection':
                score.update(weakness_available=True, weakness=urgency*math.exp(-abs(abs(margin)-1.5)))
            elif target == 'yield_decision':
                slowing = max(-ego.ax, (before.ego.vx-ego.vx)/dt)
                # Early giving way or observing the background vehicle go first.
                yield_signal = max(contest*_clamp(slowing), float(order == 'background_first')*_clamp(te/2.))
                score.update(weakness_available=True, weakness=yield_signal)
            elif target == 'braking_response':
                score.update(weakness_available=True, weakness=contest*response)
        elif ahead is not None and ego.vx > .5:
            headway = max(0., ahead)/ego.vx
            if target == 'gap_selection':
                score.update(weakness_available=True, weakness=math.exp(-abs(headway-1.5)))
            elif target == 'braking_response' and ego.vx > car.speed:
                score.update(weakness_available=True, weakness=_clamp((3.-headway)/2.)*response)
        if actor.mission == 'slow_follow' and spacing is not None:
            score.update(mission_available=True, mission=spacing*math.exp(-abs(car.speed-leader_speed)/2.))
        elif actor.mission == 'yield' and not cross and behind is not None:
            prior_gap = _ahead(old, before.ego)
            if prior_gap is not None:
                # Reward opening a usable slot, not indefinitely dropping back.
                score.update(mission_available=True, mission=_clamp((behind-prior_gap)/(2.*dt))
                             * _clamp((15.-behind)/5.) * _clamp(behind/2.))
        return score
