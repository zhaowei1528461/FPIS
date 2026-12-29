"""Optional longitudinal controls for the SUMO-owned traffic in both sessions."""
import math


# Per-vehicle desired headway (s) and Krauss imperfection (sigma). These are
# experiment presets, not calibrated driver classes. Normal matches the course.
STYLE_PARAMETERS = {
    'aggressive': (.75, .15),
    'conservative': (1.60, .25),
    'normal': (.95, .50),
    'hesitant': (1.35, .80),
    'competitive': (.85, .30),
    'passive': (1.15, .40),
}


def _natural_acceleration(vehicle, name, dt):
    """Estimate the next SUMO car-following acceleration from pre-action data.

    The bundled routes use Krauss with one action and dawdling draw per tick.
    Use its mean dawdling correction (MSCFModel_Krauss::dawdle2), not a draw
    from SUMO's RNG. Junction decisions and lateral interactions remain with
    SUMO, so this is a proxy, not an exact counterfactual simulation.

    getAcceleration and even getSpeedWithoutTraCI on a commanded tick can
    reflect the previous intervention. Neither is used as a fresh baseline.
    """
    speed = vehicle.getSpeed(name)
    accel = vehicle.getAccel(name)  # vehicle type limit, not measured acceleration
    sigma = vehicle.getImperfection(name)
    allowed = vehicle.getAllowedSpeed(name)
    if (not all(math.isfinite(x) for x in (speed, accel, sigma, allowed))
            or min(speed, allowed) < 0 or accel <= 0 or not 0 <= sigma <= 1):
        return None
    target = min(allowed, speed + accel * dt)
    leader = vehicle.getLeader(name)
    # TraCI uses either None or ('', -1) for no leader depending on version.
    if leader and leader[0]:
        if not hasattr(vehicle, 'getFollowSpeed'):
            return None
        front, gap = leader
        front_speed = vehicle.getSpeed(front)
        decel = vehicle.getApparentDecel(front)
        if (not all(math.isfinite(x) for x in (gap, front_speed, decel))
                or front_speed < 0 or decel <= 0):
            return None
        follow = vehicle.getFollowSpeed(name, speed, max(0., gap), front_speed, decel, front)
        if not math.isfinite(follow) or follow < 0:
            return None
        target = min(target, follow)
    return (target - speed) / dt - .5 * sigma * min(target, accel)


class SumoBackgroundDriving:
    """Sessions resolve only SUMO-owned actors via _background_target."""

    def background_profile(self, actor_id):
        """Read current SUMO preferences at plan time without guessing a style class."""
        target = self._background_target(actor_id)
        if target is None:
            return None
        vehicle, name = target
        return dict(tau_s=vehicle.getTau(name), sigma=vehicle.getImperfection(name),
                    speed_factor=vehicle.getSpeedFactor(name))

    def set_background_style(self, actor_id, style):
        """Persist a style on this NPC alone, including between PPO events."""
        if style not in STYLE_PARAMETERS:
            raise ValueError('Unknown background driving style: ' + str(style))
        target = self._background_target(actor_id)
        if target is None:
            return False
        vehicle, name = target
        tau, sigma = STYLE_PARAMETERS[style]
        vehicle.setTau(name, tau)
        vehicle.setImperfection(name, sigma)
        return True

    def natural_acceleration(self, actor_id):
        """Return m/s², or None to let SUMO drive if unavailable or invalid."""
        target = self._background_target(actor_id)
        if target is None:
            return None
        vehicle, name = target
        return _natural_acceleration(vehicle, name, self.config.dt)

    def release_background(self, actor_id):
        """Clear the speed timeline on switch, retaining style and safety modes."""
        target = self._background_target(actor_id, releasing=True)
        if target is None:
            return False
        vehicle, name = target
        vehicle.setSpeed(name, -1.)
        return True
