"""Bicycle ego mirrored in SUMO, with SUMO as the only integrator of NPCs."""
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

from cosim.sumo_compat import load_sumo_tools, move_to_xy
from cosim.sumo_logging import sumo_log_options
from .background_driving import SumoBackgroundDriving
from .carla_scene import NpcKinematics
from .geometry import wrap
from .models import Obstacle
from .simulation_session import BicycleSession, overlapping
from .sumo_inputs import prepare_background_config


class SumoSession(SumoBackgroundDriving, BicycleSession):
    EGO = 'nanhu-ego'

    def __init__(self, config, planner_config):
        super().__init__(config, planner_config)
        self.connection = self.workdir = None

    def reset(self, route, scene, seed, episode):
        super().reset(route, scene, seed, episode)
        self.actor_ids = {}
        self.kinematics = NpcKinematics()
        sumolib, traci = load_sumo_tools()
        self.tc = traci.constants
        self.workdir = TemporaryDirectory(prefix='nanhu_traffic_')
        cfg = prepare_background_config(scene['sumo_cfg_path'], self.workdir.name,
            net_file=self.config.path(self.config.map_dir) / 'nanhu.net.xml')
        gui = self.config.sumo_gui
        args = [sumolib.checkBinary('sumo-gui' if gui else 'sumo'), '-c', str(cfg),
                '--step-length', str(self.config.dt), '--seed', str(seed),
                '--collision.action', 'warn'] + sumo_log_options()
        label = uuid4().hex
        traci.start(args + (['--start', '--quit-on-end'] if gui else []),
                    label=label, doSwitch=False, numRetries=5)
        self.connection = traci.getConnection(label)
        vehicle = self.connection.vehicle
        self.client = SimpleNamespace(vehicle=vehicle, constants=self.tc, exceptions=traci.exceptions)
        if scene['route_case'] not in self.connection.route.getIDList():
            self.connection.route.add(scene['route_case'], scene['road_sequence'])
        vehicle.add(self.EGO, scene['route_case'])
        vehicle.setLength(self.EGO, self.ego.length)
        vehicle.setWidth(self.EGO, self.ego.width)
        # Only the mirrored ego is externally integrated. Leave NPC safety modes intact.
        vehicle.setSpeedMode(self.EGO, 0)
        vehicle.setLaneChangeMode(self.EGO, 0)
        return self._sync()

    def _sync(self):
        vehicle, ego, tc = self.connection.vehicle, self.ego, self.tc
        # Nanhu has zero netOffset. SUMO's reference point is the front bumper.
        move_to_xy(self.client, self.EGO,
                   ego.x + .5 * ego.length * math.cos(ego.yaw),
                   ego.y + .5 * ego.length * math.sin(ego.yaw),
                   (90 - math.degrees(ego.yaw)) % 360)
        vehicle.setSpeed(self.EGO, ego.vx)
        self.connection.simulationStep()
        ids = set(vehicle.getIDList())
        if self.EGO not in ids:
            raise RuntimeError('SUMO lost the ego mirror')
        ids.remove(self.EGO)
        self.obstacles = []
        self.sumo_ids = {}
        for name in sorted(ids):
            if name not in self.actor_ids:
                self.actor_ids[name] = len(self.actor_ids) + 1
                vehicle.subscribe(name, (tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED,
                                         tc.VAR_ACCELERATION, tc.VAR_LENGTH, tc.VAR_WIDTH))
            actor_id = self.actor_ids[name]
            row = vehicle.getSubscriptionResults(name)
            x, y = row[tc.VAR_POSITION]
            yaw = wrap(math.radians(90 - row[tc.VAR_ANGLE]))
            length = row[tc.VAR_LENGTH]
            x -= .5 * length * math.cos(yaw)
            y -= .5 * length * math.sin(yaw)
            if math.hypot(x - ego.x, y - ego.y) > 80.:
                continue
            self.sumo_ids[actor_id] = name
            rate = self.kinematics.update(actor_id, yaw, self.frame * self.config.dt)
            self.obstacles.append(Obstacle(actor_id, x, y, yaw, row[tc.VAR_SPEED],
                                           length, row[tc.VAR_WIDTH],
                                           acceleration=row[tc.VAR_ACCELERATION], yaw_rate=rate))
        self.kinematics.prune(self.sumo_ids)
        return self.sample()

    def advance(self, decision):
        self._advance_ego(decision)
        self.frame += 1
        return self._sync()

    def _background_target(self, actor_id, releasing=False):
        if self.connection is None:
            return None
        vehicle = self.connection.vehicle
        name = self.sumo_ids.get(actor_id)
        if releasing and name is None:
            # The last controlled car may have left the 80 m observation radius.
            name = next((n for n, i in self.actor_ids.items() if i == actor_id), None)
            if name is None or name not in vehicle.getIDList():
                return None
        return (vehicle, name) if name is not None else None

    def command_background_acceleration(self, actor_id, acceleration):
        if actor_id not in self.sumo_ids:
            return False
        self.connection.vehicle.setAcceleration(self.sumo_ids[actor_id], float(acceleration), self.config.dt)
        return True

    def background_contact(self, actor_id, frame):
        return overlapping(frame.ego, [o for o in frame.obstacles if o.id == actor_id])

    def close(self):
        super().close()
        connection, self.connection = self.connection, None
        try:
            if connection is not None:
                connection.close()
        finally:
            if self.workdir is not None:
                self.workdir.cleanup()
                self.workdir = None
