import logging
import sys
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from carla_scene import MapProjection, PoseOutsideMap, heading_to_yaw, vehicle_state
from sumo_traffic import Traffic, route_config

LOG = logging.getLogger(__name__)

DEFAULT_SUMO_ROUTES = (
    "merge_1", "npc_outer_from_14", "npc_east_exit_from_43",
    "npc_north_exit_from_44", "npc_inner_from_13",
)


class CosimScene:
    mode = "cosim"

    def __init__(self, carla_config, sumo_config, map_id, tick_hz, vehicle_id):
        self.config = carla_config
        self.sumo_config = sumo_config
        self.step = 1 / tick_hz
        self.spawn_ticks = max(1, round(tick_hz * carla_config["spawn_interval_sec"]))
        self.role = f"nanhu:{vehicle_id}:cosim:ego"
        self.projection = MapProjection(carla_config["xodr"], carla_config["offset_x"],
                                        carla_config["offset_y"], carla_config.get("projection"))
        if self.projection.map_name != carla_config.get("xodr_name", map_id):
            raise ValueError("Configured map ID does not match the co-simulation XODR header")
        bridge = Path(sumo_config["bridge"])
        if not (bridge / "cosim" / "synchronization.py").is_file():
            raise RuntimeError(f"Cannot find the existing CARLA–SUMO bridge at {bridge}")
        sys.path.insert(0, str(bridge))
        from cosim.sumo_compat import load_sumo_tools
        sumolib, self.traci = load_sumo_tools()
        sumolib.checkBinary("sumo-gui" if sumo_config.get("gui") else "sumo")
        import carla
        self.carla = carla
        client = carla.Client(carla_config["host"], carla_config["port"])
        client.set_timeout(carla_config["rpc_timeout"])
        if client.get_server_version() != client.get_client_version():
            raise RuntimeError("Use the CARLA Python API matching the simulator version")
        self.carla_sim = self.sync = self.traffic = self.workdir = None
        self.ego_id = None
        self.sumo_started = False
        self.cleanup_ids = set()
        self.restore_settings = None

    def open_task(self, command):
        from cosim.carla_simulation import CarlaSimulation
        from cosim.sumo_simulation import SumoSimulation
        from cosim.synchronization import SimulationSynchronization

        self.carla_sim = CarlaSimulation(
            self.config["host"], self.config["port"], self.step, self.config["xodr"],
            timeout=self.config["rpc_timeout"],
        )
        self.map = self.carla_sim.world.get_map()
        for point in ("start", "destination"):
            try:
                self.location_on_map(command[point])
            except PoseOutsideMap as error:
                raise ValueError(f"Task {point}: {error}") from error
        self.workdir = TemporaryDirectory(prefix="nanhu-cosim-")
        cfg = route_config(self.sumo_config["cfg"], Path(self.workdir.name))
        self.sumo_started = True
        sumo = SumoSimulation(str(cfg), self.step, sumo_gui=self.sumo_config.get("gui", False),
                              seed=self.config["traffic_seed"])
        self.traffic = Traffic(self.traci, sumo.net, self.sumo_config.get("routes", DEFAULT_SUMO_ROUTES),
                               self.sumo_config.get("vehicle_type", "npc_mix"))
        self.restore_settings = self.carla_sim.world.get_settings()
        self.sync = SimulationSynchronization(sumo, self.carla_sim, self.sumo_config.get("tls_manager", "none"))
        self.frame = 0
        self.count = command["background"]["vehicle_count"]

    def location_on_map(self, position):
        x, y = self.projection.forward(position["latitude"], position["longitude"])
        location = self.carla.Location(x=x, y=y, z=0)
        waypoint = self.map.get_waypoint(location, project_to_road=True, lane_type=self.carla.LaneType.Driving)
        if waypoint is None:
            raise PoseOutsideMap("No driving lane near the GPS sample")
        ground = waypoint.transform.location
        if hypot(ground.x - x, ground.y - y) > self.config["max_road_distance_m"]:
            raise PoseOutsideMap("GPS sample lies outside the driving lanes")
        location.z = ground.z + self.config["ego_z"]
        return location

    def tick(self, ego):
        location = self.location_on_map(ego["position"])
        motion = ego["motion"]
        offset = self.config["heading_offset_deg"]
        yaw = heading_to_yaw(motion["heading"], offset)
        transform = self.carla.Transform(location, self.carla.Rotation(yaw=yaw))
        if self.ego_id is None:
            blueprint = self.carla_sim.blueprint_library.find(self.config["ego_blueprint"])
            blueprint.set_attribute("role_name", self.role)
            actor_id = self.carla_sim.spawn_actor(blueprint, transform)
            if actor_id < 0:
                raise RuntimeError(f"Could not spawn the GPS-driven ego: {self.carla_sim.last_spawn_error}")
            self.ego_id = actor_id
        elif not self.carla_sim.synchronize_vehicle(self.ego_id, transform):
            raise RuntimeError("The GPS-driven CARLA ego disappeared")

        if self.frame % self.spawn_ticks == 0:
            offset_x, offset_y = self.sync.sumo.get_net_offset()
            self.traffic.fill(self.count, (location.x + offset_x, -location.y + offset_y),
                              self.config["min_spawn_distance_m"], self.config["spawn_radius_m"])
        self.sync.tick(external={self.ego_id: (transform, motion["speed"])})
        self.frame += 1
        if self.sync.spawn_failures:
            failure = self.sync.spawn_failure_details[-1]
            raise RuntimeError(f"SUMO mirror {failure['sumo_id']} failed: {failure['error']}")

        frames = []
        for sumo_id in sorted(self.traffic.active_ids()):
            carla_id = self.sync.sumo2carla_ids.get(sumo_id)
            if carla_id is None:
                continue
            actor = self.carla_sim.get_actor(carla_id)
            if actor is not None:
                state = vehicle_state(actor, self.projection, offset, self.traci.vehicle.getSpeed(sumo_id))
                frames.append({**state, "sumo_id": sumo_id,
                               "route_id": self.traffic.route_by_id[sumo_id]})
        return self.carla_sim.world.get_snapshot().frame, frames

    def close_task(self):
        errors = []
        if self.sync is not None:
            sync, self.sync = self.sync, None
            mirrors = set(sync.sumo2carla_ids.values()) | sync._retired_carla_ids
            try:
                sync.close()
            except RuntimeError as error:
                LOG.warning("Rechecking co-simulation cleanup: %s", error)
                self.cleanup_ids.update(mirrors)
            else:
                self.restore_settings = None
        if self.ego_id is not None:
            self.cleanup_ids.add(self.ego_id)
            self.ego_id = None
        if self.carla_sim is not None:
            for actor_id in sorted(self.cleanup_ids):
                try:
                    self.carla_sim.destroy_actor(actor_id)
                except RuntimeError as error:
                    errors.append(str(error))
                else:
                    self.cleanup_ids.discard(actor_id)
            try:
                if self.restore_settings is not None:
                    self.carla_sim.world.apply_settings(self.restore_settings)
                    self.restore_settings = None
                self.carla_sim.close()
            except RuntimeError as error:
                errors.append(str(error))
            if not errors:
                self.carla_sim = None
        if self.sumo_started:
            try:
                if self.traci.isLoaded():
                    self.traci.close()
            except (OSError, self.traci.exceptions.TraCIException, self.traci.exceptions.FatalTraCIError) as error:
                errors.append(str(error))
            else:
                self.sumo_started = False
        if not self.sumo_started and self.workdir is not None:
            try:
                self.workdir.cleanup()
            except OSError as error:
                errors.append(str(error))
            else:
                self.workdir = None
        self.traffic = None
        if errors:
            raise RuntimeError("; ".join(errors))

    def close(self):
        self.close_task()
