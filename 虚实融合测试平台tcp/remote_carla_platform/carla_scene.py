import math
import xml.etree.ElementTree as ET
from pathlib import Path


class PoseOutsideMap(ValueError):
    pass


def heading_to_yaw(heading, offset=0):
    return (heading - 90 + offset + 180) % 360 - 180


def yaw_to_heading(yaw, offset=0):
    return (yaw + 90 - offset) % 360


def vehicle_state(actor, projection, heading_offset, speed=None):
    transform = actor.get_transform()
    location = transform.location
    latitude, longitude = projection.inverse(location.x, location.y)
    if speed is None:
        velocity = actor.get_velocity()
        speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
    extent = actor.bounding_box.extent
    return {
        "id": actor.id, "latitude": latitude, "longitude": longitude, "altitude": location.z,
        "heading": yaw_to_heading(transform.rotation.yaw, heading_offset),
        "speed": speed,
        "length": 2 * extent.x, "width": 2 * extent.y, "vehicle_type": actor.type_id,
    }


class MapProjection:
    """Use the validated projection/offset convention in test_tcp/main.py."""
    def __init__(self, path, offset_x, offset_y, projection=None):
        from pyproj import Transformer

        header = ET.parse(path).getroot().find("header")
        self.map_name = header.get("name")
        reference = projection or header.findtext("geoReference")
        if not reference or not reference.strip():
            raise ValueError("The XODR header needs a geoReference or a configured PROJ string")
        self.project = Transformer.from_crs("EPSG:4326", reference.strip(), always_xy=True)
        self.unproject = Transformer.from_crs(reference.strip(), "EPSG:4326", always_xy=True)
        self.offset_x, self.offset_y = offset_x, offset_y

    def forward(self, latitude, longitude):
        x, y = self.project.transform(longitude, latitude, errcheck=True)
        return x + self.offset_x, -(y + self.offset_y)

    def inverse(self, x, y):
        longitude, latitude = self.unproject.transform(x - self.offset_x, -y - self.offset_y, errcheck=True)
        return latitude, longitude


class CarlaScene:
    mode = "carla"

    def __init__(self, config, map_id, tick_hz, role_id):
        import carla

        self.carla = carla
        self.config = config
        self.role = "nanhu:" + role_id + ":"
        path = Path(config["xodr"])
        self.projection = MapProjection(path, config["offset_x"], config["offset_y"],
                                        config.get("projection"))
        if self.projection.map_name != config.get("xodr_name", map_id):
            raise ValueError("Configured map ID does not match the XODR header")
        self.client = carla.Client(config["host"], config["port"])
        self.client.set_timeout(config["rpc_timeout"])
        if self.client.get_server_version() != self.client.get_client_version():
            raise RuntimeError("Use the CARLA 0.9.15 Python API matching the simulator version")
        source = path.read_text(encoding="utf-8-sig")
        self.world = self.client.get_world()
        if self.world.get_map().to_opendrive().strip() != source.strip():
            params = carla.OpendriveGenerationParameters(
                vertex_distance=2.0, max_road_length=500.0, wall_height=0.0,
                additional_width=0.6, smooth_junctions=True, enable_mesh_visibility=True,
            )
            self.world = self.client.generate_opendrive_world(source, params)
        self.map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(config["traffic_manager_port"])
        self.previous_settings = self.world.get_settings()
        self.ego = None
        self.traffic = {}
        self.frame = 0
        self.count = 0
        self.spawn_ticks = max(1, round(tick_hz * config["spawn_interval_sec"]))
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1 / tick_hz
        settings.no_rendering_mode = config["no_rendering"]
        try:
            self.world.apply_settings(settings)
            self.tm.set_synchronous_mode(True)
            self.tm.set_random_device_seed(config["traffic_seed"])
            for actor in self.world.get_actors().filter("vehicle.*"):
                if actor.attributes.get("role_name", "").startswith(self.role):
                    actor.destroy()
        except Exception:
            self.close()
            raise

    def waypoint(self, location):
        return self.map.get_waypoint(location, project_to_road=True, lane_type=self.carla.LaneType.Driving)

    def location(self, point, z=0):
        x, y = self.projection.forward(point["latitude"], point["longitude"])
        return self.carla.Location(x=x, y=y, z=z)

    def open_task(self, command):
        for name in ("start", "destination"):
            location = self.location(command[name])
            waypoint = self.waypoint(location)
            if waypoint is None or self.horizontal_distance(location, waypoint.transform.location) > self.config["max_road_distance_m"]:
                raise RuntimeError(f"Task {name} is outside the driving lanes")
        self.count = command["background"]["vehicle_count"]
        self.frame = 0

    @staticmethod
    def horizontal_distance(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    def tick(self, ego):
        location = self.location(ego["position"])
        waypoint = self.waypoint(location)
        if waypoint is None or self.horizontal_distance(location, waypoint.transform.location) > self.config["max_road_distance_m"]:
            raise PoseOutsideMap("Ego position lies outside the configured XODR driving lanes")
        location.z = waypoint.transform.location.z + self.config["ego_z"]
        yaw = heading_to_yaw(ego["motion"]["heading"], self.config["heading_offset_deg"])
        transform = self.carla.Transform(location, self.carla.Rotation(yaw=yaw))
        if self.ego is None:
            blueprint = self.world.get_blueprint_library().find(self.config["ego_blueprint"])
            blueprint.set_attribute("role_name", self.role + "ego")
            self.ego = self.world.try_spawn_actor(blueprint, transform)
            if self.ego is None:
                raise RuntimeError("Could not spawn the externally synchronized ego actor")
            self.ego.set_simulate_physics(False)
        else:
            self.ego.set_transform(transform)
        if self.frame % self.spawn_ticks == 0:
            self.reconcile_traffic(waypoint, location)
        frame = self.world.tick()
        self.frame += 1
        return frame, [self.serialize(actor) for actor in self.traffic.values() if actor.is_alive]

    def reconcile_traffic(self, ego_waypoint, ego_location):
        for actor_id, actor in list(self.traffic.items()):
            if not actor.is_alive:
                del self.traffic[actor_id]
            elif actor.get_location().distance(ego_location) > self.config["despawn_radius_m"]:
                if actor.destroy() or not actor.is_alive:
                    del self.traffic[actor_id]
        if len(self.traffic) >= self.count:
            return
        blueprint = self.world.get_blueprint_library().find(self.config["npc_blueprint"])
        blueprint.set_attribute("role_name", self.role + "npc")
        minimum = self.config["min_spawn_distance_m"]
        radius = self.config["spawn_radius_m"]

        occupied = [actor.get_location() for actor in self.traffic.values()]
        for candidate in self.spawn_candidates(ego_waypoint, minimum, radius):
            transform = candidate.transform
            location = transform.location
            ego_distance = location.distance(ego_location)
            if not minimum <= ego_distance <= radius or any(location.distance(other) < 6 for other in occupied):
                continue
            location.z += 0.5
            actor = self.world.try_spawn_actor(blueprint, transform)
            if actor is None:
                continue
            self.traffic[actor.id] = actor
            actor.set_autopilot(True, self.tm.get_port())
            occupied.append(location)
            if len(self.traffic) >= self.count:
                return

    def spawn_candidates(self, ego_waypoint, minimum, radius):
        for distance in range(math.ceil(minimum), math.floor(radius) + 1, 6):
            for waypoint in [*ego_waypoint.next(float(distance)), *ego_waypoint.previous(float(distance))]:
                yield waypoint
                for getter, lane_change in (
                    (waypoint.get_left_lane, self.carla.LaneChange.Left),
                    (waypoint.get_right_lane, self.carla.LaneChange.Right),
                ):
                    if waypoint.lane_change in (lane_change, self.carla.LaneChange.Both):
                        adjacent = getter()
                        if (adjacent is not None and adjacent.lane_type == self.carla.LaneType.Driving
                                and adjacent.lane_id * waypoint.lane_id > 0):
                            yield adjacent

    def serialize(self, actor):
        return vehicle_state(actor, self.projection, self.config["heading_offset_deg"])

    def close_task(self):
        actors = list(self.traffic.values())
        if self.ego is not None:
            actors.append(self.ego)
        failed = []
        for actor in actors:
            try:
                if actor.is_alive and not actor.destroy() and actor.is_alive:
                    failed.append(actor.id)
            except RuntimeError:
                failed.append(actor.id)
        self.traffic = {actor_id: actor for actor_id, actor in self.traffic.items() if actor_id in failed}
        if self.ego is not None and self.ego.id not in failed:
            self.ego = None
        if failed:
            raise RuntimeError(f"CARLA did not confirm cleanup for actors {failed}")

    def close(self):
        try:
            self.close_task()
        finally:
            try:
                self.tm.set_synchronous_mode(False)
            finally:
                self.world.apply_settings(self.previous_settings)
