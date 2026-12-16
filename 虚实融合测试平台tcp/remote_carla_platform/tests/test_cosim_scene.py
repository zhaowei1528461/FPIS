import importlib
import importlib.util
import os
import sys
import unittest
from copy import copy
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from cosim_scene import CosimScene
from run_platform import ROOT, read_config


class CarlaStandIn:
    """Stores transforms and world ticks while SUMO and its bridge run normally."""
    def __init__(self, *args, **kwargs):
        self.world = self
        self.settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
        self.blueprint_library = SimpleNamespace(find=lambda name: SimpleNamespace(set_attribute=lambda *args: None))
        self.frame = 0
        self.vehicles = {}
        self.actor_ids = set()
        self.spawned_actors = set()
        self.destroyed_actors = set()
        self.traffic_light_ids = set()
        self.serial = 0

    def get_settings(self):
        return copy(self.settings)

    def apply_settings(self, settings):
        self.settings = settings

    def get_map(self):
        return self

    def get_waypoint(self, position, **kwargs):
        return SimpleNamespace(transform=SimpleNamespace(location=position))

    def get_snapshot(self):
        return SimpleNamespace(frame=self.frame)

    def spawn_actor(self, blueprint, pose):
        self.serial += 1
        actor = SimpleNamespace(
            id=self.serial, type_id="vehicle.test", is_alive=True, attributes={}, transform=pose,
            bounding_box=SimpleNamespace(extent=SimpleNamespace(x=2.2, y=.9, z=.7)),
        )
        actor.get_transform = lambda: actor.transform
        self.vehicles[actor.id] = actor
        return actor.id

    def get_actor(self, actor_id):
        return self.vehicles.get(actor_id)

    def synchronize_vehicle(self, actor_id, pose):
        self.vehicles[actor_id].transform = pose
        return True

    def destroy_actor(self, actor_id):
        return self.vehicles.pop(actor_id, None) is not None

    def tick(self):
        current = set(self.vehicles)
        self.spawned_actors = current - self.actor_ids
        self.destroyed_actors = self.actor_ids - current
        self.actor_ids = current
        self.frame += 1

    def close(self):
        pass


@unittest.skipUnless(os.environ.get("NANHU_TEST_SUMO") and importlib.util.find_spec("pyproj"),
                     "requires SUMO and pyproj")
class CombinedBridgeTests(unittest.TestCase):
    def test_real_sumo_mirrors_one_npc_and_tracks_the_external_ego_speed(self):
        carla = ModuleType("carla")
        carla.Location = lambda x=0, y=0, z=0: SimpleNamespace(x=x, y=y, z=z)
        carla.Rotation = lambda pitch=0, yaw=0, roll=0: SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll)
        carla.Transform = lambda location, rotation: SimpleNamespace(location=location, rotation=rotation)
        carla.Vector3D = carla.Location
        carla.LaneType = SimpleNamespace(Driving=1)
        carla.Client = lambda *args: SimpleNamespace(
            set_timeout=lambda *args: None, get_server_version=lambda: "0.9.15",
            get_client_version=lambda: "0.9.15",
        )
        config = read_config(ROOT / "config.json")
        point = {"latitude": 30.51456575, "longitude": 114.331905}
        with patch.dict(sys.modules, {"carla": carla}), patch.object(sys, "path", sys.path.copy()):
            scene = CosimScene(config["carla"], config["sumo"], config["map_id"], 20, config["vehicle_id"])
            carla_simulation = importlib.import_module("cosim.carla_simulation")
            bridge = importlib.import_module("cosim.bridge_helper").BridgeHelper
            with patch.object(carla_simulation, "CarlaSimulation", CarlaStandIn), \
                    patch.object(bridge, "get_carla_blueprint", return_value="vehicle.test"), \
                    patch.object(bridge, "get_sumo_vtype", return_value="egoType"):
                try:
                    scene.open_task({"start": point, "destination": point, "background": {"vehicle_count": 1}})
                    instance = scene.carla_sim
                    for tick in range(35):
                        frame, actors = scene.tick({"position": point, "motion": {"speed": 6.5, "heading": 135.3}})
                        self.assertEqual(frame, tick + 1)
                    self.assertEqual(len(actors), 1)
                    self.assertTrue(actors[0]["sumo_id"].startswith("nanhu-bg-"))
                    self.assertGreater(actors[0]["speed"], 0)
                    shadow = scene.sync.carla2sumo_ids[scene.ego_id]
                    self.assertAlmostEqual(scene.traci.vehicle.getSpeed(shadow), 6.5, places=1)
                finally:
                    scene.close()
                self.assertFalse(instance.vehicles)
                self.assertFalse(instance.settings.synchronous_mode)
                self.assertFalse(scene.traci.isLoaded())
