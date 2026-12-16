import unittest
from socket import gethostname

from check_multihost import TestFailure, check_replay_hosts, linked_sample
from platform_core import MemoryStore, Platform


class MultihostTests(unittest.TestCase):
    def test_heartbeat_reports_the_component_host(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        platform.heartbeat("VEHICLE", "csv")
        self.assertEqual(platform.devices()["VEHICLE"]["hostname"], gethostname())

    def test_smoke_rejects_local_demo_and_live_vehicle(self):
        statuses = {
            "VEHICLE": {"online": True, "hostname": "laptop", "mode": "csv"},
            "CARLA": {"online": True, "hostname": "LAPTOP", "mode": "demo"},
        }
        with self.assertRaises(TestFailure):
            check_replay_hosts(statuses)
        statuses["CARLA"]["hostname"] = "sim-host"
        self.assertEqual(check_replay_hosts(statuses), ("laptop", "sim-host"))
        statuses["VEHICLE"]["mode"] = "ros2"
        with self.assertRaises(TestFailure):
            check_replay_hosts(statuses)

    def test_smoke_requires_running_state_and_a_linked_background_frame(self):
        value = {
            "status": "RUNNING",
            "ego": {"seq": 20},
            "background": {"seq": 18, "ego_seq": 19, "vehicles": [{"id": 1}]},
        }
        self.assertEqual(linked_sample(value, 1), (20, 18))
        self.assertIsNone(linked_sample(value, 2))
        value["background"]["ego_seq"] = 21
        self.assertIsNone(linked_sample(value, 1))

    def test_cosim_smoke_requires_sumo_vehicle_provenance(self):
        sample = {"status": "RUNNING", "ego": {"seq": 6}, "background": {
            "seq": 5, "ego_seq": 6, "scene": "cosim", "vehicles": [{"id": 123}],
        }}
        self.assertIsNone(linked_sample(sample, 1, "cosim"))
        sample["background"]["vehicles"][0]["sumo_id"] = "nanhu-bg-1"
        self.assertEqual(linked_sample(sample, 1, "cosim"), (6, 5))
