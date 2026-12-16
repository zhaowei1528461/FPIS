import unittest
from unittest.mock import patch

from platform_core import MemoryStore, Platform, ProtocolError, now_ms, task_key
from storage import Update


def task_request(count=1):
    return {
        "vehicle_id": "vehicle-1",
        "map_id": "test_6_15",
        "start": {"latitude": 30.51456575, "longitude": 114.331905},
        "destination": {"latitude": 30.514531, "longitude": 114.33263153},
        "background": {"vehicle_count": count},
    }


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.platform = Platform(MemoryStore(), vehicle_id="vehicle-1", map_id="test_6_15")
        self.task = self.platform.create(task_request())
        self.task_id = self.task["task_id"]

    def test_commands_are_idempotent_and_stale_frames_cannot_resume_a_task(self):
        start = self.platform.command(self.task_id, "start")
        self.assertEqual(self.platform.command(self.task_id, "start")["seq"], start["seq"])
        self.assertTrue(self.platform.frame(start, "ego", {
            "seq": 5, "timestamp": now_ms(), "position": task_request()["start"],
            "motion": {"speed": 2, "heading": 90},
        }))
        self.assertFalse(self.platform.frame(start, "ego", {
            "seq": 4, "timestamp": now_ms(), "position": task_request()["start"],
            "motion": {"speed": 2, "heading": 90},
        }))
        self.platform.command(self.task_id, "pause")
        resumed = self.platform.command(self.task_id, "resume")
        self.assertGreater(resumed["seq"], start["seq"])
        self.assertFalse(self.platform.frame(start, "background", {
            "seq": 2, "timestamp": now_ms(), "vehicles": [],
        }))
        stop = self.platform.command(self.task_id, "stop")
        self.assertEqual(self.platform.current()["type"], "TASK_STOP")
        self.assertEqual(self.platform.current()["seq"], stop["seq"])
        self.assertIsNone(self.platform.snapshot(self.task_id)["ego"])

    def test_task_waits_for_both_current_revision_confirmations(self):
        start = self.platform.command(self.task_id, "start")
        self.platform.status(start, "VEHICLE", "RUNNING")
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "STARTING")
        self.platform.status(start, "CARLA", "RUNNING")
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "RUNNING")
        stopped = self.platform.command(self.task_id, "stop")
        self.assertFalse(self.platform.status(start, "CARLA", "RUNNING"))
        self.platform.status(stopped, "VEHICLE", "CANCELLED")
        self.platform.status(stopped, "CARLA", "CANCELLED")
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "CANCELLED")

    def test_conflicting_task_cannot_steal_simulation(self):
        other = self.platform.create(task_request())
        start = self.platform.command(self.task_id, "start")
        with self.assertRaises(ProtocolError):
            self.platform.command(other["task_id"], "start")
        self.platform.status(start, "CARLA", "FAILED", "no driving waypoints")
        with self.assertRaises(ProtocolError):
            self.platform.command(other["task_id"], "start")
        stop = self.platform.command(self.task_id, "stop")
        self.platform.status(stop, "VEHICLE", "CANCELLED")
        self.platform.status(stop, "CARLA", "CANCELLED")
        self.assertEqual(self.platform.command(other["task_id"], "start")["type"], "TASK_START")

    def test_invalid_coordinates_and_boolean_vehicle_count_are_rejected(self):
        for payload in (
            {**task_request(), "start": {"latitude": 91, "longitude": 0}},
            task_request(True),
        ):
            with self.assertRaises(ProtocolError):
                self.platform.create(payload)

    def test_completion_cannot_be_paused_or_overwritten_by_delayed_status(self):
        command = self.platform.command(self.task_id, "start")
        self.platform.status(command, "VEHICLE", "COMPLETED")
        with self.assertRaises(ProtocolError):
            self.platform.command(self.task_id, "pause")
        self.platform.status(command, "CARLA", "COMPLETED")
        self.assertFalse(self.platform.status(command, "VEHICLE", "RUNNING"))
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "COMPLETED")

    def test_valid_at_arrival_frame_expires_from_its_acquisition_time(self):
        with patch("platform_core.now_ms", return_value=10000):
            command = self.platform.command(self.task_id, "start")
            self.assertTrue(self.platform.frame(command, "ego", {
                "timestamp": 8100, "position": task_request()["start"],
                "motion": {"speed": 2, "heading": 90},
            }))
        with patch("platform_core.now_ms", return_value=10300):
            self.assertIsNone(self.platform.latest(command, "ego"))
            self.assertIsNone(self.platform.snapshot(self.task_id)["ego"])

    def test_sumo_task_rejects_demo_frames_and_hides_legacy_demo_writes(self):
        request = task_request(0)
        request["background"]["generation_mode"] = "sumo"
        task = self.platform.create(request)
        command = self.platform.command(task["task_id"], "start")
        payload = {"timestamp": now_ms(), "vehicles": []}
        valid = self.platform.frame(command, "background", {**payload, "scene": "cosim"})
        self.assertTrue(valid)
        self.assertFalse(self.platform.frame(command, "background", {**payload, "scene": "demo"}))
        self.assertEqual(self.platform.latest(command, "background"), valid)

        key = task_key(task["task_id"]) + ":background"
        legacy = {**valid, "seq": valid["seq"] + 1, "scene": "demo"}
        self.platform.store.atomic((key,), lambda _: Update(
            writes={key: legacy}, history=((key + ":history", legacy, 10),)))
        self.assertIsNone(self.platform.latest(command, "background"))
        snapshot = self.platform.snapshot(task["task_id"])
        self.assertIsNone(snapshot["background"])
        self.assertEqual(snapshot["background_conflict"], "demo")
        self.assertEqual(self.platform.history(task["task_id"], 10)["background"], [valid])

    def test_fresh_ego_remains_visible_while_worker_waits(self):
        command = self.platform.command(self.task_id, "start")
        self.platform.status(command, "CARLA", "WAITING_DATA", "GPS sample lies outside driving lanes")
        self.platform.frame(command, "ego", {
            "timestamp": now_ms(), "position": task_request()["start"],
            "motion": {"speed": 2, "heading": 90},
        })
        state = self.platform.snapshot(self.task_id)
        self.assertEqual(state["status"], "WAITING_DATA")
        self.assertEqual(state["ego"]["position"], task_request()["start"])
