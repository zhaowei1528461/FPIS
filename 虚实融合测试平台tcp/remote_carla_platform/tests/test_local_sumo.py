import importlib.util
import os
import shutil
import time
import unittest
from pathlib import Path

from platform_core import MemoryStore, Platform
from local_sumo import DEFAULT_CONFIG, SumoScene, read_sumo_config


class LocalSumoTests(unittest.TestCase):
    def test_real_sumo_stages_drives_and_releases_a_task(self):
        home = Path(os.environ.get("SUMO_HOME", ""))
        if not (shutil.which("sumo") or (home / "bin/sumo.exe").is_file() or (home / "bin/sumo").is_file()):
            self.skipTest("SUMO executable is required")
        if not importlib.util.find_spec("pyproj"):
            self.skipTest("pyproj is required")
        config = read_sumo_config(DEFAULT_CONFIG)
        platform = Platform(MemoryStore(), config["vehicle_id"], config["map_id"],
                            staged=True, background_mode="sumo")
        scene = SumoScene(config["sumo"], config["frequencies"]["sumo"])
        self.addCleanup(scene.close_task)
        task_id = platform.create({
            "vehicle_id": platform.vehicle_id, "map_id": platform.map_id,
            **config["scenario"], "background": {"vehicle_count": 2},
        }, dispatch=True)["task_id"]
        from worker import Worker
        worker = Worker(platform, scene, 20, 10, interpolation_ms=0)
        worker.step(time.monotonic())
        self.assertEqual(platform.snapshot(task_id)["status"], "WAITING_EGO")
        self.assertIsNone(scene.connection)
        from platform_core import now_ms
        cmd = platform.current()
        pose = {"position": config["scenario"]["start"], "motion": {"speed": 0, "heading": 56}}
        platform.frame(cmd, "ego", {**pose, "timestamp": now_ms()})
        platform.control_ready(task_id, platform.vehicle_id, cmd["seq"])
        self.assertEqual(platform.snapshot(task_id)["status"], "STARTING")
        cmd = platform.current()
        platform.status(cmd, "VEHICLE", "RUNNING")
        platform.frame(cmd, "ego", {**pose, "timestamp": now_ms()})
        for _ in range(45):
            worker.step(time.monotonic())
            worker.next_publish = -1
        state = platform.snapshot(task_id)
        self.assertEqual(state["status"], "RUNNING")
        self.assertEqual(state["ego"]["motion"]["speed"], 0)
        self.assertAlmostEqual(scene.connection.vehicle.getSpeed(scene.EGO), 0)
        self.assertEqual(state["background"]["scene"], "sumo")
        self.assertEqual(len(state["background"]["vehicles"]), 2)
        self.assertTrue(all(vehicle["sumo_id"] for vehicle in state["background"]["vehicles"]))
        updated = {**pose["position"], "latitude": pose["position"]["latitude"] + .000015,
                   "longitude": pose["position"]["longitude"] + .000029}
        platform.frame(cmd, "ego", {"position": updated, "motion": {"speed": 2.5, "heading": 56},
                                    "timestamp": now_ms()})
        worker.step(time.monotonic())
        mirrored = scene.position(scene.EGO)
        self.assertAlmostEqual(mirrored["longitude"], updated["longitude"], places=5)
        self.assertAlmostEqual(mirrored["latitude"], updated["latitude"], places=5)
        self.assertAlmostEqual(scene.connection.vehicle.getSpeed(scene.EGO), 2.5)
        platform.command(task_id, "pause")
        before = worker.scene.frame
        worker.step(time.monotonic())
        self.assertEqual(worker.scene.frame, before)
        resumed = platform.command(task_id, "resume")
        platform.frame(resumed, "ego", {**pose, "timestamp": now_ms()})
        worker.step(time.monotonic())
        self.assertGreater(worker.scene.frame, before)
        platform.end_current(task_id)
        worker.step(time.monotonic())
        self.assertEqual(platform.snapshot(task_id)["status"], "CANCELLED")
        self.assertIsNone(platform.active_snapshot())
        self.assertIsNone(worker.scene.connection)

