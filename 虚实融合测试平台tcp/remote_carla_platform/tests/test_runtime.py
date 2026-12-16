import csv
import tempfile
import unittest
from pathlib import Path

from agent import Replay, VehicleAgent
from carla_scene import PoseOutsideMap
from platform_core import MemoryStore, Platform
from worker import DemoScene, Worker

from test_platform import task_request


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "path.csv"
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(("ros_time_sec", "latitude", "longitude", "yaw", "vx", "vy"))
            for step in range(31):
                out.writerow((100 + step / 100, 30.5, 114.3 + step / 100000, 0, 3, 545.12))
        self.replay = Replay(path, yaw_offset=180)
        self.platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        self.task = self.platform.create(task_request(2))
        self.task_id = self.task["task_id"]
        self.scene = DemoScene()
        self.agent = VehicleAgent(self.platform, self.replay)
        self.worker = Worker(self.platform, self.scene, 20, 10)

    def test_replay_uses_next_tick_without_replaying_a_backlog(self):
        sample = self.replay.sample(0.123)
        self.assertAlmostEqual(sample["position"]["longitude"], 114.30012)
        self.assertEqual(sample["motion"]["speed"], 3)
        self.assertEqual(sample["motion"]["heading"], 180)
        self.assertEqual(sample["recorded_timestamp"], 100120)

    def test_start_pause_resume_stop_and_background_actor_cleanup(self):
        self.platform.command(self.task_id, "start")
        self.agent.step(10.0)
        self.worker.step(10.0)
        state = self.platform.snapshot(self.task_id)
        self.assertEqual(state["status"], "RUNNING")
        self.assertEqual(len(state["background"]["vehicles"]), 2)
        self.assertEqual(state["ego"]["seq"], state["background"]["ego_seq"])
        self.assertEqual(len(self.agent.background["vehicles"]), 0)
        self.agent.step(10.1)
        self.assertEqual(len(self.agent.background["vehicles"]), 2)
        self.platform.command(self.task_id, "pause")
        self.agent.step(10.15)
        self.worker.step(10.15)
        self.assertIsNone(self.platform.snapshot(self.task_id)["background"])
        self.platform.command(self.task_id, "resume")
        self.agent.step(70.0)
        self.worker.step(70.0)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "RUNNING")
        self.platform.command(self.task_id, "stop")
        self.worker.step(70.13)
        self.agent.step(70.13)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "CANCELLED")
        self.assertEqual(self.scene.count, 0)
        self.assertEqual(self.agent.background["vehicles"], [])

    def test_replay_eof_releases_the_worker_for_the_next_task(self):
        self.platform.command(self.task_id, "start")
        self.agent.step(1)
        self.worker.step(1)
        self.agent.step(2)
        self.worker.step(2)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "COMPLETED")
        self.assertEqual(self.scene.count, 0)
        new_task = self.platform.create(task_request())
        self.platform.command(new_task["task_id"], "start")

    def test_a_transient_off_map_pose_does_not_end_the_task(self):
        class Scene(DemoScene):
            def tick(self, ego):
                if self.frame == 0:
                    self.frame = 1
                    raise PoseOutsideMap("GPS temporarily off the map")
                return super().tick(ego)

        scene = Scene()
        worker = Worker(self.platform, scene, 20, 10)
        self.platform.command(self.task_id, "start")
        self.agent.step(1)
        worker.step(1)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "WAITING_DATA")
        self.assertEqual(scene.count, 2)
        self.agent.step(1.1)
        worker.step(1.1)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "RUNNING")

    def test_stop_ack_waits_for_transient_actor_cleanup_failure_to_recover(self):
        class Scene(DemoScene):
            fail_cleanup = True

            def close_task(self):
                if self.fail_cleanup:
                    self.fail_cleanup = False
                    raise RuntimeError("temporary disconnect")
                super().close_task()

        scene = Scene()
        worker = Worker(self.platform, scene, 20, 10)
        self.platform.command(self.task_id, "start")
        self.agent.step(1)
        worker.step(1)
        self.platform.command(self.task_id, "stop")
        self.agent.step(1.1)
        with self.assertLogs("worker", level="WARNING"):
            worker.step(1.1)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "STOPPING")
        self.assertEqual(scene.count, 2)
        worker.step(1.2)
        self.assertEqual(self.platform.snapshot(self.task_id)["status"], "CANCELLED")
        self.assertEqual(scene.count, 0)

    def test_cosim_worker_publishes_sumo_provenance_in_a_task_snapshot(self):
        class CoSimulation(DemoScene):
            mode = "cosim"

            def tick(self, ego):
                frame, actors = super().tick(ego)
                return frame, [{**actor, "sumo_id": "traffic-" + actor["id"]} for actor in actors]

        self.platform.heartbeat("CARLA", "cosim")
        task_id = self.platform.create(task_request(1))["task_id"]
        started = self.platform.command(task_id, "start")
        self.assertEqual(started["background"]["generation_mode"], "sumo")
        worker = Worker(self.platform, CoSimulation(), 20, 10)
        self.agent.step(1)
        worker.step(1)
        snapshot = self.platform.snapshot(task_id)
        self.assertEqual(snapshot["status"], "RUNNING")
        self.assertEqual(snapshot["background"]["scene"], "cosim")
        self.assertEqual(snapshot["background"]["vehicles"][0]["sumo_id"], "traffic-demo-1")
