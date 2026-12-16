import unittest
from unittest.mock import patch

from agent import VehicleAgent
from platform_core import MemoryStore, Platform
from test_platform import task_request


class LinkLatencyTests(unittest.TestCase):
    def test_csv_agent_reports_redis_publish_and_obstacle_delivery_to_current_task(self):
        epoch = 100_000
        ticks = 0

        def counter():
            nonlocal ticks
            ticks += 2_000_000
            return ticks

        class ClockStore(MemoryStore):
            def clock_ms(self):
                return epoch + ticks // 1_000_000

        class Source:
            mode = "csv"

            def sample(self, elapsed):
                return {"timestamp": epoch + int(elapsed * 1000), "position": task_request()["start"],
                        "motion": {"heading": 30, "speed": 4}}

            def finished(self, elapsed):
                return False

        platform = Platform(ClockStore(), "vehicle-1", "test_6_15", background_mode="sumo")
        task = platform.create(task_request())
        agent = VehicleAgent(platform, Source())
        with patch("platform_core.now_ms", return_value=epoch), patch("agent.perf_counter_ns", counter, create=True):
            cmd = platform.command(task["task_id"], "start")
            agent.step(0)
            platform.status(cmd, "CARLA", "RUNNING")
            background = platform.frame(cmd, "background", {
                "timestamp": epoch, "scene": "cosim", "vehicles": [
                    {**task["start"], "id": 10, "speed": 5, "heading": 30, "length": 4, "width": 2,
                     "sumo_id": "nanhu-bg-1", "route_id": "merge_1"},
                ],
            })
            agent.step(0.1)
            agent.step(0.2)
            snapshot = platform.snapshot(task["task_id"])
            latency = snapshot["ego"].get("link_latency", {})
            self.assertEqual(latency.get("ego_publish_ms"), 2)
            self.assertEqual(latency["obstacle_background_seq"], background["seq"])
            self.assertGreater(latency["obstacle_receive_ms"], 0)
            self.assertLess(latency["obstacle_receive_ms"], 30)
            self.assertEqual(snapshot["background"]["vehicles"][0]["route_id"], "merge_1")

            platform.command(task["task_id"], "pause")
            self.assertIsNone(platform.snapshot(task["task_id"])["ego"])
            platform.command(task["task_id"], "resume")
            agent.step(0.3)
            self.assertNotIn("link_latency", platform.snapshot(task["task_id"])["ego"])

    def test_background_notification_is_delivered_before_the_next_position_tick(self):
        class Source:
            mode = "csv"

        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        task = platform.create(task_request(0))
        command = platform.command(task["task_id"], "start")
        agent = VehicleAgent(platform, Source())
        agent.identity = (command["task_id"], command["seq"])
        agent.desired = "RUNNING"
        agent.connected = True
        epoch = platform.store.clock_ms()
        frame = platform.frame(command, "background", {"timestamp": epoch, "vehicles": []})
        agent.background_notice(1)
        self.assertEqual(agent.background["seq"], frame["seq"])

        platform.command(task["task_id"], "pause")
        with patch.object(platform, "latest", wraps=platform.latest) as read_frame:
            agent.background_notice(1.02)
            read_frame.assert_not_called()
