import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from agent import LiveFile, Replay, VehicleAgent
from backend import create_app
from platform_core import MemoryStore, Platform, now_ms
from run_platform import ROOT
from test_platform import task_request
from worker import DemoScene, Worker


class StagedServerTests(unittest.TestCase):
    def setUp(self):
        self.platform = Platform(MemoryStore(), "vehicle-1", "test_6_15", staged=True)
        self.scene = DemoScene()
        self.worker = Worker(self.platform, self.scene, 20, 10)
        source = Replay(ROOT.parent / "test_tcp" / "test.csv")
        self.agent = VehicleAgent(self.platform, source)
        self.client = TestClient(create_app(self.platform, 10))
        self.addCleanup(self.client.close)
        self.task_id = self.client.post("/api/tasks", json=task_request()).json()["task_id"]
        self.path = "/api/tasks/" + self.task_id

    def test_server_scene_selects_sumo_even_with_an_old_demo_heartbeat(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15", staged=True,
                            background_mode="sumo")
        platform.heartbeat("CARLA", "demo")
        with TestClient(create_app(platform, 10)) as client:
            task = client.post("/api/tasks/dispatch", json=task_request())
            self.assertEqual(task.status_code, 201)
            self.assertEqual(task.json()["background"]["generation_mode"], "sumo")
            request = task_request()
            request["background"]["generation_mode"] = "traffic_manager"
            self.assertEqual(client.post("/api/tasks", json=request).status_code, 422)

    def test_dispatch_previews_ego_and_only_current_control_ready_starts_simulation(self):
        self.assertEqual(self.client.post(self.path + "/start").status_code, 409)
        command = self.client.post(self.path + "/dispatch").json()
        self.assertEqual(command["type"], "TASK_DISPATCH")
        ready = {"vehicle_id": "vehicle-1", "command_seq": command["seq"]}
        self.assertEqual(self.client.get(self.path).json()["status"], "WAITING_EGO")
        self.assertEqual(self.client.post(self.path + "/control-ready", json=ready).status_code, 409)

        self.agent.step(10)
        self.worker.step(10)
        with self.client.websocket_connect("/ws/dashboard/" + self.task_id) as socket:
            preview = socket.receive_json()
        self.assertEqual(preview["status"], "READY")
        self.assertIsNotNone(preview["ego"])
        self.assertIsNone(preview["background"])
        self.assertEqual(self.scene.frame, 0)
        self.assertEqual(self.client.post(self.path + "/control-ready", json={**ready, "command_seq": 999}).status_code, 409)
        self.assertEqual(self.client.post(self.path + "/start").status_code, 409)

        started = self.client.post(self.path + "/control-ready", json=ready)
        self.assertEqual(started.status_code, 200)
        self.agent.step(100)
        self.worker.step(100)
        snapshot = self.client.get(self.path).json()
        self.assertEqual(snapshot["status"], "RUNNING")
        self.assertEqual(snapshot["ego"]["recorded_timestamp"], preview["ego"]["recorded_timestamp"])
        self.assertEqual(len(snapshot["background"]["vehicles"]), 1)
        self.assertIsInstance(snapshot["task"]["control_ready_at"], int)
        duplicate = self.client.post(self.path + "/control-ready", json=ready).json()
        self.assertEqual(duplicate["seq"], started.json()["seq"])

    def test_preparation_cancel_releases_the_instance_without_a_vehicle(self):
        command = self.client.post(self.path + "/dispatch").json()
        self.assertEqual(self.client.post(self.path + "/stop").status_code, 200)
        self.assertEqual(self.client.get(self.path).json()["status"], "CANCELLED")
        self.assertEqual(self.client.post(self.path + "/control-ready", json={
            "vehicle_id": "vehicle-1", "command_seq": command["seq"],
        }).status_code, 409)
        next_id = self.client.post("/api/tasks", json=task_request()).json()["task_id"]
        self.assertEqual(self.client.post("/api/tasks/" + next_id + "/dispatch").status_code, 200)

    def test_stale_preview_returns_to_waiting(self):
        command = self.client.post(self.path + "/dispatch").json()
        self.agent.step(10)
        future = now_ms() + self.platform.freshness_ms + 1
        with patch("platform_core.now_ms", return_value=future):
            self.assertEqual(self.client.get(self.path).json()["status"], "WAITING_EGO")
            self.assertEqual(self.client.post(self.path + "/control-ready", json={
                "vehicle_id": "vehicle-1", "command_seq": command["seq"],
            }).status_code, 409)

    def test_web_dispatch_conflict_returns_current_task_without_creating_a_draft(self):
        self.assertIsNone(self.client.get("/api/tasks/active").json())
        self.client.post(self.path + "/dispatch").raise_for_status()
        self.assertEqual(self.client.post("/api/tasks/dispatch", json=task_request()).status_code, 409)
        self.assertEqual(len(self.client.get("/api/tasks").json()), 1)
        self.assertEqual(self.client.get("/api/tasks/active").json()["task"]["task_id"], self.task_id)
        self.client.post(self.path + "/end").raise_for_status()
        self.assertIsNone(self.client.get("/api/tasks/active").json())
        new = self.client.post("/api/tasks/dispatch", json=task_request())
        self.assertEqual(new.status_code, 201)
        self.assertNotEqual(new.json()["task_id"], self.task_id)
        self.assertEqual(new.json()["command"]["type"], "TASK_DISPATCH")
        self.assertEqual(self.client.post(self.path + "/end").status_code, 409)

    def test_end_current_releases_after_worker_cleanup_with_vehicle_offline(self):
        command = self.client.post(self.path + "/dispatch").json()
        self.agent.step(10)
        self.client.post(self.path + "/control-ready", json={
            "vehicle_id": "vehicle-1", "command_seq": command["seq"],
        }).raise_for_status()
        self.agent.step(11)
        self.worker.step(11)
        self.assertEqual(self.scene.count, 1)
        self.client.post(self.path + "/stop").raise_for_status()
        self.worker.step(12)
        self.assertEqual(self.scene.count, 0)
        self.assertEqual(self.client.get(self.path).json()["status"], "STOPPING")
        self.assertIsNotNone(self.client.get("/api/tasks/active").json())
        self.client.post(self.path + "/end").raise_for_status()
        self.assertEqual(self.client.get(self.path).json()["status"], "CANCELLED")
        self.assertIsNone(self.client.get("/api/tasks/active").json())

    def test_end_current_keeps_the_slot_reserved_until_worker_finishes(self):
        command = self.client.post(self.path + "/dispatch").json()
        self.agent.step(10)
        self.client.post(self.path + "/control-ready", json={
            "vehicle_id": "vehicle-1", "command_seq": command["seq"],
        }).raise_for_status()
        self.agent.step(11)
        self.worker.step(11)
        self.client.post(self.path + "/end").raise_for_status()
        self.assertEqual(self.client.post("/api/tasks/dispatch", json=task_request()).status_code, 409)
        self.worker.step(12)
        self.assertEqual(self.client.get(self.path).json()["status"], "CANCELLED")
        self.assertIsNone(self.client.get("/api/tasks/active").json())

    def test_vehicle_terminal_reports_the_handshake_position_and_background_snapshot(self):
        with self.assertLogs("agent", level="INFO") as messages:
            self.agent.step(1)
            self.agent.step(2)
            dispatch = self.platform.command(self.task_id, "dispatch")
            self.agent.step(3)
            self.worker.step(3)
            self.platform.control_ready(self.task_id, "vehicle-1", dispatch["seq"])
            self.agent.step(5)
            self.worker.step(5)
            self.agent.step(5.1)
            self.agent.step(5.2)
            self.platform.end_current(self.task_id)
            self.worker.step(6)
            self.agent.step(6)
        log = "\n".join(messages.output)
        self.assertLess(log.index("等待开始任务"), log.index("收到测试任务"))
        self.assertLess(log.index("收到测试任务"), log.index("已上报自车位置"))
        self.assertLess(log.index("已上报自车位置"), log.index("收到背景车信息"))
        self.assertEqual(log.count("收到测试任务"), 1)
        self.assertEqual(log.count("收到背景车信息"), 1)
        self.assertIn("demo-1", log)
        self.assertIn("30.51456575", log)
        self.assertIn("任务已结束", log)

    def test_csv_agent_can_signal_readiness_and_then_receive_background(self):
        self.agent = VehicleAgent(self.platform, self.agent.source, control_ready_api="http://testserver")
        requests = []

        def send(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise HTTPError(request.full_url, 503, "Unavailable", {}, BytesIO(b""))
            result = self.client.post(urlsplit(request.full_url).path,
                                      content=request.data, headers=request.headers)
            result.raise_for_status()
            return BytesIO(result.content)

        with patch("agent.urlopen", side_effect=send):
            self.agent.step(1)
            self.assertEqual(len(requests), 0)
            self.client.post(self.path + "/dispatch").raise_for_status()
            self.agent.step(2)
            self.assertEqual(self.client.get(self.path).json()["status"], "READY")
            self.agent.step(2.1)
            self.assertEqual(len(requests), 1)
            self.agent.step(4)
            self.assertEqual(self.platform.current()["desired"], "RUNNING")
            self.agent.step(4.1)
            self.worker.step(4.1)
            self.agent.step(4.2)
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(self.agent.background["vehicles"]), 1)
        self.assertEqual(self.client.get(self.path).json()["status"], "RUNNING")

    def test_live_file_adapter_uses_only_readiness_for_the_current_dispatch(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            pose = base / "ego.json"
            ready = base / "ready.json"
            task = base / "task.json"
            obstacles = base / "obstacles.json"
            pose.write_text(json.dumps({
                "timestamp": now_ms(), "position": task_request()["start"],
                "motion": {"speed": 3, "heading": 55},
            }), encoding="utf-8")
            agent = VehicleAgent(self.platform, LiveFile(pose), obstacles,
                                 control_ready_api="http://testserver",
                                 task_path=task, control_ready_path=ready)

            def send(request, timeout):
                result = self.client.post(urlsplit(request.full_url).path,
                                          content=request.data, headers=request.headers)
                result.raise_for_status()
                return BytesIO(result.content)

            with patch("agent.urlopen", side_effect=send) as post:
                agent.step(1)
                self.assertEqual(json.loads(task.read_text()), {"active": False})
                command = self.client.post(self.path + "/dispatch").json()
                agent.step(2)
                context = json.loads(task.read_text())
                self.assertEqual(context["task_id"], self.task_id)
                self.assertEqual(context["command_seq"], command["seq"])
                self.assertEqual(context["desired"], "ARMED")
                self.assertEqual(self.client.get(self.path).json()["status"], "READY")
                ready.write_text(json.dumps({"task_id": self.task_id, "command_seq": True}))
                agent.step(2.1)
                post.assert_not_called()

                ready.write_text(json.dumps({"task_id": self.task_id, "command_seq": command["seq"]}))
                agent.step(2.2)
                post.assert_called_once()
                self.assertEqual(self.platform.current()["desired"], "RUNNING")
                agent.step(3)
                self.worker.step(3)
                agent.step(3.1)
                self.assertEqual(len(json.loads(obstacles.read_text())["vehicles"]), 1)
                agent.connection_lost()
                self.assertEqual(json.loads(obstacles.read_text())["vehicles"], [])
                self.assertEqual(json.loads(task.read_text()), {"active": False})
