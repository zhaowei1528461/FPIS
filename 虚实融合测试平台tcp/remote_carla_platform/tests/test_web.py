import unittest

from fastapi.testclient import TestClient

from backend import create_app
from platform_core import MemoryStore, Platform, now_ms
from test_platform import task_request


class DashboardTests(unittest.TestCase):
    def test_dashboard_delivers_task_telemetry_and_history(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        with TestClient(create_app(platform, 10)) as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.headers["cache-control"], "no-cache")
            self.assertEqual(client.get("/api/vehicles").json()[0]["vehicle_id"], "vehicle-1")
            self.assertEqual(client.post("/api/tasks", json=task_request(True)).status_code, 422)
            task = client.post("/api/tasks", json=task_request()).json()
            task_id = task["task_id"]
            command = client.post(f"/api/tasks/{task_id}/start").json()
            self.assertEqual(command["type"], "TASK_START")
            with client.websocket_connect(f"/ws/dashboard/{task_id}") as socket:
                self.assertEqual(socket.receive_json()["status"], "STARTING")
            self.assertEqual(client.get(f"/api/tasks/{task_id}/history").json()["ego"], [])
            self.assertEqual(client.post(f"/api/tasks/{task_id}/stop").json()["type"], "TASK_STOP")
            self.assertEqual(client.get(f"/api/tasks/{task_id}").json()["status"], "STOPPING")

    def test_unknown_task_returns_not_found(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        with TestClient(create_app(platform, 5)) as client:
            self.assertEqual(client.get("/api/tasks/missing").status_code, 404)
            self.assertEqual(client.get("/events/dashboard/missing").json(), {"detail": "Task does not exist"})

    def test_dashboard_shows_only_fresh_control_telemetry_for_the_current_revision(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15")
        with TestClient(create_app(platform, 20)) as client:
            request = task_request(0)
            task_id = client.post("/api/tasks", json=request).json()["task_id"]
            url = "/api/tasks/" + task_id
            command = client.post(url + "/start").json()
            sample = {"vehicle_id": "vehicle-1", "command_seq": command["seq"], "timestamp": now_ms(),
                      "target_speed": .5, "steering_angle": -4.2, "points": [request["start"], request["destination"]]}
            self.assertEqual(client.post(url + "/control-telemetry", json=sample).status_code, 204)
            self.assertEqual(client.get(url).json()["control_telemetry"]["points"], sample["points"])
            self.assertEqual(client.post(url + "/control-telemetry", json={**sample, "timestamp": sample["timestamp"] - 10}).status_code, 409)
            self.assertEqual(client.post(url + "/control-telemetry", json={**sample, "timestamp": now_ms() + 3000}).status_code, 409)
            with client.websocket_connect(f"/ws/dashboard/{task_id}") as socket:
                self.assertEqual(socket.receive_json()["control_telemetry"]["steering_angle"], -4.2)
            client.post(url + "/pause").raise_for_status()
            self.assertIsNone(client.get(url).json()["control_telemetry"])
            self.assertEqual(client.post(url + "/control-telemetry", json=sample).status_code, 409)

    def test_global_plan_is_bound_to_the_active_task_and_available_in_history(self):
        platform = Platform(MemoryStore(), "vehicle-1", "test_6_15", staged=True)
        with TestClient(create_app(platform, 5)) as client:
            request = task_request()
            task = client.post("/api/tasks/dispatch", json=request).json()
            url = f"/api/tasks/{task['task_id']}/global-plan"
            payload = {"vehicle_id": "vehicle-1", "command_seq": 1, "length_m": 75.0,
                       "points": [request["start"], request["destination"]]}
            self.assertIsNone(client.get(url).json())
            self.assertEqual(client.post(url, json={**payload, "command_seq": 2}).status_code, 409)
            self.assertEqual(client.post(url, json={**payload, "points": payload["points"][:1]}).status_code, 422)
            response = client.post(url, json=payload)
            self.assertEqual(response.status_code, 200)
            plan = response.json()
            self.assertEqual(plan["points"], payload["points"])
            self.assertEqual(plan["task_id"], task["task_id"])
            self.assertEqual(client.post(url, json=payload).json(), plan)
            self.assertEqual(client.post(url, json={**payload, "length_m": 80}).status_code, 409)
            self.assertEqual(client.post(f"/api/tasks/{task['task_id']}/end").status_code, 200)
            next_task = client.post("/api/tasks/dispatch", json=request).json()
            self.assertIsNone(client.get(f"/api/tasks/{next_task['task_id']}/global-plan").json())
            self.assertEqual(client.get(url).json(), plan)
