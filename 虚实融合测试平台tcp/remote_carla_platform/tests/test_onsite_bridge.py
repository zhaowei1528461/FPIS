import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

from onsite_bridge import (
    control_fields, frame_for_task, main, marker_fields, obstacles_from_markers, read_ego,
    start_planner,
)


class Projection:
    def forward(self, latitude, longitude):
        return longitude * 10, -latitude * 10


def imu():
    return NS(header=NS(stamp=NS(sec=100, nanosec=0)), orientation_covariance=[30, 114, 90],
              orientation=NS(w=4), linear_acceleration=NS(x=.2, y=.05, z=.1),
              angular_velocity=NS(x=0))


def task(seq=1, desired="ARMED"):
    return {"task_id": "task", "command_seq": seq, "desired": desired,
            "start": {"latitude": 30, "longitude": 114},
            "destination": {"latitude": 30, "longitude": 114.01},
            "background": {"generation_mode": "sumo"}}


class OnsiteBridgeTests(unittest.TestCase):
    def test_sanjiang_obstacle_fields_round_trip_with_units(self):
        vehicle = {"id": 12, "latitude": 30, "longitude": 114, "speed": 6, "heading": 180,
                   "length": 4.5, "width": 1.8}
        fields = marker_fields(vehicle)
        marker = NS(id=12, pose=NS(position=NS(x=fields[0], y=fields[1], z=fields[2]),
                                  orientation=NS(x=fields[3])),
                    scale=NS(x=fields[4], y=fields[5]))
        self.assertEqual(fields, (114, 30, 21.6, 180, 450, 180))
        obstacle = obstacles_from_markers([marker], Projection(), 0)[0]
        self.assertAlmostEqual(obstacle["speed"], 6)
        self.assertAlmostEqual(obstacle["yaw"], -math.pi / 2)
        self.assertEqual((obstacle["x"], obstacle["y"], obstacle["length"]), (1140, 300, 4.5))

    def test_rejects_stale_wrong_task_and_demo_frames(self):
        frame = {"task_id": "task", "command_seq": 2, "seq": 9, "timestamp": 1000,
                 "scene": "cosim", "vehicles": []}
        current = task(2, "RUNNING")
        self.assertTrue(frame_for_task(frame, current, 1100, 400))
        self.assertFalse(frame_for_task(frame, task(3, "RUNNING"), 1100, 400))
        self.assertFalse(frame_for_task(frame, current, 1500, 400))
        self.assertFalse(frame_for_task({**frame, "scene": "demo"}, current, 1100, 400))

    def test_actual_nanhu_route_plan_and_control(self):
        root = Path(__file__).resolve().parents[3]
        settings = {"planner_root": str(root / "sumo_carla_cosim"),
                    "xodr": str(root / "nanhu_map/carla_huandao_map1.xodr"),
                    "route_settings": {"max_snap_distance": 8.0}}
        try:
            import pyproj
        except ImportError:
            self.skipTest("pyproj is required for the actual map")
        session = start_planner(settings)
        start = {"latitude":30.51371786,"longitude":114.33168697}
        end = {"latitude":30.51423437,"longitude":114.33273354}
        sample = imu()
        sample.linear_acceleration.x = 6
        timestamp, ego = read_ego(sample, Projection(), 1, 0, 4.5, 1.8)
        self.assertEqual((timestamp, ego["x"], ego["y"], ego["yaw"]), (100000, 1140, 300, 0))
        self.assertEqual((ego["vx"], ego["vy"], ego["yaw_rate"], ego["ax"]), (4, 0, .05, .1))
        current = {**task(), "start":start, "destination":end}
        session.prepare(current)
        self.assertGreater(session.route["summary"]["length_m"], 100)
        first = session.route["points"][0]
        middle = session.route["points"][len(session.route["points"]) // 2]
        self.assertGreater(math.hypot(middle["x"] - first["x"], middle["y"] - first["y"]), 12)
        ego.update(x=middle["x"], y=middle["y"], yaw=middle["yaw"], vx=0, ax=0, yaw_rate=0)
        session.validate_route_entry(ego)
        with self.assertRaisesRegex(ValueError, "超出跟踪范围"):
            session.validate_route_entry({**ego, "x": ego["x"] + 1000})
        result = session.control({**current,"command_seq":2,"desired":"RUNNING"}, ego, [], .1)
        self.assertAlmostEqual(result.station, middle["s"])
        self.assertGreater(result.target_speed, 0)
        lateral_spike = {**ego, "vy": 6}
        failed = session.control({**current, "command_seq": 2, "desired": "RUNNING"}, lateral_spike, [], .1)
        self.assertEqual(failed.reason, "no_safe_trajectory")
        self.assertEqual(failed.candidates_feasible, 0)
        diagnostic = session.zero_terminal_candidate_rejection(lateral_spike, failed.station, failed.lateral)
        self.assertIn("d_dot0=+6.000 m/s", diagnostic)
        self.assertIn("横向超出走廊", diagnostic)
        blocked = dict(id=11, x=ego["x"], y=ego["y"], yaw=ego["yaw"], speed=0, length=4.5, width=1.8)
        result = session.control({**current,"command_seq":2,"desired":"RUNNING"}, ego, [blocked], .1)
        self.assertTrue(result.emergency)
        self.assertEqual(control_fields(result, 10)[1], 0)
        self.assertGreater(control_fields(result, 10)[2], 0)

    def test_ros_adapter_dispatches_plan_and_pipes_obstacles_before_control(self):
        try:
            import pyproj
        except ImportError:
            self.skipTest("pyproj is required for the actual map")
        platform_dir = Path(__file__).resolve().parents[1]
        config = json.loads((platform_dir / "config.onsite.json").read_text(encoding="utf-8"))
        for name in ("planner_root", "xodr"):
            config["onsite"][name] = str((platform_dir / config["onsite"][name]).resolve())
        stamp = 100000
        topics = {}
        notices = []

        class Node:
            def __init__(self, name):
                pass

            def create_publisher(self, message, topic, qos):
                published = topics.setdefault(topic, [])
                return NS(publish=published.append)

            def create_subscription(self, *args):
                pass

            def create_timer(self, *args):
                pass

            def get_clock(self):
                return NS(now=lambda: NS(to_msg=lambda: NS(sec=stamp//1000, nanosec=0)))

            def get_logger(self):
                return NS(info=notices.append)

            def destroy_node(self):
                pass

        def pose():
            return NS(position=NS(x=0, y=0, z=0), orientation=NS(x=0, y=0, z=0, w=0))

        def header():
            return NS(frame_id="", stamp=NS(sec=0, nanosec=0))

        def marker():
            return NS(header=header(), pose=pose(), scale=NS(x=0, y=0, z=0))

        marker.CUBE, marker.ADD = 1, 0

        with TemporaryDirectory() as directory:
            base = Path(directory)
            config_path = base / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            paths = {name: base / config["agent"][name]
                     for name in ("task_state", "control_ready_file", "background_output")}
            paths["task_state"].parent.mkdir()
            current = {**task(), "active": True, "vehicle_id": config["vehicle_id"], "map_id": config["map_id"],
                       "start": {"latitude":30.51371786,"longitude":114.33168697},
                       "destination": {"latitude":30.51423437,"longitude":114.33273354}}
            paths["task_state"].write_text(json.dumps(current))
            frame = {"task_id": "task", "command_seq": 2, "timestamp": stamp, "seq": 1, "scene": "cosim",
                     "vehicles": [{**current["start"], "id": 13, "heading": 55, "speed": 4, "length": 4.5, "width": 1.8}]}

            def spin(node):
                node.step()
                self.assertGreater(len(topics["/global_plan"][-1].poses), 100)
                self.assertFalse(paths["control_ready_file"].exists())
                node.plan_upload[1].result(timeout=2)

                request = http.call_args[0][0]
                self.assertTrue(request.full_url.endswith("/api/tasks/task/global-plan"))
                uploaded = json.loads(request.data)
                self.assertEqual(uploaded["command_seq"], 1)
                self.assertEqual(len(uploaded["points"]), len(topics["/global_plan"][-1].poses))
                self.assertAlmostEqual(uploaded["points"][0]["latitude"], current["start"]["latitude"], places=4)
                self.assertAlmostEqual(uploaded["points"][-1]["longitude"],
                                       current["destination"]["longitude"], places=4)

                ego = imu()
                node.on_ego(ego)
                node.step()
                self.assertFalse(paths["control_ready_file"].exists())
                poses = topics["/global_plan"][-1].poses
                middle = len(poses) // 2
                orientation = poses[middle].pose.orientation
                heading = (90 - math.degrees(2 * math.atan2(orientation.z, orientation.w))) % 360
                position = uploaded["points"][middle]
                ego.orientation_covariance = [position["latitude"], position["longitude"], heading]
                node.on_ego(ego)
                node.step()
                self.assertEqual(json.loads(paths["control_ready_file"].read_text()), {"task_id":"task","command_seq":1})
                self.assertGreater(len(topics["/global_plan"][-1].poses), 100)
                self.assertEqual(topics["/onsite/ctrl_preview"], [])
                current.update(desired="RUNNING", command_seq=2)
                paths["task_state"].write_text(json.dumps(current))
                frame["vehicles"][0].update(position, heading=heading)
                paths["background_output"].write_text(json.dumps(frame))
                node.step()
                message = topics["/obs_info"][-1]
                self.assertAlmostEqual(message.markers[0].pose.position.z, 14.4)
                self.assertEqual(topics["/onsite/ctrl_preview"], [])
                node.on_obstacles(message)
                node.step()
                result = topics["/onsite/ctrl_preview"][-1]
                self.assertEqual(result.orientation.y, 0)
                self.assertGreater(result.orientation.z, 0)
                self.assertNotIn("/ctrl_info", topics)
                self.assertTrue(any("期望车速归零 | current_vehicle_overlap" in notice for notice in notices), notices)
                node.telemetry_upload.result(timeout=2)
                request = http.call_args[0][0]
                self.assertTrue(request.full_url.endswith("/api/tasks/task/control-telemetry"))
                self.assertEqual(json.loads(request.data), {
                    "vehicle_id": config["vehicle_id"], "command_seq": 2, "timestamp": stamp,
                    "points": [], "steering_angle": 0, "target_speed": 0,
                })
                paths["background_output"].write_text(json.dumps({**frame, "timestamp": stamp - 501}))
                node.step()
                self.assertTrue(any("期望车速归零 | 等待当前任务的虚拟障碍物帧" in notice
                                    and "SUMO 帧龄=501 ms" in notice for notice in notices), notices)
                current.update(desired="PAUSED", command_seq=3)
                paths["task_state"].write_text(json.dumps(current))
                node.step()
                self.assertEqual(topics["/obs_info"][-1].markers, [])

            modules = {
                "rclpy": NS(init=lambda:None, spin=spin, ok=lambda:False),
                "rclpy.node": NS(Node=Node),
                "rclpy.qos": NS(QoSProfile=NS, QoSReliabilityPolicy=NS(BEST_EFFORT=1),
                                QoSDurabilityPolicy=NS(TRANSIENT_LOCAL=1)),
                "geometry_msgs.msg": NS(PoseStamped=lambda: NS(header=header(), pose=pose())),
                "nav_msgs.msg": NS(Path=lambda: NS(header=header(), poses=[])),
                "sensor_msgs.msg": NS(Imu=lambda: NS(header=header(), orientation=NS(), linear_acceleration=NS())),
                "visualization_msgs.msg": NS(Marker=marker, MarkerArray=lambda: NS(markers=[])),
            }
            with patch.dict("sys.modules", modules), patch("onsite_bridge.now_ms", return_value=stamp), \
                    patch("onsite_bridge.urlopen") as http, \
                    patch("sys.argv", ["onsite_bridge.py", "--config", str(config_path)]):
                main()
