import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from onsite_bridge import start_planner
from onsite_rl import SpeedPolicy, arguments, model_settings


class OnsiteRLTests(unittest.TestCase):
    def test_model_paths_follow_model_file_and_only_selected_policy_is_required(self):
        for algo in ("ppo", "dreamer", "dsac"):
            self.assertEqual(arguments(["-" + algo])[1].algo, algo)
        with TemporaryDirectory() as base:
            directory = Path(base)
            config = directory / "models.json"
            config.write_text(json.dumps({
                "training_root": ".", "max_target_speed": 6, "inference_timeout_ms": 150,
                "ppo": {"checkpoint": "ppo.zip", "upstream": ".", "device": "cpu"},
            }))
            with self.assertRaises(FileNotFoundError):
                model_settings(config, "ppo")
            (directory / "ppo.zip").touch()
            self.assertEqual(model_settings(config, "ppo")["checkpoint"], str(config.parent.resolve() / "ppo.zip"))

    def test_rl_input_history_speed_limit_and_collision_on_nanhu(self):
        try:
            import pyproj
        except ImportError:
            self.skipTest("pyproj required for the actual map")
        root = Path(__file__).resolve().parents[3]
        session = start_planner({
            "planner_root": str(root / "sumo_carla_cosim"),
            "xodr": str(root / "nanhu_map/carla_huandao_map1.xodr"),
            "route_settings": {"max_snap_distance": 8},
            "controller": {"desired_speed": 4},
        })
        task = dict(task_id="test", command_seq=2, desired="RUNNING",
                    start={"latitude": 30.51371786, "longitude": 114.33168697},
                    destination={"latitude": 30.51423437, "longitude": 114.33273354})
        session.prepare(task)
        points = session.route["points"]
        center = points[len(points) // 2]
        ego = dict(x=center["x"], y=center["y"], yaw=center["yaw"], vx=0)
        predict = Mock(side_effect=[-.5, 1., .1, float("nan"), 1.1])
        session.policy = SpeedPolicy(predict, 6)
        result = session.control(task, ego, [], .1)
        self.assertAlmostEqual(result.speed_limit, 1.5)
        self.assertGreater(result.target_speed, 0)
        result = session.control(task, ego, [], .1)
        self.assertLessEqual(result.speed_limit, 4)
        task["command_seq"] += 1
        blocked = dict(id=1, x=ego["x"], y=ego["y"], yaw=ego["yaw"], speed=0, length=4.5, width=1.8)
        result = session.control(task, ego, [blocked], .1)
        self.assertTrue(result.emergency)
        self.assertEqual(result.target_speed, 0)
        calls = [call.args for call in predict.call_args_list]
        self.assertEqual([first for obs, first in calls], [True, False, True])
        self.assertEqual([obs["route"][5] for obs, first in calls], [0, -.5, 0])
        self.assertEqual(len(calls[2][0]["state"]), 31)
        self.assertEqual(len(calls[2][0]["route"]), 32)
        self.assertAlmostEqual(calls[2][0]["route"][7], 1/6)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "RL action"):
                session.control(task, ego, [], .1)
