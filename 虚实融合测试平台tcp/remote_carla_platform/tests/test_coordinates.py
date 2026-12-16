import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from carla_scene import MapProjection, heading_to_yaw, yaw_to_heading


class CoordinateTests(unittest.TestCase):
    def test_geographic_heading_uses_north_clockwise_convention(self):
        self.assertEqual([heading_to_yaw(v) for v in (0, 90, 180, 270)], [-90, 0, 90, -180])
        self.assertEqual([yaw_to_heading(v) for v in (-90, 0, 90, -180)], [0, 90, 180, 270])

    @unittest.skipUnless(importlib.util.find_spec("pyproj"), "install pyproj for projection tests")
    def test_formal_xodr_georeference_and_round_trip(self):
        root = Path(__file__).resolve().parents[3]
        projection = MapProjection(root / "nanhu_map" / "carla_huandao_map1.xodr", 0, 0)
        self.assertEqual(projection.map_name, "test_6_15")
        x, y = projection.forward(30.513695955616, 114.331570676638)
        self.assertAlmostEqual(x, 0, places=5)
        self.assertAlmostEqual(y, 0, places=5)
        start = (30.51456575, 114.331905)
        x, y = projection.forward(*start)
        self.assertTrue(30 < x < 35 and -100 < y < -94)
        latitude, longitude = projection.inverse(x, y)
        self.assertAlmostEqual(latitude, start[0], places=8)
        self.assertAlmostEqual(longitude, start[1], places=8)

    @unittest.skipUnless(importlib.util.find_spec("pyproj"), "install pyproj for projection tests")
    def test_eval_presets_match_simulator_routes(self):
        from onsite_bridge import start_planner

        platform = Path(__file__).resolve().parents[1]
        root = platform.parents[1]
        simulator = root / "sumo_carla_cosim"
        map_dir = root / "nanhu_map"
        xodr = map_dir / "carla_huandao_map1.xodr"
        catalog = json.loads((platform / "frontend/evaluation_scenarios.json").read_text(encoding="utf-8"))
        settings = json.loads((platform / "config.onsite.json").read_text(encoding="utf-8"))["onsite"]
        with patch.object(sys, "path", sys.path.copy()):
            onsite = start_planner({**settings, "xodr": str(xodr), "planner_root": str(simulator)})
            from python_onsite.curriculum_runtime import load_curriculum

        course = load_curriculum(simulator / "scenarios/nanhu_roundabout_eval5/manifest.json", map_dir)
        self.assertEqual(catalog["map_id"], onsite.projection.map_name)
        self.assertEqual(len(catalog["scenarios"]), 5)
        self.assertEqual(course["count"], 5)
        self.assertEqual(len({(s["entry_group"], s["exit_group"]) for s in course["scenes"]}), 5)
        for preset, scene in zip(catalog["scenarios"], course["scenes"]):
            with self.subTest(scene=preset["id"]):
                self.assertEqual(preset["id"], scene["route_case"])
                self.assertEqual(catalog["background_count"], scene["parameters"]["initial_npcs"])
                self.assertEqual(scene["parameters"]["total_flow_vph"], 0)
                request = json.loads(Path(scene["request_path"]).read_text(encoding="utf-8"))
                sim_route = onsite.planner.plan(request)
                self.assertTrue(onsite.prepare({"task_id": preset["id"], "map_id": catalog["map_id"],
                                                "start": preset["start"], "destination": preset["destination"]}))
                self.assertEqual(onsite.route["road_sequence"], scene["road_sequence"])
                self.assertEqual(onsite.route["lane_sequence"], sim_route["lane_sequence"])
                self.assertEqual(onsite.route["request"]["settings"], request["settings"])
                self.assertAlmostEqual(onsite.route["summary"]["length_m"], scene["route_length_m"], places=3)
                for real, simulated in zip(onsite.route["anchors"], sim_route["anchors"]):
                    self.assertAlmostEqual(real["station"], simulated["station"], places=3)
