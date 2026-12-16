import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from sumo_traffic import Traffic, route_config

MAP = Path(__file__).resolve().parents[3] / "nanhu_map"
ROUTES = ["merge_1", "npc_outer_from_14", "npc_east_exit_from_43"]


class SumoTrafficTests(unittest.TestCase):
    def test_task_config_keeps_routes_without_builtin_vehicles(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            config = route_config(MAP / "nanhu.sumocfg", directory)
            source = ET.parse(config)
            self.assertEqual(Path(source.find(".//net-file").get("value")), MAP / "nanhu.net.xml")
            routes = ET.parse(source.find(".//route-files").get("value"))
            self.assertIn("npc_mix", [entry.get("id") for entry in routes.findall("vTypeDistribution")])
            self.assertTrue(set(ROUTES) <= {entry.get("id") for entry in routes.findall("route")})
            self.assertEqual(routes.findall("vehicle") + routes.findall("flow"), [])
            self.assertIsNone(source.find(".//end"))

    @unittest.skipUnless(os.environ.get("NANHU_TEST_SUMO"), "set NANHU_TEST_SUMO to a real SUMO binary")
    def test_real_sumo_maintains_configured_background_count(self):
        import sumolib
        import traci

        with tempfile.TemporaryDirectory() as work:
            config = route_config(MAP / "nanhu.sumocfg", Path(work))
            traci.start([os.environ["NANHU_TEST_SUMO"], "-c", str(config),
                         "--step-length", "0.05", "--no-step-log", "true"], label="nanhu_test")
            connection = traci.getConnection("nanhu_test")
            try:
                net = sumolib.net.readNet(str(MAP / "nanhu.net.xml"))
                traffic = Traffic(connection, net, ROUTES, "npc_mix")
                for _ in range(100):
                    traffic.fill(2, (32, 96), 12, 70)
                    connection.simulationStep()
                self.assertEqual(set(connection.vehicle.getIDList()), traffic.active_ids())
                self.assertEqual(len(traffic.active_ids()), 2)
                self.assertTrue(all(connection.vehicle.getSpeed(actor) > 0 for actor in traffic.active_ids()))
                actor = next(iter(traffic.active_ids()))
                connection.vehicle.remove(actor)
                connection.simulationStep()
                for _ in range(100):
                    traffic.fill(2, (32, 96), 12, 70)
                    connection.simulationStep()
                self.assertEqual(len(traffic.active_ids()), 2)
                self.assertNotIn(actor, traffic.active_ids())
            finally:
                connection.close()
