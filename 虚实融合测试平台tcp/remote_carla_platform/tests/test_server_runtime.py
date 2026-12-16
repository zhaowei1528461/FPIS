import sys
import tempfile
import unittest
from pathlib import Path

from server_runtime import SimulationServices


class SimulationServicesTests(unittest.TestCase):
    def test_only_services_started_here_are_managed(self):
        with SimulationServices({}) as dependencies:
            dependencies.ensure("redis", lambda: True)
            self.assertEqual(dependencies.processes, [])

    def test_optional_local_service_is_waited_for_and_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "ready"
            command = [sys.executable, "-B", "-c",
                       "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)",
                       str(marker)]
            with SimulationServices({"carla": {"command": command, "startup_timeout": 5}}) as dependencies:
                dependencies.ensure("carla", marker.exists)
                process = dependencies.processes[0][1]
                self.assertIsNone(process.poll())
            self.assertIsNotNone(process.poll())
