import json
import subprocess
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

from agent import LiveFile
from run_platform import ROOT, main, read_config, redis_connection_url
from vehicle_transport import ssh_forward_command, vehicle_tunnel


class VehicleConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(ROOT / "config.vehicle.json")

    def test_vehicle_settings_are_standalone_and_paths_follow_the_config_location(self):
        self.assertNotIn("carla", self.config)
        self.assertEqual(self.config["agent"]["task_state"], str(ROOT / "run/task.json"))
        self.assertEqual(self.config["agent"]["source"], "live")
        with patch.dict("os.environ", {"NANHU_REDIS_URL": "redis://127.0.0.1:9999/0"}):
            self.assertEqual(redis_connection_url(self.config), self.config["redis"]["url"])
            self.assertEqual(redis_connection_url(read_config(ROOT / "config.json")), "redis://127.0.0.1:9999/0")

    def test_config_builds_both_loopback_forwards(self):
        command, ports = ssh_forward_command(self.config["ssh"], redis_connection_url(self.config),
                                             self.config["agent"]["web_url"])
        self.assertEqual(ports, (16381, 18888))
        self.assertIn("127.0.0.1:16381:127.0.0.1:6379", command)
        self.assertIn("127.0.0.1:18888:127.0.0.1:8888", command)
        self.assertEqual(command[-1], "hmx@10.83.1.229")

    def test_tunnel_cleans_up_the_child_it_started(self):
        process = Mock(spec=subprocess.Popen)
        process.poll.return_value = None
        with (patch("vehicle_transport.subprocess.Popen", return_value=process),
              patch("vehicle_transport.port_listens", side_effect=[False, False, True, True])):
            with vehicle_tunnel(self.config["ssh"], redis_connection_url(self.config),
                                self.config["agent"]["web_url"]) as running:
                self.assertIs(running, process)
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_agent_command_constructs_the_live_adapter_from_the_config_alone(self):
        with TemporaryDirectory() as work:
            directory = Path(work)
            configuration = directory / "car.json"
            configuration.write_text((ROOT / "config.vehicle.json").read_text(encoding="utf-8"), encoding="utf-8")
            redis = ModuleType("redis")
            exceptions = ModuleType("redis.exceptions")
            exceptions.ConnectionError = ConnectionError
            exceptions.TimeoutError = TimeoutError
            with (patch("sys.argv", ["run_platform.py", "agent", "--config", str(configuration)]),
                  patch.dict("sys.modules", {"redis": redis, "redis.exceptions": exceptions}),
                  patch("run_platform.RedisStore"),
                  patch("run_platform.vehicle_tunnel", return_value=nullcontext(None)) as tunnel,
                  patch("run_platform.loop") as run):
                main()
            agent = run.call_args.args[0]
            self.assertIsInstance(agent.source, LiveFile)
            self.assertEqual(agent.source.path, directory / "run/ego.json")
            self.assertEqual(agent.control_ready_path, directory / "run/control_ready.json")
            self.assertEqual(agent.background_path, directory / "run/background.json")
            self.assertEqual(json.loads(agent.task_path.read_text()), {"active": False})
            tunnel.assert_called_once_with(self.config["ssh"], self.config["redis"]["url"],
                                           self.config["agent"]["web_url"])
