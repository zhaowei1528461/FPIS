"""The map preflight must work before CARLA or the training stack is installed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


RUNNER = Path(__file__).resolve().parents[1] / 'run_nanhu_cosim.py'


class NanhuCommandTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(RUNNER)] + list(args),
            cwd=tempfile.gettempdir(), capture_output=True,
            encoding='utf-8', errors='replace')

    def test_preflight_resolves_map_from_script_without_carla(self):
        result = self.invoke('--check-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['stage'], 'files')
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['net_offset'], [0.0, 0.0])
        self.assertIn('merge_auto', report['routes'])

    def test_missing_map_is_a_failure_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report.json'
            result = self.invoke('--check-only', '--map-dir', directory,
                                 '--output', str(output))
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'failed')
            self.assertIn('nanhu.sumocfg', report['error'])

    def test_steps_must_be_positive(self):
        result = self.invoke('--sumo-only', '--steps', '0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('positive', result.stderr)

    def test_nanhu_delivery_van_has_a_carla_blueprint(self):
        # CARLA is unavailable locally. Only its import is substituted; the
        # production vehicle-class selection and vtypes table run unchanged.
        code = '''
import sys, types
sys.modules['carla'] = types.ModuleType('carla')
from cosim.bridge_helper import BridgeHelper
blueprint = types.SimpleNamespace(id='vehicle.volkswagen.t2')
BridgeHelper.blueprint_library = [blueprint]
actor = types.SimpleNamespace(vclass=types.SimpleNamespace(value='delivery'))
selected = BridgeHelper._get_recommended_carla_blueprint(actor)
assert selected is blueprint, 'nanhu npc_van (delivery) cannot be mirrored'
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=str(RUNNER.parent),
                                capture_output=True, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
