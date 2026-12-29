from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label_traffic import label, validate


class TeacherTests(unittest.TestCase):
    def test_invalid_examples_and_unknown_vehicles_are_rejected(self):
        good = dict(vehicle_id=3, type_id=2, reason='侧向速度较大')
        self.assertEqual(validate(good, [3, 4]), good)
        for result in [[good], dict(good, vehicle_id='车辆3'), dict(good, vehicle_id=2),
                       dict(good, type_id='2'), dict(good, type_id=True), dict(good, type_id=4),
                       dict(good, reason=' ')]:
            with self.assertRaises(ValueError):
                validate(result, [3, 4])

    def test_local_chat_contract_has_actual_vehicle_ids_and_driver_style(self):
        class Service(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                ids = data['format']['properties']['vehicle_id']['enum']
                prompt = data['messages'][0]['content']
                if (self.path != '/api/chat' or data['stream'] or ids != [12, 45] or '主动让行' not in prompt):
                    return self.send_error(400)
                self.send_response(200)
                self.end_headers()
                content = json.dumps(dict(vehicle_id=45, type_id=1, reason='左侧接近'))
                self.wfile.write(json.dumps(dict(message=dict(content=content))).encode())

            def log_message(self, *args):
                pass

        scene = dict(vehicles=[dict(vehicle_id=12), dict(vehicle_id=45)])
        with HTTPServer(('127.0.0.1', 0), Service) as server:
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            result = label(scene, '主动让行', 'qwen2.5:3b', 3, port=server.server_port)
            worker.join(timeout=3)
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            reversed_scene = dict(vehicles=list(reversed(scene['vehicles'])))
            second = label(reversed_scene, '主动让行', 'qwen2.5:3b', 3,
                           port=server.server_port, schema_ids=[12, 45])
            worker.join(timeout=3)
        self.assertEqual(result['vehicle_id'], 45)
        self.assertEqual(second['vehicle_id'], 45)
        with self.assertRaises(ValueError):
            label(scene, '主动让行', 'qwen2.5:3b', 3, schema_ids=[12, 99])
