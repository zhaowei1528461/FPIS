from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState, Obstacle
from python_onsite.simulation_session import SimulationFrame
from traffic_ppo.history import TrafficHistory
from traffic_ppo.scenario import ScenarioPlanner


def observation(ids=(8, 12, 19, 23, 33)):
    history = TrafficHistory(6)
    for step in range(3):
        cars = [Obstacle(i, i + .4 * step, 0., 0., 4., 4.5, 1.8)
                for i in ids if i != 19 or step != 1]
        cars.append(Obstacle(100, 0., 1., 0., 3., 4.5, 1.8))
        frame = SimulationFrame(EgoState(.5 * step, 0., 0., 5.), cars, step, .1 * step)
        obs = history.push(frame, controllable=set(ids))
    return obs


def answer():
    return dict(scene_id=401, seed=35, target_weakness='gap_selection', actors=[
        dict(vehicle_id=12, style='conservative', mission='yield', trigger='ego_entering_merge',
             intensity=.5, ppo_control=True, duration_steps=7, wait_steps=0),
        dict(vehicle_id=8, style='competitive', mission='compete_for_gap', trigger='close_gap',
             intensity=.7, ppo_control=True),
        dict(vehicle_id=23, style='normal', mission='natural_driving', ppo_control=False)])


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.obs = observation()
        self.params = dict(scene_id=401, seed=35, context=dict(
            dt=.1, frame=2, previous_styles={8: 'competitive'}, merge_distance_m=15.,
            recent_outcomes=[dict(target_weakness='gap_selection', reason='collision')]))

    def test_local_ollama_context_and_order(self):
        calls = []

        class Service(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                self.send_response(200)
                self.end_headers()
                msg = dict(message=dict(content=json.dumps(answer())))
                self.wfile.write(json.dumps(msg).encode())

            def log_message(self, *args):
                pass

        with HTTPServer(('127.0.0.1', 0), Service) as server:
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            planner = ScenarioPlanner(port=server.server_port, timeout=3., duration_steps=9, wait_steps=10)
            plan = planner.plan(self.obs, **self.params)
            worker.join(timeout=3.)
        self.assertEqual(len(calls), 1)
        path, body = calls[0]
        self.assertEqual(path, '/api/chat')
        self.assertFalse(body['stream'])
        self.assertEqual(body['model'], 'qwen2.5:3b')
        self.assertEqual(planner.last_source, 'ollama')
        self.assertIsNone(planner.last_error)
        item = body['format']['properties']['actors']['items']
        # The output grammar must never allow "yield" with ppo_control=false.
        branches = item.get('anyOf', [item])
        modes = {}
        for branch in branches:
            props = branch['properties']
            self.assertCountEqual(props['vehicle_id']['enum'], [8, 12, 19, 23, 33])
            for flag in props['ppo_control'].get('enum', [True, False]):
                modes[flag] = props
        self.assertEqual(modes[False]['mission']['enum'], ['natural_driving'])
        self.assertEqual(modes[False]['intensity']['enum'], [0])
        self.assertNotIn('passive', modes[True]['style']['enum'])
        self.assertNotIn('natural_driving', modes[True]['mission']['enum'])
        prompt = body['messages'][0]['content']
        self.assertEqual(prompt, planner.last_request['prompt'])
        facts = json.loads(prompt.splitlines()[-1])
        self.assertEqual(facts['context']['previous_styles']['8'], 'competitive')
        self.assertEqual(facts['context']['recent_outcomes'][0]['reason'], 'collision')
        self.assertEqual(facts['ego']['history'][0][:3], [-2, -1., 0.])
        cars = {car['vehicle_id']: car for car in facts['vehicles']}
        self.assertNotIn(100, cars)
        self.assertEqual(cars[8]['ego_pair']['closing_mps'], 1.)
        self.assertEqual([row[0] for row in cars[19]['history']], [-2])
        self.assertEqual([a.vehicle_id for a in plan.actors], [12, 8, 23])
        self.assertEqual([a.duration_steps for a in plan.actors], [7, 9, 9])
        self.assertEqual([a.wait_steps for a in plan.actors], [0, 10, 10])
        self.assertEqual(plan.actors[2].intensity, 0.)
        self.assertFalse(plan.actors[2].ppo_control)

    def test_schema_prevents_all_natural_and_keeps_the_model_selected_order(self):
        def reply(prompt, schema, *args):
            self.assertIn('primary_actor', schema['required'])
            first = schema['properties']['primary_actor']['properties']
            self.assertEqual(first['ppo_control']['enum'], [True])
            self.assertNotIn('natural_driving', first['mission']['enum'])
            self.assertNotIn('passive', first['style']['enum'])
            self.assertCountEqual(first['vehicle_id']['enum'], [8, 12, 19, 23, 33])
            self.assertEqual(schema['properties']['actors']['maxItems'], 3)
            obj = answer()
            obj['primary_actor'] = obj['actors'].pop(0)
            return obj

        planner = ScenarioPlanner(request=reply)
        plan = planner.plan(self.obs, **self.params)
        self.assertEqual([a.vehicle_id for a in plan.actors], [12, 8, 23])
        self.assertEqual([a.ppo_control for a in plan.actors], [True, True, False])
        self.assertEqual(plan.actors[0].trigger, 'ego_entering_merge')
        self.assertEqual(planner.last_request['rejected'], [])
        reviewed = json.loads(planner.sft_example(plan)['messages'][-1]['content'])
        self.assertEqual(reviewed['primary_actor']['vehicle_id'], 12)
        self.assertEqual([a['vehicle_id'] for a in reviewed['actors']], [8, 23])

    def test_retry_after_natural_only_cannot_promote_a_car_or_duplicate_the_primary(self):
        old = answer()
        old['actors'] = [dict(vehicle_id=i, style='normal', mission='natural_driving', ppo_control=False)
                         for i in (8, 12, 23)]
        duplicate = answer()
        duplicate['primary_actor'] = duplicate['actors'][1]
        corrected = answer()
        corrected['primary_actor'] = corrected['actors'].pop(1)
        replies = iter([old, duplicate, corrected])
        planner = ScenarioPlanner(request=lambda *args: next(replies))
        try:
            plan = planner.plan(self.obs, **self.params)
        except ValueError as error:
            self.fail(f'No recovery from an all-natural scene: {error}')
        self.assertEqual([a.vehicle_id for a in plan.actors], [8, 12, 23])
        self.assertEqual(plan.actors[0].mission, 'compete_for_gap')
        self.assertEqual(planner.last_source, 'ollama')
        errors = planner.last_request['rejected']
        self.assertEqual(len(errors), 2)
        self.assertIn('primary_actor', errors[0]['error'])
        self.assertIn('duplicate', errors[1]['error'])

    def test_one_candidate_and_invalid_primary(self):
        obj = answer()
        obj['primary_actor'] = obj.pop('actors')[0]
        planner = ScenarioPlanner(request=lambda *args: obj, validation_retries=0)
        try:
            single = planner.plan(observation([12]), **self.params)
        except ValueError as error:
            self.fail(f'Single candidate rejected: {error}')
        self.assertEqual([a.vehicle_id for a in single.actors], [12])
        self.assertNotIn('actors', planner.last_request['schema']['properties'])
        obj['actors'] = answer()['actors'][:2]
        obj['primary_actor'] = answer()['actors'][2]
        with self.assertRaisesRegex(ValueError, 'primary_actor'):
            planner.plan(self.obs, **self.params)

    def test_invalid_event_is_retried_with_same_scene_and_field_feedback(self):
        bad = answer()
        bad['actors'][0].update(ppo_control=False)
        requests = []

        def reply(prompt, schema, *args):
            requests.append((prompt, schema))
            return bad if len(requests) == 1 else answer()

        planner = ScenarioPlanner(request=reply)
        plan = planner.plan(self.obs, **self.params)
        self.assertEqual(planner.last_source, 'ollama')
        self.assertIsNone(planner.last_error)
        self.assertTrue(plan.actors[0].ppo_control)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][0].splitlines()[-1], requests[1][0].splitlines()[-1])
        self.assertIn('actors[0]', requests[1][0])
        self.assertIn('ppo_control', requests[1][0])
        self.assertIn('vehicle_id=12', requests[1][0])
        rejected = planner.last_request['rejected']
        self.assertEqual(json.loads(rejected[0]['raw_json']), bad)
        json.dumps(planner.last_request, allow_nan=False)

    def test_error_reports_actor_field_limits_and_preserves_invalid_result(self):
        for key, value in [('duration_steps', 25), ('wait_steps', 141), ('intensity', '0.5'),
                           ('trigger', 'unknown'), ('intensity', float('nan'))]:
            with self.subTest(key=key):
                bad = answer()
                bad['actors'][1][key] = value
                planner = ScenarioPlanner(request=Mock(return_value=bad), duration_steps=24, wait_steps=140)
                with self.assertRaises(ValueError) as raised:
                    planner.plan(self.obs, **self.params)
                message = str(raised.exception)
                self.assertIn('actors[1]', message)
                self.assertIn('vehicle_id=8', message)
                self.assertIn(key, message)
                if key.endswith('_steps'):
                    self.assertIn(str(value - 1), message)
                    self.assertIn(str(value), message)
                self.assertIsNone(planner.last_source)
                self.assertEqual(len(planner.last_request['rejected']), 3)
                json.dumps(planner.last_request, allow_nan=False)

    def test_repeated_invalid_plans_use_offline_only_when_enabled(self):
        invalid = answer()
        invalid['actors'][0]['duration_steps'] = 0
        planner = ScenarioPlanner(fallback=True, request=Mock(return_value=invalid))
        plan = planner.plan(self.obs, **self.params)
        self.assertEqual(planner.last_source, 'fallback')
        self.assertIn('duration_steps', planner.last_error)
        self.assertEqual(len(planner.last_request['rejected']), 3)
        self.assertTrue(all(actor.duration_steps > 0 for actor in plan.actors))

    def test_reject_invalid_identity_task_and_unknown_actuator_fields(self):
        raw = answer()
        invalid = [[], dict(raw, seed=1), dict(raw, scene_id=402),
                   dict(raw, target_weakness='other'), dict(raw, actors=raw['actors'][:1]),
                   dict(raw, actors=raw['actors'][:1] * 2), dict(raw, trajectory=[])]
        for change in (dict(vehicle_id=100), dict(vehicle_id=True), dict(intensity=1.1),
                       dict(intensity=float('nan')), dict(intensity=True), dict(intensity=0),
                       dict(ppo_control='false'), dict(ppo_control=False), dict(style='passive'),
                       dict(style='unknown'), dict(mission='natural_driving'), dict(mission='other'),
                       dict(acceleration=2.), dict(trigger='invalid'), dict(duration_steps=16),
                       dict(duration_steps=0), dict(wait_steps=-1), dict(wait_steps=31)):
            item = answer()
            item['actors'][0].update(change)
            invalid.append(item)
        for obj in invalid:
            with self.subTest(obj=obj):
                planner = ScenarioPlanner(request=Mock(return_value=obj))
                with self.assertRaises(ValueError):
                    planner.plan(self.obs, **self.params)
                self.assertTrue(planner.last_error)
                self.assertIsNone(planner.last_source)

    def test_offline_is_seeded_and_fallback_is_explicit(self):
        request = Mock(side_effect=TimeoutError('Ollama unavailable'))
        planner = ScenarioPlanner(mode='offline', request=request)
        plan = planner.plan(self.obs, **self.params)
        self.assertEqual(planner.last_source, 'offline')
        self.assertEqual(plan, planner.plan(self.obs, **self.params))
        self.assertEqual(sum(a.ppo_control for a in plan.actors), 3)
        other = planner.plan(self.obs, **dict(self.params, seed=36))
        self.assertNotEqual(plan.actors, other.actors)
        single = planner.plan(observation([8]), **self.params)
        self.assertEqual([a.vehicle_id for a in single.actors], [8])
        with self.assertRaises(ValueError):
            planner.plan(observation([]), **self.params)
        request.assert_not_called()
        with self.assertRaises(TimeoutError):
            ScenarioPlanner(request=request).plan(self.obs, **self.params)
        fallback = ScenarioPlanner(request=request, fallback=True)
        self.assertEqual(fallback.plan(self.obs, **self.params), plan)
        self.assertEqual(fallback.last_source, 'fallback')
        self.assertIn('TimeoutError', fallback.last_error)

    def test_sft_hook_validates_reviewed_labels_against_a_snapshot(self):
        planner = ScenarioPlanner(mode='offline')
        with self.assertRaises(RuntimeError):
            planner.sft_example(answer())
        plan = planner.plan(self.obs, **self.params)
        self.params['context']['recent_outcomes'].clear()
        self.assertTrue(planner.last_request['input']['context']['recent_outcomes'])
        messages = planner.sft_example(plan)['messages']
        self.assertEqual([m['role'] for m in messages], ['user', 'assistant'])
        label = json.loads(messages[-1]['content'])
        self.assertEqual(planner._validate(label, planner.last_request['input']), plan)
        with self.assertRaises(ValueError):
            planner.sft_example(dict(answer(), seed=99))


if __name__ == '__main__':
    unittest.main()
