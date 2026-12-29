"""Exercise event timing, credit assignment and the actual SUMO training entry point."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from python_onsite.models import EgoState, Obstacle
from python_onsite.simulation_session import SimulationFrame
from traffic_ppo.events import triggered
from traffic_ppo.interaction import InteractionConfig, InteractionController
from traffic_ppo.residual import residual_advantages
from traffic_ppo.scenario import ScenarioPlanner
from train_traffic_ppo import main, parse


def frame(tick, ids=(8, 12, 23), ax=0., collision=False):
    cars = [Obstacle(i, 5. + 5. * k, 0., 0., 4., 4., 1.8, acceleration=i / 10.)
            for k, i in enumerate(ids)]
    return SimulationFrame(EgoState(0., 0., 0., 4., ax=ax), cars, tick, tick * .1, collision)


def response(prompt, schema, *args):
    payload = json.loads(prompt.splitlines()[-1])
    a, b, c = sorted(car['vehicle_id'] for car in payload['vehicles'])[:3]
    return dict(scene_id=payload['scene_id'], seed=payload['seed'], target_weakness='gap_selection',
                actors=[dict(vehicle_id=a, style='aggressive', mission='pass_first', intensity=.5,
                             trigger='immediate', ppo_control=True, duration_steps=2),
                        dict(vehicle_id=c, style='passive', mission='natural_driving', ppo_control=False),
                        dict(vehicle_id=b, style='conservative', mission='yield', intensity=.7,
                             trigger='ego_entering_merge', ppo_control=True, duration_steps=3, wait_steps=1)])


class InteractionTest(unittest.TestCase):
    def setUp(self):
        self.query = Mock(side_effect=response)
        self.session = Mock()
        self.session.set_background_style.return_value = True
        self.session.background_profile.return_value = dict(tau_s=.95)
        self.session.natural_acceleration.return_value = .4
        self.session.command_background_acceleration.return_value = True
        self.session.background_contact.side_effect = lambda i, f: i == 12
        self.session.controllable_ids.return_value = {8, 12, 23, 30, 31}
        policy = Mock()
        policy.select.return_value = (.5, -.2, 2., math.atanh(.5))
        policy.value.return_value = 7.
        config = InteractionConfig(warmup_steps=0, max_replans=1, replan_interval=6)
        self.control = InteractionController(policy, ScenarioPlanner(request=self.query), config, 3, 42)
        self.info = dict(episode=1, scene_id=401, seed=35, route_case='test', stage='challenge', station_m=0.)
        self.reset()

    def reset(self):
        route = SimpleNamespace(points=[dict(lane_key='in', s=0.), dict(lane_key='out', s=30.)])
        net = SimpleNamespace(successors={'in': {'out'}, 'other': {'out'}})
        self.control.on_scenario_reset(self.info, route, net, .1, 1)

    def step(self, before, after, station=0., terminal=False, truncated=False):
        control = self.control
        control.before_step(before, self.session)
        control.after_transition(after, self.session, terminal, truncated,
                                 'time_limit' if truncated else 'collision' if terminal else 'running',
                                 dict(station=station, min_ttc_s=None))
        return control.row

    def test_switch_after_slot_change_wait_and_timeout(self):
        # Both planned actors drop below nearest K, but remain in controllable range.
        out = frame(1, (23, 30, 31, 12, 8))
        first = self.step(frame(0), out)
        self.assertEqual(self.control.measured, .8)
        self.assertEqual(self.session.set_background_style.call_count, 3)
        self.session.command_background_acceleration.assert_called_once_with(8, .4 + .5 * 1.5 * .5)
        second = self.step(out, frame(2))
        self.assertEqual([first.obs.actor_id, second.obs.actor_id], [8, 8])
        self.assertNotEqual(first.obs.slot, second.obs.slot)
        self.assertEqual(second.obs.context[-3], .5)
        self.assertIsNone(first.bootstrap)
        self.assertEqual(second.bootstrap, 0.)
        self.session.release_background.assert_called_once_with(8)
        waiting = self.step(frame(2), frame(3), station=27.)
        self.assertFalse(waiting.active)
        self.assertFalse(self.control.details['event_active'])
        self.assertEqual(self.control.details['planned_actor'], 12)
        self.assertEqual(self.session.command_background_acceleration.call_count, 2)
        third = self.step(frame(3), frame(4), station=36.)
        self.assertEqual(third.obs.actor_id, 12)
        self.assertEqual(third.obs.context[-3], 0.)
        self.assertNotEqual(third.event_id, first.event_id)
        # The trigger has gone false, but an activated event stays latched.
        fourth = self.step(frame(4), frame(5), truncated=True)
        self.assertEqual(fourth.bootstrap, 7.)
        self.assertEqual(self.control.policy.value.call_args.args[0].actor_id, 12)
        self.session.release_background.assert_called_with(12)
        self.assertEqual(self.query.call_count, 1)
        self.assertEqual(self.control.memory.save()[0]['plans'][0]['active_steps'], 4)
        self.assertEqual(self.control.policy.select.call_count, 4)
        adv = residual_advantages([first, second, waiting, third, fourth], 123., 1., 1.)
        self.assertAlmostEqual(adv[0], first.reward + second.reward - 2., places=5)
        self.assertAlmostEqual(adv[3], third.reward + fourth.reward + 7. - 2., places=5)

    def test_dashboard_times_only_accepted_ticks_and_resets_between_plans(self):
        control = self.control
        self.assertEqual(control.interaction_snapshot()['actors'], [])
        self.step(frame(0), frame(1))
        first = control.interaction_snapshot()
        self.assertEqual(first['actors'][0]['controlled_steps'], 1)
        self.assertEqual(first['actors'][1]['status'], 'natural')
        self.assertEqual(first['actors'][2]['status'], 'queued')
        self.step(frame(1), frame(2))
        self.step(frame(2), frame(3), station=28.)
        previous, _, waiting = control.interaction_snapshot()['actors']
        self.assertEqual(previous['status'], 'finished')
        self.assertEqual(previous['controlled_steps'], 2)
        self.assertEqual(previous['start_s'], 0.)
        self.assertEqual(previous['end_s'], .2)
        self.assertEqual(waiting['status'], 'waiting')
        self.assertEqual(waiting['waited'], 1)
        self.assertEqual(waiting['controlled_steps'], 0)
        self.assertEqual(waiting['trigger'], 'ego_entering_merge')
        self.step(frame(3), frame(4), station=29.)
        current = control.interaction_snapshot()['actors'][2]
        self.assertEqual(current['status'], 'active')
        self.assertAlmostEqual(current['start_s'], .3)
        self.assertEqual(current['controlled_steps'], 1)
        self.assertEqual(first['actors'][0]['controlled_steps'], 1)
        self.step(frame(4), frame(5))
        self.step(frame(5), frame(6))
        self.session.command_background_acceleration.return_value = False
        self.step(frame(6), frame(7))
        rejected = control.interaction_snapshot()
        self.assertEqual(rejected['plan_index'], 2)
        self.assertEqual(rejected['actors'][0]['status'], 'rejected')
        self.assertEqual(rejected['actors'][0]['controlled_steps'], 0)
        self.assertIsNone(rejected['actors'][0]['start_s'])
        self.reset()
        self.assertEqual(control.interaction_snapshot()['actors'], [])

    def test_contact_belongs_to_pre_action_actor_and_terminal_cuts_bootstrap(self):
        for index, expected in [(0, False), (1, True)]:
            self.reset()
            if index:
                self.step(frame(0), frame(1, (12, 23)), station=30.)
                self.assertEqual(self.control.row.bootstrap, 0.)
                self.assertIsNone(self.control.measured)
            row = self.step(frame(index, (12, 23)) if index else frame(0),
                            frame(index + 1, (12, 8), collision=True), terminal=True)
            self.assertEqual(self.control.contact, expected)
            self.assertEqual(row.reward > .5, expected)
            self.assertEqual(row.bootstrap, 0.)
            self.assertEqual(row.obs.actor_id, 12 if expected else 8)
        self.assertTrue(self.control.planner.last_request['input']['context']['recent_outcomes'])

    def test_expired_rejected_absent_and_missing_baseline_do_not_receive_credit(self):
        self.session.command_background_acceleration.return_value = False
        rejected = self.step(frame(0), frame(1))
        self.assertFalse(rejected.active)
        self.assertEqual(rejected.reward, 0.)
        self.assertEqual(rejected.obs.actor_id, 8)
        self.step(frame(1), frame(2))
        self.step(frame(2), frame(3))
        self.assertEqual(self.control.details['skipped_events'], [(2, 'expired')])
        for i in range(3, 6):
            self.step(frame(i), frame(i+1))
        self.assertEqual(self.query.call_count, 1)
        self.session.natural_acceleration.return_value = None
        missing = self.step(frame(6), frame(7, (8, 23)))
        self.assertFalse(missing.active)
        self.assertEqual(self.query.call_count, 2)
        self.assertEqual(self.control.policy.select.call_count, 1)
        self.step(frame(7, (8, 23)), frame(8))
        self.assertEqual(self.control.details['skipped_events'], [(4, 'absent')])
        for i in range(8, 16):
            self.step(frame(i), frame(i + 1))
        self.assertEqual(self.query.call_count, 2)
        self.reset()
        self.step(frame(0, ()), frame(1, ()))
        self.assertEqual(self.query.call_count, 2)

    def test_triggers_clipping_and_reference(self):
        ego, car = frame(0, ax=.4).ego, frame(0).obstacles[0]
        self.assertTrue(triggered('ego_start_acceleration', ego, car, .2, None))
        self.assertFalse(triggered('ego_start_acceleration', ego, car, .3, None))
        self.assertTrue(triggered('close_gap', ego, car, .5, None))
        self.assertTrue(triggered('ego_approaching_merge', ego, car, .5, 25.))
        self.assertFalse(triggered('ego_entering_merge', ego, car, .5, None))
        ego.ax = -.6
        self.assertTrue(triggered('ego_braking', ego, car, .5, None))
        cfg = InteractionConfig(warmup_steps=0, reference_weight=.1)
        self.assertEqual(cfg.command(1.8, 1., 1.), 2.)
        self.assertEqual(cfg.command(-2.8, 1., -1.), -3.)
        self.assertEqual(cfg.command(.2, 0., 1.), .2)
        default = self.step(frame(0), frame(1))
        self.control.reference_policy = Mock(return_value=-.5)
        self.control.cfg = cfg
        self.reset()
        actual = self.step(frame(0), frame(1))
        self.assertAlmostEqual(default.reward - actual.reward, .1 * (self.control.requested + .5)**2)

    def test_exhausted_invalid_plan_can_skip_without_offline_actions_or_per_tick_requests(self):
        def invalid(*args):
            raw = response(*args)
            raw['actors'][0]['duration_steps'] = 25
            return raw

        self.query.side_effect = invalid
        with TemporaryDirectory() as tmp:
            self.control.output = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'duration_steps'):
                self.step(frame(0), frame(1))
            self.assertEqual(self.query.call_count, 3)
            self.session.command_background_acceleration.assert_not_called()
            self.reset()
            self.control.cfg = InteractionConfig(warmup_steps=0, replan_interval=6, skip_invalid_plans=True)
            for t in range(6):
                row = self.step(frame(t), frame(t + 1))
                self.assertFalse(row.active)
                self.assertEqual(row.reward, 0.)
            self.assertEqual(self.query.call_count, 6)
            self.session.set_background_style.assert_not_called()
            self.session.command_background_acceleration.assert_not_called()
            self.query.side_effect = response
            self.assertTrue(self.step(frame(6), frame(7)).active)
            logs = [json.loads(s) for s in (Path(tmp) / 'plans.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual(logs[1]['source'], 'skipped')
            self.assertEqual(len(logs[1]['request']['rejected']), 3)
            self.assertEqual(logs[2]['source'], 'ollama')
            self.assertEqual(logs[2]['frame'], 6)
            self.reset()
            self.query.side_effect = ConnectionRefusedError('Ollama down')
            with self.assertRaises(ConnectionRefusedError):
                self.step(frame(0), frame(1))

    def test_skip_option_is_explicit_and_keeps_ollama(self):
        args = ['--config', str(BASE / 'examples/qwen_residual.json')]
        self.assertFalse(parse(args)[1]['interaction'].get('skip_invalid_plans', False))
        cfg = parse(args + ['--skip-invalid-plans'])[1]
        self.assertTrue(cfg['interaction']['skip_invalid_plans'])
        self.assertEqual(cfg['planner']['mode'], 'ollama')
        self.assertFalse(cfg['planner']['fallback'])

    def test_semantic_credit_keeps_target_identity_and_rejects_contact_and_idle_bonus(self):
        from traffic_ppo.residual import SEMANTIC_FEATURES
        policy = self.control.policy
        cfg = InteractionConfig(warmup_steps=0, reward_mode='semantic', contact_bonus=0.,
                                mission_weight=.45, style_weight=.1, realism_weight=.3, weakness_weight=.2)
        self.control = InteractionController(policy, ScenarioPlanner(request=self.query), cfg, 3, 42)
        self.reset()
        first = self.step(frame(0), frame(1))
        self.assertEqual(first.obs.context[SEMANTIC_FEATURES.index('target_gap_selection')], 1.)
        self.assertEqual(first.obs.context[SEMANTIC_FEATURES.index('target_yield_decision')], 0.)
        self.assertIn('interaction_evidence', self.control.planner.last_request['input']['context'])
        self.assertGreater(self.control.details['reward_terms']['style'], 0.)
        self.step(frame(1), frame(2))
        waiting = self.step(frame(2), frame(3), station=29.)
        self.assertFalse(waiting.active)
        self.assertFalse(any(self.control.details['reward_terms'].values()))
        self.assertNotIn('reward_terms', self.control.interaction_snapshot())
        hit = self.step(frame(3), frame(4, collision=True), terminal=True)
        self.assertTrue(self.control.contact)
        self.assertLess(hit.reward, 0.)
        self.assertEqual(hit.obs.actor_id, 12)
        self.assertEqual(hit.obs.context[-3], 0.)
        for name in ('mission', 'style', 'risk', 'weakness'):
            self.assertEqual(self.control.details['reward_terms'][name], 0.)
        self.reset()
        self.session.command_background_acceleration.return_value = False
        rejected = self.step(frame(0), frame(1))
        self.assertFalse(rejected.active)
        self.assertEqual(rejected.reward, 0.)
        self.assertFalse(any(self.control.details['reward_terms'].values()))


@unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
class InteractionTrainingTest(unittest.TestCase):
    def test_dashboard_replay_includes_same_map_plan_and_controlled_actor(self):
        from watch_qwen import Timeline
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'run'
            args = ['--config', str(BASE / 'examples/qwen_residual.json'), '--output', str(target),
                    '--offline-planner', '--steps', '14', '--max-episode-steps', '7',
                    '--dashboard', '--dashboard-port', '0']
            self.assertFalse(parse(args[:4])[2].dashboard)
            self.assertFalse(parse(args)[2].realtime)
            self.assertTrue(parse(args + ['--realtime'])[2].realtime)
            main(args)
            timeline = Timeline(target / 'plans.jsonl')
            self.assertTrue(json.loads((target / 'dashboard_map.json').read_text())['lanes'])
            state = timeline.replay(5)
            self.assertEqual(state['metadata']['scene_id'], 401)
            self.assertEqual(state['planning_frame'], 4)
            self.assertEqual(len(state['trail']), 5)
            self.assertTrue(state['planned'])
            self.assertTrue(state['tracking'])
            self.assertTrue(state['obstacles'])
            self.assertTrue(state['obstacle_predictions'])
            self.assertEqual(state['interaction']['actors'][0]['vehicle_id'], state['ppo_controlled_actor_id'])
            self.assertEqual(state['interaction']['actors'][0]['controlled_steps'], 1)
            self.assertEqual(timeline.replay(7)['interaction']['actors'][0]['controlled_steps'], 3)
            reset = timeline.replay(8)
            self.assertNotEqual(state['route_id'], reset['route_id'])
            self.assertEqual(reset['interaction']['actors'], [])
            self.assertEqual(len(reset['trail']), 1)
            self.assertTrue(timeline.route(state['route_id'])['points'])
            self.assertEqual(timeline.replay(5), state)

    def test_ctrl_c_keeps_last_complete_checkpoint_and_logs_finished_ticks(self):
        def stop_after_eight(obs, info):
            if info['step'] == 8:
                raise KeyboardInterrupt
            return [.5]

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'run'
            args = ['--config', str(BASE / 'examples/qwen_residual.json'), '--output', str(target),
                    '--offline-planner', '--steps', '40', '--rollout-steps', '6']
            try:
                main(args, ego_reference=stop_after_eight)
            except KeyboardInterrupt:
                self.fail('Manual interruption left the run without a summary')
            summary = json.loads((target / 'summary.json').read_text())
            self.assertTrue(summary['interrupted'])
            self.assertEqual(summary['steps'], 8)
            self.assertEqual(summary['checkpoint_steps'], 6)
            self.assertEqual(len((target / 'steps.jsonl').read_text().splitlines()), 8)
            self.assertTrue((target / 'last.pt').is_file())

    def test_ollama_correction_and_skip_preserve_physics_clock(self):
        frames = []

        class Service(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                prompt = body['messages'][0]['content']
                data = json.loads(prompt.splitlines()[-1])
                frames.append(data['context']['frame'])
                plan = response(prompt, body['format'])
                if len(frames) == 1:
                    plan['actors'][0]['duration_steps'] = 25
                elif len(frames) == 2:
                    for car in plan['actors']:
                        car.pop('duration_steps', None)
                        car.pop('wait_steps', None)
                    plan['actors'][2]['trigger'] = 'immediate'
                else:
                    plan['actors'][0]['ppo_control'] = False
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(message=dict(content=json.dumps(plan)))).encode())

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), Service) as server:
            root = Path(tmp)
            cfg = json.loads((BASE / 'examples/qwen_residual.json').read_text(encoding='utf8'))
            cfg['planner'].update(port=server.server_port, duration_steps=2, timeout=3.)
            cfg['interaction']['replan_interval'] = 6
            cfg['ppo']['epochs'] = 1
            path = root / 'config.json'
            path.write_text(json.dumps(cfg), encoding='utf8')
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                main(['--config', str(path), '--steps', '14', '--skip-invalid-plans',
                      '--output', str(root / 'run')])
            finally:
                server.shutdown()
                thread.join(3.)
            self.assertEqual(frames, [4, 4, 10, 10, 10])
            logs = [json.loads(s) for s in (root / 'run/plans.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual([p['source'] for p in logs], ['ollama', 'skipped'])
            self.assertEqual([len(p['request']['rejected']) for p in logs], [1, 3])
            steps = [json.loads(s) for s in (root / 'run/steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['source_frame'] for r in steps], list(range(14)))
            self.assertEqual([r['source_frame'] for r in steps if r['active']], [4, 5, 6, 7])
            stats = json.loads((root / 'run/summary.json').read_text())
            self.assertEqual(stats.get('planning'), dict(ollama=1, offline=0, fallback=0, skipped=1,
                                                          corrected=1, rejected_replies=4))
            self.assertEqual(stats['optimizer_steps'], 1)

    def test_ollama_protocol_to_sumo_and_checkpoint(self):
        calls = []

        class Ollama(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, data))
                plan = response(data['messages'][0]['content'], data['format'])
                plan['actors'][-1]['trigger'] = 'immediate'
                plan['primary_actor'] = plan['actors'].pop(0)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(message=dict(content=json.dumps(plan)))).encode())

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), Ollama) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            root = Path(tmp)
            cfg = json.loads((BASE / 'examples/qwen_residual.json').read_text(encoding='utf8'))
            cfg['planner'].update(port=server.server_port, timeout=3.)
            cfg['ppo']['epochs'] = 1
            path = root / 'config.json'
            path.write_text(json.dumps(cfg), encoding='utf8')
            args = ['--config', str(path), '--steps', '10', '--rollout-steps', '6']
            try:
                main(args + ['--output', str(root / 'train')])
            finally:
                server.shutdown()
                thread.join(3.)
            self.assertEqual([call[0] for call in calls], ['/api/chat'])
            plan = json.loads((root / 'train/plans.jsonl').read_text(encoding='utf8'))
            self.assertEqual(plan['source'], 'ollama')
            self.assertTrue(plan['request']['input']['context']['sumo_profiles'])
            self.assertTrue(plan['request']['input']['ego']['history'])
            a, passive, b = [actor['vehicle_id'] for actor in plan['plan']['actors']]
            rows = [json.loads(line) for line in (root / 'train/steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['actor_id'] for r in rows], [None]*4 + [a]*2 + [b]*3 + [None])
            self.assertEqual(rows[4]['vehicles'], [
                {k: v[k] for k in ('vehicle_id', 'x', 'y', 'sin_yaw', 'cos_yaw')}
                for v in sorted(plan['request']['input']['vehicles'],
                                key=lambda car: rows[4]['actor_ids'].index(car['vehicle_id']))])
            self.assertNotEqual(rows[4]['vehicles'], rows[5]['vehicles'])
            for row in rows[4:9]:
                self.assertNotEqual(row['actor_id'], passive)
                self.assertEqual(row['actor_ids'][row['slot']], row['actor_id'])
                self.assertAlmostEqual(row['requested_acceleration'], InteractionConfig().command(
                    row['baseline'], row['intensity'], row['action']))
            self.assertEqual([rows[i]['bootstrap'] for i in (5, 8)], [0., 0.])
            self.assertEqual(rows[6]['previous_action'], 0.)
            checkpoint = ['--checkpoint', str(root / 'train/last.pt')]
            with self.assertRaisesRegex(ValueError, 'specification differs'):
                main(['--config', str(BASE / 'examples/traffic_ppo.json')] + checkpoint)
            ego = Mock(return_value=[.5])
            main(args + checkpoint + ['--offline-planner', '--eval', '--output', str(root / 'eval')],
                 ego_reference=ego)
            self.assertEqual(ego.call_count, 10)
            self.assertEqual(ego.call_args_list[0].args[1]['reason'], 'reset')
            summary = json.loads((root / 'eval/summary.json').read_text())
            self.assertEqual(summary['optimizer_steps'], 0)
            self.assertGreater(summary['active'], 0)
