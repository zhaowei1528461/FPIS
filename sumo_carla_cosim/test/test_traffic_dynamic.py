from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'test'))
from traffic_ppo.events import EventQueue
from traffic_ppo.scenario import Actor, Plan, ScenarioPlanner
from traffic_ppo.interaction import InteractionConfig, InteractionController
from test_traffic_scenario import observation
from test_traffic_interaction import frame
from train_traffic_ppo import main, parse


def car(vid, mission='slow_follow', trigger='immediate', **overrides):
    result = dict(vehicle_id=vid, mission=mission, style='normal', trigger=trigger,
                  intensity=.6, ppo_control=True)
    result.update(overrides)
    return result


def reply(*actors):
    return dict(scene_id=401, seed=35, target_weakness='gap_selection', actors=list(actors))


class DynamicTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(scene_id=401, seed=35, context=dict(
            event_missions={8: ['slow_follow'], 12: ['yield'], 23: ['slow_follow']},
            merge_distance_m=None))

    def test_prompt_schema_validation_retries_and_sft(self):
        first = car(8)
        second = car(12, 'yield', after_vehicle_id=8)
        valid = reply(car(23))
        valid.update(primary_actor=first, secondary_actor=second)
        query = Mock(side_effect=[reply(car(8,trigger='close_gap'), second),
                                  reply(first, car(12,'natural_driving',ppo_control=False,intensity=0.)),
                                  valid])
        planner = ScenarioPlanner(request=query)
        plan = planner.plan(observation(), **self.options)
        schema = query.call_args_list[0].args[1]
        self.assertIn('secondary_actor', schema['required'])
        self.assertNotIn('close_gap', json.dumps(schema['properties']['primary_actor']))
        self.assertNotIn('ego_entering_merge', json.dumps(schema['properties']['secondary_actor']))
        self.assertEqual(query.call_count, 3)
        self.assertEqual([a.vehicle_id for a in plan.actors], [8,12,23])
        self.assertEqual(plan.actors[1].after_vehicle_id, 8)
        label = json.loads(planner.sft_example(plan)['messages'][-1]['content'])
        self.assertEqual(label['secondary_actor']['vehicle_id'], 12)
        self.assertEqual(planner._validate(label, planner.last_request['input']), plan)
        for bad in [reply(car(8,'pass_first'),second), reply(first,car(12,'yield','ego_entering_merge')),
                    reply(first,car(12,'yield',after_vehicle_id=23)), reply(first,car(19))]:
            with self.assertRaises(ValueError):
                planner._validate(bad,planner.last_request['input'])

    def test_one_supported_vehicle_does_not_force_second_event(self):
        self.options['context']['event_missions'] = {8:['slow_follow']}
        planner = ScenarioPlanner(request=lambda *args:reply(car(8)), validation_retries=0)
        self.assertEqual(len(planner.plan(observation(), **self.options).actors),1)
        self.assertNotIn('secondary_actor', planner.last_request['schema']['properties'])

    def test_duplicate_feedback_excludes_first_id_and_honors_duration_limit(self):
        repeated = dict(reply(),primary_actor=car(8),secondary_actor=car(8))
        corrected = dict(reply(),primary_actor=car(8),secondary_actor=car(12,'yield'))
        query = Mock(side_effect=[repeated,corrected])
        planner = ScenarioPlanner(request=query, duration_steps=30, default_duration_steps=20)
        plan = planner.plan(observation(), **self.options)
        schema = query.call_args.args[1]['properties']
        self.assertEqual(schema['primary_actor']['properties']['vehicle_id']['enum'], [8])
        for branch in schema['secondary_actor']['anyOf']:
            self.assertNotIn(8, branch['properties']['vehicle_id']['enum'])
        self.assertEqual(plan.actors[0].duration_steps,20)
        corrected['primary_actor']['duration_steps']=30
        self.assertEqual(planner._validate(corrected,planner.last_request['input']).actors[0].duration_steps,30)
        with self.assertRaises(ValueError):
            ScenarioPlanner(duration_steps=30,default_duration_steps=31)

    def test_ready_can_pass_waiting_without_interrupting_or_losing_priority(self):
        queue = EventQueue(dynamic=True)
        items = [Actor(**car(8, trigger='ego_braking',wait_steps=2)),Actor(**car(12))]
        queue.install(Plan(401,35,'gap_selection',tuple(items)), Mock(), {})
        event, _ = queue.select(frame(0),[8,12],None,None)
        self.assertEqual(event.number,2)
        event.elapsed += 1
        self.assertEqual(queue.select(frame(1,ax=-1.),[8,12],0.,None)[0].number,2)
        queue.finish(True)
        self.assertEqual(queue.select(frame(2,ax=-1.),[8,12],0.,None)[0].number,1)

    def test_dependency_is_enforced_even_after_expiry(self):
        data=reply(car(23,after_vehicle_id=12))
        data.update(primary_actor=car(8),secondary_actor=car(12,'yield','ego_braking',wait_steps=1))
        plan=ScenarioPlanner(request=lambda *args:data).plan(observation(),**self.options)
        queue=EventQueue(dynamic=True)
        queue.install(plan,Mock(),{})
        queue.finish(True)
        self.assertEqual(queue.select(frame(1),[8,12,23],None,None),(None,[]))
        self.assertEqual(queue.select(frame(2),[8,12,23],None,None),
                         (None,[(2,'expired'),(3,'dependency_failed')]))

    def test_no_observable_mission_spends_no_plan_budget(self):
        from types import SimpleNamespace
        session = Mock()
        session.controllable_ids.return_value={8}
        cfg = InteractionConfig(dynamic_events=True, warmup_steps=0)
        planner = Mock()
        controller = InteractionController(Mock(),planner,cfg,3,42)
        controller.on_scenario_reset(dict(episode=1,scene_id=401,seed=442,stage='challenge',
                    route_case='test',station_m=0.),SimpleNamespace(points=[]),
                    SimpleNamespace(successors={}),.1,1)
        for i in range(5):
            controller.before_step(frame(i, ids=(8,)), session)
            controller.after_transition(frame(i+1, ids=(8,)),session,False,False,'running',
                                        dict(station=0.,min_ttc_s=None))
        planner.plan.assert_not_called()
        report = controller.episode_summary('running')
        self.assertEqual(report['idle_steps'], {'no_candidate':5})
        self.assertIsNone(report['mission_coverage'])
        self.assertEqual(controller.interaction_snapshot()['interventions'], 0)

    def test_failed_commands_replan_with_cooldown_and_budget(self):
        from types import SimpleNamespace
        cfg = InteractionConfig(dynamic_events=True, warmup_steps=0, max_replans=2,
                                replan_interval=50, failure_replan_steps=4, reward_mode='semantic')
        session = Mock()
        session.controllable_ids.return_value={8,12,23}
        session.background_profile.return_value={}
        session.set_background_style.return_value=False
        controller=InteractionController(Mock(),ScenarioPlanner(mode='offline'),cfg,3,42)
        controller.on_scenario_reset(dict(episode=1,scene_id=401,seed=442,stage='challenge',
                    route_case='test',station_m=0.),SimpleNamespace(points=[]),
                    SimpleNamespace(successors={}),.1,1)
        plans=[]
        for i in range(15):
            count=controller.plan_count
            controller.before_step(frame(i),session)
            controller.after_transition(frame(i+1),session,False,False,'running',dict(station=0.,min_ttc_s=None))
            if controller.plan_count!=count:
                plans.append(i)
        self.assertEqual(plans,[0,4,8])
        self.assertEqual(controller.active_steps,0)
        self.assertEqual(controller.episode_summary('running')['unavailable'],6)

    @unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
    def test_ollama_duplicate_retry_then_two_distinct_events(self):
        calls = []

        class LocalReply(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                data = json.loads(body['messages'][0]['content'].splitlines()[-1])
                context = data['context']
                calls.append((self.path, body['model'], context['frame'], data['seed']))
                tasks = context['event_missions']
                first, second = list(tasks)[:2]
                primary = car(int(first), tasks[first][0])
                secondary = car(int(second), tasks[second][0], after_vehicle_id=int(first))
                plan = dict(scene_id=data['scene_id'], seed=data['seed'], target_weakness='gap_selection',
                            primary_actor=primary, secondary_actor=primary if len(calls)==1 else secondary)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(message=dict(content=json.dumps(plan)))).encode())

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), LocalReply) as server:
            run = Path(tmp)/'train'
            config = Path(tmp)/'probe.json'
            cfg = json.loads((BASE/'examples/qwen_dynamic.json').read_text(encoding='utf8'))
            cfg['planner'].update(port=server.server_port, timeout=3.)
            config.write_text(json.dumps(cfg), encoding='utf8')
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                main(['--config',str(config),'--steps','48','--rollout-steps','16',
                      '--qwen-model','test-model','--skip-invalid-plans','--output',str(run)])
            finally:
                server.shutdown()
                worker.join(3.)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[0],calls[1])
            self.assertEqual(calls[0][:3],('/api/chat','test-model',4))
            summary = json.loads((run/'summary.json').read_text())
            self.assertEqual(summary['planning']['corrected'],1)
            rows = [json.loads(s) for s in (run/'steps.jsonl').read_text(encoding='utf8').splitlines()]
            a, b = rows[4]['actor_id'], rows[24]['actor_id']
            self.assertNotEqual(a,b)
            self.assertEqual([r['actor_id'] for r in rows], [None]*4+[a]*20+[b]*20+[None]*4)
            self.assertEqual(rows[23]['bootstrap'],0.)
            self.assertEqual(rows[24]['previous_action'],0.)
            self.assertEqual(rows[24]['display']['interaction']['interventions'],2)
            self.assertEqual(rows[24]['display']['interaction']['coverage'],21/25)
            self.assertEqual(rows[24]['display']['interaction']['actors'][1]['after_vehicle_id'],a)
            self.assertEqual([r['reward'] for r in rows if not r['active']], [0.]*8)

    @unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
    def test_episode_accounting_independent_of_rollout(self):
        with TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            opts=['--config',str(BASE/'examples/qwen_dynamic.json'),'--output',str(run),
                  '--steps','47','--max-episode-steps','35','--rollout-steps','20']
            self.assertEqual(parse(opts+['--qwen-model','local-large'])[1]['planner']['model'],'local-large')
            main(opts+['--offline-planner'])
            reports=[json.loads(s) for s in (run/'episodes.jsonl').read_text().splitlines()]
            rows=[json.loads(s) for s in (run/'steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['steps'] for r in reports],[35,12])
            self.assertEqual(reports[-1]['reason'],'step_limit')
            for report in reports:
                active=[r for r in rows if r['active'] and r['episode']==report['episode']]
                self.assertEqual(report['active'],len(active))
                for metric in ('mission','weakness'):
                    self.assertEqual(report[metric+'_coverage'],report[metric+'_steps']/len(active))
                self.assertEqual(report['interventions'],len(set(r['event_id'] for r in active)))
                self.assertEqual(report['active']+sum(report['idle_steps'].values()),report['steps'])
                self.assertGreaterEqual(report['planned_events'],2)
                self.assertEqual(active[0]['source_frame'],4)
