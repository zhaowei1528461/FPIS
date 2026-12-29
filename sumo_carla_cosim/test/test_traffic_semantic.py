"""Semantic PPO objective, measured in the right-handed simulator frame."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from python_onsite.models import EgoState, Obstacle
from python_onsite.reference import ReferencePath
from python_onsite.simulation_session import SimulationFrame
from traffic_ppo.interaction import build_interaction
from traffic_ppo.scenario import Actor
from traffic_ppo.semantic import EventObjective
from train_traffic_ppo import main


def scene(x, y, speed=4., ego_speed=4., ax=0., acceleration=0., yaw=math.pi/2):
    return SimulationFrame(EgoState(x, 0., 0., ego_speed, ax=ax),
                           [Obstacle(8, 10., y, yaw, speed, 4., 1.8, acceleration=acceleration)],
                           0, 0., False)


class SemanticTest(unittest.TestCase):
    def setUp(self):
        self.route = ReferencePath(dict(coordinate_frame=dict(name='map'), points=[
            dict(x=float(i), y=0., s=float(i), yaw=0., kappa=0., lane_width=3.5)
            for i in range(41)]))

    def evaluate(self, mission, before, after, target='gap_selection', style='normal', event=None):
        actor = Actor(8, style, mission, intensity=.8, ppo_control=True)
        return (event or EventObjective()).observe(
            actor, target, before, after, self.route, before.ego.x, after.ego.x, .1, 0.)

    def test_measured_crossing_and_yield_are_opposite_and_credited_once(self):
        a, b = scene(2., -.2), scene(2.4, .2)
        event = EventObjective()
        result = self.evaluate('pass_first', a, b, event=event)
        self.assertEqual(result['order'], 'background_first')
        self.assertEqual(result['mission'], 1.)
        self.assertLess(self.evaluate('yield', a, b)['mission'], 0.)
        self.assertIsNone(self.evaluate('pass_first', b, scene(2.8, .6), event=event)['order'])
        c, d = scene(9.8, -8.), scene(10.2, -7.6)
        self.assertEqual(self.evaluate('yield', c, d)['mission'], 1.)
        self.assertLess(self.evaluate('pass_first', c, d)['mission'], 0.)
        self.assertLess(self.evaluate('yield', scene(9.8,-1.), scene(10.2,-.6))['mission'], 1.)

    def test_competing_gap_and_target_specific_response(self):
        a = scene(2., -8.)
        b = scene(2.4, -7.6)
        contest = self.evaluate('compete_for_gap', a, b)
        self.assertGreater(contest['mission'], self.evaluate('pass_first', a, b)['mission'])
        self.assertGreater(contest['weakness'], self.evaluate('compete_for_gap', a, b, 'yield_decision')['weakness'])
        self.assertGreater(self.evaluate('yield', a, scene(2.4, -7.6, ax=-1.), 'yield_decision')['weakness'], 0.)
        self.assertGreater(self.evaluate('yield', a, scene(2.4, -7.6, ax=-2.), 'braking_response')['weakness'], 0.)
        self.assertGreater(self.evaluate('yield', a, scene(2.4, -7.6, ego_speed=3.6), 'yield_decision')['weakness'], 0.)
        stopped = self.evaluate('compete_for_gap', scene(2.,-8.,0.,0.), scene(2.,-8.,0.,0.))
        self.assertEqual(stopped['mission'], 0.)

    def test_headway_style_jerk_and_no_spurious_parallel_crossing(self):
        a = scene(21., 0., yaw=0.)
        b = scene(21.4, 0., yaw=0.)
        good = self.evaluate('slow_follow', a, b, style='conservative')
        self.assertGreater(good['mission'], self.evaluate('slow_follow', a, scene(21.4,0.,speed=7.,yaw=0.), style='conservative')['mission'])
        self.assertGreater(good['style'], self.evaluate('slow_follow', a, b, style='aggressive')['style'])
        self.assertGreater(self.evaluate('slow_follow', a, scene(21.4,0.,acceleration=4.,yaw=0.))['unrealistic'], 0.)
        for mission in ('pass_first', 'yield', 'compete_for_gap', 'slow_follow'):
            parallel = self.evaluate(mission, scene(2., 4., yaw=0.), scene(2.4, 4., yaw=0.))
            self.assertFalse(parallel['mission_available'])
            self.assertEqual(parallel['mission'], 0.)
            self.assertEqual(parallel['weakness'], 0.)
        b.obstacles.clear()
        lost = self.evaluate('slow_follow', a, b)
        self.assertFalse(lost['mission_available'])
        self.assertEqual(lost['style'], 0.)

    def test_opt_in_model_spec_and_config_validation(self):
        cfg = json.loads((BASE/'examples/qwen_semantic.json').read_text())
        old = json.loads((BASE/'examples/qwen_residual.json').read_text())
        spec, ppo, _ = build_interaction(cfg)
        legacy, base, _ = build_interaction(old)
        self.assertEqual((len(spec['conditions']), len(legacy['conditions'])), (19, 16))
        self.assertEqual((ppo.model.actor[0].in_features, base.model.actor[0].in_features), (147,144))
        self.assertEqual(ppo.model.critic[0].in_features, 147)
        self.assertNotEqual(spec['policy'], legacy['policy'])
        cfg['planner']['weaknesses'] = ['unknown']
        with self.assertRaises(ValueError):
            build_interaction(cfg)

    @unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
    def test_real_sumo_training_logs_credit_and_checkpoint_compatibility(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)/'semantic'
            args = ['--config', str(BASE/'examples/qwen_semantic.json'), '--offline-planner',
                    '--steps', '34', '--rollout-steps', '16']
            main(args + ['--output', str(run)])
            rows = [json.loads(l) for l in (run/'steps.jsonl').read_text().splitlines()]
            for row in rows:
                self.assertAlmostEqual(row['reward'], sum(row['reward_terms'].values()))
                if not row['active']:
                    self.assertFalse(any(row['reward_terms'].values()))
                else:
                    self.assertIn(row['target_weakness'], ('gap_selection','yield_decision','braking_response'))
                    self.assertIn('mission_available', row['semantic'])
            self.assertTrue(rows[4]['active'])
            self.assertEqual(rows[28]['previous_action'], 0.)
            stats = json.loads((run/'summary.json').read_text())
            self.assertAlmostEqual(sum(stats['reward_totals'].values()), sum(r['reward'] for r in rows))
            self.assertGreater(stats['optimizer_steps'], 0)
            self.assertGreater(stats['semantic_coverage']['mission_steps'], 0)
            self.assertGreater(stats['reward_totals']['mission'], 0.)
            checkpoint = ['--checkpoint', str(run/'last.pt')]
            with self.assertRaisesRegex(ValueError, 'specification differs'):
                main(['--config', str(BASE/'examples/qwen_residual.json')] + checkpoint)
            main(args + checkpoint + ['--eval', '--output', str(Path(tmp)/'eval')])
