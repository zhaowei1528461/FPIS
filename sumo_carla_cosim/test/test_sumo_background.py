"""Run the real Nanhu curriculum / TraCI boundary if SUMO is installed."""
import os
from pathlib import Path
import shutil
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from python_onsite.rl_env import NanhuCosimEnv
from python_onsite.rl_config import load_config
from python_onsite.curriculum_runtime import load_curriculum


class CourseMapTests(unittest.TestCase):
    def test_packaged_curricula_use_registered_map_and_keep_explicit_overrides(self):
        for name in (None, 'examples/nanhu_rl_env.json', 'examples/nanhu_roundabout_eval5.json'):
            settings = load_config(name)
            course = load_curriculum(settings.path(settings.curriculum), settings.path(settings.map_dir))
            self.assertGreater(len(course['scenes']), 0)
        self.assertEqual(load_config({'request': 'custom.json'}).map_dir, '../nanhu_map')
        self.assertEqual(load_config({'map_dir': 'custom_map'}).map_dir, 'custom_map')


@unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
class SumoTrafficTest(unittest.TestCase):
    def test_empty_evaluation_scene_needs_no_sumo_route_for_the_ego(self):
        with NanhuCosimEnv(dict(backend='sumo',
                                curriculum='scenarios/nanhu_roundabout_eval5/manifest.json')) as env:
            env.reset()
            _, _, _, _, info = env.step([0.])
            self.assertEqual(info['trajectory_risk']['npc_count'], 0)
            self.assertGreater(env._frame.ego.vx, 0.)

    def test_acceleration_changes_next_frame_for_same_seed(self):
        def drive(accel):
            with NanhuCosimEnv(dict(backend='sumo', map_dir='scenarios/nanhu_course_map',
                                    start_scene=241, max_steps=2)) as env:
                obs, initial = env.reset(seed=282)
                self.assertEqual((len(obs['state']), len(obs['route'])), (31, 32))
                actor = min(env._frame.obstacles, key=lambda o: o.id)
                self.assertFalse(env._session.command_background_acceleration(-1, accel))
                self.assertTrue(env._session.command_background_acceleration(actor.id, accel))
                _, _, terminated, truncated, info = env.step([.5])
                self.assertFalse(terminated or truncated)
                self.assertEqual(info['frame'], initial['frame'] + 1)
                self.assertEqual(info['trajectory_risk']['source_frame'], initial['frame'])
                self.assertGreater(env._frame.ego.vx, 0.)
                after = next(o for o in env._frame.obstacles if o.id == actor.id)
                self.assertNotEqual((after.x, after.y), (actor.x, actor.y))
                self.assertAlmostEqual((after.speed - actor.speed) / .1, after.acceleration, places=4)
                return actor, after.speed

        start, faster = drive(1.)
        same, slower = drive(-1.5)
        self.assertEqual(start, same)
        self.assertGreater(faster, start.speed)
        self.assertLess(slower, start.speed)
