import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec('gymnasium'), 'Gymnasium is required')
class NanhuGymTests(unittest.TestCase):
    def test_native_environment_keeps_scene_seed_and_action_mapping(self):
        from python_onsite.nanhu_gym import NanhuGymEnv
        from python_onsite.rl_env import NanhuCosimEnv

        core = NanhuCosimEnv(dict(backend='bicycle', dashboard=False, log_dir=None, max_steps=2))
        env = NanhuGymEnv(core)
        try:
            obs, first = env.reset(seed=200)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(first['scene_id'], 1)
            self.assertNotEqual(first['seed'], 200)
            self.assertNotIn('episode', first)
            self.assertEqual(first['nanhu_episode_id'], 1)
            _, _, terminal, truncated, active = env.step([1.])
            self.assertEqual((terminal, truncated), (False, False))
            self.assertNotIn('episode', active)
            self.assertEqual(active['nanhu_episode_id'], 1)
            _, _, terminal, truncated, info = env.step([1.])
            self.assertEqual((terminal, truncated), (False, True))
            self.assertNotIn('episode', info)
            self.assertEqual(info['nanhu_episode_id'], 1)
            self.assertEqual(info['requested_speed_mps'], core.config.max_target_speed)
            self.assertEqual(info['frame'] - first['frame'], 2)
        finally:
            env.close()

    def test_spaces_and_transition_match_the_ego_environment(self):
        from python_onsite.nanhu_gym import NanhuGymEnv

        class Core:
            observation = {'state': list(range(31)), 'route': list(range(31, 63))}

            def reset(self, seed=None, options=None):
                self.reset_args = seed, options
                return self.observation, {'scene_id': 7}

            def step(self, action):
                self.action = action
                return self.observation, 1.5, False, True, {'cost': .25, 'reason': 'time_limit'}

            def close(self):
                self.closed = True

        core = Core()
        env = NanhuGymEnv(core)
        obs, _ = env.reset(seed=100)
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs, np.arange(63, dtype=np.float32))
        self.assertEqual(core.reset_args, (None, None))
        env.reset(options={'scene_id': 7, 'scene_seed': 48})
        self.assertEqual(core.reset_args, (48, {'scene_id': 7}))
        self.assertEqual(env.action_space.shape, (1,))
        self.assertTrue(env.action_space.contains(np.array([-1.], np.float32)))
        obs, reward, terminated, truncated, info = env.step([.5])
        np.testing.assert_array_equal(core.action, np.array([.5], np.float32))
        self.assertEqual((reward, terminated, truncated, info['cost']), (1.5, False, True, .25))
        env.close()
        self.assertTrue(core.closed)
