from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_ppo.history import FEATURES, HISTORY, Observation
from traffic_ppo.residual import (CONDITION_FEATURES, ResidualPPO, ResidualTransition,
                                  SquashedNormal, condition, residual_advantages)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(55)
        tracks = np.random.default_rng(5).normal(size=(4, HISTORY, len(FEATURES))).astype('float32')
        valid = np.ones(tracks.shape[:2], bool)
        valid[3] = False
        self.traffic = Observation(tracks, valid, np.array([8, 12, -1]))
        self.ppo = ResidualPPO(width=32, heads=4, layers=1, epochs=2, batch_size=4)

    def obs(self, actor=8, traffic=None, style='aggressive', mission='pass_first', baseline=1.5):
        return condition(traffic or self.traffic, actor, style, mission, .7, True, -.5, baseline)

    def test_condition_validates_current_id_and_marks_missing_baseline(self):
        obs = self.obs()
        self.assertEqual(obs.slot, 0)
        self.assertEqual(obs.context.shape, (len(CONDITION_FEATURES),))
        features = dict(zip(CONDITION_FEATURES, obs.context))
        self.assertEqual(features['style_aggressive'], 1.)
        self.assertEqual(features['mission_pass_first'], 1.)
        np.testing.assert_allclose(obs.context[-5:], [.7, 1., -.5, .3, 1.])
        np.testing.assert_allclose(self.obs(baseline=None).context[-2:], [0., 0.])
        np.testing.assert_allclose(self.obs(baseline=0.).context[-2:], [0., 1.])
        for actor in (-1, 9):
            with self.assertRaises(ValueError):
                self.obs(actor)
        with self.assertRaises(ValueError):
            self.obs(baseline=math.nan)
        with self.assertRaises(ValueError):
            self.obs(traffic=replace(self.traffic, actor_ids=np.array([8, 8, -1])))
        self.traffic.valid[1, -1] = False
        with self.assertRaises(ValueError):
            self.obs()

    def test_one_shared_policy_gathers_by_vehicle_id_after_slot_changes(self):
        t = self.traffic
        swapped = Observation(t.tracks[[0, 2, 1, 3]], t.valid[[0, 2, 1, 3]], np.array([12, 8, -1]))
        obs = [self.obs(), self.obs(8, swapped), self.obs(12),
               self.obs(style='conservative', mission='yield')]
        result = self.ppo.select_many(obs, True)
        self.assertEqual(self.ppo.select_many([]), [])
        np.testing.assert_allclose(result[0], result[1], atol=1e-6)
        np.testing.assert_allclose(result[0], self.ppo.select(obs[0], True), atol=1e-6)
        for other in result[2:]:
            self.assertNotAlmostEqual(result[0][0], other[0])
            self.assertNotAlmostEqual(result[0][2], other[2])

    def test_squashed_density_and_saturated_samples(self):
        dist = SquashedNormal(torch.tensor(0.), torch.tensor(1.))
        z = torch.tensor([-.75, 0., 2.])
        expected = dist.base.log_prob(z) - torch.log1p(-z.tanh().square())
        torch.testing.assert_close(dist.log_prob(z), expected)
        self.assertTrue(torch.isfinite(dist.log_prob(torch.tensor([-40., 40.]))).all())
        with torch.no_grad():
            self.ppo.model.actor[-1].bias.fill_(40.)
        sample = self.ppo.select(self.obs())
        self.assertEqual(sample[0], 1.)
        stats = self.ppo.update([ResidualTransition(self.obs(), *sample, 1., True, 0., 0, 0)], 0.)
        self.assertTrue(all(math.isfinite(x) for x in stats.values()))
        self.assertLess(stats['initial_ratio_error'], 1e-5)

    def test_gae_cuts_actor_event_idle_and_frame_gaps_and_respects_timeouts(self):
        def row(frame, actor, event, reward, bootstrap=None):
            return ResidualTransition(self.obs(actor) if actor else None, 0., 0., 2., 0.,
                                      reward, actor is not None, bootstrap, event, frame)

        rows = [row(0, 8, 0, 1.), row(1, 8, 0, 5.), row(2, 12, 0, 9.),
                row(3, 12, 1, 5.), row(4, None, 1, 100.), row(5, 12, 1, 1.),
                row(7, 12, 1, 4., 6.), row(8, 12, 1, 6., 0.), row(9, 12, 1, 2.)]
        result = residual_advantages(rows, last_value=4., gamma=.5, lam=.5)
        np.testing.assert_allclose(result, [.75, 3., 7., 3., 0., -1., 5., 4., 2.])
        self.assertEqual(self.ppo.update([rows[4]], 0.)['optimizer_steps'], 0)

    def test_on_policy_update_uses_recorded_continuous_actions(self):
        rows = []
        for step in range(8):
            obs = self.obs(8 if step < 4 else 12)
            sample = self.ppo.select(obs)
            self.assertAlmostEqual(sample[0], math.tanh(sample[3]), places=6)
            self.assertAlmostEqual(sample[2], self.ppo.value(obs))
            rows.append(ResidualTransition(obs, *sample, step * .1, True, None, step // 4, step))
        rows.insert(4, replace(rows[0], obs=None, active=False))
        before = {k: v.detach().clone() for k, v in self.ppo.model.named_parameters()}
        stats = self.ppo.update(rows, .5)
        self.assertEqual(stats['optimizer_steps'], 4)
        self.assertEqual(stats['active'], 8)
        self.assertLess(stats['initial_ratio_error'], 1e-5)
        self.assertTrue(all(math.isfinite(x) for x in stats.values()))
        for part in ['actor', 'critic', 'log_std', 'temporal', 'cross', 'interaction']:
            self.assertTrue(any(not torch.equal(before[k], v) for k, v in
                                self.ppo.model.named_parameters() if k.startswith(part)), part)
