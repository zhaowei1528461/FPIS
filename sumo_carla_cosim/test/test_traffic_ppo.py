import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState, Obstacle
from python_onsite.simulation_session import SimulationFrame, overlapping
from traffic_ppo.ppo import PPO, Transition, advantages
from traffic_ppo.controller import TrafficController


def sample(t, *ids, collision=False):
    return SimulationFrame(EgoState(0, 0, 0, 3), [
        Obstacle(actor, 3 + 7 * i, 0, 0, 2., 4.5, 1.8) for i, actor in enumerate(ids)
    ], t, .1 * t, collision)


class TrafficPPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        self.ppo = PPO(width=32, heads=4, layers=1, actions=4, epochs=2, batch_size=8)
        self.policy = TrafficController(self.ppo, candidates=3, accelerations=[-1.5, -.5, .5, 1.])

    def test_gae_does_not_leak_next_episode_and_bootstraps_timeout(self):
        # All V(s)=2. Episode one times out with bootstrap V=4. Episode two terminates.
        rows = [Transition(None, 0, 0., 2., r, True, end)
                for r, end in [(1., None), (2., 4.), (8., 0.), (3., None)]]
        result = advantages(rows, last_value=6., gamma=.5, lam=.5)
        np.testing.assert_allclose(result, [.5, 2., 6., 4.])

    def test_uncontrolled_frames_have_no_credit_or_optimizer_step(self):
        class Unavailable:
            def command_background_acceleration(self, actor, accel):
                return False

        for actors in [(), (5,)]:
            self.policy.reset()
            self.assertIsNone(self.policy.before_step(sample(0, *actors), Unavailable()))
            self.policy.after_step(sample(1, 5, collision=True), Unavailable(), done=True)
            transition = self.policy.finish(terminal=True, truncated=False)
            self.assertFalse(transition.active)
            self.assertEqual(transition.reward, 0.)
            self.assertEqual(self.ppo.update([transition], 0.)['optimizer_steps'], 0)

    def test_collision_credit_uses_selected_actor_on_new_frame(self):
        class Mirrors:
            def controllable_ids(self):
                return {7}

            def command_background_acceleration(self, actor, accel):
                return actor == 7

            def background_contact(self, actor, frame):
                return overlapping(frame.ego, [o for o in frame.obstacles if o.id == actor])

        for ids, credited in [((7, 9), True), ((9, 7), False)]:
            self.policy.reset()
            self.assertEqual(self.policy.before_step(sample(0, 9, 7), Mirrors()), 7)
            self.policy.after_step(sample(1, *ids, collision=True), Mirrors(), done=True)
            transition = self.policy.finish(terminal=True, truncated=False)
            self.assertEqual(transition.reward >= 20., credited)
            self.assertEqual(transition.bootstrap, 0.)
            self.assertEqual(transition.obs.valid[0].sum(), 1)

    def test_on_policy_update_changes_actor_and_value_with_finite_losses(self):
        class Session:
            def command_background_acceleration(self, actor, accel):
                return True

        self.policy.reset()
        rows = []
        for t in range(12):
            self.policy.before_step(sample(t, 10, 11), Session())
            self.policy.after_step(sample(t + 1, 11, 10), Session(), done=t == 11)
            rows.append(self.policy.finish(terminal=False, truncated=t == 11))
        self.assertAlmostEqual(rows[-1].bootstrap, self.ppo.value(self.policy.current))
        self.assertEqual(self.policy.current.valid[0].sum(), 13)
        before = {k: p.detach().clone() for k, p in self.ppo.model.named_parameters()}
        stats = self.ppo.update(rows, 0.)
        self.assertEqual(stats['optimizer_steps'], 4)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertAlmostEqual(stats['initial_ratio_error'], 0., places=5)
        for name in ['actor', 'critic', 'temporal', 'cross', 'interaction']:
            self.assertTrue(any(not torch.equal(before[k], p) for k, p in
                                self.ppo.model.named_parameters() if k.startswith(name)), name)
