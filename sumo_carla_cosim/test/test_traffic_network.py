import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_ppo.network import ActorCritic, joint_policy


class TrafficNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(15)
        self.model = ActorCritic(width=32, heads=4, layers=1, actions=4)
        self.x = torch.randn(2, 4, 21, 11)
        self.mask = torch.zeros(2, 4, 21, dtype=torch.bool)
        self.mask[0, :3, -12:] = True
        self.mask[1, 0, -1] = True

    def test_padding_and_empty_traffic_are_safe_and_unselectable(self):
        scores, accel, value = self.model(self.x, self.mask)
        self.assertEqual(scores.shape, (2, 3))
        self.assertEqual(accel.shape, (2, 3, 4))
        self.assertEqual(value.shape, (2,))
        alt = self.model(self.x.masked_fill(~self.mask[..., None], 9876.), self.mask)
        for actual, expected in zip(alt, (scores, accel, value)):
            torch.testing.assert_close(actual, expected)
        policy = joint_policy(scores, accel, self.mask[:, 1:, -1])
        self.assertTrue(torch.isfinite(policy.entropy()).all())
        self.assertEqual(policy.probs[0, 8:].sum().item(), 0.)
        self.assertEqual(policy.probs[1, -1].item(), 1.)  # explicit no-op
        self.assertEqual(policy.probs[0, -1].item(), 0.)
        (policy.entropy().sum() + value.sum()).backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_vehicle_permutation_equivariance_and_history_sensitivity(self):
        scores, accel, v = self.model(self.x, self.mask)
        s2, a2, v2 = self.model(self.x[:, [0, 2, 1, 3]], self.mask[:, [0, 2, 1, 3]])
        torch.testing.assert_close(scores[:, [1, 0, 2]], s2)
        torch.testing.assert_close(accel[:, [1, 0, 2]], a2)
        torch.testing.assert_close(v, v2)
        # Same current frame, reversed earlier history.
        self.x[0, 1, -12:-1] = self.x[0, 1, -12:-1].flip(0)
        new, _, _ = self.model(self.x, self.mask)
        self.assertGreater((new[0] - scores[0]).abs().max().item(), 1e-6)

    def test_joint_log_probability_includes_conditional_acceleration(self):
        scores = torch.tensor([[1., 3., 90.]]).log()
        acceleration = torch.tensor([[[1., 1.], [3., 2.], [2., 2.]]]).log()
        policy = joint_policy(scores, acceleration, torch.tensor([[True, True, False]]))
        torch.testing.assert_close(policy.probs, torch.tensor([[.125, .125, .45, .30, 0., 0., 0.]]))
        self.assertAlmostEqual(policy.log_prob(torch.tensor([3])).item(), math.log(.30), places=6)
