import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class LagTests(unittest.TestCase):
    def test_dsact_cost_term_reaches_action_gradient_and_preserves_distribution_scale(self):
        import torch
        from nanhu_sb3_lag import constrained_q

        action = torch.tensor([[2.]], requires_grad=True)
        outputs = (torch.cat((2 * action, torch.ones_like(action)), dim=-1),
                   torch.cat((3 * action, 2 * torch.ones_like(action)), dim=-1))
        adjusted = constrained_q(outputs, 4 * action, .75)
        self.assertEqual([q[0, 1].item() for q in adjusted], [1., 2.])
        loss = -torch.minimum(adjusted[0][:, 0], adjusted[1][:, 0]).mean()
        loss.backward()
        self.assertAlmostEqual(action.grad.item(), 1.)

    def test_dsact_hook_only_penalizes_online_actor_queries(self):
        import torch
        from nanhu_sb3_lag import dsact_lag_class

        class Critic(torch.nn.Module):
            def forward(self, obs, action):
                q = torch.cat((action, torch.ones_like(action)), dim=-1)
                return (q, q)

        class Upstream:
            def __init__(self, **kwargs):
                self.observation_space = self.action_space = SimpleNamespace(shape=(1,))
                self.seed, self.tau, self.device = 0, .005, 'cpu'
                self.lr_schedule = lambda _: .001
                self._setup_model()

            def _setup_model(self):
                self.critic = Critic()
                self.actor_target = SimpleNamespace(action_log_prob=lambda obs: (torch.zeros_like(obs), None))
                self.replay_buffer = SimpleNamespace(sample_cost=lambda *args: (torch.zeros((1, 1)),) * 5)
                self.logger = SimpleNamespace(record=lambda *args: None, record_mean=lambda *args: None)

            def train(self, *args):
                obs = torch.zeros((1, 1))
                self.reward_query = self.critic(obs, torch.ones_like(obs))[0].detach()
                self.policy_query = self.critic(obs, torch.ones_like(obs, requires_grad=True))[0].detach()

        with patch.dict(sys.modules, {'stable_baselines3.common.buffers': SimpleNamespace(ReplayBuffer=object)}):
            cls = dsact_lag_class(Upstream)
        model = cls(lag_options=dict(cost_limit=.5, lag_lr=.1, lag_init=1., lag_max=2.))
        with torch.no_grad():
            for parameter in model.cost_q.parameters():
                parameter.zero_()
            model.cost_q[-1].bias.fill_(2.)
        model.train(1, 1)
        self.assertEqual(model.reward_query.tolist(), [[1., 1.]])
        self.assertLess(model.policy_query[0, 0].item(), 0.)
        self.assertEqual(model.policy_query[0, 1].item(), 1.)
        self.assertEqual(model.critic(torch.zeros((1, 1)), torch.ones((1, 1), requires_grad=True))[0].tolist(),
                         [[1., 1.]])

    def test_cost_gae_bootstraps_timeouts_and_stops_at_resets(self):
        from nanhu_sb3_lag import cost_gae

        costs = np.array([[1., 1.], [10., 10.]], dtype=np.float32)
        values = np.zeros_like(costs)
        next_values = np.full_like(costs, 4.)
        done = np.array([[True, True], [True, True]])
        terminated = np.array([[True, False], [True, True]])
        advantages, returns = cost_gae(costs, values, next_values, done, terminated, .5, .95)
        np.testing.assert_array_equal(advantages, [[1., 3.], [10., 10.]])
        np.testing.assert_array_equal(returns, advantages)

    def test_multiplier_uses_episode_cost_and_projection(self):
        from nanhu_sb3_lag import Lagrange

        lag = Lagrange(cost_limit=.5, lag_lr=.1, lag_init=0., lag_max=.2)
        lag.add_cost(2.)
        lag.add_cost(1.)
        lag.update()
        self.assertAlmostEqual(lag.value, .1)
        lag.update()
        self.assertAlmostEqual(lag.value, .1)
        lag.add_cost(10.)
        lag.update()
        self.assertEqual(lag.value, .2)
        for _ in range(5):
            lag.add_cost(0.)
            lag.update()
        self.assertEqual(lag.value, 0.)

    def test_episode_logs_match_dreamer_keys(self):
        from nanhu_sb3_lag import EpisodeMetrics

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = EpisodeMetrics(root, 2)
            self.assertEqual(metrics.step(2, [1., 2.], [.125, 0.], [False, False]), [])
            self.assertEqual(len(metrics.step(4, [3., 4.], [.25, .5], [True, True])), 2)
            scores = [json.loads(line) for line in (root / 'scores.jsonl').read_text().splitlines()]
            self.assertEqual(scores, [
                {'step': 4, 'episode/score': 4., 'episode/cost': .375},
                {'step': 4, 'episode/score': 6., 'episode/cost': .5}])

    def test_ppo_updates_reward_surrogate_with_cost_without_replacing_reward_returns(self):
        import torch
        from nanhu_sb3_lag import ppo_lag_class

        class Upstream:
            def __init__(self):
                self.observation_space = SimpleNamespace(shape=(1,))
                self.device = 'cpu'
                self.lr_schedule = lambda _: .001
                self.n_epochs, self.batch_size, self.max_grad_norm, self.gae_lambda = 1, 2, .5, .95
                self.rollout_buffer = SimpleNamespace(observations=np.zeros((2, 1, 1), np.float32),
                                                      advantages=np.full((2, 1), 3., np.float32),
                                                      returns=np.full((2, 1), 4., np.float32))
                self.logger = SimpleNamespace(record=lambda *args: None)
                self._setup_model()

            def _setup_model(self):
                pass

            def train(self):
                self.recorded_advs = self.rollout_buffer.advantages.copy()
                self.recorded_returns = self.rollout_buffer.returns.copy()

        model = ppo_lag_class(Upstream)(lag_options=dict(cost_limit=.5, lag_lr=.1, lag_init=1., lag_max=2.))
        with torch.no_grad():
            for parameter in model.cost_value.parameters():
                parameter.zero_()
        for value in (1., 2.):
            model.record_cost_transition(np.array([value], np.float32), np.array([True]), [{}], [[0.]])
        model.train()
        np.testing.assert_allclose(model.recorded_advs, [[1.], [.5]])
        np.testing.assert_array_equal(model.recorded_returns, [[4.], [4.]])
        np.testing.assert_array_equal(model.rollout_buffer.advantages, [[3.], [3.]])
