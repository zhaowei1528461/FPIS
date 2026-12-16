"""Cost critics, Lagrangian updates and Dreamer-compatible logs for Nanhu SB3."""
from copy import deepcopy
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Lagrange:
    def __init__(self, cost_limit, lag_lr, lag_init, lag_max):
        self.limit, self.lr, self.maximum = cost_limit, lag_lr, lag_max
        self.value = lag_init
        self.costs = []
        self.mean_cost = None

    def add_cost(self, cost):
        self.costs.append(cost)

    def update(self):
        if self.costs:
            self.mean_cost = float(np.mean(self.costs))
            self.value = float(np.clip(self.value + self.lr * (self.mean_cost - self.limit), 0., self.maximum))
            self.costs.clear()

    def log(self, logger):
        logger.record('lag/multiplier', self.value)
        logger.record('lag/cost_limit', self.limit)
        if self.mean_cost is not None:
            logger.record('lag/mean_episode_cost', self.mean_cost)


def append_jsonl(path, rows):
    if rows:
        with path.open('a', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + '\n')


class EpisodeMetrics:
    def __init__(self, run, workers):
        self.run = run
        self.rewards = np.zeros(workers, np.float64)
        self.costs = np.zeros(workers, np.float64)
        self.lengths = np.zeros(workers, np.int64)
        self.cost_ema = 0.

    def step(self, step, rewards, costs, done):
        self.rewards += rewards
        self.costs += costs
        self.lengths += 1
        scores, metrics = [], []
        for i in np.flatnonzero(done):
            cost = float(self.costs[i])
            self.cost_ema = .99 * self.cost_ema + .01 * cost
            rows = {'step': int(step), 'episode/score': float(self.rewards[i]), 'episode/cost': cost}
            scores.append(rows)
            metrics.append({**rows, 'episode/length': int(self.lengths[i]), 'episode/cost_ema': self.cost_ema})
            self.rewards[i] = self.costs[i] = self.lengths[i] = 0
        append_jsonl(self.run / 'scores.jsonl', scores)
        append_jsonl(self.run / 'metrics.jsonl', metrics)
        return metrics


def make_log_callbacks(run):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import KVWriter

    class LogTrainingMetrics(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            scalars = {key: float(val) for key, val in key_values.items()
                       if not key.startswith('episode/') and isinstance(val, (int, float, np.number))
                       and math.isfinite(float(val))}
            append_jsonl(run / 'metrics.jsonl', [dict(step=int(step), **scalars)] if scalars else [])

        def close(self):
            pass

    class LogEpisodes(BaseCallback):
        def _on_training_start(self):
            self.episodes = EpisodeMetrics(run, self.training_env.num_envs)

        def _on_step(self):
            infos = self.locals['infos']
            costs = np.asarray([info['cost'] for info in infos], dtype=np.float32)
            dones = self.locals['dones']
            rows = self.episodes.step(self.num_timesteps, self.locals['rewards'], costs, dones)
            lag = getattr(self.model, 'lag', None)
            for row in rows:
                if lag is not None:
                    lag.add_cost(row['episode/cost'])
                for key, value in row.items():
                    if key != 'step':
                        self.logger.record_mean(key, value)
            collect = getattr(self.model, 'record_cost_transition', None)
            if collect is not None:
                collect(costs, dones, infos, self.locals['new_obs'])
            return True

    return LogTrainingMetrics(), LogEpisodes()


def cost_gae(costs, values, next_values, done, terminated, gamma, trace):
    errors = costs + gamma * np.where(terminated, 0., next_values) - values
    advantages = np.empty_like(costs)
    next_advantage = np.zeros_like(costs[0])
    for t in reversed(range(len(costs))):
        next_advantage = errors[t] + gamma * trace * np.where(done[t], 0., next_advantage)
        advantages[t] = next_advantage
    return advantages, advantages + values


def cost_network(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 1))


def ppo_lag_class(upstream):
    class PPOLag(upstream):
        def __init__(self, *args, lag_options=None, cost_gamma=.99, cost_width=128, **kwargs):
            self.lag = Lagrange(**lag_options) if lag_options is not None else None
            self.cost_gamma, self.cost_width = cost_gamma, cost_width
            self.cost_transitions = []
            super().__init__(*args, **kwargs)

        def _setup_model(self):
            super()._setup_model()
            self.cost_value = cost_network(self.observation_space.shape[0], self.cost_width).to(self.device)
            self.cost_optimizer = torch.optim.Adam(self.cost_value.parameters(), lr=self.lr_schedule(1.))

        def _excluded_save_params(self):
            return super()._excluded_save_params() + ['cost_transitions']

        def _get_torch_save_params(self):
            states, variables = super()._get_torch_save_params()
            return states + ['cost_value', 'cost_optimizer'], variables

        def record_cost_transition(self, costs, dones, infos, next_obs):
            next_obs = np.asarray(next_obs, dtype=np.float32).copy()
            terminated = np.asarray(dones).copy()
            for i in np.flatnonzero(dones):
                if infos[i].get('TimeLimit.truncated', False):
                    next_obs[i] = infos[i]['terminal_observation']
                    terminated[i] = False
            self.cost_transitions.append((costs, dones.copy(), terminated, next_obs))

        def train(self):
            self.lag.update()
            buffer = self.rollout_buffer
            costs, done, terminated, next_obs = map(np.stack, zip(*self.cost_transitions))
            self.cost_transitions.clear()
            shape = costs.shape
            obs = torch.as_tensor(buffer.observations, device=self.device).flatten(0, 1)
            next_obs = torch.as_tensor(next_obs, device=self.device).flatten(0, 1)
            with torch.no_grad():
                values = self.cost_value(obs).cpu().numpy().reshape(shape)
                next_values = self.cost_value(next_obs).cpu().numpy().reshape(shape)
            cost_advs, cost_returns = cost_gae(costs, values, next_values, done, terminated,
                                              self.cost_gamma, self.gae_lambda)
            targets = torch.as_tensor(cost_returns, device=self.device).reshape(-1, 1)
            losses = []
            for _ in range(self.n_epochs):
                indices = torch.randperm(len(obs), device=self.device)
                for batch in indices.split(self.batch_size):
                    loss = F.mse_loss(self.cost_value(obs[batch]), targets[batch])
                    self.cost_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.cost_value.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                    self.cost_optimizer.step()
                    losses.append(loss.detach())
            reward_advs = buffer.advantages
            weight = self.lag.value
            buffer.advantages = (reward_advs - weight * cost_advs) / (1. + weight)
            try:
                super().train()
            finally:
                buffer.advantages = reward_advs
            self.logger.record('train/cost_critic_loss', torch.stack(losses).mean().item())
            self.logger.record('train/vc_mean', float(values.mean()))
            self.logger.record('train/qc_target_mean', float(cost_returns.mean()))
            self.lag.log(self.logger)

    return PPOLag


def constrained_q(outputs, cost_q, weight):
    penalty = weight * cost_q
    return tuple(torch.cat((q[..., :1] - penalty, q[..., 1:]), dim=-1) for q in outputs)


def dsact_lag_class(upstream):
    from stable_baselines3.common.buffers import ReplayBuffer

    class CostReplay(ReplayBuffer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.optimize_memory_usage:
                raise ValueError('DSAC-T-Lag requires stored next observations')
            self.costs = np.zeros((self.buffer_size, self.n_envs), np.float32)

        def add(self, obs, next_obs, action, reward, done, infos):
            self.costs[self.pos] = [info['cost'] for info in infos]
            super().add(obs, next_obs, action, reward, done, infos)

        def sample_cost(self, size, rng):
            rows = rng.integers(self.buffer_size if self.full else self.pos, size=size)
            workers = rng.integers(self.n_envs, size=size)
            idx = rows, workers
            terminal = self.dones[idx] * (1. - self.timeouts[idx])
            fields = (self.observations[idx], self.actions[idx], self.next_observations[idx],
                      self.costs[idx][:, None], terminal[:, None])
            return tuple(self.to_torch(field) for field in fields)

    class DSACTLag(upstream):
        def __init__(self, *args, lag_options=None, cost_gamma=.99, cost_width=128, **kwargs):
            self.lag = Lagrange(**lag_options) if lag_options is not None else None
            self.cost_gamma, self.cost_width = cost_gamma, cost_width
            kwargs['replay_buffer_class'] = CostReplay
            super().__init__(*args, **kwargs)

        def _setup_model(self):
            super()._setup_model()
            inputs = self.observation_space.shape[0] + self.action_space.shape[0]
            self.cost_q = cost_network(inputs, self.cost_width).to(self.device)
            self.cost_q_target = deepcopy(self.cost_q).requires_grad_(False)
            self.cost_optimizer = torch.optim.Adam(self.cost_q.parameters(), lr=self.lr_schedule(1.))
            self.cost_rng = np.random.default_rng(self.seed)

        def _get_torch_save_params(self):
            states, variables = super()._get_torch_save_params()
            return states + ['cost_q', 'cost_q_target', 'cost_optimizer'], variables

        def train(self, gradient_steps, batch_size=64):
            self.lag.update()
            for _ in range(gradient_steps):
                obs, action, next_obs, cost, terminal = self.replay_buffer.sample_cost(batch_size, self.cost_rng)
                with torch.no_grad():
                    next_action, _ = self.actor_target.action_log_prob(next_obs)
                    target = self.cost_q_target(torch.cat((next_obs, next_action), dim=-1))
                    target = cost + self.cost_gamma * (1. - terminal) * target
                prediction = self.cost_q(torch.cat((obs, action), dim=-1))
                loss = F.mse_loss(prediction, target)
                self.cost_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.cost_q.parameters(), 10., error_if_nonfinite=True)
                self.cost_optimizer.step()
                with torch.no_grad():
                    for slow, fast in zip(self.cost_q_target.parameters(), self.cost_q.parameters()):
                        slow.lerp_(fast, self.tau)
                self.logger.record_mean('train/cost_critic_loss', loss.item())
                self.logger.record_mean('train/qc_mean', prediction.detach().mean().item())
                self.logger.record_mean('train/qc_target_mean', target.mean().item())

            def apply_actor_cost(_critic, inputs, outputs):
                obs, action = inputs
                # Upstream uses detached replay actions for the critic update
                # and differentiable policy actions only for the actor update.
                if not action.requires_grad:
                    return None
                policy_cost = self.cost_q(torch.cat((obs, action), dim=-1))
                self.logger.record_mean('train/qc_policy_mean', policy_cost.detach().mean().item())
                return constrained_q(outputs, policy_cost, self.lag.value)

            self.cost_q.requires_grad_(False)
            hook = self.critic.register_forward_hook(apply_actor_cost)
            try:
                super().train(gradient_steps, batch_size)
            finally:
                hook.remove()
                self.cost_q.requires_grad_(True)
            self.lag.log(self.logger)

    return DSACTLag
