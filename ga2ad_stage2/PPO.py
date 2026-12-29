import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal
from torch.distributions import Categorical


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(name + ' contains NaN or Inf')


################################## PPO Policy ##################################
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
        self.active_masks = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]
        del self.active_masks[:]


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, has_continuous_action_space, action_std_init):
        super(ActorCritic, self).__init__()

        self.has_continuous_action_space = has_continuous_action_space
        self.action_dim = action_dim
        if has_continuous_action_space:

            self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)
        # actor
        if has_continuous_action_space :
            self.actor = nn.Sequential(
                            nn.Linear(state_dim, 128),
                            nn.Tanh(),
                            nn.Linear(128, 128),
                            nn.Tanh(),
                            nn.Linear(128, action_dim),
                            nn.Tanh()
                        )
        else:
            self.actor = nn.Sequential(
                            nn.Linear(state_dim, 128),
                            nn.Tanh(),
                            nn.Linear(128, 128),
                            nn.Tanh(),
                            nn.Linear(128, action_dim[0]+action_dim[1]),
                            nn.Softmax(dim=-1)
                        )
        # critic
        self.critic = nn.Sequential(
                        nn.Linear(state_dim, 128),
                        nn.Tanh(),
                        nn.Linear(128, 128),
                        nn.Tanh(),
                        nn.Linear(128, 1)
                    )
        
    def set_action_std(self, new_action_std):
        if self.has_continuous_action_space:
            self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)
        else:
            print("--------------------------------------------------------------------------------------------")
            print("WARNING : Calling ActorCritic::set_action_std() on discrete action space policy")
            print("--------------------------------------------------------------------------------------------")

    def forward(self):
        raise NotImplementedError
    
    def _states(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=next(self.parameters()).device)
        if state.ndim != 2 or state.shape[1] != self.actor[0].in_features:
            raise ValueError('Expected states [B,D] with matching observation dimension')
        _finite(state, 'states')
        return state

    def _distributions(self, state):
        probabilities = self.actor(state)
        _finite(probabilities, 'actor output')
        if self.has_continuous_action_space:
            return (MultivariateNormal(probabilities, torch.diag(self.action_var)),)
        return (Categorical(probabilities[:, :self.action_dim[0]]),
                Categorical(probabilities[:, self.action_dim[0]:]))

    def act(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=next(self.parameters()).device)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        state = self._states(state)
        if state.shape[0] != 1:
            raise ValueError('act expects one state [D] or [1,D]')
        distributions = self._distributions(state)
        samples = [dist.sample() for dist in distributions]
        action = samples[0] if self.has_continuous_action_space else torch.stack(samples, dim=-1)
        logprob = sum(dist.log_prob(sample) for dist, sample in zip(distributions, samples))
        value = self.critic(state).reshape(())
        _finite(value, 'value')
        return action.squeeze(0).detach(), logprob.reshape(()).detach(), value.detach()

    def evaluate(self, state, action):
        state = self._states(state)
        action = torch.as_tensor(action, device=state.device)
        expected = self.action_dim if self.has_continuous_action_space else 2
        if tuple(action.shape) != (state.shape[0], expected):
            raise ValueError('Expected actions [B,{}]'.format(expected))
        _finite(action, 'actions')
        distributions = self._distributions(state)
        if self.has_continuous_action_space:
            logprobs = distributions[0].log_prob(action)
        else:
            logprobs = sum(dist.log_prob(action[:, i]) for i, dist in enumerate(distributions))
        entropy = sum(dist.entropy() for dist in distributions)
        values = self.critic(state).squeeze(-1)
        for tensor, name in ((logprobs, 'logprobs'), (entropy, 'entropy'), (values, 'values')):
            _finite(tensor, name)
        return logprobs, values, entropy


class PPO:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space,  action_std_init=0.6):



        self.has_continuous_action_space = has_continuous_action_space

        if has_continuous_action_space:
            self.action_std = action_std_init

        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init).to(device)
        self.optimizer = torch.optim.Adam([
                        {'params': self.policy.actor.parameters(), 'lr': lr_actor},
                        {'params': self.policy.critic.parameters(), 'lr': lr_critic}
                    ])

        self.policy_old = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        if self.has_continuous_action_space:
            self.action_std = new_action_std
            self.policy.set_action_std(new_action_std)
            self.policy_old.set_action_std(new_action_std)
        else:
            print("--------------------------------------------------------------------------------------------")
            print("WARNING : Calling PPO::set_action_std() on discrete action space policy")
            print("--------------------------------------------------------------------------------------------")

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        print("--------------------------------------------------------------------------------------------")
        if self.has_continuous_action_space:
            self.action_std = self.action_std - action_std_decay_rate
            self.action_std = round(self.action_std, 4)
            if (self.action_std <= min_action_std):
                self.action_std = min_action_std
                print("setting actor output action_std to min_action_std : ", self.action_std)
            else:
                print("setting actor output action_std to : ", self.action_std)
            self.set_action_std(self.action_std)

        else:
            print("WARNING : Calling PPO::decay_action_std() on discrete action space policy")
        print("--------------------------------------------------------------------------------------------")

    def select_action(self, state):
        """Sample the behavior policy without implicitly recording a transition."""
        with torch.no_grad():
            return self.policy_old.act(state)

    def record(self, state_t, action, logprob, value, reward, done, active=True):
        """Store every time step; activation masks only policy and entropy losses."""
        def copy(value, dtype=torch.float32):
            result = torch.as_tensor(value, dtype=dtype).detach().cpu().clone()
            _finite(result, 'rollout sample')
            return result
        state = copy(state_t).reshape(-1)
        if state.numel() != self.policy.actor[0].in_features:
            raise ValueError('Rollout state dimension mismatch')
        action = copy(action, torch.float32 if self.has_continuous_action_space else torch.long).reshape(-1)
        logprob, value = copy(logprob).reshape(()), copy(value).reshape(())
        reward = copy(reward).item()
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(logprob)
        self.buffer.state_values.append(value)
        self.buffer.rewards.append(reward)
        self.buffer.is_terminals.append(bool(done))
        self.buffer.active_masks.append(bool(active))

    def update(self):
        """Caller flushes completed episodes, including forced budget terminals.

        Returns retain original reward scale (no normalization, safe for B=1).
        Entirely inactive rollouts are cleared without any optimizer update.
        """
        count = len(self.buffer.states)
        stats = dict(num_samples=count, num_active=sum(self.buffer.active_masks),
                     policy_loss=0., value_loss=0., entropy=0., approx_kl=0.,
                     clip_fraction=0., optimizer_steps=0)
        if not count or not stats['num_active']:
            self.buffer.clear()
            return stats
        if any(len(values) != count for values in vars(self.buffer).values()):
            raise ValueError('Rollout fields have inconsistent lengths; use PPO.record')
        returns = []
        running = 0.
        for reward, terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            running = reward + self.gamma * running * (not terminal)
            returns.append(running)
        returns = torch.tensor(returns[::-1], dtype=torch.float32, device=device)
        states = torch.stack(self.buffer.states).to(device)
        actions = torch.stack(self.buffer.actions).to(device)
        old_logprobs = torch.stack(self.buffer.logprobs).to(device).reshape(count)
        old_values = torch.stack(self.buffer.state_values).to(device).reshape(count)
        mask = torch.tensor(self.buffer.active_masks, device=device, dtype=torch.bool)
        advantages = returns - old_values
        for tensor, name in ((returns, 'returns'), (old_logprobs, 'old logprobs'), (advantages, 'advantages')):
            _finite(tensor, name)
        for _ in range(self.K_epochs):
            logprobs, values, entropy = self.policy.evaluate(states, actions)
            logratio = logprobs[mask] - old_logprobs[mask]
            ratios = logratio.exp()
            _finite(ratios, 'PPO ratios')
            surrogate = torch.min(ratios * advantages[mask],
                                  ratios.clamp(1 - self.eps_clip, 1 + self.eps_clip) * advantages[mask])
            policy_loss = -surrogate.mean()
            value_loss = self.MseLoss(values, returns)
            mean_entropy = entropy[mask].mean()
            loss = policy_loss + .5 * value_loss - .01 * mean_entropy
            _finite(loss, 'PPO loss')
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), .5, error_if_nonfinite=True)
            self.optimizer.step()
            stats.update(policy_loss=policy_loss.item(), value_loss=value_loss.item(),
                         entropy=mean_entropy.item(), approx_kl=((ratios - 1) - logratio).mean().item(),
                         clip_fraction=((ratios - 1).abs() > self.eps_clip).float().mean().item())
            stats['optimizer_steps'] += 1
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()
        return stats

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)
   
    def load(self, checkpoint_path):
        weights = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.policy_old.load_state_dict(weights, strict=True)
        self.policy.load_state_dict(weights, strict=True)
