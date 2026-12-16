"""Gymnasium adapter for the existing Nanhu ego-vehicle environment."""
import gymnasium as gym
import numpy as np


class NanhuGymEnv(gym.Env):
    metadata = {'render_modes': []}
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(63,), dtype=np.float32)
    render_mode = None

    def __init__(self, core):
        self.core = core
        self.action_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)

    @staticmethod
    def _observation(obs):
        state = np.asarray(obs['state'], dtype=np.float32)
        route = np.asarray(obs['route'], dtype=np.float32)
        if state.shape != (31,) or route.shape != (32,):
            raise ValueError(f'Expected Nanhu state (31,) and route (32,), got {state.shape} and {route.shape}')
        return np.concatenate((state, route))

    @staticmethod
    def _info(info):
        # SB3 Monitor writes its episode summary under this reserved key.
        info = dict(info)
        if 'episode' in info:
            info['nanhu_episode_id'] = info.pop('episode')
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Agent seeds must not change the seed attached to each curriculum scene.
        scene_options = dict(options or {})
        scene_seed = scene_options.pop('scene_seed', None)
        obs, info = self.core.reset(seed=scene_seed, options=scene_options or None)
        return self._observation(obs), self._info(info)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError(f'Expected one finite Nanhu action in [-1, 1], got {action}')
        obs, reward, terminated, truncated, info = self.core.step(action)
        return self._observation(obs), float(reward), bool(terminated), bool(truncated), self._info(info)

    def close(self):
        self.core.close()
