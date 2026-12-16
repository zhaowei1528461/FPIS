from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import embodied
from embodied.core.basics import unpack
from embodied.run.train_eval import train_eval


class Env(embodied.Env):
    act_space = dict(action=embodied.Space(np.float32, (1,), -1., 1.), reset=embodied.Space(bool))
    obs_space = dict(is_first=embodied.Space(bool))

    def step(self, action):
        first = bool(action['reset'])
        return dict(is_first=first, is_last=not first, is_terminal=not first,
                    arrive_dest=not first, reward=np.float32(first), cost=np.float32(0))


class Agent(embodied.RandomAgent):
    def train(self, *args): return {}, None, {}
    def report(self, *args): return {}
    def dataset(self, source): return source()
    def save(self): return 1
    def load(self, data): assert data == 1
    def sync(self): pass


class PretrainLimitTests(unittest.TestCase):
    def test_excludes_prefill_and_restores_total_on_resume(self):
        with TemporaryDirectory() as root:
            args = NS(logdir=root, expl_until=0, train_ratio=0., batch_steps=1, log_every=0, save_every=0,
                      eval_every=0, eval_initial=False, sync_every=1, train_episodes=3, steps=999,
                      train_fill=0, eval_fill=0, eval_eps=1, log_keys_video=[], log_keys_sum='^$',
                      log_keys_mean='^$', log_keys_max='^$', log_zeros=False, from_checkpoint='', use_cost=False)
            lag = NS(lagrange_penalty=0., delta_p=0., pid_i=0., pid_d=0.)
            for limit, expected in ((3, [1, 2, 3]), (4, [4])):
                args.train_episodes = limit
                train_env = embodied.BatchEnv([Env()], parallel=False)
                eval_env = embodied.BatchEnv([Env()], parallel=False)
                train_replay = embodied.replay.Uniform(1, 1000, Path(root) / 'train')
                eval_replay = embodied.replay.Uniform(1, 1000, Path(root) / 'eval')
                rows = []
                logger = embodied.Logger(embodied.Counter(), [rows.extend])
                train_eval(Agent(Env.act_space), train_env, eval_env, train_replay, eval_replay, logger, args, lag)
                checkpoint = unpack((Path(root) / 'checkpoint.ckpt').read_bytes())
                self.assertEqual(checkpoint['train_episodes'], limit)
                self.assertEqual([int(value) for _, key, value in rows if key == 'train/completed_episodes'], expected)


if __name__ == '__main__':
    unittest.main()
