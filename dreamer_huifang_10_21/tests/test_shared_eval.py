"""Real Embodied drivers and replay with two reusable episode state machines."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import embodied


class EpisodeEnv(embodied.Env):
    def __init__(self, length):
        self.length = length
        self.phase = 0
        self.done = True
        self.steps = 0
        self.resets = 0
        self.closed = False
        self.events = []

    @property
    def obs_space(self):
        return dict(reward=embodied.Space(np.float32), phase=embodied.Space(np.int32),
                    position=embodied.Space(np.int32), is_first=embodied.Space(bool),
                    is_last=embodied.Space(bool), is_terminal=embodied.Space(bool))

    @property
    def act_space(self):
        return dict(action=embodied.Space(np.float32, (1,), -1, 1), reset=embodied.Space(bool))

    def step(self, action):
        first = bool(action['reset'])
        if first:
            if not self.done:
                raise AssertionError('A live episode was discarded')
            self.steps = 0
            self.resets += 1
            self.done = False
        else:
            if self.done:
                raise AssertionError('Must reset before the next action')
            self.steps += 1
            self.done = self.steps >= self.length
        self.events.append((self.phase, self.steps, first, float(action['action'][0])))
        return dict(reward=np.float32(not first), phase=np.int32(self.phase),
                    position=np.int32(self.steps), is_first=first,
                    is_last=self.done, is_terminal=False)

    def begin_evaluation(self):
        if not self.done:
            raise AssertionError('Evaluation started inside a training episode')
        self.phase = 1

    def end_evaluation(self):
        self.phase = 0
        self.done = True

    def close(self):
        self.closed = True


class SharedEvaluationTests(unittest.TestCase):
    def test_separate_eval_remains_available_and_reuse_rejects_unsupported_tasks(self):
        from types import SimpleNamespace
        from embodied.run.shared_eval import make_eval_env
        calls=[]
        config=SimpleNamespace(run=SimpleNamespace(eval_reuse_train=False))
        def create(config,**kwargs):
            calls.append(kwargs)
            return 'separate'
        self.assertEqual(make_eval_env(config,None,create,danger_generation_enabled=False),'separate')
        self.assertEqual(calls,[dict(mode='eval',danger_generation_enabled=False)])
        config.run.eval_reuse_train=True
        config.task='sumo_None'
        with self.assertRaisesRegex(ValueError,'Nanhu cosim'):
            make_eval_env(config,None,create)
        config.task='cosim_nanhu';config.danger_posttrain=SimpleNamespace(enabled=True)
        with self.assertRaisesRegex(ValueError,'danger post-training'):
            make_eval_env(config,None,create)

    def make(self):
        from embodied.run.shared_eval import borrow_eval_env, make_drivers
        workers = [EpisodeEnv(3), EpisodeEnv(8)]
        train_env = embodied.BatchEnv(workers, parallel=False)
        eval_env = borrow_eval_env(train_env)
        train_driver, eval_driver = make_drivers(train_env, eval_env)
        return workers, train_env, eval_env, train_driver, eval_driver

    @staticmethod
    def policy(obs, state=None):
        dual = obs['log_policy_dual_mask'] * obs['log_policy_dual_enabled']
        return dict(action=np.where(dual[:, None] > 0, .8, -.8).astype(np.float32),
                    log_use_dual=dual), state

    def test_borrowed_view_does_not_own_or_close_the_worker(self):
        workers, train, evaluation, _, _ = self.make()
        self.assertEqual(len(train), 2)
        self.assertEqual(len(evaluation), 1)
        self.assertIs(evaluation._envs[0], train._envs[0])
        evaluation.close()
        self.assertFalse(any(w.closed for w in workers))
        train.close()
        self.assertTrue(all(w.closed for w in workers))

    def test_train_eval_replay_boundaries_and_second_worker_resume(self):
        workers, env, evaluation, train, evaluate = self.make()
        replay = embodied.replay.Uniform(length=2, capacity=100)
        eval_replay = embodied.replay.Uniform(length=2, capacity=100)
        episodes = []
        eval_episodes = []
        train.on_step(replay.add)
        train.on_episode(lambda ep, worker: episodes.append((worker, ep)))
        evaluate.on_step(eval_replay.add)
        evaluate.on_episode(lambda ep, worker: eval_episodes.append(ep))
        try:
            train(self.policy, steps=4, dual_enabled=True, dual_ratio=.5)
            evaluate(self.policy, episodes=1)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes[0][0], 0)
            self.assertEqual(episodes[0][1]['is_first'].tolist(), [True, False, False, False])
            self.assertEqual(len(eval_episodes), 1)
            self.assertTrue((eval_episodes[0]['phase'] == 1).all())
            self.assertTrue((eval_episodes[0]['log_use_dual'] == 0).all())
            self.assertEqual(workers[1].steps, 3)
            before = len(workers[1].events)
            train(self.policy, steps=2, dual_enabled=True, dual_ratio=.5)
            self.assertTrue(workers[0].events[-1][2])
            self.assertEqual(len(workers[1].events), before + 1)
            self.assertFalse(workers[1].events[-1][2])
            self.assertEqual(workers[1].steps, 4)
            self.assertAlmostEqual(workers[1].events[-1][3], .8)
            for stream in replay.streams.values():
                self.assertTrue(all(row['phase'] == 0 for row in stream))
            for stream in eval_replay.streams.values():
                self.assertTrue(all(row['phase'] == 1 for row in stream))
            for seq in replay.table.values():
                self.assertTrue(all(row['phase'] == 0 for row in seq))
        finally:
            evaluation.close()
            env.close()

    def test_step_budget_prefill_finishes_eval_episode_before_return(self):
        workers, env, _, train, evaluate = self.make()
        try:
            train(self.policy, steps=2)
            evaluate(self.policy, steps=1)
            self.assertTrue(workers[0].done)
            self.assertEqual(workers[0].phase, 0)
            self.assertEqual([e[1] for e in workers[0].events if e[0] == 1], [0, 1, 2, 3])
        finally:
            env.close()

    def test_failed_policy_restores_worker_phase(self):
        workers, env, _, train, evaluate = self.make()
        def fail(obs, state=None):
            raise RuntimeError('policy failed')
        try:
            train(self.policy, steps=2)
            with self.assertRaisesRegex(RuntimeError, 'policy failed'):
                evaluate(fail, episodes=1)
            self.assertEqual(workers[0].phase, 0)
            self.assertTrue(workers[0].done)
            train(self.policy, steps=2)
            self.assertTrue(workers[0].events[-1][2])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
