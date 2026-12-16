"""Sequential evaluation on a borrowed training worker, without another server."""
import embodied


class BorrowedEvalEnv(embodied.BatchEnv):
    """A one-worker view; the training batch owns the process and its lifetime."""

    def __init__(self, train_env, worker=0):
        if not 0 <= worker < len(train_env):
            raise ValueError('Invalid evaluation worker')
        super().__init__([train_env._envs[worker]], train_env._parallel)
        self.train_env = train_env
        self.worker = worker

    def close(self):
        pass


def borrow_eval_env(train_env, worker=0):
    return BorrowedEvalEnv(train_env, worker)


def make_eval_env(config, train_env, make_envs, **overrides):
    if not config.run.eval_reuse_train:
        return make_envs(config, mode='eval', **overrides)
    if config.task.split('_', 1)[0] != 'cosim':
        raise ValueError('eval_reuse_train currently requires the Nanhu cosim adapter')
    if config.danger_posttrain.enabled:
        raise ValueError('Shared evaluation does not support danger post-training')
    return borrow_eval_env(train_env)


class TrainingDriver(embodied.Driver):
    def reset(self):
        super().reset()
        self._last_policy = None
        self._last_options = {}

    def __call__(self, policy, steps=0, episodes=0, **kwargs):
        self._last_policy = policy
        self._last_options = dict(kwargs)
        return super().__call__(policy, steps=steps, episodes=episodes, **kwargs)

    def finish_episode(self, worker):
        # reset=True means either no episode has started or its terminal row
        # has already passed through all replay and episode callbacks.
        while not self._acts['reset'][worker]:
            self(self._last_policy, steps=len(self._env), **self._last_options)


class SharedEvalDriver(embodied.Driver):
    def __init__(self, env, train_driver):
        super().__init__(env)
        self._train_driver = train_driver

    def __call__(self, policy, steps=0, episodes=0, **kwargs):
        self._train_driver.finish_episode(self._env.worker)
        self._env.call('begin_evaluation')
        try:
            self.reset()
            super().__call__(policy, steps=steps, episodes=episodes, **kwargs)
            # A step-budget prefill may otherwise leave a partial episode in
            # eval replay and reset the physical worker before its terminal row.
            while not self._acts['reset'][0]:
                super().__call__(policy, steps=1, **kwargs)
        finally:
            self._env.call('end_evaluation')
            self.reset()


def make_drivers(train_env, eval_env):
    if isinstance(eval_env, BorrowedEvalEnv):
        if eval_env.train_env is not train_env:
            raise ValueError('Evaluation must borrow from this training batch')
        train_driver = TrainingDriver(train_env)
        return train_driver, SharedEvalDriver(eval_env, train_driver)
    return embodied.Driver(train_env), embodied.Driver(eval_env)
