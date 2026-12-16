"""Train upstream PPO or DSAC-T on the same Nanhu ego-driving environment."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from functools import partial
from importlib import import_module
from importlib.metadata import Distribution
import json
import math
from pathlib import Path
import subprocess
import sys


COSIM = Path(__file__).resolve().parents[1] / 'sumo_carla_cosim'


def load_algorithm(algo, upstream):
    # The repositories publish the same Python namespace. Each run imports
    # only the selected checkout, including all its common SB3 modules.
    upstream = upstream.resolve()
    module, name = {
        'ppo': ('stable_baselines3.ppo.ppo', 'PPO'),
        'dsact': ('stable_baselines3.dsact.dsact', 'DSACT'),
    }[algo]
    source = upstream.joinpath(*module.split('.')).with_suffix('.py')
    if not source.is_file():
        raise ValueError(f'{algo} source missing from the selected checkout: {source}')
    sys.path.insert(0, str(upstream))
    imported = import_module(module)
    if Path(imported.__file__).resolve() != source:
        raise RuntimeError(f'Loaded {imported.__file__}, expected {source}. Start a fresh Python process.')
    package = import_module('stable_baselines3')
    if not hasattr(package, '__version__'):
        # DSAC-T ships a namespace package, but its logger and model saver
        # still read the SB3 version from the package object.
        distribution = Distribution.at(upstream / 'stable_baselines3.egg-info')
        package.__version__ = distribution.metadata.get('Version', 'unknown')
    return getattr(imported, name)


def make_env(config, run, worker, workers, port_stride, monitor=False, evaluation=False):
    from python_onsite.nanhu_gym import NanhuGymEnv
    from python_onsite.rl_config import load_config
    from python_onsite.rl_env import NanhuCosimEnv

    phase = 'eval' if evaluation else 'train'
    settings = load_config(
        config, port=config.port + worker * port_stride,
        scene_offset=worker, scene_stride=workers,
        dashboard=config.dashboard and worker == 0 and not evaluation,
        open_browser=False, log_dir=str(run / 'episodes' / f'{phase}_worker_{worker}'))
    env = NanhuGymEnv(NanhuCosimEnv(settings))
    if monitor:
        from stable_baselines3.common.monitor import Monitor
        env = Monitor(env, str(run / f'train_worker_{worker}'), info_keywords=('scene_id', 'seed', 'reason'))
    return env


def read_cases(path):
    if path is None:
        return []
    with path.open(encoding='utf-8-sig') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    cases = [(int(row['scene_id']), int(row['seed'])) for row in rows]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError('Evaluation needs a nonempty list of unique scene/seed pairs')
    return cases


def evaluate_cases(model, env, cases, run):
    from nanhu_sb3_lag import append_jsonl

    reasons = Counter()
    score_sum = cost_sum = length_sum = 0.
    with (run / 'eval_scenes.jsonl').open('w', encoding='utf-8') as stream:
        for scene, seed in cases:
            obs, info = env.reset(options={'scene_id': scene, 'scene_seed': seed})
            if (info['scene_id'], info['seed']) != (scene, seed):
                raise RuntimeError('The evaluation environment reset to a different scene/seed')
            ended = False
            score = cost = 0.
            while not ended:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                score += reward
                cost += info['cost']
                ended = terminated or truncated
            reason = info['reason']
            reasons[reason] += 1
            score_sum += score
            cost_sum += cost
            length_sum += info['agent_step']
            row = dict(scene_id=scene, seed=seed, reason=reason, steps=info['agent_step'],
                       episode_reward=score, episode_cost=cost)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
    n = len(cases)
    summary = dict(episodes=n, arrive_rate=reasons['goal'] / n, collision_rate=reasons['collision'] / n,
                   timeout_rate=reasons['time_limit'] / n, mean_reward=score_sum / n, mean_cost=cost_sum / n,
                   reasons=dict(reasons))
    (run / 'eval_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    append_jsonl(run / 'metrics.jsonl', [{
        'step': int(model.num_timesteps), 'eval_episode/score': summary['mean_reward'],
        'eval_episode/cost': summary['mean_cost'], 'eval_episode/length': length_sum / n,
        'eval/episodes': n, 'eval/arrive_rate': summary['arrive_rate'],
        'eval/collision_rate': summary['collision_rate'], 'eval/timeout_rate': summary['timeout_rate'],
    }])
    print(json.dumps(summary, allow_nan=False))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', required=True, choices=('ppo', 'dsact', 'ppo-lag', 'dsact-lag'))
    parser.add_argument('--upstream', required=True, type=Path, help='Path to the corresponding Git checkout')
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--steps', required=True, type=int, help='Total environment transitions across all workers')
    parser.add_argument('--env-config', type=Path, default=COSIM / 'examples/nanhu_rl_env.json')
    parser.add_argument('--logdir', type=Path, default=Path('nanhu_sb3_log'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--port-stride', type=int, default=10)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--hidden-width', type=int, default=128)
    parser.add_argument('--ppo-rollout-steps', type=int, default=1000, help='PPO rollout steps per worker')
    parser.add_argument('--ppo-batch-size', type=int, default=100)
    parser.add_argument('--dsact-learning-starts', type=int, default=1000)
    parser.add_argument('--cost-limit', type=float, default=.5, help='Undiscounted cost budget per episode')
    parser.add_argument('--cost-gamma', type=float, default=.99)
    parser.add_argument('--lag-lr', type=float, default=.01)
    parser.add_argument('--lag-init', type=float, default=0.)
    parser.add_argument('--lag-max', type=float, default=100.)
    parser.add_argument('--save-every', type=int, default=100_000, help='Checkpoint interval in total transitions')
    parser.add_argument('--eval-cases', type=Path, help='Run final evaluation using this JSONL list of scene_id and seed')
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or min(args.steps, args.workers, args.hidden_width, args.save_every) < 1:
        parser.error('Use a 32-bit nonnegative seed and positive steps, workers, hidden width and save interval')
    if args.workers > 1 and args.port_stride < 2:
        parser.error('Independent CARLA workers need --port-stride >= 2')
    if args.steps % args.workers:
        parser.error('--steps must be divisible by --workers for an exact transition budget')
    if args.algo.endswith('-lag'):
        settings = (args.cost_limit, args.cost_gamma, args.lag_lr, args.lag_init, args.lag_max)
        if (not all(math.isfinite(value) for value in settings) or args.cost_limit < 0 or
                not 0 < args.cost_gamma <= 1 or args.lag_lr <= 0 or not 0 <= args.lag_init <= args.lag_max):
            parser.error('Use a nonnegative cost limit, cost gamma in (0,1], and valid multiplier bounds and rate')
    if args.algo.startswith('ppo'):
        rollout = args.ppo_rollout_steps * args.workers
        if args.ppo_rollout_steps < 1 or args.ppo_batch_size < 2 or rollout % args.ppo_batch_size:
            parser.error('The PPO rollout size must be a multiple of the PPO minibatch size (>= 2)')
        if args.steps % rollout:
            parser.error(f'--steps must be a multiple of the PPO rollout size ({rollout}) to match the DSAC-T budget')
    elif not 0 <= args.dsact_learning_starts < args.steps:
        parser.error('DSAC-T learning-starts must be nonnegative and below the total step budget')
    return args


def main(argv=None):
    args = arguments(argv)
    upstream_algo = args.algo.removesuffix('-lag')
    algorithm = load_algorithm(upstream_algo, args.upstream)
    import gymnasium
    import stable_baselines3
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    import torch
    from nanhu_sb3_lag import dsact_lag_class, make_log_callbacks, ppo_lag_class

    sys.path.insert(0, str(COSIM))
    from python_onsite.rl_config import load_config

    config = load_config(args.env_config.resolve())
    cases = read_cases(args.eval_cases)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run = args.logdir.resolve() / f'{args.algo}_seed{args.seed}_{stamp}'
    run.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(['git', '-C', str(args.upstream.resolve()), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=False)
    algo_options = dict(policy_kwargs=dict(net_arch=[args.hidden_width] * 2), gamma=.99,
                        learning_rate=3e-4, seed=args.seed, device=args.device, verbose=1)
    if upstream_algo == 'ppo':
        algo_options.update(n_steps=args.ppo_rollout_steps, batch_size=args.ppo_batch_size)
    else:
        algo_options.update(learning_starts=args.dsact_learning_starts, buffer_size=1_000_000,
                            batch_size=256, train_freq=1, gradient_steps=1, delay_update=2, tau_b=.005)
    if args.algo.endswith('-lag'):
        algorithm = ppo_lag_class(algorithm) if upstream_algo == 'ppo' else dsact_lag_class(algorithm)
        lag_options = {key: getattr(args, key) for key in ('cost_limit', 'lag_lr', 'lag_init', 'lag_max')}
        algo_options.update(lag_options=lag_options, cost_gamma=args.cost_gamma, cost_width=args.hidden_width)
    metadata = dict(arguments=vars(args), environment=asdict(config), algorithm=algo_options,
                    upstream_path=str(args.upstream.resolve()),
                    upstream_commit=revision.stdout.strip() or None, sb3=stable_baselines3.__version__,
                    torch=torch.__version__, gymnasium=gymnasium.__version__, eval_cases=cases)
    (run / 'run_config.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n', encoding='utf-8')
    print(f'Run directory {run}')
    factories = [partial(make_env, config, run, worker, args.workers, args.port_stride, monitor=True)
                 for worker in range(args.workers)]
    envs = DummyVecEnv(factories) if args.workers == 1 else SubprocVecEnv(factories, start_method='spawn')
    try:
        model = algorithm('MlpPolicy', envs, **algo_options)
        logger = configure(str(run), ['stdout', 'csv', 'tensorboard'])
        json_writer, episode_callback = make_log_callbacks(run)
        logger.output_formats.append(json_writer)
        model.set_logger(logger)
        checkpoints = CheckpointCallback(max(1, args.save_every // args.workers), str(run / 'checkpoints'))
        model.learn(total_timesteps=args.steps, callback=[episode_callback, checkpoints])
        if model.num_timesteps != args.steps:
            raise RuntimeError(f'Expected {args.steps} environment steps, collected {model.num_timesteps}')
        model.logger.dump(step=model.num_timesteps)
        model.save(str(run / 'model_final'))
    finally:
        envs.close()
    if cases:
        eval_env = make_env(config, run, 0, 1, args.port_stride, evaluation=True)
        try:
            evaluate_cases(model, eval_env, cases, run)
        finally:
            eval_env.close()


if __name__ == '__main__':
    main()
