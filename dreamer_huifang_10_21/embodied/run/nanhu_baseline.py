"""Evaluate a frozen Nanhu agent once per original curriculum scene."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import embodied
import numpy as np


def _write(path, text):
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(text, encoding='utf-8')
    pending.replace(path)


def _jsonl(path, rows):
    _write(path, ''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))


def _without_dashboard_settings(config):
    if config is None:
        return None
    display_keys = {'dashboard', 'dashboard_port', 'open_browser'}
    return {key: value for key, value in config.items() if key not in display_keys}


def evaluate(agent, worker, logger, args, options):
    if not args.from_checkpoint or not options.output_dir:
        raise ValueError('Nanhu baseline requires a checkpoint and an output directory')
    root = Path(options.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    scenes = sorted(worker.get_baseline_scenes(), key=lambda row: row['scene_id'])
    groups = defaultdict(list)
    for scene in scenes:
        groups[scene['stage'], scene['route_case']].append(scene['scene_id'])
    holdout = {scene_id for group in groups.values() for scene_id in group[4::5]}
    holdout.update(scene['scene_id'] for scene in scenes if scene['stage'] == 'evaluation')
    scenes = [row for row in scenes if row['scene_id'] >= options.start_scene
              and (not options.stop_scene or row['scene_id'] <= options.stop_scene)]
    if not scenes:
        raise ValueError('No Nanhu scenes match the evaluation range')

    model = Path(args.from_checkpoint).resolve()
    digest = hashlib.sha256()
    with model.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    identity = dict(checkpoint=str(model), sha256=digest.hexdigest(), scenes=scenes,
                    holdout=sorted(holdout), config=_without_dashboard_settings(
                        getattr(options, 'config_identity', None)))
    identity_path = root / 'evaluation_identity.json'
    if identity_path.exists():
        previous = json.loads(identity_path.read_text(encoding='utf-8'))
        previous['config'] = _without_dashboard_settings(previous.get('config'))
        if previous != identity:
            raise ValueError('Baseline directory belongs to a different checkpoint, config or scene list')
    _write(identity_path, json.dumps(identity, indent=2, allow_nan=False) + '\n')

    journal = root / 'baseline_scenes.jsonl'
    results = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    ids = {row['scene_id'] for row in results}
    if len(ids) != len(results) or not ids <= {row['scene_id'] for row in scenes}:
        raise ValueError('Unexpected or duplicate scene in baseline results')
    if len(results) < len(scenes):
        checkpoint = embodied.Checkpoint()
        checkpoint.agent = agent
        checkpoint.load(str(model), keys=['agent'])
    driver = embodied.Driver(embodied.BatchEnv([worker], parallel=False))

    def collect(episode, _):
        info = worker.info
        results.append(dict(scene_id=info['scene_id'], seed=info['seed'], stage=scene['stage'],
            route_case=scene['route_case'], split='holdout' if scene['scene_id'] in holdout else 'train',
            backend=info['backend'], reason=info['reason'], steps=len(episode['reward']) - 1,
            episode_reward=float(episode['reward'].sum(dtype='float64')),
            episode_cost=float(episode['cost'].sum(dtype='float64'))))

    driver.on_step(lambda transition, worker: logger.step.increment())
    driver.on_episode(collect)
    for index, scene in enumerate(scenes):
        if scene['scene_id'] in ids:
            continue
        # Keep each rollout independent of earlier or already completed scenes.
        agent.rng = np.random.default_rng([scene['seed'], scene['scene_id']])
        driver.reset()
        worker.prepare_stage2_episode(scene['scene_id'], scene['seed'], None, index)
        driver(lambda obs, state: agent.policy(obs, state, mode='eval'), episodes=1)
        row = results[-1]
        if (row['scene_id'], row['seed']) != (scene['scene_id'], scene['seed']):
            raise RuntimeError('Evaluation ran a different scene or seed')
        _jsonl(journal, results)
        logger.add(dict(scene_id=row['scene_id'], score=row['episode_reward'], cost=row['episode_cost'],
                        collision=int(row['reason'] == 'collision'), arrived=int(row['reason'] == 'goal')),
                   prefix='baseline')
        logger.write()
        print(f'[nanhu baseline] {len(results)}/{len(scenes)} scene={row["scene_id"]} '
              f'seed={row["seed"]} split={row["split"]} reason={row["reason"]}')

    failures = [row for row in results if row['split'] == 'train' and row['stage'] != 'warmup'
                and row['reason'] == 'collision']
    _jsonl(root / 'stage2_failure_cases.jsonl', failures)
    _jsonl(root / 'holdout_cases.jsonl', (row for row in results if row['split'] == 'holdout'))
    counts = {split: dict(Counter(row['reason'] for row in results if split == 'all' or row['split'] == split))
              for split in ('all', 'train', 'holdout')}
    _write(root / 'baseline_summary.json', json.dumps(dict(**counts, total=len(results),
        stage2_failure_cases=len(failures)), indent=2) + '\n')
