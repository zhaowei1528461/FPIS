"""Standalone Nanhu background PPO training and deterministic evaluation."""
import argparse
from contextlib import nullcontext, suppress
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
import torch

from python_onsite.rl_config import load_config
from python_onsite.rl_env import NanhuCosimEnv
from traffic_ppo.controller import TrafficController
from traffic_ppo.history import FEATURES, HISTORY
from traffic_ppo.ppo import PPO


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='New directory, defaults to runs/traffic_ppo/<timestamp>')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--rollout-steps', type=int)
    parser.add_argument('--max-episode-steps', type=int)
    parser.add_argument('--start-scene', type=int)
    parser.add_argument('--device')
    parser.add_argument('--qwen-model', help='Use an installed Ollama model tag for this run')
    parser.add_argument('--dashboard', action='store_true', help='Show the original Nanhu planning dashboard')
    parser.add_argument('--dashboard-port', type=int, help='Override dashboard port (default 8765)')
    parser.add_argument('--realtime', action='store_true', help='Pace physics at the configured simulation dt')
    parser.add_argument('--export-scenes-every', type=int, default=0,
                        help='Export pre-action observations every N ticks for offline annotation')
    parser.add_argument('--backend', choices=('sumo', 'carla'))
    parser.add_argument('--checkpoint', type=Path, help='Start a new episode with saved weights')
    parser.add_argument('--eval', action='store_true', help='Deterministic policy actions, no updates')
    parser.add_argument('--offline-planner', action='store_true',
                        help='Use seeded smoke plans instead of Ollama in qwen_residual mode')
    parser.add_argument('--skip-invalid-plans', action='store_true',
                        help='After invalid Ollama replies, leave traffic natural until the next planning phase')
    args = parser.parse_args(argv)
    if args.export_scenes_every < 0:
        parser.error('Export interval must be nonnegative')
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if cfg.get('policy', 'joint') not in ('joint', 'qwen_residual'):
        parser.error('Unknown traffic policy')
    if args.qwen_model is not None:
        if (cfg.get('policy') != 'qwen_residual' or args.offline_planner
                or cfg['planner'].get('mode') == 'offline' or not args.qwen_model.strip()):
            parser.error('--qwen-model requires an Ollama configuration and a nonempty model tag')
        cfg['planner']['model'] = args.qwen_model.strip()
    if args.skip_invalid_plans:
        if cfg.get('policy') != 'qwen_residual' or args.offline_planner:
            parser.error('--skip-invalid-plans requires qwen_residual with Ollama')
        cfg['interaction']['skip_invalid_plans'] = True
    if args.offline_planner:
        if cfg.get('policy') != 'qwen_residual':
            parser.error('--offline-planner requires a qwen_residual config')
        cfg['planner']['mode'] = 'offline'
    for key in ('steps', 'rollout_steps', 'device'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.dashboard:
        cfg['environment']['dashboard'] = True
    if args.realtime:
        cfg['environment']['realtime'] = True
    for key, value in [('backend', args.backend), ('dashboard_port', args.dashboard_port),
                       ('start_scene', args.start_scene),
                       ('max_steps', args.max_episode_steps)]:
        if value is not None:
            cfg['environment'][key] = value
    if args.eval and not args.checkpoint:
        parser.error('--eval requires --checkpoint')
    if min(cfg['steps'], cfg['rollout_steps']) < 1:
        parser.error('Training and rollout lengths must be positive')
    env_cfg = load_config(cfg['environment'], seed=cfg['seed'])
    if env_cfg.backend not in ('carla', 'sumo') or env_cfg.action_repeat != 1:
        parser.error('Use a SUMO traffic backend with action_repeat=1')
    if not 0 <= cfg['ego_speed_mps'] <= env_cfg.max_target_speed:
        parser.error('Ego speed outside environment speed bounds')
    return args, cfg, env_cfg


def line(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + '\n')


def report_episode(controller, output, reason):
    report = controller.episode_summary(reason)
    with (output/'episodes.jsonl').open('a', encoding='utf8') as stream:
        line(stream, report)
    print('episode_summary ' + json.dumps({k:v for k,v in report.items() if k != 'events'}),
          flush=True)


def main(argv=None, *, ego_reference=None):
    """Optional Onsite ego reference maps (observation, info) to one normalized speed action."""
    args, cfg, settings = parse(argv)
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    output = args.output or Path('runs/traffic_ppo') / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    residual = cfg.get('policy') == 'qwen_residual'
    if residual:
        from traffic_ppo.interaction import build_interaction
        spec, ppo, controller = build_interaction(cfg, output, deterministic=args.eval)
    else:
        spec = dict(features=FEATURES, history=HISTORY, network=cfg['network'],
                    candidates=cfg['candidates'], accelerations=cfg['accelerations'])
        ppo = PPO(**cfg['network'], **cfg['ppo'], actions=len(cfg['accelerations']), device=cfg['device'])
        controller = TrafficController(ppo, cfg['candidates'], cfg['accelerations'], deterministic=args.eval)
    previous = 0
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=ppo.device, weights_only=True)
        if state['spec'] != spec:
            raise ValueError('Checkpoint observation, model or action specification differs')
        ppo.model.load_state_dict(state['model'])
        if not args.eval:
            ppo.optimizer.load_state_dict(state['optimizer'])
            if residual:
                controller.memory.load(state['recent_outcomes'])
        previous = state['steps']
    ppo.model.train(not args.eval)
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(cfg, environment=asdict(settings), spec=spec, evaluation=args.eval,
                    export_scenes_every=args.export_scenes_every,
                    checkpoint=str(args.checkpoint) if args.checkpoint else None, torch=str(torch.__version__))
    if ego_reference is not None:
        metadata['ego_reference'] = getattr(ego_reference, '__name__', type(ego_reference).__name__)
    (output / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    print(f"run={output} backend={settings.backend} device={ppo.device} eval={args.eval}", flush=True)
    action = [2 * cfg['ego_speed_mps'] / settings.max_target_speed - 1]
    rows = []
    active = contacts = collisions = optimizations = 0
    completed = episodes_started = 0
    reported = 0
    checkpoint_steps = None
    interrupted = True
    interrupt_guard = suppress(KeyboardInterrupt) if residual else nullcontext()
    done = True
    scenes = (output / 'scenes.jsonl').open('w', encoding='utf8') if args.export_scenes_every else nullcontext()
    with interrupt_guard, NanhuCosimEnv(settings) as env, \
            (output / 'steps.jsonl').open('w', encoding='utf8', buffering=1 if residual else -1) as steps, \
            (output / 'updates.jsonl').open('w', encoding='utf8') as updates, scenes as snapshots:
        env.background_adversary = controller
        for step in range(1, cfg['steps'] + 1):
            if done:
                if not residual:
                    controller.reset()
                obs, info = env.reset()
                episodes_started = info['episode']
                if residual and settings.dashboard:
                    env._dashboard.record_route(output)
                print(f"episode={info['episode']} scene={info['scene_id']} seed={info['seed']}", flush=True)
            ego_action = action if ego_reference is None else ego_reference(obs, info)
            obs, _, terminal, truncated, info = env.step(ego_action)
            done = terminal or truncated
            row = controller.row if residual else controller.finish(terminal, truncated)
            source = controller.source if residual else row.obs
            risk = info['trajectory_risk']
            details = {}
            if residual:
                # Same pre-action observation as the policy, including empty frames.
                vehicles = [{k: car[k] for k in ('vehicle_id', 'x', 'y', 'sin_yaw', 'cos_yaw')}
                            for car in source.scene()['vehicles']]
                details = dict(controller.details, vehicles=vehicles)
                if settings.dashboard:
                    details['display'] = env._dashboard.replay_frame()
            if snapshots and (info['step'] - 1) % args.export_scenes_every == 0 and source.valid[1:, -1].any():
                line(snapshots, dict(step=step, episode=info['episode'], scene_id=info['scene_id'],
                     seed=info['seed'], source_frame=risk['source_frame'], **source.scene()))
            line(steps, dict(step=step, episode=info['episode'], scene_id=info['scene_id'], seed=info['seed'],
                 frame=info['frame'], source_frame=risk['source_frame'], sim_time=info['sim_time'],
                 history_frames=int(source.valid[0].sum()), actor_ids=source.actor_ids.tolist(),
                 slot=controller.slot, actor_id=controller.actor, active=row.active,
                 requested_acceleration=controller.requested, measured_acceleration=controller.measured,
                 action=row.action, log_prob=row.log_prob, value=row.value, reward=row.reward,
                 pair_risk=controller.risk, contact=controller.contact, trajectory_risk=risk['weighted_risk'],
                 ego_speed=obs['state'][0] * 10., min_ttc_s=info['min_ttc_s'], cost=info['cost'],
                 reason=info['reason'], terminal=terminal, truncated=truncated,
                 **details))
            completed = step
            active += int(row.active)
            contacts += int(controller.contact)
            collisions += int(info['reason'] == 'collision')
            if residual and done:
                report_episode(controller, output, info['reason'])
                reported = episodes_started
            if args.eval:
                continue
            rows.append(row)
            if len(rows) == cfg['rollout_steps'] or step == cfg['steps']:
                last = 0. if done or controller.current is None else ppo.value(controller.current)
                stats = ppo.update(rows, last)
                optimizations += stats['optimizer_steps']
                stats.update(step=step, mean_reward=sum(r.reward for r in rows)/len(rows))
                line(updates, stats)
                updates.flush()
                steps.flush()
                print(json.dumps(stats, allow_nan=False), flush=True)
                rows.clear()
                if stats['optimizer_steps'] or (residual and optimizations and step == cfg['steps']):
                    checkpoint = dict(spec=spec, steps=previous + step, model=ppo.model.state_dict(),
                                      optimizer=ppo.optimizer.state_dict())
                    if residual:
                        checkpoint['recent_outcomes'] = controller.memory.save()
                    torch.save(checkpoint, output / 'next.pt')
                    (output / 'next.pt').replace(output / 'last.pt')
                    checkpoint_steps = checkpoint['steps']
        interrupted = False
    summary = dict(steps=completed, episodes_started=episodes_started, active=active,
                   collisions=collisions, credited_contacts=contacts, optimizer_steps=optimizations)
    if residual:
        if episodes_started > reported:
            report_episode(controller, output, 'interrupted' if interrupted else 'step_limit')
        summary.update(planning=controller.planning_stats, interrupted=interrupted,
                       checkpoint_steps=checkpoint_steps)
        if controller.semantic:
            summary.update(reward_totals=controller.reward_totals, semantic_coverage=controller.coverage)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(json.dumps(summary), flush=True)
    if interrupted:
        print('Interrupted. Unfinished rollouts were not saved. Last checkpoint:',
              output / 'last.pt' if checkpoint_steps is not None else args.checkpoint, flush=True)
        return
    if not args.eval and not optimizations:
        if residual and controller.planning_stats['skipped']:
            raise RuntimeError(f'No accepted background commands. Inspect rejected plans in {output / "plans.jsonl"}')
        raise RuntimeError('No accepted background commands. Check traffic and scene selection.')


if __name__ == '__main__':
    main()
