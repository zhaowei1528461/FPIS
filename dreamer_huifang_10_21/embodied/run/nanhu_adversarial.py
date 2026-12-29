"""Stage 2: matched Nanhu scene reruns and alternating SafeDreamer/background PPO."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import embodied
from embodied.envs.nanhu_adversary import (
    ACCELERATIONS, CANDIDATES, STATE_SIZE, BackgroundAdversary, episode_assignment, load_cases)
import numpy as np


def _load_ga2ad(directory, name):
    path = Path(directory) / (name + '.py')
    if not path.is_file():
        raise FileNotFoundError(f'Missing GA2AD source file: {path}')
    spec = importlib.util.spec_from_file_location('_nanhu_ga2ad_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StageState:
    def __init__(self, ppo, torch, cases, lag, switcher, reference_kl, ppo_decision_interval_s,
                 *, scenario=None, adversary=None):
        self.ppo, self.torch, self.cases = ppo, torch, cases
        self.lag = lag
        self.episode = self.train_steps = 0
        self.last_eval_step = -1
        self.switcher = switcher
        self.reference_kl = reference_kl
        self.ppo_decision_interval_s = ppo_decision_interval_s
        self.scenario, self.adversary = scenario, adversary

    def save(self):
        model = self.ppo.model if self.scenario else self.ppo.policy
        state = dict(episode=self.episode, train_steps=self.train_steps, cases=self.cases,
                     policy=model.state_dict(), optimizer=self.ppo.optimizer.state_dict(),
                     rng=self.torch.get_rng_state(), lag=vars(self.lag).copy(), last_eval_step=self.last_eval_step,
                     asm=vars(self.switcher).copy() if self.switcher else None, reference_kl=self.reference_kl,
                     ppo_decision_interval_s=self.ppo_decision_interval_s)
        if self.scenario:
            state.update(scenario=self.scenario, memory=self.adversary.memory.save(),
                         ppo_buffer=list(self.adversary.rows))
            if self.ppo.device.type == 'cuda':
                state['cuda_rng'] = self.torch.cuda.get_rng_state(self.ppo.device)
        else:
            state['ppo_buffer'] = vars(self.ppo.buffer).copy() if self.switcher else None
        return state

    def load(self, state):
        if state.get('scenario') != self.scenario:
            raise ValueError('Resume Stage 2 with its original background policy and scenario configuration')
        if state['cases'] != self.cases:
            raise ValueError('Stage 2 resume requires the same ordered failure case list')
        if state.get('reference_kl', False) != self.reference_kl:
            raise ValueError('Resume Stage 2 with its original reference KL setting')
        if state.get('ppo_decision_interval_s', 0.) != self.ppo_decision_interval_s:
            raise ValueError('Resume Stage 2 with its original PPO decision interval')
        asm = state.get('asm')
        if bool(asm) != bool(self.switcher):
            raise ValueError('Resume Stage 2 with its original switching mode')
        if self.switcher:
            if asm['threshold'] != self.switcher.threshold:
                raise ValueError('Resume Stage 2 with its original ASM threshold')
            vars(self.switcher).update(asm)
        self.episode, self.train_steps = state['episode'], state['train_steps']
        self.last_eval_step = state.get('last_eval_step', -1)
        if self.scenario:
            self.ppo.model.load_state_dict(state['policy'])
            self.adversary.memory.load(state['memory'])
            self.adversary.rows[:] = state['ppo_buffer']
            if self.ppo.device.type == 'cuda':
                self.torch.cuda.set_rng_state(state['cuda_rng'], self.ppo.device)
        else:
            if self.switcher:
                vars(self.ppo.buffer).update(state['ppo_buffer'])
            self.ppo.policy.load_state_dict(state['policy'])
            self.ppo.policy_old.load_state_dict(state['policy'])
        self.ppo.optimizer.load_state_dict(state['optimizer'])
        self.torch.set_rng_state(state['rng'])
        vars(self.lag).update(state['lag'])


def train_adversarial(agent, env, replay, logger, args, lag, *, config, seed, use_dual, resumed):
    if len(env) != 1:
        raise ValueError('Nanhu Stage 2 uses one local simulation worker')
    switching = getattr(config, 'switching', 'fixed')
    if switching not in ('fixed', 'adaptive'):
        raise ValueError('Stage 2 switching must be fixed or adaptive')
    adaptive = switching == 'adaptive'
    scenario_path = getattr(config, 'scenario_config', '')
    reference_kl = getattr(config, 'reference_kl_enabled', False)
    if reference_kl and use_dual:
        raise ValueError('Stage 2 reference KL requires use_dual_policy=False')
    if adaptive and (use_dual or config.ppo_update_samples < 1):
        raise ValueError('Adaptive Stage 2 requires use_dual_policy=False and a positive PPO sample threshold')
    if ((config.ppo_episodes < 0 if adaptive else config.ppo_episodes < 1) or
            (not scenario_path and not 0 <= config.activation_lower < config.activation_upper <= 2)):
        raise ValueError('Invalid PPO phase length or activation interval')
    if not resumed and not args.from_checkpoint:
        raise ValueError('Nanhu Stage 2 requires the Stage 1 checkpoint via --run.from_checkpoint')
    cases = load_cases(*(path.strip() for path in config.failure_logs.split(',') if path.strip()))
    eval_cases = []
    eval_path = getattr(config, 'eval_cases', '')
    if eval_path:
        with Path(eval_path).open(encoding='utf-8-sig') as stream:
            held = [json.loads(line) for line in stream if line.strip()]
        if not held or any(row.get('split') != 'holdout' for row in held) or args.eval_eps < 1:
            raise ValueError('Use a nonempty baseline holdout_cases.jsonl and a positive run.eval_eps')
        if {row['scene_id'] for row in held} & {scene for scene, _ in cases}:
            raise ValueError('Stage 2 training and evaluation scenes must be disjoint')
        held = sorted(held, key=lambda row: row['scene_id'])
        count = min(args.eval_eps, len(held))
        eval_cases = [(held[i]['scene_id'], held[i]['seed'])
                      for i in (n * len(held) // count for n in range(count))]
    import torch
    torch.manual_seed(seed)
    scenario = None
    if scenario_path:
        # NanhuCosim has added the selected co-simulation project to sys.path.
        cfg = json.loads(Path(scenario_path).read_text(encoding='utf-8-sig'))
        if not isinstance(cfg, dict) or cfg.get('policy') != 'qwen_residual':
            raise ValueError('Stage 2 scenario_config requires policy=qwen_residual')
        from traffic_ppo.interaction import build_interaction
        spec, ppo, adversary = build_interaction(cfg, output=Path(args.logdir))
        scenario = dict(config=cfg, spec=spec, ppo_episodes=config.ppo_episodes,
                        update_samples=config.ppo_update_samples if adaptive else None)
        ppo_decision_interval_s = 0.
        activation = _load_ga2ad(config.ga2ad_dir, 'asm') if adaptive else None
        print(f'[nanhu stage2] Qwen residual PPO on every physics tick ({scenario_path})')
    else:
        module = _load_ga2ad(config.ga2ad_dir, 'PPO')
        activation = _load_ga2ad(config.ga2ad_dir, 'asm')
        module.device = torch.device('cpu')
        ppo = module.PPO(STATE_SIZE, (CANDIDATES, len(ACCELERATIONS)),
                         config.actor_lr, config.critic_lr, .99, 4, .2, False)
        ppo_decision_interval_s = getattr(config, 'ppo_decision_interval_s', 0.)
        adversary = BackgroundAdversary(ppo, activation.activation_value,
            lambda value: activation.activation_flag(value, config.activation_lower, config.activation_upper),
            decision_interval_s=ppo_decision_interval_s)
    switcher = activation.AdaptiveSwitch(config.asm_threshold) if adaptive else None
    stage = _StageState(ppo, torch, cases, lag, switcher, reference_kl, ppo_decision_interval_s,
                        scenario=scenario, adversary=adversary)
    step = logger.step
    checkpoint = embodied.Checkpoint(embodied.Path(args.logdir) / 'checkpoint.ckpt', parallel=False)
    checkpoint.step = step
    checkpoint.agent = agent
    checkpoint.adversarial = stage
    if resumed:
        checkpoint.load(keys=['step', 'agent', 'adversarial'])
    elif reference_kl:
        source = embodied.Checkpoint()
        source.agent = SimpleNamespace(save=agent.save, load=agent.load_pretrained_with_reference)
        source.load(args.from_checkpoint, keys=['agent'])
        logger.add(agent.freeze_reference_policy(), prefix='stage2')
        print('[nanhu stage2] Froze the reference Actor from the Stage 1 checkpoint.')
    else:
        checkpoint.load(args.from_checkpoint, keys=['agent'])
    if reference_kl:
        agent.validate_stage2_reference()
    if ppo_decision_interval_s:
        print(f'[nanhu stage2] Background PPO decision interval: {ppo_decision_interval_s:g} s')

    driver = embodied.Driver(env)
    eval_driver = embodied.Driver(env) if eval_cases else None
    metrics = embodied.Metrics()
    should_train = embodied.when.Ratio(args.train_ratio / args.batch_steps)
    should_save = embodied.when.Every(args.save_every)
    dataset = None
    carry = None
    phase = None
    episode = None

    def on_step(transition, worker):
        nonlocal carry, dataset
        step.increment()
        if phase == 'ppo':
            return
        stage.train_steps += 1
        replay.add(transition, worker)
        if len(replay) < max(args.batch_steps, args.train_fill):
            return
        if dataset is None:
            dataset = agent.dataset(replay.dataset)
        for _ in range(should_train(stage.train_steps)):
            output, carry, stats = agent.train(next(dataset), carry)
            metrics.add(stats, prefix='train')
            if 'priority' in output:
                replay.prioritize(output['key'], output['priority'])

    def on_episode(trajectory, worker):
        nonlocal episode
        episode = dict(score=float(np.asarray(trajectory['reward']).sum()),
            cost=float(np.asarray(trajectory['cost']).sum()), length=len(trajectory['reward']) - 1,
            arrived=int(np.asarray(trajectory['arrive_dest']).any()))

    driver.on_step(on_step)
    driver.on_episode(on_episode)

    def evaluate():
        evaluation_step = int(step)
        rng = agent.rng
        agent.sync()
        env.call('begin_evaluation')
        evaluations = []
        try:
            for index, (scene_id, scene_seed) in enumerate(eval_cases):
                agent.rng = np.random.default_rng([scene_seed, scene_id])
                eval_driver.reset()
                env.call('prepare_stage2_episode', scene_id, scene_seed, None,
                         evaluation_step * len(eval_cases) + index)
                eval_driver(lambda obs, state: agent.policy(obs, state, mode='eval'), episodes=1)
                evaluations.append(env.call('get_episode_reason')[0])
        finally:
            agent.rng = rng
            env.call('end_evaluation')
        stage.last_eval_step = evaluation_step
        logger.add(dict(episodes=len(evaluations), arrive_rate=evaluations.count('goal') / len(evaluations),
                        collision_rate=evaluations.count('collision') / len(evaluations),
                        timeout_rate=evaluations.count('time_limit') / len(evaluations)), prefix='eval')
        logger.write()
        print(f'[nanhu stage2 eval] step={evaluation_step} scenes={len(evaluations)}')

    if eval_cases and args.eval_initial and stage.last_eval_step < 0 and int(step) == 0:
        evaluate()
    while int(step) < args.steps:
        warmup = adaptive and stage.episode < config.ppo_episodes
        if adaptive:
            phase = 'ppo' if warmup or switcher.phase == 'BV' else 'adversarial'
            scene_id, scene_seed = cases[stage.episode % len(cases)]
        else:
            phase, (scene_id, scene_seed) = episode_assignment(cases, stage.episode, config.ppo_episodes)
        adversary.begin_episode(train=phase == 'ppo')
        env.call('prepare_stage2_episode', scene_id, scene_seed,
                 None if phase == 'natural' else adversary, stage.episode)
        agent.sync()
        cycle = stage.episode // (config.ppo_episodes + 2)
        dual = bool(use_dual and phase != 'ppo' and (cycle + cycle // len(cases)) % 2)
        mode = 'eval' if phase == 'ppo' else 'train'
        driver(lambda obs, state: agent.policy(obs, state, mode=mode), episodes=1,
            lag=lag.lagrange_penalty, lag_p=lag.delta_p, lag_i=lag.pid_i, lag_d=lag.pid_d,
            dual_enabled=dual, dual_ratio=float(dual))
        if adaptive:
            contact = adversary.credited_contacts > 0
            if not warmup:
                switcher.end_episode(collision=contact, activated=contact)
            logger.add(dict(cr=switcher.cr, cc=switcher.cc, warmup=int(warmup), qualified_contact=int(contact),
                            next_is_ppo=int((warmup and stage.episode + 1 < config.ppo_episodes) or
                                            switcher.phase == 'BV')), prefix='stage2/asm')
        if phase == 'ppo':
            samples = sum(row.active for row in adversary.rows) if scenario else sum(ppo.buffer.active_masks)
            if (not adaptive or int(step) >= args.steps or
                    samples >= config.ppo_update_samples or
                    (warmup and stage.episode + 1 == config.ppo_episodes) or
                    (not warmup and switcher.phase == 'TV')):
                if scenario:
                    # Episode ends already carry their own terminal or timeout bootstrap.
                    logger.add(ppo.update(adversary.rows, 0.), prefix='ppo')
                    adversary.rows.clear()
                else:
                    logger.add(ppo.update(), prefix='ppo')
        elif args.use_cost and not dual:
            lag.pid_update(episode['cost'], int(step))
        stage.episode += 1
        logger.add(episode, prefix='episode')
        logger.add(dict(scene_id=scene_id, seed=scene_seed, is_ppo=int(phase == 'ppo'),
            is_adversarial=int(phase == 'adversarial'), use_dual=int(dual),
            active_steps=adversary.active_steps, credited_contacts=adversary.credited_contacts,
            ppo_decision_interval_s=ppo_decision_interval_s, ppo_decisions=adversary.decisions,
            ppo_active_decisions=adversary.active_decisions,
            opponent_return=adversary.return_), prefix='stage2')
        logger.add(metrics.result())
        logger.write()
        print(f'[nanhu stage2] episode={stage.episode} phase={phase} scene={scene_id} seed={scene_seed} '
              f'steps={episode["length"]} npc_commands={adversary.active_steps} arrived={episode["arrived"]}')
        if (eval_cases and args.eval_every > 0 and
                int(step) // args.eval_every > max(0, stage.last_eval_step) // args.eval_every):
            evaluate()
        if should_save(step) or int(step) >= args.steps:
            replay.save(wait=True)
            checkpoint.save()
