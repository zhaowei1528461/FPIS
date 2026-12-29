import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Stage 2 requires PyTorch')
class StageTwoTests(unittest.TestCase):
    def test_residual_controller_with_interrupted_adaptive_batch(self):
        import embodied
        from embodied.run.nanhu_adversarial import train_adversarial
        import torch
        cosim = PROJECT.parent / 'sumo_carla_cosim'
        sys.path.insert(0, str(cosim))
        self.addCleanup(sys.path.remove, str(cosim))
        from python_onsite.models import EgoState, Obstacle
        from python_onsite.simulation_session import SimulationFrame

        class Env:
            act_space = dict(action=embodied.Space(np.float32, (1,), -1., 1.), reset=embodied.Space(bool))
            stop_before = None

            def __len__(self):
                return 1

            def call(self, name, scene, seed, adversary, index):
                assert name == 'prepare_stage2_episode'
                if index == self.stop_before:
                    raise InterruptedError
                self.npc = adversary
                self.info = dict(scene_id=scene, seed=seed, episode=index + 1,
                                 stage='challenge', route_case='test', station_m=0.)

            def step(self, action):
                first = bool(action['reset'][0])
                if self.npc and first:
                    self.npc.on_scenario_reset(self.info, NS(points=[dict(lane_key='a', s=0.)]),
                                               NS(successors={}), .1, 1)
                elif self.npc:
                    session = NS(set_background_style=lambda *x: True, natural_acceleration=lambda i: .2,
                                 command_background_acceleration=lambda *x: True,
                                 release_background=lambda i: None, background_contact=lambda *x: False)
                    cars = [Obstacle(i, i + 3., 0., 0., 2., 4.5, 1.8) for i in (8, 12)]
                    ego = EgoState(0., 0., 0., 3.)
                    self.npc.before_step(SimulationFrame(ego, cars, 0, 0.), session)
                    self.npc.after_transition(SimulationFrame(ego, cars, 1, .1), session, True, False,
                                              'goal', dict(station=.3, min_ttc_s=None))
                return dict(is_first=np.array([first]), is_last=np.array([not first]),
                            is_terminal=np.array([not first]), arrive_dest=np.array([not first]),
                            reward=np.array([0.]), cost=np.array([0.]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank = root / 'cases.jsonl'
            bank.write_text(json.dumps(dict(scene_id=401, seed=32, reason='collision')), encoding='utf8')
            scenario = root / 'scenario.json'
            cfg = json.loads((cosim / 'examples/qwen_residual.json').read_text(encoding='utf8'))
            cfg['planner']['mode'] = 'offline'
            cfg['interaction']['warmup_steps'] = 0
            cfg['network'] = dict(width=16, heads=2, layers=1)
            cfg['ppo']['epochs'] = 1
            scenario.write_text(json.dumps(cfg), encoding='utf8')
            # The residual path needs only ASM for adaptive switching.
            (root / 'asm.py').write_bytes((PROJECT.parent / 'ga2ad_stage2/asm.py').read_bytes())
            config = NS(failure_logs=str(bank), scenario_config=str(scenario), ga2ad_dir=str(root),
                        switching='adaptive', ppo_episodes=2, ppo_update_samples=100,
                        asm_threshold=.5, ppo_decision_interval_s=1.)
            agent = NS(save=lambda: {}, load=lambda data: None, sync=lambda: None,
                       policy=lambda obs, state, mode: (dict(action=np.zeros((1, 1), np.float32)), None))
            baseline = embodied.Checkpoint(root / 'stage1.ckpt', parallel=False)
            baseline.agent = agent
            baseline.save()
            lag = NS(lagrange_penalty=0., delta_p=0., pid_i=0., pid_d=0.)

            def run(name, *, resume=False, stop=None):
                output = root / name
                output.mkdir(exist_ok=True)
                env, logs = Env(), []
                env.stop_before = stop
                args = NS(logdir=str(output), from_checkpoint=str(root / 'stage1.ckpt'),
                          steps=6, save_every=2, batch_steps=1, train_fill=100, train_ratio=0., use_cost=False)
                logger = embodied.Logger(embodied.Counter(), [logs.extend])
                replay = embodied.replay.Uniform(1, 100, output / 'replay')
                train_adversarial(agent, env, replay, logger, args, lag, config=config,
                                  seed=42, use_dual=False, resumed=resume)
                return logs

            with self.assertRaises(InterruptedError):
                run('resume', stop=1)
            torch.rand(100)
            logs = run('resume', resume=True)
            self.assertEqual([v for _, k, v in logs if k == 'ppo/active'], [2])
            self.assertEqual([v for _, k, v in logs if k == 'ppo/optimizer_steps'], [1])
            self.assertEqual([v for _, k, v in logs if k == 'stage2/ppo_decision_interval_s'], [0., 0.])
            run('continuous')
            for filename in ('plans.jsonl', 'interaction_steps.jsonl'):
                self.assertEqual((root / 'resume' / filename).read_bytes(),
                                 (root / 'continuous' / filename).read_bytes())
            cfg['interaction']['residual_scale'] = .25
            scenario.write_text(json.dumps(cfg), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'original background policy'):
                run('resume', resume=True)
            config.switching, config.ga2ad_dir, config.ppo_episodes = 'fixed', '', 1
            logs = run('fixed')
            self.assertEqual([v for _, k, v in logs if k == 'stage2/active_steps'], [1, 0, 1])

    def test_real_ppo_with_fake_simulator_and_checkpoint_resume(self):
        import embodied
        from embodied.run.nanhu_adversarial import train_adversarial

        class Env:
            act_space = dict(action=embodied.Space(np.float32, (1,), -1., 1.), reset=embodied.Space(bool))
            resets = 0
            evaluating = False
            evaluations = 0
            contacts = None

            def __len__(self): return 1

            def call(self, name, *params):
                if name == 'begin_evaluation':
                    self.evaluating = True
                    return
                if name == 'end_evaluation':
                    self.evaluating = False
                    return
                if name == 'get_episode_reason':
                    return ['goal']
                scene, seed, npc, episode_index = params
                self.adversary = npc
                assert name == 'prepare_stage2_episode'
                if self.evaluating:
                    assert (scene, seed, npc) == (271, 312, None)
                    return
                assert (scene, seed) == (270, 311)
                assert episode_index == self.resets

            def step(self, action):
                first = bool(action['reset'][0])
                if first and self.evaluating:
                    self.evaluations += 1
                elif first:
                    self.resets += 1
                elif self.adversary:
                    ego = NS(x=0., y=0., yaw=0., vx=6., length=4.5, width=1.8)
                    npcs = [NS(id=i, x=6., y=0., yaw=0., speed=4., acceleration=0.,
                               length=4.5, width=1.8) for i in range(6)]
                    frame = NS(ego=ego, obstacles=npcs, collision=True, sim_time=0.)
                    session = NS(command_background_acceleration=lambda *x: True,
                                 background_contact=lambda *x: self.contacts is None or self.resets in self.contacts)
                    self.adversary.before_step(frame, session)
                    self.adversary.after_step(frame, session, done=True)
                return dict(is_first=np.array([first]), is_last=np.array([not first]),
                            is_terminal=np.array([not first]), arrive_dest=np.array([False]),
                            reward=np.array([0. if first else -1.]), cost=np.array([0. if first else 1.]))

        class Agent:
            def __init__(self):
                self.updates = 0
                self.rng = np.random.default_rng(0)
                self.reference = None
                self.freeze_calls = 0
            def save(self): return dict(updates=self.updates, reference=self.reference)
            def load(self, data):
                self.updates, self.reference = data['updates'], data['reference']
            def load_pretrained_with_reference(self, data):
                self.load(data)
                self.reference = None
            def freeze_reference_policy(self):
                self.reference = self.updates
                self.freeze_calls += 1
                return {'reference_policy_frozen': 1.}
            def validate_stage2_reference(self):
                assert self.reference == 0, self.reference
            def sync(self): pass
            def policy(self, obs, state, mode): return dict(action=np.zeros((1, 1), np.float32)), None
            def dataset(self, generator): return generator()
            def train(self, data, carry):
                self.updates += 1
                return {}, None, {'updates': self.updates}

        root = PROJECT.parent
        ga2ad = root / '对抗的版本' / 'MoMingQimio-GA2AD-c3c420a'
        if not ga2ad.is_dir():
            ga2ad = root / 'ga2ad_stage2'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            bank = directory / 'cases.jsonl'
            bank.write_text(json.dumps(dict(scene_id=270, seed=311, reason='collision')), encoding='utf-8')
            holdout = directory / 'holdout.jsonl'
            holdout.write_text(json.dumps(dict(scene_id=271, seed=312, split='holdout')), encoding='utf-8')
            baseline = directory / 'baseline.ckpt'
            agent = Agent()
            checkpoint = embodied.Checkpoint(baseline, parallel=False)
            checkpoint.agent = agent
            checkpoint.save()
            replay = embodied.replay.Uniform(1, 100, directory / 'replay')
            env, rows = Env(), []
            logger = embodied.Logger(embodied.Counter(), [rows.extend])
            lag = NS(lagrange_penalty=0., delta_p=0., pid_i=0., pid_d=0.)
            args = NS(steps=6, from_checkpoint=str(baseline), logdir=str(directory), save_every=100,
                      batch_steps=1, train_fill=0, train_ratio=1., use_cost=False,
                      eval_every=4, eval_eps=1, eval_initial=False)
            config = NS(failure_logs=str(bank), ppo_episodes=1, ga2ad_dir=str(ga2ad),
                        activation_lower=.05, activation_upper=.9, actor_lr=.0003, critic_lr=.001,
                        eval_cases=str(holdout))
            train_adversarial(agent, env, replay, logger, args, lag, config=config,
                              seed=0, use_dual=False, resumed=False)
            self.assertEqual(env.resets, 3)
            self.assertEqual(env.evaluations, 1)
            self.assertEqual([int(value) for _, name, value in rows if name == 'eval/episodes'], [1])
            self.assertEqual([int(value) for _, name, value in rows if name == 'ppo/optimizer_steps'], [4])
            self.assertEqual(len(replay), 4)
            self.assertEqual(agent.updates, 4)
            args.steps = 8
            resumed_agent = Agent()
            resumed_replay = embodied.replay.Uniform(1, 100, directory / 'replay')
            train_adversarial(resumed_agent, env, resumed_replay, logger, args, lag, config=config,
                              seed=0, use_dual=False, resumed=True)
            self.assertEqual(resumed_agent.updates, 4)
            self.assertEqual(int(logger.step), 8)
            self.assertEqual(env.resets, 4)
            self.assertEqual(env.evaluations, 2)

            config.reference_kl_enabled = True
            with self.assertRaisesRegex(ValueError, 'original reference KL setting'):
                train_adversarial(Agent(), env, resumed_replay, logger, args, lag, config=config,
                                  seed=0, use_dual=False, resumed=True)

            adaptive = directory / 'adaptive'
            adaptive.mkdir()
            args.logdir = str(adaptive)
            args.steps = 6
            args.save_every = 2
            config.eval_cases = ''
            config.switching = 'adaptive'
            config.asm_threshold = .5
            config.ppo_decision_interval_s = 1.
            config.ppo_update_samples = 1000
            adaptive_env, adaptive_agent, adaptive_rows = Env(), Agent(), []
            adaptive_env.contacts = {3, 4}
            stage_replay = embodied.replay.Uniform(1, 100, adaptive / 'replay')
            adaptive_logger = embodied.Logger(embodied.Counter(), [adaptive_rows.extend])
            train_adversarial(adaptive_agent, adaptive_env, stage_replay, adaptive_logger, args, lag,
                              config=config, seed=0, use_dual=False, resumed=False)
            self.assertEqual(adaptive_agent.freeze_calls, 1)
            self.assertEqual(adaptive_agent.reference, 0)
            args.steps = 10
            adaptive_agent = Agent()
            stage_replay = embodied.replay.Uniform(1, 100, adaptive / 'replay')
            train_adversarial(adaptive_agent, adaptive_env, stage_replay, adaptive_logger, args, lag,
                              config=config, seed=0, use_dual=False, resumed=True)
            self.assertEqual([int(value) for _, key, value in adaptive_rows if key == 'stage2/is_ppo'],
                             [1, 0, 0, 1, 0])
            self.assertEqual([int(value) for _, key, value in adaptive_rows if key == 'stage2/is_adversarial'],
                             [0, 1, 1, 0, 1])
            self.assertEqual([int(value) for _, key, value in adaptive_rows if key == 'ppo/optimizer_steps'], [4, 4])
            self.assertEqual([value for _, key, value in adaptive_rows
                              if key == 'stage2/ppo_decision_interval_s'], [1.] * 5)
            self.assertEqual(adaptive_agent.updates, 6)
            self.assertEqual(adaptive_agent.freeze_calls, 0)
            self.assertEqual(adaptive_agent.reference, 0)
            self.assertEqual(len(stage_replay), 6)

            config.ppo_decision_interval_s = 0.
            with self.assertRaisesRegex(ValueError, 'original PPO decision interval'):
                train_adversarial(Agent(), adaptive_env, stage_replay, adaptive_logger, args, lag,
                                  config=config, seed=0, use_dual=False, resumed=True)


if __name__ == '__main__':
    unittest.main()
