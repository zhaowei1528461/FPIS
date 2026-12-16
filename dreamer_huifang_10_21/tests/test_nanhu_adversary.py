import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'embodied/envs'))
from nanhu_adversary import BackgroundAdversary, episode_assignment, load_cases


class NanhuAdversaryTests(unittest.TestCase):
    def test_failure_cases_and_schedule(self):
        rows = [dict(scene_id=270, seed=311, reason='collision', stage='medium'),
                dict(scene_id=272, seed=313, reason='collision', stage='medium'),
                dict(scene_id=271, seed=312, reason='goal', stage='medium'),
                dict(scene_id=100, seed=141, reason='collision', stage='warmup')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episodes.jsonl'
            path.write_text('\n'.join(map(json.dumps, rows + rows)), encoding='utf-8')
            cases = load_cases(path)
        self.assertEqual(cases, [(270, 311), (272, 313)])
        self.assertEqual([episode_assignment(cases, i, 2) for i in range(5)], [
            ('ppo', cases[0]), ('ppo', cases[1]), ('natural', cases[0]),
            ('adversarial', cases[0]), ('ppo', cases[1])])

    def test_training_records_only_eligible_controls_and_collision_credit(self):
        class Policy:
            def __init__(self): self.rows = []
            def select_action(self, state): return [0, 0], 0., 0.
            def record(self, *sample, active): self.rows.append((sample, active))
        ppo = Policy()
        controller = BackgroundAdversary(ppo, lambda risk, total: risk, lambda risk: risk > .1)
        calls = []
        session = SimpleNamespace(command_background_acceleration=lambda actor, accel: (
            calls.append((actor, accel)) or True), background_contact=lambda actor, frame: actor == 7)
        ego = SimpleNamespace(x=0., y=0., yaw=0., vx=6., length=4.5, width=1.8)
        lead = SimpleNamespace(id=7, x=6., y=0., yaw=0., speed=4., acceleration=0., length=4.5, width=1.8)
        source = SimpleNamespace(ego=ego, obstacles=[lead], collision=False)
        collision = SimpleNamespace(ego=ego, obstacles=[lead], collision=True)
        controller.begin_episode(train=True)
        controller.before_step(source, session)
        controller.after_step(collision, session, done=True)
        self.assertEqual(calls, [(7, -1.5)])
        self.assertTrue(ppo.rows[-1][1])
        self.assertGreater(ppo.rows[-1][0][4], 10.)
        controller.begin_episode(train=False)
        controller.before_step(source, session)
        controller.after_step(collision, session, done=True)
        self.assertEqual(len(ppo.rows), 1)
        controller.begin_episode(train=True)
        empty = SimpleNamespace(ego=ego, obstacles=[], collision=False)
        controller.before_step(empty, session)
        controller.after_step(empty, session, done=True)
        self.assertFalse(ppo.rows[-1][1])

    def test_one_second_keeps_actor_id_and_records_one_transition(self):
        commands, selections, rows = [], [], []

        def select(state):
            selections.append(state)
            return [0, len(selections) - 1], 0., 0.

        ppo = SimpleNamespace(select_action=select,
                              record=lambda *sample, active: rows.append((sample, active)))
        controller = BackgroundAdversary(ppo, lambda risk, total: risk, lambda risk: risk > .1,
                                         decision_interval_s=1.)
        session = SimpleNamespace(command_background_acceleration=lambda actor, accel: (
            commands.append((actor, accel)) or True), background_contact=lambda actor, frame: actor == 8)
        ego = SimpleNamespace(x=0., y=0., yaw=0., vx=6., length=4.5, width=1.8)
        lead = SimpleNamespace(id=7, x=6., y=0., yaw=0., speed=4., acceleration=0., length=4.5, width=1.8)
        nearer = SimpleNamespace(**{**vars(lead), 'id': 8, 'x': 5.})

        def frame(tick, collision=False):
            return SimpleNamespace(ego=ego, obstacles=[lead, nearer] if tick else [lead],
                                   sim_time=12.3 + tick * .1, collision=collision)

        controller.begin_episode(train=True)
        for tick in range(12):
            terminal = tick == 11
            controller.before_step(frame(tick), session)
            controller.after_step(frame(tick + 1, collision=terminal), session, done=terminal)
            self.assertEqual(len(rows), 0 if tick < 9 else 1 if tick < 11 else 2)

        self.assertEqual(len(selections), 2)
        self.assertEqual(commands, [(7, -1.5)] * 10 + [(8, -.5)] * 2)
        self.assertEqual([(sample[4], sample[5], active) for sample, active in rows],
                         [(5., False, True), (21., True, True)])
        self.assertEqual(controller.active_steps, 12)
        self.assertEqual(controller.credited_contacts, 1)
        self.assertEqual(controller.return_, 26.)


if __name__ == '__main__':
    unittest.main()
