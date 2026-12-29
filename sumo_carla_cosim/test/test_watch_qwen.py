import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def example():
    return dict(episode=2, frame=104, source='ollama', plan_index=2,
                request=dict(input=dict(scene_id=401, vehicles=[
                    dict(vehicle_id=i, x=i, y=-2) for i in (8, 12, 23)]), rejected=[]),
                events=[[4, 12], [5, 8]], plan=dict(scene_id=401, target_weakness='gap_selection', actors=[
                    dict(vehicle_id=12, style='conservative', mission='yield', trigger='close_gap',
                         intensity=.6, ppo_control=True),
                    dict(vehicle_id=23, style='passive', mission='natural_driving', ppo_control=False),
                    dict(vehicle_id=8, style='aggressive', mission='pass_first', trigger='immediate',
                         intensity=.8, ppo_control=True)]))


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('watch_qwen'), 'Missing read-only plan viewer')
        import watch_qwen
        self.viewer = watch_qwen

    def test_follow_steps_replay_and_never_cross_episode_or_plan(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'plans.jsonl'
            steps = path.with_name('steps.jsonl')
            path.write_text(json.dumps(example()) + '\n')
            timeline = self.viewer.Timeline(path)
            self.assertIn('规划快照', timeline.packet()['html'])
            tick = dict(episode=2, plan_index=2, source_frame=104, step=70, scene_id=401,
                        vehicles=[dict(vehicle_id=12, x=7, y=0)], actor_id=12, active=True,
                        planned_actor=12, action=.23, requested_acceleration=.53)
            steps.write_text(json.dumps(tick) + '\n' + '{"step":')
            first = timeline.packet()
            self.assertEqual(first['count'], 1)
            self.assertIn('PPO 正在控制 #12', first['html'])
            tick.update(step=71, source_frame=105, vehicles=[dict(vehicle_id=12, x=2, y=0)],
                        actor_id=None, planned_actor=8, active=False)
            with steps.open('a') as out:
                out.write('71,' + json.dumps(tick)[1:] + '\n')
            second = timeline.packet()
            self.assertEqual(second['count'], 2)
            self.assertIn('等待 #8', second['html'])
            self.assertIn('源帧 105', second['html'])
            self.assertNotEqual(first['html'].split('<svg')[1], second['html'].split('<svg')[1])
            self.assertEqual(timeline.packet(at=1)['html'], first['html'])
            self.assertIn('规划快照', timeline.packet(plan=1)['html'])
            with steps.open('a') as out:
                out.write(json.dumps(dict(tick, episode=3, plan_index=0, source_frame=0,
                                          planned_actor=None, vehicles=[])) + '\n')
            self.assertNotIn('抢先通行', timeline.packet()['html'])
            with steps.open('a') as out:
                out.write(json.dumps(dict(tick, plan_index=3)) + '\n')
            self.assertNotIn('抢先通行', timeline.packet()['html'])
            with path.open('a') as out:
                out.write(json.dumps(dict(episode=2, plan_index=3, frame=105, source='skipped')) + '\n')
            self.assertIn('已跳过', timeline.packet()['html'])
            self.assertIn('PPO 正在控制 #12', timeline.packet(at=1)['html'])

    def test_old_steps_use_explicitly_labeled_snapshot(self):
        row = example()
        page = self.viewer.render(row, dict(step=3, episode=2, source_frame=112, active=False))
        self.assertIn('旧日志', page)
        self.assertIn('源帧 112', page)
        self.assertIn('规划快照', page)

    def test_follows_partial_lines_and_skipped_plans_without_stale_actors(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'plans.jsonl'
            log = self.viewer.PlanLog(path)
            self.assertEqual(log.poll(), [])
            raw = json.dumps(example())
            path.write_text(raw[:50], encoding='utf8')
            self.assertEqual(log.poll(), [])
            with path.open('a', encoding='utf8') as stream:
                stream.write(raw[50:] + '\n')
            self.assertEqual(log.poll(), [example()])
            self.assertEqual(log.poll(), [])
            with path.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(source='skipped', error='<bad>', frame=110)) + '\n')
            fragment = self.viewer.render(log.poll()[0])
            self.assertIn('跳过', fragment)
            self.assertNotIn('抢先通行', fragment)
            self.assertIn('&lt;bad&gt;', fragment)

    def test_renders_plan_order_natural_drivers_and_source(self):
        row = example()
        page = self.viewer.render(row)
        self.assertIn('401', page)
        self.assertIn('104', page)
        self.assertIn('0.60', page)
        self.assertLess(page.index('主动让行'), page.index('抢先通行'))
        self.assertIn('自然驾驶', page)
        self.assertIn('Qwen', page)
        self.assertIn('<svg', page)
        row['source'] = 'fallback'
        self.assertIn('回退', self.viewer.render(row))
        row['source'] = 'offline'
        self.assertIn('离线', self.viewer.render(row))
