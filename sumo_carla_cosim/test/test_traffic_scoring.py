import json
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from score_traffic import evaluate, evidence, prompt_for, validate_score


def abstain(*args):
    return dict(priority=0, type_id=-1, reason='证据不足')


class TrafficScoringTests(unittest.TestCase):
    def setUp(self):
        self.scenes = [json.loads(s) for s in (BASE / 'scenes.jsonl').read_text().splitlines()]
        self.scene = self.scenes[4]
        self.row = dict(scene=self.scene, style='保守且主动让行', model='qwen2.5:3b')

    def test_motion_facts_exclude_ids_and_nonclosing_or_displaced_ttc(self):
        car19, car8 = self.scene['vehicles'][:2]
        side = evidence(self.scene, car19)
        self.assertEqual(side['position'], '右前方')
        self.assertIsNone(side['ttc_s'])
        self.assertEqual(evidence(self.scene, car8)['ttc_s'], 2.24)
        self.assertIsNone(evidence(self.scenes[0], self.scenes[0]['vehicles'][0])['ttc_s'])
        prompt = prompt_for(side, self.row['style'])
        self.assertIn('右前方', prompt)
        self.assertIn('主动让行', prompt)
        self.assertNotIn('vehicle_id', prompt)
        self.assertNotIn('scene_id', prompt)

    def test_unique_highest_score_is_mapped_back_to_id_in_both_orders(self):
        calls = []
        def respond(prompt, *args):
            calls.append(prompt)
            if '2.24 秒' in prompt:
                return dict(priority=3, type_id=0, reason='纵向净距缩小')
            return abstain()
        result = evaluate(self.row, 3, check_order=True, request=respond)
        self.assertEqual(result['label']['vehicle_id'], 8)
        self.assertEqual(result['status'], 'candidate')
        self.assertEqual(len(calls), 12)
        self.assertEqual(calls[:6], calls[6:][::-1])
        self.assertTrue(result['same_choice'])

    def test_ties_abstention_and_contradictions_do_not_produce_a_label(self):
        def tie(*args):
            return dict(priority=2, type_id=1, reason='侧向')
        def contradiction(prompt, *args):
            return tie() if '2.24 秒' in prompt else abstain()
        for answer, expected in [(tie, 'tie'), (abstain, 'abstain'), (contradiction, 'review')]:
            result = evaluate(self.row, 3, request=answer)
            self.assertEqual(result['status'], expected)
            self.assertNotIn('label', result)

    def test_order_disagreement_rejects_label_even_if_first_result_was_valid(self):
        replies = iter([abstain(), dict(priority=3, type_id=0, reason='追尾')] + [abstain()] * 10)
        result = evaluate(self.row, 3, check_order=True, request=lambda *args: next(replies))
        self.assertEqual(result['status'], 'unstable')
        self.assertNotIn('label', result)

    def test_malformed_score_is_not_coerced_to_a_label(self):
        for changes in [dict(priority=True), dict(priority=4), dict(type_id=0),
                        dict(priority=2), dict(type_id='0'), dict(reason='')]:
            with self.assertRaises(ValueError):
                validate_score(dict(abstain(), **changes))
