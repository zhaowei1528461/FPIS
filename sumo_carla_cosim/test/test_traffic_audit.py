import json
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from audit_traffic import audit, reverse_trial, summarize


class TrafficAuditTests(unittest.TestCase):
    def setUp(self):
        samples = (BASE / 'scenes.jsonl').read_text(encoding='utf8').splitlines()
        choices = [(8, 1, '车在左侧'), (8, 1, '侧向冲突'), (19, 1, '追尾'),
                   (19, 1, '在左侧突然加速'), (19, 0, '在同一条车道上')]
        self.rows = [dict(scene=json.loads(text), model='qwen2.5:3b', style='保守',
                          label=dict(vehicle_id=actor, type_id=kind, reason=reason))
                     for text, (actor, kind, reason) in zip(samples, choices)]

    def test_pasted_labels_fail_motion_consistency_despite_valid_json(self):
        reports = [audit(row) for row in self.rows]
        self.assertEqual(summarize(reports)['first_choices'], 5)
        self.assertEqual(summarize(reports)['review'], 5)
        self.assertIn('side_unsubstantiated', reports[0]['flags'])
        self.assertIn('type_reason_mismatch', reports[2]['flags'])
        self.assertIn('lateral_separation', reports[4]['flags'])
        self.assertIsNone(reports[0]['front']['ttc_s'])
        self.assertEqual(reports[4]['front']['vehicle_id'], 8)
        self.assertAlmostEqual(reports[4]['front']['gap_m'], 9.6976)
        self.assertAlmostEqual(reports[4]['front']['ttc_s'], 2.24, places=2)

    def test_first_position_is_not_itself_an_error_and_lateral_closing_is_allowed(self):
        row = self.rows[4]
        row['label'] = dict(vehicle_id=19, type_id=2, reason='从右侧靠近')
        row['scene']['vehicles'][0]['vy'] = 2.0
        self.assertEqual(audit(row)['flags'], [])
        row['label'] = dict(vehicle_id=8, type_id=0, reason='前车车速较低')
        self.assertEqual(audit(row)['flags'], [])

    def test_missing_or_failed_labels_never_count_as_valid(self):
        self.rows[0]['label']['type_id'] = '1'
        self.rows[1].pop('label')
        self.rows[1]['error'] = 'timeout'
        stats = summarize([audit(r) for r in self.rows])
        self.assertEqual((stats['valid'], stats['first_choices']), (3, 3))

    def test_reversed_prompt_preserves_original_schema_and_scene(self):
        row = self.rows[0]
        before = json.dumps(row)
        def reply(scene, style, model, timeout, *, schema_ids):
            self.assertEqual(schema_ids, [8, 19, 6, 5, 7])
            self.assertEqual([v['vehicle_id'] for v in scene['vehicles']], [7, 5, 6, 19, 8])
            return dict(vehicle_id=7, type_id=1, reason='侧向')
        trial = reverse_trial(row, 3, request=reply)
        self.assertEqual(json.dumps(row), before)
        self.assertFalse(trial['same_vehicle'])
        self.assertTrue(trial['new_first'])
