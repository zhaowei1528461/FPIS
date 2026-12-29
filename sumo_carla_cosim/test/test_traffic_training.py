import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from train_traffic_ppo import main


@unittest.skipUnless(os.environ.get('SUMO_HOME') or shutil.which('sumo'), 'requires SUMO')
class TrafficTrainingTests(unittest.TestCase):
    def test_rollout_update_checkpoint_and_deterministic_replay(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / 'train'
            args = ['--config', str(BASE / 'examples/traffic_ppo.json'), '--device', 'cpu']
            main(args + ['--steps', '24', '--rollout-steps', '12', '--output', str(run),
                         '--export-scenes-every', '10'])
            read = lambda p: [json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]
            steps = read(run / 'steps.jsonl')
            self.assertEqual(len(steps), 24)
            summary = json.loads((run / 'summary.json').read_text(encoding='utf8'))
            self.assertEqual(summary['collisions'], sum(s['reason'] == 'collision' for s in steps))
            self.assertEqual(summary['credited_contacts'], sum(s['contact'] for s in steps))
            self.assertEqual([r['history_frames'] for r in steps[19:22]], [20, 21, 21])
            self.assertTrue(all(step['actor_id'] in step['actor_ids'] for step in steps))
            self.assertTrue(any(abs(step['measured_acceleration']) > .01 for step in steps))
            self.assertTrue(all(step['frame'] == step['source_frame'] + 1 for step in steps))
            scenes = read(run / 'scenes.jsonl')
            self.assertEqual([s['source_frame'] for s in scenes], [0, 10, 20])
            self.assertEqual(scenes[0]['ego']['vx'], 0.)
            self.assertEqual([c['vehicle_id'] for c in scenes[0]['vehicles']],
                             [actor for actor in steps[0]['actor_ids'] if actor >= 0])
            self.assertNotIn('reward', scenes[0])
            updates = read(run / 'updates.jsonl')
            self.assertEqual(len(updates), 2)
            self.assertGreater(updates[0]['optimizer_steps'], 0)
            self.assertGreater(updates[-1]['active'], 0)
            checkpoint = run / 'last.pt'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            self.assertEqual(saved['steps'], 24)
            self.assertTrue(saved['optimizer']['state'])
            actions = []
            for index in range(2):
                target = Path(tmp) / str(index)
                main(args + ['--steps', '3', '--checkpoint', str(checkpoint), '--eval',
                             '--output', str(target)])
                actions.append([(s['actor_id'], s['requested_acceleration'])
                                for s in read(target / 'steps.jsonl')])
                self.assertFalse((target / 'last.pt').exists())
            self.assertEqual(actions[0], actions[1])
