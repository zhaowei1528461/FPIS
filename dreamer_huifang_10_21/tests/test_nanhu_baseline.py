import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import embodied
from embodied.run.nanhu_baseline import evaluate


class BaselineTests(unittest.TestCase):
    def test_exact_sweep_resume_and_holdout_collision_exclusion(self):
        scenes = [dict(scene_id=i, seed=100+i, stage='medium', route_case='test') for i in range(1, 6)]
        scenes.append(dict(scene_id=6, seed=106, stage='evaluation', route_case='RB-01'))

        class Env:
            act_space = dict(action=embodied.Space(np.float32, (1,), -1., 1.), reset=embodied.Space(bool))
            obs_space = dict(is_first=embodied.Space(bool))
            def __len__(self): return 0
            def get_baseline_scenes(self): return scenes
            def prepare_stage2_episode(self, scene, seed, opponent, index):
                assert opponent is None
                visited.append((scene, seed, index))
                self.info = dict(scene_id=scene, seed=seed, reason='collision', backend='carla')
            def step(self, action):
                first = bool(action['reset'])
                return dict(is_first=first, is_last=not first, is_terminal=not first,
                            reward=0. if first else -1., cost=0. if first else 1.)

        class Agent:
            def save(self): return 3
            def load(self, state): self.state = state
            def policy(self, obs, state, mode):
                assert mode == 'eval' and self.state == 3
                return dict(action=np.zeros((1, 1), np.float32)), None

        visited = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'first.ckpt'
            checkpoint = embodied.Checkpoint(model, parallel=False)
            checkpoint.agent = Agent()
            checkpoint.save()
            args = NS(from_checkpoint=str(model))
            options = NS(output_dir=str(root / 'eval'), start_scene=1, stop_scene=0,
                         config_identity=dict(config_file='nanhu.json', dashboard=False))
            logger = embodied.Logger(embodied.Counter(), [lambda _: None])
            evaluate(Agent(), Env(), logger, args, options)
            identity_path = root / 'eval' / 'evaluation_identity.json'
            identity = json.loads(identity_path.read_text(encoding='utf-8'))
            identity['config'].update(dashboard=False, dashboard_port=8765, open_browser=False)
            identity_path.write_text(json.dumps(identity), encoding='utf-8')
            journal = root / 'eval' / 'baseline_scenes.jsonl'
            first_two = journal.read_text(encoding='utf-8').splitlines()[:2]
            journal.write_text('\n'.join(first_two) + '\n', encoding='utf-8')
            del visited[2:]
            options.config_identity.update(dashboard=True, dashboard_port=8766, open_browser=False)
            evaluate(Agent(), Env(), logger, args, options)
            self.assertEqual(visited, [(i, 100+i, i-1) for i in range(1, 7)])
            options.config_identity['config_file'] = 'other.json'
            with self.assertRaisesRegex(ValueError,'different checkpoint, config or scene list'):
                evaluate(Agent(), Env(), logger, args, options)
            lines = (root / 'eval' / 'stage2_failure_cases.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(line)['scene_id'] for line in lines], [1, 2, 3, 4])
            held = (root / 'eval' / 'holdout_cases.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(line)['scene_id'] for line in held], [5, 6])
            summary = json.loads((root / 'eval' / 'baseline_summary.json').read_text())
            self.assertEqual(summary['all']['collision'], 6)


if __name__ == '__main__':
    unittest.main()
