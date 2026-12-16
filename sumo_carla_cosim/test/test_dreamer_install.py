from pathlib import Path
import sys
import tempfile
import unittest

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))


class DreamerInstallTests(unittest.TestCase):
    def runtime_sources(self,root):
        import json
        edits=json.loads((BASE/'integrations/dreamer/shared_eval_edits.json').read_text(encoding='utf-8'))
        train_edits=[edit['old'] for edit in edits if edit['path']=='train.py']
        run_edits=[edit['old'] for edit in edits if edit['path']=='embodied/run/train_eval.py']
        train="CUSTOM = 123\nregistry = {\n    'sumo': 'embodied.envs.sumo:SumoEnv',\n}\ndef entry():\n"
        train+=train_edits[0]+"                danger_generation_enabled=False)\n"+train_edits[1]+'\n'
        run=root/'embodied/run';run.mkdir(parents=True)
        (run/'train_eval.py').write_text('def entry():\n'+'\n'.join(run_edits)+'\n',encoding='utf-8')
        core=root/'embodied/core';core.mkdir(parents=True)
        parallel=(BASE/'integrations/dreamer/embodied/core/parallel.py').read_text(encoding='utf-8')
        for edit in reversed(edits):
            if edit['path']=='embodied/core/parallel.py':parallel=parallel.replace(edit['new'],edit['old'],1)
        (core/'parallel.py').write_text(parallel,encoding='utf-8')
        return train

    def test_targeted_install_preserves_custom_content_and_is_idempotent(self):
        from install_dreamer_env import install
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'embodied/envs').mkdir(parents=True)
            train=self.runtime_sources(root)
            config='defaults:\n  custom: 123\n  env:\n    sumo:\n      repeat: 1\n'
            (root/'train.py').write_text(train,encoding='utf-8');(root/'configs.yaml').write_text(config,encoding='utf-8')
            result=install(root)
            self.assertTrue(result['backup'])
            self.assertEqual((Path(result['backup'])/'train.py').read_text(encoding='utf-8'),train)
            self.assertIn('CUSTOM = 123',(root/'train.py').read_text())
            self.assertIn('  custom: 123',(root/'configs.yaml').read_text())
            again=install(root)
            self.assertEqual(again['changed'],[])
            self.assertEqual((root/'train.py').read_text().count("'cosim':"),1)
            self.assertIn('  envs.amount: 2',(root/'configs.yaml').read_text())
            self.assertIn('  run.eval_reuse_train: True',(root/'configs.yaml').read_text())
            self.assertIn('  run.policy_timing: True',(root/'configs.yaml').read_text())
            self.assertIn('from .shared_eval import make_drivers',(root/'embodied/run/train_eval.py').read_text())
            self.assertTrue((root/'embodied/run/shared_eval.py').is_file())

    def test_upgrade_old_nanhu_preset_and_backup_runtime(self):
        from install_dreamer_env import install,PRESET
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'embodied/envs').mkdir(parents=True)
            train=self.runtime_sources(root)
            (root/'train.py').write_text(train,encoding='utf-8')
            old=PRESET.replace('  envs.amount: 2','  envs.amount: 1').replace('  run.eval_reuse_train: True\n','').replace('  run.policy_timing: True\n','')
            config='defaults:\n  run:\n    eval_initial: False\n  env:\n    sumo:\n      repeat: 1\n'+old
            (root/'configs.yaml').write_text(config,encoding='utf-8')
            run=(root/'embodied/run/train_eval.py').read_bytes()
            result=install(root)
            self.assertEqual((Path(result['backup'])/'embodied/run/train_eval.py').read_bytes(),run)
            self.assertIn('  envs.amount: 2',(root/'configs.yaml').read_text())
            self.assertIn('    eval_reuse_train: False',(root/'configs.yaml').read_text())
            self.assertIn('    policy_timing: False',(root/'configs.yaml').read_text())
            self.assertIn('  run.policy_timing: True',(root/'configs.yaml').read_text())
            self.assertEqual(install(root)['changed'],[])

    def test_unrecognized_runtime_is_rejected_before_any_write(self):
        from install_dreamer_env import install
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'embodied/envs').mkdir(parents=True)
            train=self.runtime_sources(root)
            (root/'train.py').write_text(train,encoding='utf-8')
            config='defaults:\n  env:\n    sumo:\n      repeat: 1\n'
            (root/'configs.yaml').write_text(config,encoding='utf-8')
            (root/'embodied/run/train_eval.py').write_text('CUSTOM_RUNTIME = True\n')
            with self.assertRaises(ValueError):install(root)
            self.assertEqual((root/'train.py').read_text(),train)
            self.assertEqual((root/'configs.yaml').read_text(),config)

    def test_conflicting_registry_is_rejected_before_any_write(self):
        from install_dreamer_env import install
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'embodied/envs').mkdir(parents=True)
            code="registry = {\n 'cosim': 'another.module:Env',\n 'sumo': 'old:Env'\n}\n"
            (root/'train.py').write_text(code);(root/'configs.yaml').write_text('defaults: {}')
            with self.assertRaises(ValueError):install(root)
            self.assertEqual((root/'train.py').read_text(),code)
