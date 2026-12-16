"""Failure-site recording must preserve the actual before-update inputs."""
from pathlib import Path
import importlib.util
import json
import pickle
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def helper():
    spec=importlib.util.spec_from_file_location('failure_under_test',ROOT/'numerical_failure.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class FailureBundleTests(unittest.TestCase):
    def save(self,folder,**kw):
        import embodied
        return helper().save_failure(folder,dict(variables={'actor/kernel':np.array([.25],np.float32)},
            batch={'state':np.zeros((2,3,31),np.float32)},carry={'x':np.array([1.])},rng=np.array([1,2],np.uint32)),
            config={'jax':{'precision':'float32'}},obs_space={'state':embodied.Space(np.float32,(31,))},
            act_space={'action':embodied.Space(np.float32,(1,),-1,1)},update=5918,
            error='actor gradient nonfinite',source_root=ROOT,**kw)

    def test_roundtrip_includes_prng_and_pre_update_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.save(folder)
            with (path/'inputs.pkl').open('rb') as stream:data=pickle.load(stream)
            np.testing.assert_array_equal(data['variables']['actor/kernel'],[.25])
            np.testing.assert_array_equal(data['rng'],[1,2])
            meta=json.loads((path/'metadata.json').read_text())
            self.assertEqual(meta['update'],5918)
            self.assertEqual(meta['config']['jax']['precision'],'float32')
            self.assertEqual(meta['obs_space']['state']['shape'],[31])
            self.assertIn('jaxagent.py',meta['sources'])
            loaded,payload=helper().load_failure(path,ROOT)
            self.assertEqual(loaded['update'],5918)
            np.testing.assert_array_equal(payload['rng'],[1,2])

    def test_load_rejects_corrupt_payload_or_changed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.save(folder)
            meta=json.loads((path/'metadata.json').read_text())
            meta['sources']['agent.py']='incorrect'
            (path/'metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'Source files differ'):helper().load_failure(path,ROOT)
            helper().load_failure(path,ROOT,allow_source_change=True)
            with (path/'inputs.pkl').open('ab') as stream:stream.write(b'incomplete data')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                helper().load_failure(path,ROOT,allow_source_change=True)

    def test_load_requires_matching_versions_or_explicit_override(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.save(folder)
            meta=json.loads((path/'metadata.json').read_text());meta['versions']['jax']='99.0'
            (path/'metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'versions differ'):helper().load_failure(path,ROOT)
            helper().load_failure(path,ROOT,allow_version_mismatch=True)

    def test_records_device_environment_without_copying_arbitrary_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1','PRIVATE_TOKEN':'do not record'}):
                path=self.save(folder)
            meta=json.loads((path/'metadata.json').read_text())
            self.assertEqual(meta['runtime_env']['CUDA_VISIBLE_DEVICES'],'1')
            self.assertNotIn('PRIVATE_TOKEN',meta['runtime_env'])

    def test_concurrent_or_repeated_errors_do_not_overwrite_prior_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            a=self.save(folder);b=self.save(folder)
            self.assertNotEqual(a,b)
            self.assertTrue((a/'inputs.pkl').exists() and (b/'inputs.pkl').exists())

    def test_disk_error_is_visible_instead_of_claiming_snapshot_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('pickle.dump',side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError,'disk full'):self.save(folder)


if __name__=='__main__':unittest.main()
