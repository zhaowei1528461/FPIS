import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]


class MapReuseTests(unittest.TestCase):
    def loader(self):
        fake=types.SimpleNamespace(OpendriveGenerationParameters=lambda **kw:types.SimpleNamespace(**kw))
        spec=importlib.util.spec_from_file_location('tested_map_loader',BASE/'cosim/map_loader.py')
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,carla=fake):spec.loader.exec_module(module)
        return module

    def test_repeated_resets_generate_once_and_disable_pedestrian_navigation(self):
        loader=self.loader();calls=[]
        class Client:
            data='<OpenDRIVE><road id="town"/></OpenDRIVE>'
            def get_world(self):
                return types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(to_opendrive=lambda:self.data))
            def generate_opendrive_world(self,data,parameters):
                calls.append(parameters);self.data=data;return self.get_world()
        client=Client()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'map.xodr';path.write_text('<OpenDRIVE><road id="1"/></OpenDRIVE>')
            for _ in range(30):loader.load_customized_world(path,client)
            self.assertEqual(len(calls),1)
            self.assertFalse(calls[0].enable_pedestrian_navigation)
            path.write_text('<OpenDRIVE><road id="2"/></OpenDRIVE>')
            loader.load_customized_world(path,client)
            self.assertEqual(len(calls),2)

    def test_dead_server_is_not_hidden_by_another_generate_request(self):
        loader=self.loader();generated=[]
        def fail():raise RuntimeError('server unavailable')
        client=types.SimpleNamespace(get_world=fail,generate_opendrive_world=lambda *a:generated.append(a))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'map.xodr';path.write_text('<OpenDRIVE/>')
            with self.assertRaisesRegex(RuntimeError,'server unavailable'):
                loader.load_customized_world(path,client)
        self.assertEqual(generated,[])
