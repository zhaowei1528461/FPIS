"""The physical ego must survive recreation of a SUMO shadow at route ends."""
from pathlib import Path
import subprocess
import sys
import unittest
import os
import json


class PhysicalEgoSyncTests(unittest.TestCase):
    def test_external_ego_pose_and_speed_are_applied_before_the_single_step(self):
        code = '''
import sys, types
sys.modules['carla'] = types.ModuleType('carla')
from cosim.synchronization import SimulationSynchronization
from cosim.bridge_helper import BridgeHelper
BridgeHelper.get_sumo_transform = lambda pose, extent: 'front-' + pose
events = []
class Sumo:
    spawned_actors = set(); destroyed_actors = set(); traffic_light_ids = set()
    def tick(self): events.append('sumo')
    def synchronize_vehicle(self, actor, pose, speed): events.append((actor, pose, speed))
class Carla:
    spawned_actors = {2}; destroyed_actors = set(); traffic_light_ids = set()
    def tick(self): events.append('carla')
    def get_actor(self, actor): return types.SimpleNamespace(bounding_box=types.SimpleNamespace(extent=None))
sync = SimulationSynchronization.__new__(SimulationSynchronization)
sync.sumo = Sumo(); sync.carla = Carla(); sync.tls_manager = 'none'
sync.sumo2carla_ids = {}; sync.carla2sumo_ids = {1: 'ego-shadow'}
sync.mirrored_ids = set(); sync.spawn_failures = 0
sync.tick(external={1: ('current', 7.5)})
assert events == [('ego-shadow', 'front-current', 7.5), 'sumo', 'carla'], events
assert sync.carla2sumo_ids == {1: 'ego-shadow'}
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_npc_mapping_is_stable_across_python_hash_seeds(self):
        code='''
import sys,types,random,json
sys.modules['carla']=types.ModuleType('carla')
from cosim.synchronization import SimulationSynchronization
from cosim.bridge_helper import BridgeHelper
random.seed(442)
BridgeHelper.get_carla_blueprint=lambda actor,sync_color:random.choice(['sedan','suv','van'])
BridgeHelper.get_carla_transform=lambda transform,extent:transform
class Sumo:
    spawned_actors={'npc_%03d'%i for i in range(12)}
    destroyed_actors=set();traffic_light_ids=set()
    def tick(self):pass
    def subscribe(self,identifier):pass
    def get_actor(self,identifier):return types.SimpleNamespace(transform=identifier,extent=None)
class Carla:
    spawned_actors=set();destroyed_actors=set();traffic_light_ids=set()
    seen={}
    def spawn_actor(self,blueprint,pose):self.seen[pose]=blueprint;return len(self.seen)
    def synchronize_vehicle(self,*args):return True
    def tick(self):pass
sync=SimulationSynchronization.__new__(SimulationSynchronization)
sync.sumo=Sumo();sync.carla=Carla();sync.tls_manager='none'
sync.sumo2carla_ids={};sync.carla2sumo_ids={};sync.mirrored_ids=set();sync.spawn_failures=0
sync.tick()
print(json.dumps(sync.carla.seen,sort_keys=True))
'''
        results=[]
        for seed in ('1','2'):
            result=subprocess.run([sys.executable,'-c',code],cwd=str(Path(__file__).resolve().parents[1]),
                env=dict(os.environ,PYTHONHASHSEED=seed),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            results.append(json.loads(result.stdout))
        self.assertEqual(results[0],results[1])

    def test_arrived_shadow_is_recreated_and_receives_physical_speed(self):
        code='''
import sys,types
sys.modules['carla']=types.ModuleType('carla')
from cosim.synchronization import SimulationSynchronization
from cosim.bridge_helper import BridgeHelper
BridgeHelper.get_sumo_vtype=lambda actor:'vehicle.test'
BridgeHelper.get_sumo_transform=lambda pose,extent:pose
class Sumo:
    traffic_light_ids=set()
    spawned_actors=set()
    destroyed_actors={'old_shadow'}
    def tick(self):pass
    def spawn_actor(self,*args):return 'new_shadow'
    def subscribe(self,*args):pass
    def synchronize_vehicle(self,identifier,pose,speed=None):self.received=(identifier,speed)
class Carla:
    spawned_actors=set()
    destroyed_actors=set()
    traffic_light_ids=set()
    def tick(self):pass
    def get_actor(self,identifier):
        return types.SimpleNamespace(attributes={},bounding_box=types.SimpleNamespace(extent=None),
            get_transform=lambda:'pose',get_velocity=lambda:types.SimpleNamespace(x=3,y=4,z=0))
sync=SimulationSynchronization.__new__(SimulationSynchronization)
sync.sumo=Sumo();sync.carla=Carla();sync.tls_manager='none'
sync.sumo2carla_ids={};sync.carla2sumo_ids={1:'old_shadow'}
sync.mirrored_ids=set();sync.spawn_failures=0
sync.tick()
assert sync.carla2sumo_ids=={1:'new_shadow'}, sync.carla2sumo_ids
assert sync.sumo.received==('new_shadow',5.0), sync.sumo.received
'''
        result=subprocess.run([sys.executable,'-c',code],cwd=str(Path(__file__).resolve().parents[1]),
                              capture_output=True,encoding='utf-8',errors='replace')
        self.assertEqual(result.returncode,0,result.stderr)
