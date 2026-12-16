"""Vehicle destruction and duplicate lifecycle events must not leak mirrors."""
from pathlib import Path
import subprocess
import sys
import unittest

BASE=Path(__file__).resolve().parents[1]
SETUP=r'''
import sys,types
sys.modules['carla']=types.ModuleType('carla')
from cosim.synchronization import SimulationSynchronization
from cosim.bridge_helper import BridgeHelper
BridgeHelper.get_carla_blueprint=lambda actor,sync_color:'blueprint'
BridgeHelper.get_carla_transform=lambda transform,extent:transform
BridgeHelper.get_sumo_transform=lambda transform,extent:transform
BridgeHelper.get_sumo_vtype=lambda actor:'type'
class Sumo:
    spawned_actors={'npc'};destroyed_actors=set();traffic_light_ids=set()
    subscriptions=[];removed=[];ticks=0
    def tick(self):self.ticks+=1
    def subscribe(self,identifier):self.subscriptions.append(identifier)
    def get_actor(self,identifier):return types.SimpleNamespace(transform='pose',extent=None)
    def spawn_actor(self,*args):return 'shadow'
    def destroy_actor(self,identifier):self.removed.append(identifier)
    def synchronize_vehicle(self,*args,**kw):pass
class Carla:
    spawned_actors=set();destroyed_actors=set();traffic_light_ids=set()
    created=[];removed=[];missing=False
    world=types.SimpleNamespace(apply_settings=lambda value:None)
    def spawn_actor(self,*args):self.created.append(len(self.created)+1);return self.created[-1]
    def destroy_actor(self,identifier):self.removed.append(identifier)
    def synchronize_vehicle(self,*args):return not self.missing
    def tick(self):pass
    def close(self):pass
    def get_actor(self,identifier):return None
sync=SimulationSynchronization.__new__(SimulationSynchronization)
sync.sumo=Sumo();sync.carla=Carla();sync.tls_manager='none';sync.origin_settings=None
sync.sumo2carla_ids={};sync.carla2sumo_ids={};sync.mirrored_ids=set();sync.spawn_failures=0
'''


class VehicleLifecycleTests(unittest.TestCase):
    def run_case(self,code):
        result=subprocess.run([sys.executable,'-c',SETUP+code],cwd=BASE,
            capture_output=True,encoding='utf-8',errors='replace',timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)

    def test_spawn_failure_preserves_sumo_type_blueprint_pose_and_rpc_error(self):
        self.run_case('''
pose=types.SimpleNamespace(location=types.SimpleNamespace(x=1.,y=2.,z=3.),
 rotation=types.SimpleNamespace(yaw=45.))
actor=types.SimpleNamespace(type_id='npc_suv',vclass=types.SimpleNamespace(value='passenger'),
 transform=pose,extent=None)
sync.sumo.get_actor=lambda identifier:actor
BridgeHelper.get_carla_blueprint=lambda actor,sync_color:types.SimpleNamespace(id='vehicle.test')
sync.carla.spawn_actor=lambda *args:-1
sync.carla.last_spawn_error='Spawn failed because of collision at spawn position'
sync.tick()
assert sync.spawn_failures==1
detail=sync.spawn_failure_details[0]
assert detail['sumo_id']=='npc' and detail['sumo_type']=='npc_suv',detail
assert detail['blueprint']=='vehicle.test' and detail['vclass']=='passenger',detail
assert detail['pose_carla']==dict(x=1.,y=2.,z=3.,yaw_deg=45.),detail
assert 'collision at spawn position' in detail['error'],detail
''')

    def test_unsupported_vehicle_has_mapping_failure_context(self):
        self.run_case('''
BridgeHelper.get_carla_blueprint=lambda actor,sync_color:None
sync.tick()
assert sync.spawn_failures==1
assert sync.spawn_failure_details[0]['stage']=='blueprint_mapping'
assert 'blueprint' in sync.spawn_failure_details[0]['error']
''')

    def test_new_actor_without_live_snapshot_can_sync_before_first_tick(self):
        self.run_case('''
from cosim.carla_simulation import CarlaSimulation
updates=[]
actor=types.SimpleNamespace(is_alive=False,set_transform=updates.append)
sync.carla.world.get_actor=lambda identifier:actor
sync.carla.synchronize_vehicle=CarlaSimulation.synchronize_vehicle.__get__(sync.carla)
def tick():
 assert updates==['pose'],updates
 actor.is_alive=True
 sync.carla.actor_ids={1}
sync.carla.tick=tick
sync.tick()
assert sync.sumo2carla_ids=={'npc':1},sync.sumo2carla_ids
assert not getattr(sync,'_invalid',False)
''')

    def test_new_actor_still_missing_after_tick_invalidates_episode(self):
        self.run_case('''
from cosim.carla_simulation import CarlaSimulation
actor=types.SimpleNamespace(is_alive=False,set_transform=lambda pose:None)
sync.carla.world.get_actor=lambda identifier:actor
sync.carla.synchronize_vehicle=CarlaSimulation.synchronize_vehicle.__get__(sync.carla)
sync.carla.actor_ids=set()
try:sync.tick()
except RuntimeError as error:assert 'during tick' in str(error),str(error)
else:raise AssertionError('Missing mirror passed post-tick validation')
assert sync.sumo2carla_ids=={}
assert sync._invalid
''')

    def test_duplicate_sumo_birth_does_not_subscribe_or_create_second_mirror(self):
        self.run_case('''
sync.tick();sync.tick()
assert sync.carla.created==[1],sync.carla.created
assert sync.sumo.subscriptions==[],sync.sumo.subscriptions
''')

    def test_duplicate_carla_birth_does_not_create_second_sumo_shadow(self):
        self.run_case('''
sync.sumo.spawned_actors=set();sync.carla.spawned_actors={9}
actor=types.SimpleNamespace(is_alive=True,attributes={},bounding_box=types.SimpleNamespace(extent=None),
 get_transform=lambda:'pose',get_velocity=lambda:types.SimpleNamespace(x=0,y=0))
sync.carla.get_actor=lambda identifier:actor
calls=[]
def spawn(*args):calls.append(True);return 'shadow'+str(len(calls))
sync.sumo.spawn_actor=spawn
sync.tick();sync.tick()
assert len(calls)==1,calls
assert sync.sumo.subscriptions==[]
''')

    def test_arrival_and_birth_same_tick_does_not_recreate_departed_vehicle(self):
        self.run_case('''
sync.sumo.destroyed_actors={'npc'}
sync.tick()
assert sync.carla.created==[],sync.carla.created
''')

    def test_missing_npc_invalidates_once_and_removes_its_mapping(self):
        self.run_case('''
sync.tick();sync.sumo.spawned_actors=set();sync.carla.missing=True
try:sync.tick()
except RuntimeError:pass
else:raise AssertionError('Missing NPC was silently ignored')
assert sync.sumo2carla_ids=={},sync.sumo2carla_ids
before=sync.sumo.ticks
try:sync.tick()
except RuntimeError:pass
else:raise AssertionError('Invalid episode was resumed')
assert sync.sumo.ticks==before
sync.close()
assert sync.carla.removed==[1]
''')

    def test_manual_sumo_removal_is_detected_without_an_arrival_event(self):
        self.run_case('''
import cosim.sumo_simulation as module
module.traci=types.SimpleNamespace(simulationStep=lambda:None,
 vehicle=types.SimpleNamespace(getIDList=lambda:['stay','new']),
 simulation=types.SimpleNamespace(getDepartedIDList=lambda:['new','flew'],getArrivedIDList=lambda:['flew']))
simulation=module.SumoSimulation.__new__(module.SumoSimulation)
simulation.traffic_light_manager=types.SimpleNamespace(tick=lambda:None)
simulation._active_actors={'stay','manual_removed'}
simulation.tick()
assert simulation.spawned_actors=={'new'},simulation.spawned_actors
assert simulation.destroyed_actors=={'manual_removed','flew'},simulation.destroyed_actors
''')

    def test_missing_physical_source_removes_shadow_without_reading_dead_actor(self):
        self.run_case('''
sync.sumo.spawned_actors=set();sync.carla2sumo_ids={9:'shadow'}
sync.tick()
assert sync.carla2sumo_ids=={}
assert sync.sumo.removed==['shadow']
''')

    def test_mirror_destroyed_during_tick_is_detected_before_returning_observation(self):
        self.run_case('''
sync.tick();sync.sumo.spawned_actors=set()
def tick():sync.carla.destroyed_actors={1}
sync.carla.tick=tick
try:sync.tick()
except RuntimeError as error:assert 'during tick' in str(error)
else:raise AssertionError('Missing obstacle was accepted as a valid frame')
assert sync.sumo2carla_ids=={}
''')

    def test_new_mirror_missing_from_first_tick_snapshot_is_detected(self):
        self.run_case('''
sync.carla.actor_ids=set()
try:sync.tick()
except RuntimeError as error:assert 'during tick' in str(error)
else:raise AssertionError('New missing mirror was accepted')
assert sync.sumo2carla_ids=={}
''')

    def test_close_cleans_remaining_resources_after_one_destroy_fails(self):
        self.run_case('''
sync.sumo2carla_ids={'a':1,'b':2};sync.carla2sumo_ids={9:'shadow'}
def destroy(identifier):
 sync.carla.removed.append(identifier)
 if identifier==1:raise RuntimeError('actor unavailable')
sync.carla.destroy_actor=destroy
try:sync.close()
except RuntimeError:pass
assert sync.carla.removed==[1,2],sync.carla.removed
assert sync.sumo.removed==['shadow'],sync.sumo.removed
assert not sync.sumo2carla_ids and not sync.carla2sumo_ids
sync.close()
assert sync.carla.removed==[1,2]
''')
