"""Actual spawn adapter with a no-tick RPC server and collision checks."""
from pathlib import Path
import subprocess
import sys
import unittest

BASE=Path(__file__).resolve().parents[1]
SETUP=r'''
import sys,types
carla=types.ModuleType('carla')
class Location:
 def __init__(self,x=0,y=0,z=0):self.x,self.y,self.z=x,y,z
 def __add__(self,o):return Location(self.x+o.x,self.y+o.y,self.z+o.z)
class Transform:
 def __init__(self,location,rotation=None):self.location,self.rotation=location,rotation
class Spawn:
 def __init__(self,bp,pose):self.pose=pose;self.after=[]
 def then(self,c):self.after.append(c);return self
class Physics:
 def __init__(self,actor,enabled):self.actor,self.enabled=actor,enabled
class Move:
 def __init__(self,actor,pose):self.actor,self.pose=actor,pose
class Destroy:
 def __init__(self,actor):self.actor=actor
carla.Location=Location;carla.Transform=Transform
carla.command=types.SimpleNamespace(SpawnActor=Spawn,SetSimulatePhysics=Physics,
 ApplyTransform=Move,DestroyActor=Destroy,FutureActor=0)
sys.modules['carla']=carla
from cosim.carla_simulation import CarlaSimulation
class Client:
 def __init__(self):
  self.actors={};self.physics={};self.heights=[];self.blocked=set();self.next_id=1
  self.spawn_error=self.move_error=self.physics_error=self.destroy_error=None
 def apply_batch_sync(self,commands,tick):
  assert tick is False,'Spawn advanced the simulator'
  return [self.execute(c) for c in commands]
 def execute(self,c):
  error=None;identifier=getattr(c,'actor',0)
  if isinstance(c,Spawn):
   p=c.pose.location;self.heights.append(p.z)
   collision=p.z in self.blocked or any(abs(p.x-q.location.x)<2 and
    abs(p.y-q.location.y)<2 and abs(p.z-q.location.z)<2 for q in self.actors.values())
   error=self.spawn_error or ('Spawn failed because of collision at spawn position' if collision else None)
   if not error:
    identifier=self.next_id;self.next_id+=1
    self.actors[identifier]=c.pose;self.physics[identifier]=True
    for operation in c.after:
     operation.actor=identifier;self.execute(operation)
  elif isinstance(c,Physics):
   error=self.physics_error
   if not error:self.physics[identifier]=c.enabled
  elif isinstance(c,Move):
   error=self.move_error
   if not error:self.actors[identifier]=c.pose
  elif isinstance(c,Destroy):
   error=self.destroy_error
   if not error:self.actors.pop(identifier,None);self.physics.pop(identifier,None)
  return types.SimpleNamespace(error=error,actor_id=identifier)
simulation=CarlaSimulation.__new__(CarlaSimulation);simulation.client=Client()
blueprint=types.SimpleNamespace(id='vehicle.test')
pose=Transform(Location(0,0,0),'yaw')
'''


class CarlaSpawnTests(unittest.TestCase):
    def run_case(self,code):
        result=subprocess.run([sys.executable,'-c',SETUP+code],cwd=BASE,
            capture_output=True,encoding='utf-8',errors='replace',timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)

    def test_each_spawn_leaves_staging_before_next_birth_without_tick(self):
        self.run_case('''
one=simulation.spawn_actor(blueprint,pose)
two=simulation.spawn_actor(blueprint,Transform(Location(1,0,0),'yaw'))
assert (one,two)==(1,2),(one,two)
assert simulation.client.actors[one].location.z==0
assert simulation.client.actors[two].location.z==0
assert not simulation.client.physics[one] and not simulation.client.physics[two]
assert pose.location.z==0,'Caller target was mutated'
''')

    def test_collision_retries_alternate_height_then_uses_original_pose(self):
        self.run_case('''
simulation.client.blocked={25}
identifier=simulation.spawn_actor(blueprint,pose)
assert identifier==1,identifier
assert simulation.client.heights==[25,50],simulation.client.heights
assert simulation.client.actors[identifier].location.z==0
assert simulation.last_spawn_error is None
''')

    def test_all_staging_collisions_have_bounded_attempts_and_original_error(self):
        self.run_case('''
simulation.client.blocked={25,50,75}
assert simulation.spawn_actor(blueprint,pose)==-1
assert simulation.client.heights==[25,50,75],simulation.client.heights
assert 'collision at spawn position' in simulation.last_spawn_error
assert not simulation.client.actors
''')

    def test_non_collision_spawn_error_is_not_retried(self):
        self.run_case('''
simulation.client.spawn_error='unknown blueprint'
assert simulation.spawn_actor(blueprint,pose)==-1
assert simulation.client.heights==[25]
assert 'unknown blueprint' in simulation.last_spawn_error
''')

    def test_configuration_errors_are_checked_and_new_actor_rolled_back(self):
        for name in ('move_error','physics_error'):
            self.run_case('''
simulation.client.%s='configuration rejected'
try:simulation.spawn_actor(blueprint,pose)
except RuntimeError as error:assert 'configuration rejected' in str(error),str(error)
else:raise AssertionError('Configuration error hidden by spawn response')
assert not simulation.client.actors,simulation.client.actors
assert simulation.client.heights==[25]
'''%name)

    def test_rollback_error_reports_actor_id_and_original_error(self):
        self.run_case('''
simulation.client.move_error='placement rejected'
simulation.client.destroy_error='destroy rejected'
try:simulation.spawn_actor(blueprint,pose)
except RuntimeError as error:
 assert 'placement rejected' in str(error) and 'destroy rejected' in str(error),str(error)
 assert '1' in str(error),str(error)
else:raise AssertionError('Rollback failure hidden')
''')

    def test_cleanup_before_first_tick_does_not_depend_on_actor_snapshot(self):
        self.run_case('''
identifier=simulation.spawn_actor(blueprint,pose)
simulation.world=types.SimpleNamespace(get_actor=lambda identifier:None)
assert simulation.destroy_actor(identifier) is True
assert not simulation.client.actors,simulation.client.actors
''')

    def test_transport_error_is_not_misclassified_as_spawn_collision(self):
        self.run_case('''
calls=[]
def disconnected(commands,tick):
 calls.append(True)
 raise RuntimeError('RPC connection timed out')
simulation.client.apply_batch_sync=disconnected
try:simulation.spawn_actor(blueprint,pose)
except RuntimeError as error:assert 'connection timed out' in str(error)
else:raise AssertionError('Transport failure hidden')
assert len(calls)==1,calls
''')

    def test_destroy_ignores_only_explicit_missing_actor_error(self):
        self.run_case('''
simulation.client.destroy_error='unable to destroy actor: not found'
assert simulation.destroy_actor(999) is False
simulation.client.destroy_error='server rejected destruction'
try:simulation.destroy_actor(999)
except RuntimeError as error:assert 'server rejected destruction' in str(error)
else:raise AssertionError('Destroy error hidden')
''')

    def test_failed_rollback_remains_owned_and_close_retries_cleanup(self):
        self.run_case('''
simulation.client.move_error='placement rejected'
simulation.client.destroy_error='transient destroy failure'
try:simulation.spawn_actor(blueprint,pose)
except RuntimeError:pass
else:raise AssertionError('Expected failed placement')
assert simulation._pending_cleanup_ids=={1},simulation._pending_cleanup_ids
simulation.client.destroy_error=None
simulation.world=types.SimpleNamespace(get_actors=lambda:[])
simulation.close()
assert not simulation.client.actors,simulation.client.actors
assert not simulation._pending_cleanup_ids
simulation.close()
''')


if __name__=='__main__':unittest.main()
