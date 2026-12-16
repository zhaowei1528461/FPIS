import math
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def vector(x=0,y=0,z=0):
    value=types.SimpleNamespace(x=x,y=y,z=z)
    value.distance=lambda other:math.hypot(x-other.x,y-other.y)
    return value


def actor(identifier,yaw=0):
    pose=types.SimpleNamespace(location=vector(identifier*10),rotation=types.SimpleNamespace(yaw=yaw))
    pose.transform=lambda local:vector(pose.location.x+local.x,local.y)
    return types.SimpleNamespace(id=identifier,get_transform=lambda:pose,
        get_velocity=lambda:vector(3,4),get_acceleration=lambda:vector(2,1),
        get_angular_velocity=lambda:vector(z=10),
        bounding_box=types.SimpleNamespace(extent=vector(2.2,.9),location=vector(1,.2)))


class RiskKinematicsTests(unittest.TestCase):
    def test_history_wrap_duplicate_time_pruning_and_reappearance(self):
        from python_onsite.carla_scene import NpcKinematics
        history=NpcKinematics()
        self.assertEqual(history.update(2,math.radians(179),1.),0)
        rate=history.update(2,math.radians(-179),1.2)
        self.assertAlmostEqual(rate,math.radians(10))
        self.assertEqual(history.update(2,math.radians(-179),1.2),rate)
        history.prune(set())
        self.assertEqual(history.update(2,0,2.),0)
        self.assertEqual(history.update(2,1,1.),0)

    def test_scene_uses_sumo_acceleration_and_measured_yaw_for_mirrors(self):
        from python_onsite.carla_scene import read_scene,NpcKinematics
        ego,npc=actor(1),actor(2,-179)
        actors=[ego,npc]
        world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(get_waypoint=lambda *a:None),
            get_actors=lambda:types.SimpleNamespace(filter=lambda pattern:actors))
        sync=types.SimpleNamespace(sumo2carla_ids={'npc':2})
        traci=types.SimpleNamespace(vehicle=types.SimpleNamespace(getSpeed=lambda key:7.,getAcceleration=lambda key:-2.))
        history=NpcKinematics()
        state,objects=read_scene(ego,world,sync,traci,None,.1,kinematics=history,sim_time=1.)
        self.assertEqual((objects[0].speed,objects[0].acceleration,objects[0].yaw_rate),(7.,-2.,0.))
        self.assertEqual((state.center_offset_x,state.center_offset_y),(1.,-.2))
        npc.get_transform().rotation.yaw=179
        _,objects=read_scene(ego,world,sync,traci,None,.1,kinematics=history,sim_time=1.2)
        self.assertAlmostEqual(objects[0].yaw_rate,math.radians(10))
        actors[:]=[ego]
        read_scene(ego,world,sync,traci,None,.1,kinematics=history,sim_time=1.3)
        actors.append(npc)
        _,objects=read_scene(ego,world,sync,traci,None,.1,kinematics=history,sim_time=1.4)
        self.assertEqual(objects[0].yaw_rate,0.)

    def test_native_actor_acceleration_projection_and_angular_sign(self):
        from python_onsite.carla_scene import read_scene
        ego,npc=actor(1),actor(2)
        world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(get_waypoint=lambda *a:None),
            get_actors=lambda:types.SimpleNamespace(filter=lambda pattern:[ego,npc]))
        _,objects=read_scene(ego,world,types.SimpleNamespace(sumo2carla_ids={}),None,None,.1)
        self.assertEqual(objects[0].speed,5.)
        self.assertAlmostEqual(objects[0].acceleration,2.)
        self.assertAlmostEqual(objects[0].yaw_rate,-math.radians(10))


if __name__=='__main__':unittest.main()
