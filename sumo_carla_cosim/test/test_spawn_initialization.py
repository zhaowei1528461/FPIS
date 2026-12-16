import copy
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def event(frame,actor_id=0,type_id='static.unknown'):
    vector=types.SimpleNamespace(x=0.,y=0.,z=10.)
    pose=types.SimpleNamespace(location=types.SimpleNamespace(x=1.,y=2.,z=.3),
                               rotation=types.SimpleNamespace(yaw=0.,pitch=0.,roll=0.))
    return types.SimpleNamespace(frame=frame,timestamp=frame*.1,normal_impulse=vector,
        transform=pose,other_actor=types.SimpleNamespace(id=actor_id,type_id=type_id))


class SpawnInitializationTests(unittest.TestCase):
    def test_delayed_warmup_event_is_not_a_driving_collision(self):
        from python_onsite.initialization import CollisionRecorder
        recorder=CollisionRecorder()
        recorder.arm(100)
        recorder.record(event(99))
        self.assertEqual(len(recorder.initialization_events),1)
        self.assertEqual(len(recorder.driving_events),0)

    def test_actor_zero_collision_during_driving_is_kept(self):
        from python_onsite.initialization import CollisionRecorder
        recorder=CollisionRecorder();recorder.arm(100)
        recorder.record(event(101))
        self.assertEqual(recorder.driving_events[0]['other_actor'],0)
        self.assertEqual(recorder.driving_events[0]['other_type'],'static.unknown')
        self.assertEqual(recorder.driving_events[0]['normal_impulse_norm'],10)

    def test_vehicle_contact_during_initialization_is_flagged(self):
        from python_onsite.initialization import CollisionRecorder
        recorder=CollisionRecorder()
        recorder.record(event(50,9,'vehicle.test'))
        self.assertTrue(recorder.has_initial_dynamic_contact())

    def test_unstable_falling_vehicle_is_not_ready(self):
        from python_onsite.initialization import SpawnStability
        monitor=SpawnStability(.1)
        for _ in range(20):
            self.assertFalse(monitor.update(dict(z=-2,vx=0,vy=0,vz=-3,pitch=0,roll=0),0))

    def test_settled_vehicle_requires_minimum_warmup(self):
        from python_onsite.initialization import SpawnStability
        monitor=SpawnStability(.1)
        sample=dict(z=.3,vx=0,vy=0,vz=0,pitch=0,roll=0)
        for _ in range(9):
            self.assertFalse(monitor.update(sample,0))
        self.assertTrue(monitor.update(sample,0))

    def test_sync_physics_is_enabled_before_spawn_and_original_is_preserved(self):
        from python_onsite.initialization import configure_physics
        class World:
            def __init__(self):
                self.settings=types.SimpleNamespace(synchronous_mode=False,fixed_delta_seconds=None,
                    substepping=False,max_substep_delta_time=.02,max_substeps=2)
            def get_settings(self):return copy.copy(self.settings)
            def apply_settings(self,value):self.settings=value
        world=World()
        original=configure_physics(world,.1)
        self.assertFalse(original.synchronous_mode)
        self.assertTrue(world.settings.synchronous_mode)
        self.assertLessEqual(world.settings.fixed_delta_seconds,
                             world.settings.max_substep_delta_time*world.settings.max_substeps)

    def test_settle_sequence_arms_after_warmup_and_keeps_late_contacts_separate(self):
        from python_onsite.initialization import CollisionRecorder,settle_vehicle
        recorder=CollisionRecorder()
        class World:
            frame=0
            def get_snapshot(self):return types.SimpleNamespace(frame=self.frame)
        world=World()
        class Sync:
            def tick(self):
                world.frame+=1
                if world.frame==1:recorder.record(event(1))
        ego=types.SimpleNamespace(get_transform=lambda:event(0).transform,
                                 get_velocity=lambda:types.SimpleNamespace(x=0.,y=0.,z=0.))
        result=settle_vehicle(Sync(),ego,world,recorder,.1,0)
        self.assertEqual(result['status'],'settled')
        self.assertEqual(recorder.start_frame,10)
        recorder.record(event(9))
        self.assertEqual(len(recorder.driving_events),0)
        recorder.record(event(11))
        self.assertEqual(len(recorder.driving_events),1)

    def test_failed_settling_retains_physics_diagnostics(self):
        from python_onsite.initialization import CollisionRecorder,InitializationError,settle_vehicle
        class World:
            def get_snapshot(self):return types.SimpleNamespace(frame=1)
        ego=types.SimpleNamespace(get_transform=lambda:event(0).transform,
                                 get_velocity=lambda:types.SimpleNamespace(x=0.,y=0.,z=-3.))
        with self.assertRaises(InitializationError) as raised:
            settle_vehicle(types.SimpleNamespace(tick=lambda:None),ego,World(),CollisionRecorder(),.1,0,1)
        self.assertEqual(raised.exception.details['status'],'spawn_not_settled')
        self.assertEqual(len(raised.exception.details['samples']),10)

    def test_cleanup_restores_settings_even_if_sensor_and_sumo_cleanup_fail(self):
        from python_onsite.initialization import cleanup_episode
        actions=[]
        def fail():raise RuntimeError('disconnected')
        ego=types.SimpleNamespace(is_alive=True,apply_control=lambda value:actions.append('brake'),
                                  destroy=lambda:actions.append('ego_destroy'))
        sensor=types.SimpleNamespace(stop=fail,destroy=lambda:actions.append('sensor_destroy'))
        simulation=types.SimpleNamespace(world=types.SimpleNamespace(
            apply_settings=lambda value:actions.append(('restore',value))))
        errors=cleanup_episode(ego,sensor,types.SimpleNamespace(close=fail),
            types.SimpleNamespace(close=fail),None,simulation,'original',lambda:'brake')
        self.assertIn('ego_destroy',actions)
        self.assertIn('sensor_destroy',actions)
        self.assertEqual(actions[-1],('restore','original'))
        self.assertEqual(len(errors),3)

    def test_late_driving_contact_overrides_success_report(self):
        from python_onsite.initialization import CollisionRecorder,reconcile_collisions
        recorder=CollisionRecorder();recorder.arm(10);recorder.record(event(11))
        report=dict(status='passed',goal_reached=True)
        reconcile_collisions(report,recorder)
        self.assertEqual(report['status'],'collision')
        self.assertFalse(report['goal_reached'])
