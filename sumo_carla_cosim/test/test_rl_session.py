import copy
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class RLSessionTests(unittest.TestCase):
    def test_rpc_spawn_exception_keeps_episode_context_and_original_cause(self):
        from python_onsite.simulation_session import CarlaSession
        session=CarlaSession.__new__(CarlaSession)
        session._spawn_context=dict(scene_id=101,seed=321,episode=2,host='localhost',port=2010)
        original=RuntimeError('CARLA NPC placement rejected')
        def tick():raise original
        session.sync=types.SimpleNamespace(tick=tick,spawn_failures=1,
            spawn_failure_details=[dict(sumo_id='npc_001',error=str(original))])
        session.ego=types.SimpleNamespace(apply_control=lambda control:None)
        session.carla=types.SimpleNamespace(VehicleControl=lambda **values:values)
        session.recorder=types.SimpleNamespace(check_late=lambda:None)
        with self.assertRaises(RuntimeError) as caught:
            session.advance(types.SimpleNamespace(throttle=0,brake=0,steer=0))
        for expected in ('101','321','2010','advance','npc_001'):
            self.assertIn(expected,str(caught.exception))
        self.assertIs(caught.exception.__cause__,original)
        with self.assertRaises(RuntimeError) as reset_error:
            session._check_mirror_spawns('reset',original)
        self.assertIn('reset',str(reset_error.exception))
        self.assertIs(reset_error.exception.__cause__,original)

    def test_spawn_failure_reports_episode_context_before_state_is_sampled(self):
        from python_onsite.simulation_session import CarlaSession
        session=CarlaSession.__new__(CarlaSession)
        session._spawn_context=dict(scene_id=101,seed=321,episode=2,host='localhost',port=2010)
        session.ego=types.SimpleNamespace(apply_control=lambda control:None)
        session.carla=types.SimpleNamespace(VehicleControl=lambda **values:values)
        session.sync=types.SimpleNamespace(tick=lambda:None,spawn_failures=1,
            spawn_failure_details=[dict(sumo_id='npc_001',error='collision at spawn position')])
        session.recorder=types.SimpleNamespace(check_late=lambda:None,has_initial_dynamic_contact=lambda:False)
        session.sample=lambda:self.fail('Incomplete frame was sampled')
        with self.assertRaises(RuntimeError) as caught:
            session.advance(types.SimpleNamespace(throttle=0,brake=0,steer=0))
        message=str(caught.exception)
        for expected in ('npc_001','collision at spawn position','101','321','2010','advance'):
            self.assertIn(expected,message)
        self.assertTrue(session.sync._invalid)
        with self.assertRaisesRegex(RuntimeError,'reset'):
            session._check_mirror_spawns('reset')

    def test_endpoint_lease_refuses_second_owner_and_can_reopen(self):
        from python_onsite.simulation_session import EndpointLease
        one=EndpointLease('127.0.0.1',65001);two=EndpointLease('127.0.0.1',65001)
        one.acquire()
        try:
            with self.assertRaises(RuntimeError):two.acquire()
        finally:one.close()
        two.acquire();two.close();two.close()

    def test_advance_orders_control_then_exactly_one_tick_then_read(self):
        from python_onsite.simulation_session import CarlaSession
        calls=[]
        session=CarlaSession.__new__(CarlaSession)
        session.ego=types.SimpleNamespace(apply_control=lambda control:calls.append('apply'))
        session.carla=types.SimpleNamespace(VehicleControl=lambda **values:values)
        session.sync=types.SimpleNamespace(tick=lambda:calls.append('tick'),spawn_failures=0)
        session.recorder=types.SimpleNamespace(has_initial_dynamic_contact=lambda:False,check_late=lambda:None)
        session.sample=lambda:calls.append('sample')
        session.advance(types.SimpleNamespace(throttle=.2,brake=0,steer=.1))
        self.assertEqual(calls,['apply','tick','sample'])

    def test_no_rendering_is_applied_and_original_remains_unchanged(self):
        from python_onsite.initialization import configure_physics
        class World:
            settings=types.SimpleNamespace(no_rendering_mode=False,synchronous_mode=False)
            def get_settings(self):return copy.copy(self.settings)
            def apply_settings(self,settings):self.settings=settings
        world=World();original=configure_physics(world,.1,no_rendering_mode=True)
        self.assertTrue(world.settings.no_rendering_mode)
        self.assertFalse(original.no_rendering_mode)

    def test_host_aliases_share_one_endpoint_lease(self):
        from python_onsite.simulation_session import EndpointLease
        self.assertEqual(EndpointLease('localhost',2000).path,EndpointLease('127.0.0.1',2000).path)

    def test_close_is_idempotent_and_releases_lease_if_temp_cleanup_fails(self):
        from python_onsite.rl_config import load_config
        from python_onsite.models import PlannerConfig
        import python_onsite.simulation_session as module
        session=module.CarlaSession(load_config(),PlannerConfig())
        closed=[]
        session.lease=types.SimpleNamespace(close=lambda:closed.append(True))
        import tempfile
        def fail():raise OSError('test cleanup failure')
        session.temporary=types.SimpleNamespace(name=str(Path(tempfile.gettempdir())/'nanhu_rl_sumo_test'),cleanup=fail)
        with patch.object(module,'_PROCESS_OWNER',session):
            with self.assertRaisesRegex(RuntimeError,'cleanup failed'):session.close()
            self.assertIsNone(module._PROCESS_OWNER)
        session.close()
        self.assertEqual(closed,[True])
