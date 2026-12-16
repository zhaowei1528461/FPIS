import math
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))


def straight():
    return dict(coordinate_frame=dict(name='map'),points=[dict(x=i*.5,y=0,z=0,
        yaw=0,kappa=0,s=i*.5,lane_width=4) for i in range(101)])


class RLEnvTests(unittest.TestCase):
    def env(self,**kwargs):
        from python_onsite.rl_env import NanhuCosimEnv
        config=dict(backend='bicycle',request=str(BASE/'examples/nanhu_route_carla.json'),
                    curriculum=None,dashboard=False,log_dir=None)
        config.update(kwargs)
        return NanhuCosimEnv(config)

    def test_reset_and_step_have_real_post_action_state_and_one_tick(self):
        with self.env() as env:
            first,info=env.reset()
            self.assertEqual(len(first['state']),31);self.assertEqual(len(first['route']),32)
            self.assertEqual(first['state'][0],0)
            frame=info['frame']
            obs,reward,terminated,truncated,info=env.step([1.])
            self.assertEqual(info['frame'],frame+1)
            self.assertGreater(obs['state'][0],first['state'][0])
            self.assertEqual(info['requested_speed_mps'],6)
            self.assertFalse(terminated);self.assertFalse(truncated)
            self.assertTrue(math.isfinite(reward));self.assertGreaterEqual(info['cost'],0)

    def test_invalid_action_is_rejected_without_advancing(self):
        with self.env() as env:
            _,info=env.reset();frame=info['frame']
            for action in ([float('nan')],[0,1],[2]):
                with self.assertRaises(ValueError):env.step(action)
            _,_,_,_,info=env.step([0])
            self.assertEqual(info['frame'],frame+1)
            self.assertEqual(info['requested_speed_mps'],3)

    def test_time_limit_is_truncated_not_terminal_and_requires_reset(self):
        with self.env(max_steps=1) as env:
            env.reset();_,_,terminal,truncated,info=env.step([1])
            self.assertFalse(terminal);self.assertTrue(truncated)
            self.assertEqual(info['reason'],'time_limit')
            with self.assertRaises(RuntimeError):env.step([1])
            first,info=env.reset()
            self.assertEqual(first['state'][0],0);self.assertEqual(info['step'],0)

    def test_curriculum_advances_and_bicycle_does_not_fake_traffic(self):
        from python_onsite.rl_env import NanhuCosimEnv
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=None,max_steps=1)) as env:
            _,one=env.reset();_,two=env.reset()
            self.assertEqual(one['scene_id'],1);self.assertEqual(two['scene_id'],2)
            with self.assertRaisesRegex(ValueError,'traffic|Traffic'):
                env.reset(options=dict(scene_id=101))

    def test_collision_and_goal_are_terminal_using_post_step_frame(self):
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.models import EgoState,Obstacle
        from python_onsite.simulation_session import SimulationFrame
        class Session:
            max_steer=40
            def __init__(self,*args,**kwargs):self.closed=False
            def reset(self,route,scene,seed,episode):return SimulationFrame(EgoState(0,0,0,0),[],1,0)
            def advance(self,decision):return SimulationFrame(EgoState(.01,0,0,0),[],2,.1,collision=True)
            def close(self):self.closed=True
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=None),session_factory=Session) as env:
            env._plan=lambda request:straight()
            env.reset();_,_,terminal,truncated,info=env.step([1])
            self.assertTrue(terminal);self.assertFalse(truncated)
            self.assertEqual(info['cost'],1);self.assertEqual(info['reason'],'collision')
        class Goal(Session):
            def advance(self,decision):return SimulationFrame(EgoState(49.5,0,0,0),[],2,.1)
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=None),session_factory=Goal) as env:
            env._plan=lambda request:straight()
            env.reset();_,_,terminal,truncated,info=env.step([1])
            self.assertTrue(terminal);self.assertFalse(truncated);self.assertEqual(info['reason'],'goal')
            self.assertEqual(info['arrive_dest'],1)

    def test_features_are_ego_relative_sorted_and_reset_has_no_phantom_reward(self):
        from python_onsite.rl_features import encode_observation
        from python_onsite.models import EgoState,Obstacle
        from python_onsite.reference import ReferencePath
        reference=ReferencePath(straight())
        ego=EgoState(10,10,math.pi/2,2)
        obs,_=encode_observation(ego,[Obstacle(2,10,20,math.pi/2,3,4.5,1.8),
            Obstacle(1,10,15,math.pi/2,1,4.5,1.8)],reference,0)
        self.assertAlmostEqual(obs['state'][1],.05)
        self.assertAlmostEqual(obs['state'][2],0)
        self.assertAlmostEqual(obs['state'][3],.1)
        self.assertEqual(obs['state'][11:],[0.]*20)

    def test_close_log_error_still_releases_session(self):
        env=self.env();env.reset();session=env._session
        with patch.object(env,'_write_episode',side_effect=OSError('log failure')):
            with self.assertRaises(OSError):env.close()
        self.assertIsNone(env._session);self.assertFalse(session.active)
        env.close()

    def test_reset_export_error_still_releases_session(self):
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.simulation_session import BicycleSession
        created=[]
        def factory(*args):
            item=BicycleSession(*args);created.append(item);return item
        with tempfile.TemporaryDirectory() as directory:
            with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=directory),session_factory=factory) as env:
                with patch('global_planner.export_route',side_effect=OSError('export failure')):
                    with self.assertRaises(OSError):env.reset()
                self.assertIsNone(env._session);self.assertFalse(created[0].active)

    def test_terminal_collision_drain_takes_priority_over_goal(self):
        from dataclasses import replace
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.models import EgoState
        from python_onsite.simulation_session import SimulationFrame
        class Session:
            max_steer=40
            def __init__(self,*args):pass
            def reset(self,*args):return SimulationFrame(EgoState(0,0,0,0),[],1,0)
            def advance(self,decision):return SimulationFrame(EgoState(49.5,0,0,0),[],2,.1)
            def finalize_frame(self,frame,terminal=False):
                assert terminal
                return replace(frame,collision=True)
            def close(self):pass
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=True,dashboard_port=0,open_browser=False,log_dir=None),session_factory=Session) as env:
            env._plan=lambda request:straight();env.reset()
            _,_,terminal,truncated,info=env.step([1])
            self.assertTrue(terminal);self.assertFalse(truncated)
            self.assertEqual(info['reason'],'collision');self.assertEqual(info['arrive_dest'],0)
            self.assertEqual(info['cost'],1)
            display=env._dashboard.buffer.state()
            self.assertEqual(display['ego']['x'],49.5)
            self.assertEqual(display['transition_frame'],2)
            self.assertEqual(display['planned'],[])

    def test_scenario_mode_change_does_not_reset_active_episode_identity(self):
        with self.env() as env:
            env.reset();env.set_scenario_mode('sweep')
            _,_,_,_,info=env.step([1])
            self.assertEqual(info['episode'],1)

    def test_wrong_simulation_time_delta_raises_instead_of_returning_a_transition(self):
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.models import EgoState
        from python_onsite.simulation_session import SimulationFrame
        class Session:
            max_steer=40
            def __init__(self,*args):self.closed=False
            def reset(self,*args):return SimulationFrame(EgoState(0,0,0,0),[],1,0)
            def advance(self,decision):return SimulationFrame(EgoState(.01,0,0,0),[],2,.2)
            def close(self):self.closed=True
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=None),session_factory=Session) as env:
            env._plan=lambda request:straight();env.reset();session=env._session
            with self.assertRaisesRegex(RuntimeError,'time delta'):env.step([1])
            self.assertTrue(session.closed);self.assertIsNone(env._session)
