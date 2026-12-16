"""Recover expected spatial geometry failures without inventing transitions."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from python_onsite import EgoState,OnsiteController,PlannerConfig
from python_onsite.control import SteeringFilter
from python_onsite.trajectory import quintic


def route():
    return dict(coordinate_frame=dict(name='map'),points=[dict(
        x=i*.5,y=0,z=0,yaw=0,kappa=0,s=i*.5,lane_width=3.5) for i in range(201)])


def seeded(controller):
    # Valid 10m profile, but inheriting this slope over 20m leaves the corridor.
    controller.spatial_profile=(0.,quintic(.1,.2,0.,0.,0.,0.,10.))
    controller.spatial_profile_length=10.


class SteeringRateTests(unittest.TestCase):
    def test_rate_is_applied_after_smoothing_and_respects_reversal_and_dt(self):
        for dt in (.05,.1):
            filt=SteeringFilter();previous=0.
            for command in [42.]*8+[-42.]*16:
                actual=filt.update(command,.3,dt,max_rate_deg_s=20.)
                self.assertLessEqual(abs(actual-previous),20*dt+1e-9)
                previous=actual
            self.assertTrue(filt.rate_limited)

    def test_legacy_filter_keeps_weighted_mean_without_rate_limit(self):
        self.assertAlmostEqual(SteeringFilter().update(30.,.3,.1),15.)


class TrackingFallbackTests(unittest.TestCase):
    def controller(self,**kwargs):
        result=OnsiteController(PlannerConfig(**kwargs),terminal_speed_control=True)
        result.reset(route());seeded(result)
        return result

    def step(self,controller,speed=5.,x=0.,y=.1,yaw=0.):
        return controller.step(EgoState(x,y,yaw,speed),[],.1,
            decision=dict(target_speed=4.5))

    def test_speed_schedule_is_monotone_and_clamped(self):
        controller=self.controller()
        self.assertEqual(controller._steer_rate_limit(0),60)
        self.assertEqual(controller._steer_rate_limit(2),60)
        self.assertEqual(controller._steer_rate_limit(4),40)
        self.assertEqual(controller._steer_rate_limit(6),20)
        self.assertEqual(controller._steer_rate_limit(12),20)
        self.assertEqual(controller._steer_rate_limit(-4),40)

    def test_actual_output_increment_uses_current_speed_schedule(self):
        for speed,want in ((1.,6.),(4.,4.),(6.,2.)):
            controller=self.controller()
            with patch('python_onsite.planner.feedforward',return_value=42.), \
                 patch('python_onsite.planner.lqr_feedback',return_value=0.):
                result=self.step(controller,speed=speed)
            self.assertAlmostEqual(result.steer_deg,want)

    def test_cached_path_is_trimmed_at_current_station_and_never_extrapolated(self):
        controller=self.controller()
        steer,path=controller._reuse_tracking(EgoState(1,.1,0,5),1.,.1,.1)
        self.assertAlmostEqual(path[0]['s'],1.)
        self.assertAlmostEqual(path[-1]['s'],10.)
        self.assertTrue(all(1.<=p['s']<=10. for p in path))
        # Expired old polynomial derivatives cannot seed a new longer profile.
        decision=self.step(controller,x=11.)
        self.assertFalse(decision.tracking_failed or decision.tracking_fallback)

    def test_bad_new_profile_keeps_cache_and_retracks_old_path_then_expires(self):
        controller=self.controller();cached=controller.spatial_profile
        previous=0.
        for i in range(3):
            decision=self.step(controller)
            self.assertTrue(decision.tracking_fallback)
            self.assertFalse(decision.tracking_failed)
            self.assertAlmostEqual(decision.tracking_fallback_elapsed_s,(i+1)*.1)
            self.assertIs(controller.spatial_profile,cached)
            self.assertLessEqual(max(abs(p['d']) for p in decision.path),.7+1e-6)
            self.assertLessEqual(abs(decision.steer_deg-previous),3+1e-9)
            self.assertEqual(decision.terminal_speed,4.5)
            self.assertFalse(decision.emergency)
            previous=decision.steer_deg
        failed=self.step(controller)
        self.assertTrue(failed.tracking_failed)
        self.assertEqual(failed.reason,'tracking_failure')
        self.assertEqual(failed.steer_deg,previous)
        self.assertFalse(failed.emergency)
        self.assertEqual(failed.terminal_speed,4.5)
        self.assertIn('candidate',failed.tracking_diagnostics)

    def test_successful_replan_resets_fallback_timer(self):
        controller=self.controller();self.step(controller)
        recovered=self.step(controller,speed=2.)
        self.assertFalse(recovered.tracking_fallback)
        self.assertFalse(recovered.tracking_failed)
        self.assertEqual(recovered.tracking_fallback_elapsed_s,0.)

    def test_cache_domain_exhaustion_and_deviation_prevent_unsafe_reuse(self):
        from python_onsite.planner import TrackingError
        for x,y in ((10.1,.1),(0.,.65)):
            controller=self.controller()
            with patch.object(controller,'_tracking',side_effect=TrackingError('candidate rejected')):
                decision=self.step(controller,x=x,y=y)
            self.assertTrue(decision.tracking_failed)
            self.assertFalse(decision.tracking_fallback)

    def test_fallback_does_not_replay_stale_angle(self):
        first=self.controller();second=self.controller()
        a=self.step(first,yaw=0.)
        b=self.step(second,yaw=.15)
        self.assertTrue(a.tracking_fallback and b.tracking_fallback)
        self.assertNotAlmostEqual(a.steer_raw_deg,b.steer_raw_deg)

    def test_no_valid_cache_produces_failure_and_does_not_commit_bad_candidate(self):
        controller=self.controller();controller.spatial_profile=None
        result=self.step(controller,y=1.)
        self.assertTrue(result.tracking_failed)
        self.assertIsNone(controller.spatial_profile)

    def test_invalid_current_state_is_expected_failure_not_worker_exception(self):
        controller=self.controller()
        decision=self.step(controller,yaw=math.pi)
        self.assertTrue(decision.tracking_failed)
        self.assertFalse(decision.emergency)

    def test_config_rejects_inverted_speed_schedule_and_negative_limits(self):
        for config in (dict(steer_rate_low_speed_mps=6,steer_rate_high_speed_mps=2),
                       dict(steer_rate_high_speed_deg_s=100),
                       dict(tracking_fallback_seconds=-1)):
            with self.assertRaises(ValueError):PlannerConfig(**config).validate()

    def test_display_reports_filtered_command_and_cached_path_during_fallback(self):
        from python_onsite.telemetry import build_snapshot,selected_plan
        controller=self.controller();decision=self.step(controller)
        plan=selected_plan(controller,decision)
        self.assertEqual([p['x'] for p in plan],[p['x'] for p in decision.path])
        snapshot=build_snapshot(controller,EgoState(0,.1,0,5),[],decision,.1)
        self.assertTrue(snapshot['tracking_fallback'])
        self.assertEqual(snapshot['steering']['command_deg'],decision.steer_deg)
        self.assertEqual(snapshot['steering']['rate_limit_deg_s'],30.)
        self.assertEqual(snapshot['steering']['raw_command_deg'],decision.steer_raw_deg)


class TrackingEnvTests(unittest.TestCase):
    def env(self,**config):
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.simulation_session import SimulationFrame
        class Session:
            max_steer=40
            def __init__(self,*args):self.frame=0;self.decisions=[];self.finalized=[]
            def reset(self,*args):
                return SimulationFrame(EgoState(0,.1,0,5),[],0,0.)
            def advance(self,decision):
                self.frame+=1;self.decisions.append(decision)
                return SimulationFrame(EgoState(0,.1,0,5),[],self.frame,self.frame*.1)
            def finalize_frame(self,frame,terminal=False):
                self.finalized.append(terminal);return frame
            def close(self):pass
        settings=dict(backend='bicycle',dashboard=False,log_dir=None,max_steps=20)
        settings.update(config)
        env=NanhuCosimEnv(settings,session_factory=Session)
        env._plan=lambda request:route()
        env.reset();seeded(env.controller)
        return env

    def test_fallback_expires_as_real_post_action_truncation_not_exception(self):
        with self.env() as env:
            for i in range(3):
                _,_,terminal,truncated,info=env.step([.5])
                self.assertFalse(terminal or truncated)
                self.assertTrue(info['tracking_fallback'])
                self.assertEqual(info['frame'],i+1)
            obs,_,terminal,truncated,info=env.step([.5])
            self.assertFalse(terminal);self.assertTrue(truncated)
            self.assertEqual(info['reason'],'tracking_failure')
            self.assertEqual(info['frame'],4)
            self.assertEqual(info['executed_ticks'],1)
            self.assertAlmostEqual(info['transition_dt'],.1)
            self.assertEqual(info['reward_components']['timeout'],-env.config.reward.timeout)
            self.assertEqual(info['cost'],0)
            self.assertFalse(info['safety_override'])
            self.assertEqual(obs['state'][0],.5)
            self.assertEqual(env._session.finalized,[False,False,False,True])
            with self.assertRaises(RuntimeError):env.step([.5])
            env.reset();self.assertEqual(env.controller.tracking_fallback_elapsed,0.)

    def test_action_repeat_stops_exactly_at_tracking_failure(self):
        with self.env(action_repeat=8) as env:
            _,_,terminal,truncated,info=env.step([.5])
            self.assertFalse(terminal);self.assertTrue(truncated)
            self.assertEqual(info['executed_ticks'],4)
            self.assertEqual(len(env._session.decisions),4)
            self.assertAlmostEqual(info['transition_dt'],.4)

    def test_final_sensor_collision_takes_precedence_over_tracking_failure(self):
        from dataclasses import replace
        with self.env() as env:
            env.controller.spatial_profile=None
            from python_onsite.planner import TrackingError
            with patch.object(env.controller,'_tracking',side_effect=TrackingError('bad path')), \
                 patch.object(env._session,'finalize_frame',side_effect=lambda frame,terminal:replace(frame,collision=True)):
                _,_,terminal,truncated,info=env.step([.5])
            self.assertTrue(terminal);self.assertFalse(truncated)
            self.assertEqual(info['reason'],'collision');self.assertEqual(info['cost'],1)

    def test_unknown_value_error_is_not_disguised_as_done(self):
        with self.env() as env:
            with patch.object(env.controller,'_tracking',side_effect=ValueError('unexpected bug')):
                with self.assertRaisesRegex(ValueError,'unexpected bug'):env.step([.5])


if __name__=='__main__':unittest.main()
