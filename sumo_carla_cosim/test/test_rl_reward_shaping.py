"""Actual-state rewards must not intervene in the policy's trajectory."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from python_onsite.models import EgoState,Obstacle
from python_onsite.rl_config import load_config
from python_onsite.rl_features import encode_observation,reward_and_cost
from python_onsite.reference import ReferencePath


def straight(reverse=False):
    return dict(coordinate_frame=dict(name='map'),points=[dict(
        x=50-i*.5 if reverse else i*.5,y=0,z=0,yaw=math.pi if reverse else 0,
        kappa=0,s=i*.5,lane_width=4) for i in range(101)])


class RewardShapingTests(unittest.TestCase):
    def reward(self,speed=3,remaining=5,curvature=0,dt=.1,reason='running',action=0,**weights):
        settings=dict(curve=2.,curve_comfort_accel=1.,stop_speed=4.,stop_distance=10.)
        settings.update(weights)
        config=load_config(dict(reward=settings))
        before=dict(station=0)
        after=dict(station=speed*dt,lateral=0,lane_width=4,remaining=remaining,
            curvature=curvature,min_ttc_s=None)
        return reward_and_cost(config,before,after,EgoState(0,0,0,speed),action,action,reason,dt)

    def test_curve_penalty_has_deadband_and_is_symmetric(self):
        self.assertEqual(self.reward(speed=2,curvature=.2)[2]['curve'],0)
        self.assertAlmostEqual(self.reward(speed=4,curvature=.1)[2]['curve'],-.072)
        self.assertAlmostEqual(self.reward(speed=4,curvature=-.1)[2]['curve'],-.072)
        self.assertEqual(self.reward(speed=6,curvature=0)[2]['curve'],0)

    def test_stop_penalty_and_speed_reward_fade_with_remaining_distance(self):
        far=self.reward(remaining=10)[2]
        near=self.reward(remaining=5)[2]
        end=self.reward(remaining=0)[2]
        self.assertEqual(far['stop_speed'],0)
        self.assertAlmostEqual(far['speed'],.01)
        self.assertAlmostEqual(near['stop_speed'],-.025)
        self.assertAlmostEqual(near['speed'],.0075)
        self.assertAlmostEqual(end['stop_speed'],-.1)
        self.assertEqual(end['speed'],0)

    def test_waiting_does_not_farm_positive_stop_reward(self):
        reward,_,parts=self.reward(speed=0,remaining=.5,curvature=.3)
        self.assertEqual(parts['stop_speed'],0)
        self.assertEqual(parts['curve'],0)
        self.assertEqual(parts['goal'],0)
        self.assertLess(reward,0)

    def test_penalties_use_actual_speed_not_requested_action(self):
        for action in (-1,1):
            parts=self.reward(speed=0,curvature=.2,action=action)[2]
            self.assertEqual(parts['curve'],0)
            self.assertEqual(parts['stop_speed'],0)

    def test_dense_terms_scale_with_physical_timestep(self):
        one=self.reward(speed=4,curvature=.1,dt=.1)[2]
        two=self.reward(speed=4,curvature=.1,dt=.2)[2]
        for name in ('curve','stop_speed','speed'):
            self.assertAlmostEqual(two[name],2*one[name])

    def test_zero_weights_disable_new_penalties(self):
        parts=self.reward(speed=6,curvature=.2,curve=0,stop_speed=0)[2]
        self.assertEqual(parts['curve'],0)
        self.assertEqual(parts['stop_speed'],0)

    def test_goal_and_overshoot_have_distinct_once_only_outcome_rewards(self):
        parts=self.reward(reason='goal')[2]
        self.assertAlmostEqual(parts['goal'],100/3)
        self.assertEqual(parts['goal_overshoot'],0)
        _,cost,parts=self.reward(reason='goal_overshoot')
        self.assertEqual(parts['goal'],0)
        self.assertEqual(parts['goal_overshoot'],-100)
        self.assertEqual(cost,0)

    def test_goal_reward_scales_with_actual_speed_and_is_capped_at_full_goal(self):
        for speed,scale in ((0,1),(.2,1),(1,1),(2,.5),(6,1/6),(-6,1/6)):
            parts=self.reward(speed=speed,reason='goal',goal=120)[2]
            self.assertAlmostEqual(parts['goal'],120*scale)
            self.assertGreater(parts['goal'],0)
        self.assertEqual(self.reward(speed=6,reason='goal',goal=0)[2]['goal'],0)

    def test_goal_scaling_uses_measured_speed_and_is_a_once_only_outcome_term(self):
        for action in (-1,1):
            for dt in (.05,.1):
                self.assertAlmostEqual(self.reward(speed=6,reason='goal',action=action,dt=dt)[2]['goal'],100/6)
        self.assertEqual(self.reward(speed=6,reason='running')[2]['goal'],0)

    def test_invalid_denominators_and_tolerances_are_rejected(self):
        for key in ('curve_comfort_accel','stop_distance'):
            for value in (0,-1,float('nan')):
                with self.assertRaises(ValueError):load_config(dict(reward={key:value}))
        for value in (0,-1,float('nan')):
            with self.assertRaises(ValueError):load_config(dict(goal_overshoot_tolerance_m=value))


class LongitudinalTtcTests(unittest.TestCase):
    def check_reward(self,obstacles,dt=.1,weight=2.):
        ego=EgoState(10,0,0,6,length=4.5,width=1.8)
        reference=ReferencePath(straight())
        _,after=encode_observation(ego,obstacles,reference,0.,longitudinal_ttc=True)
        config=load_config(dict(reward=dict(longitudinal_ttc_weight=weight)))
        reward,cost,parts=reward_and_cost(config,dict(station=10-6*dt),after,ego,
            0.,0.,'running',dt,predicted_risk=.3)
        return after['longitudinal_ttc_s'],reward,cost,parts

    def test_closing_on_front_vehicle_changes_only_reward(self):
        lead=Obstacle(1,17.5,0,0,3,4.5,1.8)
        ttc,reward,cost,parts=self.check_reward([lead])
        self.assertAlmostEqual(ttc,1.)
        self.assertAlmostEqual(parts['longitudinal_ttc'],-.1)
        self.assertAlmostEqual(self.check_reward([lead],dt=.05)[3]['longitudinal_ttc'],-.05)
        _,disabled_reward,disabled_cost,disabled_parts=self.check_reward([lead],weight=0.)
        self.assertAlmostEqual(reward,disabled_reward-.1)
        self.assertEqual((cost,disabled_cost),(.3,.3))
        self.assertEqual(disabled_parts['longitudinal_ttc'],0.)

    def test_rear_adjacent_oncoming_and_nonclosing_vehicles_are_ignored(self):
        for obstacle in (Obstacle(1,2,0,0,9,4.5,1.8),
                         Obstacle(2,17,4,0,2,4.5,1.8),
                         Obstacle(3,17,0,math.pi,2,4.5,1.8),
                         Obstacle(4,17,0,0,6,4.5,1.8)):
            with self.subTest(obstacle=obstacle.id):
                ttc,_,_,parts=self.check_reward([obstacle])
                self.assertIsNone(ttc)
                self.assertEqual(parts['longitudinal_ttc'],0.)

    def test_ttc_uses_the_nearest_lead_and_has_a_two_second_deadband(self):
        farther=Obstacle(2,20,0,0,1,4.5,1.8)
        closer=Obstacle(1,17.5,0,0,6,4.5,1.8)
        self.assertIsNone(self.check_reward([farther,closer])[0])
        ttc,_,_,parts=self.check_reward([Obstacle(1,23.5,0,0,3,4.5,1.8)])
        self.assertEqual(ttc,3.)
        self.assertEqual(parts['longitudinal_ttc'],0.)

    def test_front_vehicle_is_detected_along_a_bend(self):
        radius=10.
        points=[dict(x=radius*math.sin(a),y=radius*(1-math.cos(a)),z=0,
            yaw=a,kappa=1/radius,s=radius*a,lane_width=4) for a in (i*.025 for i in range(61))]
        reference=ReferencePath(dict(coordinate_frame=dict(name='map'),points=points))
        lead=Obstacle(1,radius*math.sin(.7),radius*(1-math.cos(.7)),.7,3,4.5,1.8)
        _,metrics=encode_observation(EgoState(0,0,0,6,length=4.5,width=1.8),[lead],
            reference,0.,longitudinal_ttc=True)
        self.assertIsNone(metrics['min_ttc_s'])
        self.assertAlmostEqual(metrics['longitudinal_ttc_s'],(7-4.5)/3)


class EndpointMetricTests(unittest.TestCase):
    def test_signed_endpoint_distance_works_in_both_directions(self):
        for reverse,x,yaw in ((False,54,0),(True,-4,math.pi)):
            obs,metrics=encode_observation(EgoState(x,0,yaw,4),[],ReferencePath(straight(reverse)),0)
            self.assertEqual(metrics['remaining'],0)
            self.assertAlmostEqual(metrics['remaining_signed'],-4)
            self.assertAlmostEqual(metrics['goal_overshoot_m'],4)
            self.assertEqual(len(obs['state']),31)
            self.assertEqual(len(obs['route']),32)

    def test_endpoint_plane_does_not_trigger_on_earlier_route_segment(self):
        points=[(0,-10,0),(10,-10,math.pi/2),(10,10,math.pi),(0,10,-math.pi/2),(0,1,-math.pi/2)]
        station=0;route=[]
        for i,(x,y,yaw) in enumerate(points):
            if i:station+=math.hypot(x-points[i-1][0],y-points[i-1][1])
            route.append(dict(x=x,y=y,z=0,yaw=yaw,s=station,kappa=0,lane_width=4))
        ref=ReferencePath(dict(coordinate_frame=dict(name='map'),points=route))
        _,metrics=encode_observation(EgoState(0,-10,0,2),[],ref,0)
        self.assertEqual(metrics['goal_overshoot_m'],0)
        self.assertGreater(metrics['remaining_signed'],40)


class OvershootOutcomeTests(unittest.TestCase):
    def run_frame(self,x,speed=4,collision=False,late_collision=False,**settings):
        from dataclasses import replace
        from python_onsite.rl_env import NanhuCosimEnv
        from python_onsite.simulation_session import SimulationFrame
        class Session:
            max_steer=40
            def __init__(self,*args):self.calls=0
            def reset(self,*args):return SimulationFrame(EgoState(49,0,0,4),[],1,0)
            def advance(self,decision):
                self.calls+=1
                self.decision=decision
                return SimulationFrame(EgoState(x,0,0,speed),[],2,.1,collision=collision)
            def finalize_frame(self,frame,terminal=False):
                if late_collision:
                    assert terminal
                    return replace(frame,collision=True)
                return frame
            def close(self):pass
        config=dict(backend='bicycle',dashboard=False,log_dir=None)
        config.update(settings)
        env=NanhuCosimEnv(config,session_factory=Session)
        self.addCleanup(env.close)
        env._plan=lambda request:straight()
        env.reset()
        result=env.step([1])
        return env,result

    def test_actual_overshoot_terminates_without_aeb_or_second_transition(self):
        env,(_,_,terminal,truncated,info)=self.run_frame(54)
        self.assertTrue(terminal)
        self.assertFalse(truncated)
        self.assertEqual(info['reason'],'goal_overshoot')
        self.assertEqual(info['reward_components']['goal_overshoot'],-100)
        self.assertFalse(info['safety_override'])
        self.assertEqual(info['planned_terminal_speed_mps'],6)
        self.assertFalse(env._session.decision.emergency)
        with self.assertRaises(RuntimeError):env.step([1])
        self.assertEqual(env._session.calls,1)

    def test_predicted_crossing_does_not_end_episode_before_goal_position(self):
        for x in (48.5,48.9):
            env,(_,_,terminal,truncated,info)=self.run_frame(x)
            self.assertFalse(terminal)
            self.assertFalse(truncated)
            self.assertEqual(info['reason'],'running')
            self.assertGreater(env.controller.previous_trajectory[-1].s,50)

    def test_moving_goal_receives_scaled_reward_and_ends_once(self):
        for speed,expected in ((1,100),(2,50),(6,100/6)):
            env,(_,_,terminal,truncated,info)=self.run_frame(49.5,speed=speed,action_repeat=3)
            self.assertTrue(terminal);self.assertFalse(truncated)
            self.assertEqual(info['reason'],'goal')
            self.assertEqual(info['arrive_dest'],1)
            self.assertAlmostEqual(info['reward_components']['goal'],expected)
            self.assertEqual(info['executed_ticks'],1)
            self.assertEqual(env._session.calls,1)
            with self.assertRaises(RuntimeError):env.step([1])

    def test_fast_goal_still_loses_to_real_and_finalized_collision(self):
        for settings in (dict(collision=True),dict(late_collision=True)):
            _,(_,_,terminal,truncated,info)=self.run_frame(49.5,speed=6,**settings)
            self.assertTrue(terminal);self.assertFalse(truncated)
            self.assertEqual(info['reason'],'collision')
            self.assertEqual(info['reward_components']['goal'],0)
            self.assertEqual(info['arrive_dest'],0)

    def test_stopped_goal_still_succeeds(self):
        _,(_,_,terminal,_,info)=self.run_frame(49.5,speed=0)
        self.assertTrue(terminal)
        self.assertEqual(info['reason'],'goal')
        self.assertEqual(info['reward_components']['goal'],100)

    def test_stricter_tolerance_also_applies_to_a_stopped_vehicle(self):
        _,(_,_,terminal,_,info)=self.run_frame(52,speed=0,goal_overshoot_tolerance_m=1)
        self.assertTrue(terminal)
        self.assertEqual(info['reason'],'goal_overshoot')
        self.assertEqual(info['reward_components']['goal'],0)

    def test_action_repeat_stops_at_first_actual_overshoot(self):
        env,(_,_,terminal,_,info)=self.run_frame(54,action_repeat=3)
        self.assertTrue(terminal)
        self.assertEqual(info['executed_ticks'],1)
        self.assertEqual(info['reward_components']['goal_overshoot'],-100)
        self.assertEqual(env._session.calls,1)

    def test_collision_and_late_collision_override_overshoot_failure(self):
        for settings in (dict(collision=True),dict(late_collision=True)):
            _,(_,_,terminal,_,info)=self.run_frame(54,**settings)
            self.assertTrue(terminal)
            self.assertEqual(info['reason'],'collision')
            self.assertEqual(info['reward_components']['goal_overshoot'],0)
            self.assertEqual(info['cost'],1)


if __name__=='__main__':unittest.main()
