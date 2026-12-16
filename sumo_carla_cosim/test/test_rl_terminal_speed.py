"""Policy-owned longitudinal decisions with trajectory-only physical bounds."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_onsite import EgoState, Obstacle, OnsiteController, PlannerConfig
from python_onsite.trajectory import evaluate


def route(length=100, curvature=0):
    return dict(coordinate_frame=dict(name='map'), points=[
        dict(x=i*.5,y=0,z=0,yaw=0,kappa=curvature,s=i*.5,lane_width=4)
        for i in range(int(length*2)+1)])


class BoundedTerminalTests(unittest.TestCase):
    def trajectory(self, speed, target, acceleration=3, deceleration=3, jerk=1000, duration=5):
        from python_onsite.trajectory import bounded_quartic
        return bounded_quartic(10, speed, target, duration, acceleration, deceleration, jerk)

    def test_feasible_request_is_exact_terminal_boundary(self):
        q, terminal=self.trajectory(2, 5)
        self.assertEqual(terminal, 5)
        self.assertAlmostEqual(evaluate(q, 0), 10)
        self.assertAlmostEqual(evaluate(q, 0, 1), 2)
        self.assertAlmostEqual(evaluate(q, 5, 1), 5)
        self.assertAlmostEqual(evaluate(q, 0, 2), 0)
        self.assertAlmostEqual(evaluate(q, 5, 2), 0)

    def test_unreachable_request_projects_to_continuous_acceleration_bound(self):
        q, terminal=self.trajectory(0, 6, acceleration=.3)
        self.assertAlmostEqual(terminal, 1)
        self.assertAlmostEqual(evaluate(q, 2.5, 2), .3)
        self.assertAlmostEqual(evaluate(q, 5, 1), 1)

    def test_deceleration_bound_does_not_replace_request_with_full_braking(self):
        q, terminal=self.trajectory(6, 0, deceleration=.6)
        self.assertAlmostEqual(terminal, 4)
        self.assertAlmostEqual(evaluate(q, 2.5, 2), -.6)

    def test_jerk_bound_applies_to_acceleration_and_braking(self):
        for speed,target,want in ((1,6,1.2),(1,0,.8)):
            q,terminal=self.trajectory(speed,target,jerk=.3,duration=2)
            self.assertAlmostEqual(terminal,want)
            for i in range(101):
                t=2*i/100
                self.assertLessEqual(abs(evaluate(q,t,3)),.3+1e-9)
                self.assertGreaterEqual(evaluate(q,t,1),-1e-9)


class TerminalControllerTests(unittest.TestCase):
    def controller(self, path=None, **config):
        controller=OnsiteController(PlannerConfig(**config),terminal_speed_control=True)
        controller.reset(path or route(),1)
        return controller

    def step(self, controller, speed=2, target=5, x=0, obstacles=()):
        return controller.step(EgoState(x,0,0,speed),list(obstacles),.1,
            decision=dict(episode_id=1,step_id=controller.step_id,target_speed=target))

    def test_curvature_road_limit_and_obstacles_do_not_override_terminal_speed(self):
        controller=self.controller(route(curvature=.2),road_speed_limit=1)
        obstacles=[Obstacle(9,0,0,0,0,4.5,1.8),Obstacle(10,7,0,0,0,4.5,1.8)]
        with patch.object(controller,'_speed_limit',side_effect=AssertionError('rule cap')), \
             patch.object(controller,'_predict',side_effect=AssertionError('prediction')), \
             patch.object(controller,'_collision_and_cost',side_effect=AssertionError('collision rejection')):
            result=self.step(controller,obstacles=obstacles)
        self.assertFalse(result.emergency)
        self.assertFalse(result.no_solution)
        self.assertEqual(result.terminal_speed,5)
        self.assertAlmostEqual(controller.previous_trajectory[-1].speed,5)
        self.assertEqual(result.candidates_all,1)

    def test_different_requests_produce_their_own_terminal_speeds(self):
        for target in (0,1.37,4.93,6):
            controller=self.controller()
            result=self.step(controller,target=target)
            self.assertAlmostEqual(controller.previous_trajectory[-1].speed,target)
            self.assertAlmostEqual(result.requested_terminal_speed,target)

    def test_route_end_is_not_a_stop_or_a_trajectory_rejection(self):
        for x in (9.5,10,11):
            controller=self.controller(route(10))
            result=self.step(controller,speed=4,target=4,x=x)
            self.assertFalse(result.goal)
            self.assertFalse(result.emergency)
            self.assertEqual(result.target_speed,4)
            self.assertEqual(result.brake,0)
            self.assertGreater(controller.previous_trajectory[-1].s,10)

    def test_physical_projection_is_reported_and_does_not_trigger_aeb(self):
        controller=self.controller(max_acceleration=.3)
        result=self.step(controller,speed=0,target=6)
        self.assertEqual(result.requested_terminal_speed,6)
        self.assertAlmostEqual(result.terminal_speed,1)
        self.assertTrue(result.physical_limited)
        self.assertFalse(result.emergency)
        self.assertGreater(result.throttle,0)
        self.assertEqual(result.brake,0)

    def test_invalid_tracking_raises_without_issuing_emergency_control(self):
        controller=self.controller()
        with patch.object(controller,'_tracking',side_effect=ValueError('invalid corridor')), \
             patch.object(controller.mapper,'convert',side_effect=AssertionError('control issued')):
            with self.assertRaisesRegex(ValueError,'invalid corridor'):
                self.step(controller)

    def test_missing_policy_request_is_explicit_error(self):
        controller=self.controller()
        with self.assertRaisesRegex(ValueError,'terminal|target_speed'):
            controller.step(EgoState(0,0,0,0),[],.1)

    def test_display_does_not_stack_overshoot_points_at_route_endpoint(self):
        from python_onsite.telemetry import selected_plan
        controller=self.controller(route(10))
        result=self.step(controller,speed=4,target=4,x=9.5)
        plan=selected_plan(controller,result)
        self.assertLess(len(plan),len(controller.previous_trajectory))
        self.assertTrue(all(p['x']<=10 for p in plan))
        self.assertLessEqual(sum(abs(p['x']-10)<1e-9 for p in plan),1)

    def test_legacy_display_does_not_claim_zero_terminal_speed(self):
        from python_onsite.telemetry import build_snapshot
        controller=OnsiteController()
        controller.reset(route(),1)
        result=controller.step(EgoState(0,0,0,0),[],.1)
        snapshot=build_snapshot(controller,EgoState(0,0,0,0),[],result,.1)
        self.assertNotIn('requested_terminal_speed_mps',snapshot)
        self.assertNotIn('planned_terminal_speed_mps',snapshot)


class TerminalEnvTests(unittest.TestCase):
    def test_real_rl_env_enables_terminal_mode_and_reports_boundary(self):
        from python_onsite.rl_env import NanhuCosimEnv
        with NanhuCosimEnv(dict(backend='bicycle',dashboard=False,log_dir=None,max_steps=2)) as env:
            env._plan=lambda request:route()
            env.reset()
            _,_,_,_,info=env.step([1])
            self.assertTrue(env.controller.terminal_speed_control)
            self.assertEqual(info['requested_terminal_speed_mps'],6)
            self.assertEqual(info['planned_terminal_speed_mps'],6)
            self.assertFalse(info['physical_limited'])
            self.assertFalse(info['safety_override'])
            self.assertAlmostEqual(env.controller.previous_trajectory[-1].speed,6)


if __name__=='__main__':
    unittest.main()
