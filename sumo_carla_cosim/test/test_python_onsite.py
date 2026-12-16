import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def straight_route(length=100):
    return dict(schema_version='global_path/1.0',coordinate_frame=dict(name='map',handedness='right'),
        points=[dict(x=i*.5,y=0,z=0,yaw=0,kappa=0,s=i*.5,lane_width=4)
                for i in range(int(length*2)+1)])


class OnsiteTests(unittest.TestCase):
    def test_polynomials_match_original_cpp_boundary_conditions(self):
        from python_onsite.trajectory import quartic,quintic,evaluate
        q=quartic(3,2,0,5,0,5)
        self.assertAlmostEqual(evaluate(q,0),3)
        self.assertAlmostEqual(evaluate(q,0,1),2)
        self.assertAlmostEqual(evaluate(q,5,1),5)
        self.assertAlmostEqual(evaluate(q,5,2),0)
        d=quintic(1,.3,0,-1,0,0,5)
        self.assertAlmostEqual(evaluate(d,5),-1)
        self.assertAlmostEqual(evaluate(d,5,1),0)
        self.assertAlmostEqual(evaluate(d,5,2),0)

    def test_obb_collision_uses_full_vehicle_shapes(self):
        from python_onsite.geometry import Box,overlap
        self.assertTrue(overlap(Box(0,0,4.5,1.8,0),Box(3,0,4.5,1.8,math.pi/4)))
        self.assertFalse(overlap(Box(0,0,4.5,1.8,0),Box(0,5,4.5,1.8,0)))

    def test_ctra_time_zero_and_turn(self):
        from python_onsite.geometry import predict_ctra
        self.assertEqual(predict_ctra(0,0,0,2,0,.5,0),(0,0,0,2))
        x,y,_,_=predict_ctra(0,0,0,2,0,.5,2)
        self.assertAlmostEqual(x,4*math.sin(1))
        self.assertAlmostEqual(y,4*(1-math.cos(1)))

    def test_free_road_generates_forward_decision_and_control(self):
        from python_onsite import OnsiteController,EgoState
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=1)
        result=controller.step(EgoState(0,0,0,0),[],dt=.1)
        self.assertFalse(result.emergency)
        self.assertGreater(result.target_speed,0)
        self.assertGreater(result.throttle,0)
        self.assertGreater(result.candidates_safe,0)

    def test_close_obstacle_brakes_from_first_frame(self):
        from python_onsite import OnsiteController,EgoState,Obstacle
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=1)
        result=controller.step(EgoState(0,0,0,3),[Obstacle(9,4,0,0,0,4.5,1.8)],dt=.1)
        self.assertEqual(result.throttle,0)
        self.assertGreater(result.brake,0)

    def test_measured_ego_yaw_is_used_for_initial_collision(self):
        from python_onsite import OnsiteController,EgoState,Obstacle
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=1)
        result=controller.step(EgoState(0,0,.5,3),[Obstacle(9,0,2.3,0,0,4.5,1.8)],dt=.1)
        self.assertEqual(result.throttle,0)
        self.assertTrue(result.emergency)
        self.assertGreater(result.brake,0)

    def test_leading_vehicle_reduces_requested_speed(self):
        from python_onsite import OnsiteController,EgoState,Obstacle
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=1)
        free=controller.step(EgoState(0,0,0,4),[],dt=.1)
        controller.reset(straight_route(),episode_id=2)
        following=controller.step(EgoState(0,0,0,4),[Obstacle(9,15,0,0,1,4.5,1.8)],dt=.1)
        self.assertLess(following.speed_limit,free.speed_limit)

    def test_episode_reset_discards_previous_projection_pid_and_trajectory(self):
        from python_onsite import OnsiteController,EgoState
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=1)
        controller.step(EgoState(60,0,0,3),[],dt=.1)
        controller.reset(straight_route(),episode_id=2)
        result=controller.step(EgoState(0,0,0,0),[],dt=.1)
        self.assertLess(result.station,1)
        self.assertEqual(result.episode_id,2)

    def test_original_brake_lut_can_be_loaded(self):
        from python_onsite.control import BrakeLUT
        package=Path(__file__).resolve().parents[1]
        path=package/'python_onsite/assets/brake_lut_speed_pressure.csv'
        self.assertGreater(BrakeLUT(path).pressure(3,1),0)

    def test_feedforward_and_lqr_match_original_cpp_coefficients(self):
        from python_onsite.control import feedforward,lqr_feedback
        from python_onsite import PlannerConfig
        self.assertAlmostEqual(feedforward(0,.1,PlannerConfig()),16.3292971612,places=7)
        self.assertAlmostEqual(lqr_feedback(.1,0,.05,0),-3.70251,places=7)

    def test_stale_upstream_decision_is_rejected_after_reset(self):
        from python_onsite import OnsiteController,EgoState
        controller=OnsiteController()
        controller.reset(straight_route(),episode_id=2)
        with self.assertRaisesRegex(ValueError,'Stale'):
            controller.step(EgoState(0,0,0,0),[],decision={'episode_id':1,'target_speed':3})

    def test_offline_straight_loop_reaches_goal_and_stops(self):
        from python_onsite import OnsiteController
        from python_onsite.simulation import offline_episode
        route=straight_route(25)
        controller=OnsiteController()
        controller.reset(route,1)
        report=offline_episode(controller,route,steps=400)
        self.assertEqual(report['status'],'passed')
        self.assertLess(report['final_speed_mps'],.2)


if __name__=='__main__':
    unittest.main()
