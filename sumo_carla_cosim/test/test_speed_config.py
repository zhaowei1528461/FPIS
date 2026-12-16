"""Curve-speed tuning must raise free-road speed while retaining stop limits."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def circle_route():
    curvature=.15
    return dict(coordinate_frame=dict(name='map'),points=[dict(
        x=math.sin(i*.5*curvature)/curvature,
        y=(1-math.cos(i*.5*curvature))/curvature,
        z=0,yaw=i*.5*curvature,kappa=curvature,s=i*.5,lane_width=4)
        for i in range(81)])


class SpeedConfigTests(unittest.TestCase):
    def cap(self,config,station=0,obstacles=()):
        from python_onsite import OnsiteController,EgoState
        controller=OnsiteController(config);controller.reset(circle_route(),1)
        for _ in range(80):
            cap=controller._speed_limit(EgoState(0,0,0,3),station,0,obstacles,.1,None)
        return cap

    def fast_config(self):
        from python_onsite import PlannerConfig
        return PlannerConfig(desired_speed=6,lateral_accel_tight=.9,
            lateral_accel_medium=1.1,lateral_accel_gentle=1.3)

    def test_raising_cruise_alone_does_not_remove_curve_limit(self):
        from python_onsite import PlannerConfig
        self.assertAlmostEqual(self.cap(PlannerConfig(desired_speed=4)),
                               self.cap(PlannerConfig(desired_speed=6)))

    def test_curve_budget_raises_speed_by_expected_square_root_ratio(self):
        from python_onsite import PlannerConfig
        old=self.cap(PlannerConfig(desired_speed=6))
        new=self.cap(self.fast_config())
        self.assertAlmostEqual(new/old,math.sqrt(.9/.5),places=6)
        self.assertLessEqual(new,6)

    def test_fast_profile_keeps_following_and_end_stop(self):
        from python_onsite import Obstacle
        obstacle=Obstacle(1,4,0,0,0,4.5,1.8)
        self.assertEqual(self.cap(self.fast_config(),obstacles=[dict(actor=obstacle,s=4,d=0,heading=0)]),0)
        self.assertEqual(self.cap(self.fast_config(),station=39.5),0)

    def test_nonpositive_curve_budget_is_rejected(self):
        config=self.fast_config();config.lateral_accel_tight=0
        with self.assertRaises(ValueError):config.validate()
