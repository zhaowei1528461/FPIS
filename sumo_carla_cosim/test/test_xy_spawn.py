import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class XYSpawnTests(unittest.TestCase):
    def route(self,frame='carla',start=None):
        return dict(request=dict(input_frame=frame,start=start or dict(x=10.2,y=-20.3)),
                    points=[dict(x=10,y=20,yaw=.5,z=0)])

    def test_carla_xy_spawn_is_not_replaced_by_projected_centerline(self):
        from python_onsite.coordinates import resolve_spawn_xy
        pose=resolve_spawn_xy(self.route())
        self.assertEqual((pose['x'],pose['y']),(10.2,-20.3))
        self.assertAlmostEqual(pose['yaw_deg'],-math.degrees(.5))

    def test_map_xy_is_reflected_once_and_explicit_yaw_is_converted(self):
        from python_onsite.coordinates import resolve_spawn_xy
        pose=resolve_spawn_xy(self.route('map',dict(x=10.2,y=20.3,yaw=.2)))
        self.assertEqual((pose['x'],pose['y']),(10.2,-20.3))
        self.assertAlmostEqual(pose['yaw_deg'],-math.degrees(.2))

    def test_explicit_carla_yaw_keeps_degrees(self):
        from python_onsite.coordinates import resolve_spawn_xy
        pose=resolve_spawn_xy(self.route(start=dict(x=10,y=-20,yaw=90)))
        self.assertEqual(pose['yaw_deg'],90)

    def test_nonfinite_spawn_is_rejected(self):
        from python_onsite.coordinates import resolve_spawn_xy
        with self.assertRaises(ValueError):
            resolve_spawn_xy(self.route(start=dict(x=float('nan'),y=0)))

    def test_legacy_lane_request_keeps_centerline_spawn(self):
        from python_onsite.coordinates import resolve_spawn_xy
        pose=resolve_spawn_xy(self.route(start=dict(road_id='13',lane_id=-1,s=8)))
        self.assertEqual((pose['x'],pose['y']),(10,-20))

    def test_offline_replay_also_starts_at_requested_xy(self):
        from python_onsite import OnsiteController
        from python_onsite.simulation import offline_episode
        route=dict(request=dict(input_frame='map',start=dict(x=0,y=.5)),
            coordinate_frame=dict(name='map'),points=[dict(x=i*.5,y=0,z=0,yaw=0,kappa=0,
            s=i*.5,lane_width=4) for i in range(101)])
        controller=OnsiteController();controller.reset(route,1)
        result=offline_episode(controller,route,steps=1)
        self.assertAlmostEqual(result['trace'][0]['y'],.5)
