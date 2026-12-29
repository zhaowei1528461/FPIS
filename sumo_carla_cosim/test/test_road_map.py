"""Road layer geometry must use exactly the dashboard's CARLA coordinates."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.request import urlopen

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))


class RoadMapTests(unittest.TestCase):
    def straight_map(self,directory):
        from global_planner.xodr import OpenDriveMap
        path=Path(directory)/'test.xodr'
        path.write_text('''<OpenDRIVE>
          <header><offset x="100" y="200" z="0" hdg="1.5707963267948966"/></header>
          <road id="1" length="10" junction="-1">
            <planView><geometry s="0" x="0" y="0" hdg="0" length="10"><line/></geometry></planView>
            <lanes><laneSection s="0"><center><lane id="0" type="none"/></center>
              <right><lane id="-1" type="driving"><width sOffset="0" a="4" b="0" c="0" d="0"/></lane></right>
            </laneSection></lanes>
          </road></OpenDRIVE>''',encoding='utf-8')
        return OpenDriveMap(path)

    def test_carla_xy_offset_rotation_width_and_polygon(self):
        from python_onsite.road_map import build_road_map
        with tempfile.TemporaryDirectory() as directory:
            data=build_road_map(self.straight_map(directory))
        self.assertEqual(data['coordinate_frame'],'carla')
        self.assertEqual(len(data['lanes']),1)
        lane=data['lanes'][0]
        self.assertAlmostEqual(lane['centerline'][0][0],102)
        self.assertAlmostEqual(lane['centerline'][0][1],-200)
        self.assertAlmostEqual(lane['centerline'][-1][1],-210)
        self.assertAlmostEqual(data['bounds']['min_x'],100)
        self.assertAlmostEqual(data['bounds']['max_x'],104)
        self.assertEqual(len(lane['polygon']),2*len(lane['centerline']))
        self.assertTrue(all(math.isfinite(v) for p in lane['polygon'] for v in p))
        json.dumps(data,allow_nan=False)

    def test_nanhu_map_covers_global_route_in_same_coordinate_frame(self):
        from global_planner import GlobalPlanner
        from python_onsite.road_map import build_road_map
        planner=GlobalPlanner(BASE/'scenarios/nanhu_course_map/carla_huandao_map1.xodr')
        data=build_road_map(planner.map)
        request=json.loads((BASE/'examples/nanhu_route.json').read_text(encoding='utf-8'))
        route=planner.plan(request)
        self.assertEqual(len(data['lanes']),len(planner.map.lanes))
        bounds=data['bounds']
        for p in route['points']:
            self.assertLessEqual(bounds['min_x']-.1,p['x'])
            self.assertGreaterEqual(bounds['max_x']+.1,p['x'])
            self.assertLessEqual(bounds['min_y']-.1,-p['y'])
            self.assertGreaterEqual(bounds['max_y']+.1,-p['y'])

    def test_http_map_is_static_and_available_before_first_episode(self):
        from python_onsite.live_display import LiveDashboard
        with tempfile.TemporaryDirectory() as directory:
            with LiveDashboard(port=0,open_browser=False,map_data=self.straight_map(directory)) as dashboard:
                with urlopen(dashboard.url+'api/map',timeout=2) as response:
                    first=json.load(response)
                dashboard.buffer.reset(dict(points=[dict(x=102,y=200)]),1)
                with urlopen(dashboard.url+'api/map',timeout=2) as response:
                    self.assertEqual(json.load(response),first)
                self.assertEqual(first['coordinate_frame'],'carla')
                self.assertEqual(len(first['lanes']),1)

    def test_empty_optional_map_and_invalid_sampling_resolution(self):
        from python_onsite.road_map import build_road_map
        self.assertEqual(build_road_map(None)['lanes'],[])
        with tempfile.TemporaryDirectory() as directory:
            model=self.straight_map(directory)
            for resolution in (0,-1,float('nan'),float('inf')):
                with self.assertRaises(ValueError):build_road_map(model,resolution)
