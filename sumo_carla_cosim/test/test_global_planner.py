import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def network_file(directory):
    def road(rid, points, pred='', succ='', junction='-1'):
        geometries = []
        station = 0.0
        for a, b in zip(points, points[1:]):
            length = math.hypot(b[0]-a[0], b[1]-a[1])
            heading = math.atan2(b[1]-a[1], b[0]-a[0])
            geometries.append(f'<geometry s="{station}" x="{a[0]}" y="{a[1]}" hdg="{heading}" length="{length}"><line/></geometry>')
            station += length
        return f'''<road id="{rid}" length="{station}" junction="{junction}">
        <link>{pred}{succ}</link><planView>{''.join(geometries)}</planView>
        <lanes><laneOffset s="0" a="2" b="0" c="0" d="0"/>
        <laneSection s="0"><center><lane id="0" type="none"/></center><right>
        <lane id="-1" type="driving"><link><predecessor id="-1"/><successor id="-1"/></link>
        <width sOffset="0" a="4" b="0" c="0" d="0"/></lane>
        </right></laneSection></lanes></road>'''
    text = '<OpenDRIVE><header/>'
    text += road('A', [(0,0),(10,0)], succ='<successor elementType="junction" elementId="J"/>')
    text += road('I', [(10,0),(12,0)], succ='<successor elementType="road" elementId="C" contactPoint="start"/>', junction='J')
    text += road('C', [(12,0),(22,0)], succ='<successor elementType="junction" elementId="K"/>')
    text += road('D', [(10,0),(10,10),(22,10),(22,0)], succ='<successor elementType="junction" elementId="K"/>', junction='J')
    text += road('B', [(22,0),(32,0)], junction='K')
    text += '''<junction id="J"><connection incomingRoad="A" connectingRoad="I" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
    <connection incomingRoad="A" connectingRoad="D" contactPoint="start"><laneLink from="-1" to="-1"/></connection></junction>
    <junction id="K"><connection incomingRoad="C" connectingRoad="B" contactPoint="start"><laneLink from="-1" to="-1"/></connection>
    <connection incomingRoad="D" connectingRoad="B" contactPoint="start"><laneLink from="-1" to="-1"/></connection></junction></OpenDRIVE>'''
    path = Path(directory) / 'map.xodr'
    path.write_text(text, encoding='utf-8')
    return path


class PlannerTests(unittest.TestCase):
    def setUp(self):
        from global_planner import GlobalPlanner
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.planner = GlobalPlanner(network_file(self.directory.name))

    def test_astar_chooses_short_branch_and_includes_internal_lane(self):
        route = self.planner.plan({'start': {'road_id': 'A', 'lane_id': -1, 's': 2},
                                   'goal': {'road_id': 'B', 'lane_id': -1, 's': 8}})
        self.assertEqual(route['road_sequence'], ['A', 'I', 'C', 'B'])
        self.assertIn('I:0:-1', route['lane_sequence'])
        self.assertAlmostEqual(route['points'][0]['x'], 2)
        self.assertAlmostEqual(route['points'][-1]['x'], 30)
        self.assertAlmostEqual(route['points'][-1]['s'], 28, places=5)
        self.assertLess(max(abs(p['kappa']) for p in route['points']), 1e-7)

    def test_no_reverse_shortcut_on_same_lane(self):
        with self.assertRaisesRegex(ValueError, 'No directed route'):
            self.planner.plan({'start': {'road_id': 'A', 'lane_id': -1, 's': 8},
                               'goal': {'road_id': 'A', 'lane_id': -1, 's': 2}})

    def test_waypoint_forces_long_branch_and_is_preserved(self):
        route = self.planner.plan({'start': {'road_id': 'A', 'lane_id': -1, 's': 2},
                                   'via': [{'road_id': 'D', 'lane_id': -1, 's': 15}],
                                   'goal': {'road_id': 'B', 'lane_id': -1, 's': 8}})
        self.assertEqual(route['road_sequence'], ['A', 'D', 'B'])
        via = route['anchors'][1]
        self.assertTrue(any(math.hypot(p['x']-via['x'], p['y']-via['y']) < 1e-7
                            for p in route['points']))

    def test_all_xy_input_preserves_multiple_ordered_waypoints(self):
        route=self.planner.plan(dict(input_frame='map',start=dict(x=2,y=0),
            via=[dict(x=10,y=5),dict(x=17,y=10)],goal=dict(x=30,y=0)))
        self.assertEqual(route['road_sequence'],['A','D','B'])
        self.assertEqual(len(route['anchors']),4)
        indices=route['smoothing']['anchor_point_indices']
        self.assertTrue(all(b>a for a,b in zip(indices,indices[1:])))
        for wanted,index in zip([(2,0),(10,5),(17,10),(30,0)],indices):
            point=route['points'][index]
            self.assertLess(math.hypot(point['x']-wanted[0],point['y']-wanted[1]),1e-7)

    def test_carla_xy_and_map_xy_project_to_same_lane(self):
        from global_planner import GlobalPlanner
        root = ET.parse(network_file(self.directory.name)).getroot()
        root.find('./road/lanes/laneOffset').set('a','0')
        path = Path(self.directory.name)/'carla_frame.xodr'
        ET.ElementTree(root).write(path)
        route = GlobalPlanner(path).plan({'input_frame': 'carla',
            'start': {'x':2,'y':2,'yaw':0},
            'goal': {'road_id':'A','lane_id':-1,'s':8}})
        self.assertEqual(route['anchors'][0]['road_id'], 'A')
        self.assertAlmostEqual(route['anchors'][0]['road_s'], 2)
        self.assertAlmostEqual(route['points'][0]['y'],-2)
        self.assertEqual(route['coordinate_frame']['name'], 'map')

    def test_off_map_anchor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'snap'):
            self.planner.plan({'start': {'x': 999, 'y': 999},
                               'goal': {'road_id': 'B', 'lane_id': -1, 's': 8}})

    def test_lane_position_out_of_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.planner.plan({'start': {'road_id': 'A', 'lane_id': -1, 's': 20},
                               'goal': {'road_id': 'B', 'lane_id': -1, 's': 8}})

    def test_unsupported_frame_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'frame'):
            self.planner.plan({'input_frame': 'sumo',
                               'start': {'x': 102, 'y': 200},
                               'goal': {'road_id': 'B', 'lane_id': -1, 's': 8}})

    def test_smoothing_removes_short_digitization_backtrack(self):
        from global_planner.smoothing import smooth
        route = dict(raw=[(0,0,0,0,4),(5,0,0,5,4),(4.9,0,0,5.1,4),(10,0,0,10,4)],
                     keys=['lane']*4,stations=[0,5,5.1,10.2],anchor_stations=[0,10.2])
        points,_ = smooth(route)
        self.assertTrue(all(b['x']>a['x'] for a,b in zip(points,points[1:])))
        self.assertLess(max(abs(p['yaw']) for p in points),1e-7)

    def test_positive_lane_travels_against_road_s(self):
        from global_planner import GlobalPlanner
        root = ET.parse(network_file(self.directory.name)).getroot()
        road = root.find('road')
        section = road.find('./lanes/laneSection')
        section.find('right').tag = 'left'
        section.find('./left/lane').set('id','1')
        lane = section.find('./left/lane')
        for link in lane.findall('./link/*'):
            link.set('id','1')
        ET.ElementTree(root).write(Path(self.directory.name)/'positive.xodr')
        planner = GlobalPlanner(Path(self.directory.name)/'positive.xodr')
        route = planner.plan({'start':{'road_id':'A','lane_id':1,'s':8},
                              'goal':{'road_id':'A','lane_id':1,'s':2}})
        self.assertAlmostEqual(route['points'][0]['x'],8)
        self.assertAlmostEqual(route['points'][-1]['x'],2)
        self.assertAlmostEqual(abs(route['points'][0]['yaw']),math.pi)

    def test_lane_section_links_are_followed(self):
        from global_planner import GlobalPlanner
        import copy
        root = ET.parse(network_file(self.directory.name)).getroot()
        road = root.find('road')
        second = copy.deepcopy(road.find('./lanes/laneSection'))
        second.set('s','5')
        road.find('lanes').append(second)
        path = Path(self.directory.name)/'sections.xodr'
        ET.ElementTree(root).write(path)
        route = GlobalPlanner(path).plan({'start':{'road_id':'A','lane_id':-1,'s':2},
                                         'goal':{'road_id':'A','lane_id':-1,'s':8}})
        self.assertEqual(route['lane_sequence'],['A:0:-1','A:1:-1'])
        self.assertAlmostEqual(route['points'][-1]['s'],6)

    def test_arc_centerline_uses_lane_width_offset(self):
        from global_planner.xodr import OpenDriveMap
        root = ET.parse(network_file(self.directory.name)).getroot()
        road = root.find('road')
        road.find('./lanes/laneOffset').set('a','0')
        geometry = road.find('./planView/geometry')
        geometry.remove(geometry.find('line'))
        ET.SubElement(geometry,'arc',curvature='0.1')
        path = Path(self.directory.name)/'arc.xodr'
        ET.ElementTree(root).write(path)
        point = OpenDriveMap(path).lanes['A:0:-1'].at(0)
        end = OpenDriveMap(path).lanes['A:0:-1'].samples[-1]
        self.assertAlmostEqual(point[1],-2)
        self.assertAlmostEqual(end[0],12*math.sin(1),places=6)
        self.assertAlmostEqual(end[1],10-12*math.cos(1),places=6)

    def test_noisy_centerline_curvature_is_smoothed(self):
        from global_planner.smoothing import smooth
        raw = [(i*0.1,0.08*math.sin(i*0.1*2*math.pi/2.7),0,i*0.1,4)
               for i in range(301)]
        stations = [0.0]
        for a,b in zip(raw,raw[1:]):
            stations.append(stations[-1]+math.hypot(b[0]-a[0],b[1]-a[1]))
        route = dict(raw=raw,keys=['lane']*len(raw),stations=stations,
                     anchor_stations=[0,stations[-1]])
        points,_ = smooth(route)
        self.assertLess(max(abs(p['kappa']) for p in points),0.025)

    def test_road_contact_end_enters_positive_lane(self):
        from global_planner import GlobalPlanner
        root = ET.parse(network_file(self.directory.name)).getroot()
        source = root.find('road')
        source.find('./link/successor').attrib.update(elementType='road',elementId='B',contactPoint='end')
        source.find('./lanes/laneSection/right/lane/link/successor').set('id','1')
        source.find('./lanes/laneOffset').set('a','0')
        target = next(r for r in root.findall('road') if r.get('id')=='B')
        target.find('./planView/geometry').attrib.update(x='20',y='0',hdg=str(math.pi))
        target.find('./lanes/laneOffset').set('a','0')
        target.find('./lanes/laneSection/right').tag = 'left'
        target.find('./lanes/laneSection/left/lane').set('id','1')
        path = Path(self.directory.name)/'contact_end.xodr'
        ET.ElementTree(root).write(path)
        route = GlobalPlanner(path).plan({'start':{'road_id':'A','lane_id':-1,'s':2},
                                         'goal':{'road_id':'B','lane_id':1,'s':2}})
        self.assertEqual(route['road_sequence'],['A','B'])
        self.assertAlmostEqual(route['points'][-1]['x'],18)
        self.assertAlmostEqual(route['points'][-1]['y'],-2)

    def test_same_lane_backward_goal_uses_directed_loop(self):
        from global_planner import GlobalPlanner
        root = ET.parse(network_file(self.directory.name)).getroot()
        road = root.find('road')
        road.set('length','40')
        road.find('./link/successor').attrib.update(elementType='road',elementId='A',contactPoint='start')
        view = road.find('planView')
        view.clear()
        for i,(x,y,heading) in enumerate([(0,0,0),(10,0,math.pi/2),(10,10,math.pi),(0,10,-math.pi/2)]):
            geometry = ET.SubElement(view,'geometry',s=str(i*10),x=str(x),y=str(y),hdg=str(heading),length='10')
            ET.SubElement(geometry,'line')
        path = Path(self.directory.name)/'loop.xodr'
        ET.ElementTree(root).write(path)
        route = GlobalPlanner(path).plan({'start':{'road_id':'A','lane_id':-1,'s':8},
                                         'goal':{'road_id':'A','lane_id':-1,'s':2}})
        self.assertAlmostEqual(route['summary']['astar_cost_m'],34)
        self.assertAlmostEqual(route['points'][0]['x'],8)
        self.assertAlmostEqual(route['points'][-1]['x'],2)

    def test_discontinuous_xodr_link_is_not_bridged(self):
        from global_planner import GlobalPlanner
        root = ET.parse(network_file(self.directory.name)).getroot()
        source = root.find('road')
        source.find('./link/successor').attrib.update(elementType='road',elementId='B',contactPoint='start')
        path = Path(self.directory.name)/'gap.xodr'
        ET.ElementTree(root).write(path)
        with self.assertRaisesRegex(ValueError,'geometry gaps'):
            GlobalPlanner(path).plan({'start':{'road_id':'A','lane_id':-1,'s':2},
                                      'goal':{'road_id':'B','lane_id':-1,'s':8}})

    def test_road_link_cannot_enter_lane_that_starts_in_middle_of_road(self):
        from global_planner import GlobalPlanner
        import copy
        root = ET.parse(network_file(self.directory.name)).getroot()
        source = root.find('road')
        source.find('./link/successor').attrib.update(elementType='road',elementId='B',contactPoint='start')
        target = next(r for r in root.findall('road') if r.get('id')=='B')
        target.find('./planView/geometry').set('x','5')
        first = target.find('./lanes/laneSection')
        second = copy.deepcopy(first)
        second.set('s','5')
        first.find('./right/lane').set('type','shoulder')
        target.find('lanes').append(second)
        path = Path(self.directory.name)/'interior_lane.xodr'
        ET.ElementTree(root).write(path)
        with self.assertRaisesRegex(ValueError,'No directed route'):
            GlobalPlanner(path).plan({'start':{'road_id':'A','lane_id':-1,'s':2},
                                      'goal':{'road_id':'B','lane_id':-1,'s':8}})

    def test_goal_at_shared_boundary_keeps_requested_lane_identity(self):
        route = self.planner.plan({'start':{'road_id':'A','lane_id':-1,'s':2},
                                   'goal':{'road_id':'I','lane_id':-1,'s':0}})
        self.assertEqual(route['points'][-1]['road_id'],'I')
        self.assertAlmostEqual(route['points'][-1]['road_s'],0)

    def test_exported_samples_obey_curvature_limit(self):
        from global_planner.smoothing import smooth
        import random
        rng = random.Random(23)
        for trial in range(34):
            raw = [(i*.2,rng.uniform(-.15,.15),0,i*.2,10) for i in range(60)]
        stations = [0.0]
        for a,b in zip(raw,raw[1:]):
            stations.append(stations[-1]+math.hypot(b[0]-a[0],b[1]-a[1]))
        route = dict(raw=raw,keys=['lane']*len(raw),stations=stations,
                     anchor_stations=[0,stations[-1]])
        cap = 1.0057856582347569
        try:
            points,diagnostics = smooth(route,smoothing_weight=0,max_deviation=1,max_curvature=cap)
        except ValueError as error:
            self.assertIn('max_curvature',str(error))
        else:
            self.assertLessEqual(max(abs(p['kappa']) for p in points),cap)
            self.assertLessEqual(max(abs(p['kappa']) for p in points),diagnostics['max_abs_curvature_per_m']+1e-9)


class NanhuIntegrationTests(unittest.TestCase):
    def test_cli_exports_consistent_path_from_external_working_directory(self):
        import csv
        package = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'output'
            command = [sys.executable,str(package/'plan_global_route.py'),
                       '--xodr',str(package/'scenarios/nanhu_course_map/carla_huandao_map1.xodr'),
                       '--request',str(package/'examples/nanhu_route.json'),
                       '--output-dir',str(output)]
            result = subprocess.run(command,cwd=directory,capture_output=True,
                                    encoding='utf-8',errors='replace')
            self.assertEqual(result.returncode,0,result.stderr)
            route = json.loads((output/'global_route.json').read_text(encoding='utf-8'))
            self.assertEqual(route['source']['type'],'OpenDRIVE')
            self.assertEqual(route['road_sequence'],['13','17','3','69','55','65','54','46'])
            self.assertGreater(len(route['points']),100)
            self.assertTrue(all(b['s']>a['s'] for a,b in zip(route['points'],route['points'][1:])))
            for anchor,index in zip(route['anchors'],route['smoothing']['anchor_point_indices']):
                point = route['points'][index]
                self.assertLess(math.hypot(point['x']-anchor['x'],point['y']-anchor['y']),1e-7)
                self.assertEqual(point['road_id'],anchor['road_id'])
                self.assertAlmostEqual(point['road_s'],anchor['road_s'])
            with (output/'global_path_xy.csv').open(newline='',encoding='utf-8') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows),len(route['points']))
            self.assertEqual(set(rows[0]),{'x','y'})


if __name__ == '__main__':
    unittest.main()
