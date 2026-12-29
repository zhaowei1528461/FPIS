import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
from contextlib import redirect_stdout,redirect_stderr
import io

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))


class CurriculumTests(unittest.TestCase):
    def test_course_parameters_increase_and_cover_five_stages(self):
        from python_onsite.curriculum import difficulty_parameters
        items=[difficulty_parameters(i,500) for i in range(500)]
        self.assertEqual([items[i]['stage'] for i in (0,100,200,300,400)],
                         ['warmup','easy','medium','hard','challenge'])
        self.assertEqual(sum(p['initial_npcs']==0 for p in items),100)
        for key in ('initial_npcs','total_flow_vph'):
            values=[p[key] for p in items]
            self.assertEqual(values,sorted(values))
        self.assertGreater(items[-1]['initial_npcs'],20)

    def test_catalog_has_ten_valid_xy_routes_and_forces_ring_for_northwest_exit(self):
        from global_planner import GlobalPlanner
        from python_onsite.curriculum import build_route_catalog
        planner=GlobalPlanner(BASE.parent/'nanhu_map/carla_huandao_map1.xodr')
        catalog=build_route_catalog(planner)
        self.assertEqual(len(catalog),10)
        self.assertEqual(len({c['entry_group'] for c in catalog}),2)
        self.assertEqual(len({c['exit_group'] for c in catalog}),3)
        for item in catalog:
            request=item['request']
            self.assertEqual(request['input_frame'],'carla')
            self.assertNotIn('road_id',request['start'])
            route=planner.plan(request)
            self.assertGreater(route['summary']['length_m'],100)
            self.assertLessEqual(route['smoothing']['max_abs_curvature_per_m'],.25)
            if item['entry_road']=='14' and item['exit_road']=='9':
                self.assertIn('68',route['road_sequence'])

    def test_generation_is_portable_reproducible_and_has_ego_guard(self):
        from python_onsite.curriculum import generate_curriculum,network_lane_point,read_network,spawn_box
        from python_onsite.geometry import overlap
        from python_onsite.curriculum_runtime import load_curriculum,select_scenes
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'a'
            manifest=generate_curriculum(BASE.parent/'nanhu_map',output,count=10,seed=17)
            self.assertEqual(len(manifest['scenes']),10)
            again=generate_curriculum(BASE.parent/'nanhu_map',Path(directory)/'b',count=10,seed=17)
            self.assertEqual(manifest,again)
            loaded=load_curriculum(output/'manifest.json',BASE.parent/'nanhu_map')
            selected=select_scenes(loaded,start_scene=8,episodes=3)
            self.assertEqual([s['scene_id'] for s in selected],[8,9,10])
            with self.assertRaises(ValueError): select_scenes(loaded,10,2)
            filtered=select_scenes(loaded,1,1,route_cases=['southwest_outer_to_northwest'])
            self.assertEqual(filtered[0]['scene_id'],10)
            with self.assertRaises(ValueError): select_scenes(loaded,1,1,route_cases=['missing_case'])
            for row in loaded['scenes']:
                request=json.loads(Path(row['request_path']).read_text(encoding='utf-8'))
                cfg=ET.parse(row['sumo_cfg_path']).getroot()
                net=Path(row['sumo_cfg_path']).parent/cfg.find('./input/net-file').get('value')
                self.assertTrue(net.is_file())
                rou=ET.parse(Path(row['sumo_cfg_path']).parent/cfg.find('./input/route-files').get('value')).getroot()
                self.assertIsNone(rou.find("vehicle[@id='Auto']"))
                self.assertEqual(len(rou.findall('vehicle')),row['parameters']['initial_npcs'])
                self.assertTrue(all(v.get('color')=='0,255,0' for v in rou.findall('vType')))
                routes={r.get('id'):r.get('edges').split() for r in rou.findall('route')}
                locations=[]
                lanes,_=read_network(net)
                for v in rou.findall('vehicle'):
                    x,y=network_lane_point(net,routes[v.get('route')][0],float(v.get('departPos')))
                    self.assertGreaterEqual(math.hypot(x-request['start']['x'],y+request['start']['y']),15-1e-5)
                    box=spawn_box(lanes[routes[v.get('route')][0]],float(v.get('departPos')))
                    self.assertTrue(all(not overlap(box,other) for other in locations))
                    locations.append(box)
            self.assertEqual(len({s['route_case'] for s in loaded['scenes']}),10)
            # Exercise the actual runner's episode loop; only the CARLA boundary is replaced.
            import run_python_onsite
            seen=[]
            def physical(args,route,config,episode,folder):
                seen.append((args.episode_seed,str(args.sumo_cfg),route['request']))
                return dict(status='passed')
            report=Path(directory)/'reports/result.json'
            argv=['run_python_onsite.py','--curriculum',str(output/'manifest.json'),
                  '--start-scene','8','--episodes','3','--output',str(report)]
            with patch.object(sys,'argv',argv),patch.object(run_python_onsite,'physical_episode',physical),redirect_stdout(io.StringIO()):
                self.assertEqual(run_python_onsite.main(),0)
            self.assertEqual([row[0] for row in seen],[24,25,26])
            result=json.loads(report.read_text(encoding='utf-8'))
            self.assertEqual([e['curriculum']['scene_id'] for e in result['episodes']],[8,9,10])
            self.assertTrue(all(Path(e['episode_report_file']).is_file() for e in result['episodes']))
            for item,scene in zip(seen,selected):
                self.assertEqual(item[1],scene['sumo_cfg_path'])
                self.assertEqual(item[2],json.loads(Path(scene['request_path']).read_text(encoding='utf-8')))
            with patch.object(sys,'argv',argv+['--offline']),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                self.assertEqual(run_python_onsite.main(),1)
            self.assertIn('Traffic curriculum requires',json.loads(report.read_text(encoding='utf-8'))['episodes'][0]['error'])

    def test_map_mismatch_is_rejected(self):
        from python_onsite.curriculum_runtime import load_curriculum
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'manifest.json'
            target.write_text(json.dumps(dict(schema_version='nanhu_curriculum/1.0',
                map=dict(xodr_sha256='incorrect'),scenes=[])),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'map|Map|XODR'):
                load_curriculum(target,BASE.parent/'nanhu_map')

    def test_background_copy_forces_green_without_editing_source(self):
        from python_onsite.sumo_inputs import prepare_background_config
        with tempfile.TemporaryDirectory() as directory:
            cfg=prepare_background_config(BASE.parent/'nanhu_map/nanhu.sumocfg',Path(directory))
            copied=ET.parse(cfg).getroot().find('./input/route-files').get('value')
            root=ET.parse(copied).getroot()
            self.assertTrue(all(v.get('color')=='0,255,0' for v in root.findall('vType')))
            original=ET.parse(BASE.parent/'nanhu_map/nanhu.rou.xml').getroot()
            self.assertEqual(original.find("vType[@id='npc_sedan']").get('color'),'blue')


class ConnectionBlendingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from global_planner import GlobalPlanner
        # The trim station and corridor tolerances below refer to the course geometry.
        cls.planner=GlobalPlanner(BASE/'scenarios/nanhu_course_map/carla_huandao_map1.xodr')

    def test_disabled_blending_preserves_original_result(self):
        from python_onsite.curriculum import route_request
        request=route_request(self.planner,'13','46')
        expected=self.planner.plan(request)
        request['settings']['connection_blend']=0
        actual=self.planner.plan(request)
        self.assertEqual(actual['points'],expected['points'])
        self.assertNotIn('blended_connections',actual['smoothing'])

    def test_anchor_inside_trim_window_is_rejected(self):
        from python_onsite.curriculum import route_request
        request=route_request(self.planner,'4','9',start_s=10)
        with self.assertRaisesRegex(ValueError,'Anchor too close'):
            self.planner.plan(request)

    def test_blended_curve_must_also_fit_original_lane_corridor(self):
        from python_onsite.curriculum import route_request
        request=route_request(self.planner,'14','9')
        request['settings']['max_deviation']=.9
        with self.assertRaisesRegex(ValueError,'original XODR lane corridor'):
            self.planner.plan(request)
