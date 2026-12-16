"""Check generated data, optionally load all scenes with a real SUMO binary."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from python_onsite.curriculum import read_network,lane_point,spawn_box
from python_onsite.curriculum_runtime import load_curriculum
from python_onsite.geometry import overlap


def validate(manifest,map_dir,sumo_binary=None,seconds=10):
    course=load_curriculum(manifest,map_dir)
    lanes,connections=read_network(Path(map_dir)/'nanhu.net.xml')
    last_n=last_flow=-1
    for scene in course['scenes']:
        params=scene['parameters']
        assert params['initial_npcs']>=last_n and params['total_flow_vph']>=last_flow
        last_n,last_flow=params['initial_npcs'],params['total_flow_vph']
        cfg=ET.parse(scene['sumo_cfg_path']).getroot()
        directory=Path(scene['sumo_cfg_path']).parent
        net=directory/cfg.find('./input/net-file').get('value')
        assert net.resolve()==(Path(map_dir)/'nanhu.net.xml').resolve()
        traffic=ET.parse(directory/cfg.find('./input/route-files').get('value')).getroot()
        routes={r.get('id'):r.get('edges').split() for r in traffic.findall('route')}
        for roads in routes.values():
            assert not set(roads)-set(lanes)
            assert all(pair in connections for pair in zip(roads,roads[1:]))
        assert all(v.get('color')=='0,255,0' for v in traffic.findall('vType'))
        vehicles=traffic.findall('vehicle')
        assert len(vehicles)==params['initial_npcs']
        assert all(v.get('id')!='Auto' for v in vehicles)
        request=json.loads(Path(scene['request_path']).read_text(encoding='utf-8'))
        boxes=[]
        for vehicle in vehicles:
            lane=lanes[routes[vehicle.get('route')][0]]
            station=float(vehicle.get('departPos'))
            assert 0<station<float(lane.get('length'))
            x,y=lane_point(lane,station)
            assert math.hypot(x-request['start']['x'],y+request['start']['y'])>=18-1e-5
            box=spawn_box(lane,station)
            assert not any(overlap(box,other) for other in boxes)
            boxes.append(box)
        assert abs(sum(float(f.get('vehsPerHour')) for f in traffic.findall('flow'))-params['total_flow_vph'])<1e-5
    result=dict(status='passed',scene_count=len(course['scenes']),
        stage_counts=dict(Counter(s['stage'] for s in course['scenes'])),
        route_counts=dict(Counter(s['route_case'] for s in course['scenes'])),
        static_checks='map hashes, relative paths, SUMO connections, counts, colors, spawn clearance, OBB separation')
    if sumo_binary:
        with tempfile.TemporaryDirectory(prefix='curriculum_sumo_') as temporary:
            temp=Path(temporary).resolve()
            assert temp.name.startswith('curriculum_sumo_')
            def run(scene):
                summary=temp/('%04d.xml'%scene['scene_id'])
                command=[str(sumo_binary),'-c',scene['sumo_cfg_path'],'--end',str(seconds),
                    '--seed',str(scene['seed']),'--summary-output',str(summary),
                    '--no-step-log','true','--duration-log.disable','true','--xml-validation','never']
                completed=subprocess.run(command,capture_output=True,text=True,errors='replace',timeout=60,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if completed.returncode:
                    raise RuntimeError('Scene %s SUMO failed: %s'%(scene['scene_id'],completed.stderr))
                steps=ET.parse(summary).getroot().findall('step')
                last=steps[-1].attrib if steps else {}
                return dict(scene_id=scene['scene_id'],stage=scene['stage'],summary=last,
                            warnings=completed.stderr.strip())
            with ThreadPoolExecutor(max_workers=4) as executor:
                runs=list(executor.map(run,course['scenes']))
        result['sumo']=dict(binary=str(sumo_binary),horizon_s=seconds,validated_count=len(runs),runs=runs)
    return result


def main():
    base=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curriculum',type=Path,default=base/'scenarios/nanhu_curriculum/manifest.json')
    parser.add_argument('--map-dir',type=Path,default=base.parent/'nanhu_map')
    parser.add_argument('--sumo-binary',type=Path)
    parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--output',type=Path,default=base/'reports/curriculum_validation.json')
    args=parser.parse_args()
    result=validate(args.curriculum,args.map_dir,args.sumo_binary,args.seconds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='sumo'},indent=2))
    if 'sumo' in result: print('Real SUMO: %d scenes loaded and simulated for %.1f s each'%(result['sumo']['validated_count'],args.seconds))


if __name__=='__main__': main()
