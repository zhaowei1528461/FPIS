"""Load a portable ordered course and bind request, traffic config and seed."""
import hashlib
import json
from pathlib import Path


def load_curriculum(path,map_dir):
    path=Path(path).resolve();map_dir=Path(map_dir).resolve()
    course=json.loads(path.read_text(encoding='utf-8'))
    if course.get('schema_version')!='nanhu_curriculum/1.0':
        raise ValueError('Unsupported curriculum schema')
    for filename,key in (('carla_huandao_map1.xodr','xodr_sha256'),('nanhu.net.xml','net_sha256')):
        actual=hashlib.sha256((map_dir/filename).read_bytes()).hexdigest()
        if course.get('map',{}).get(key)!=actual:
            raise ValueError('Curriculum map mismatch: '+filename)
    scenes=course.get('scenes',[])
    if not scenes or course.get('count')!=len(scenes):
        raise ValueError('Empty or incomplete curriculum')
    for index,scene in enumerate(scenes):
        if scene['scene_id']!=index+1:
            raise ValueError('Curriculum scene ids must be ordered and consecutive')
        for key,target in (('request','request_path'),('sumo_cfg','sumo_cfg_path')):
            filename=(path.parent/scene[key]).resolve()
            if not filename.is_file(): raise ValueError('Missing scene file: '+str(filename))
            scene[target]=str(filename)
    return course


def select_scenes(course,start_scene=1,episodes=1,route_cases=None):
    if start_scene<1 or episodes<1:
        raise ValueError('Requested scene range is outside curriculum; no automatic wrapping')
    valid={scene['route_case'] for scene in course['scenes']}
    if route_cases and set(route_cases)-valid:
        raise ValueError('Unknown route case: '+', '.join(sorted(set(route_cases)-valid)))
    selected=[scene for scene in course['scenes'] if scene['scene_id']>=start_scene
              and (not route_cases or scene['route_case'] in route_cases)]
    if len(selected)<episodes:
        raise ValueError('Requested scene range is outside curriculum; no automatic wrapping')
    return selected[:episodes]
