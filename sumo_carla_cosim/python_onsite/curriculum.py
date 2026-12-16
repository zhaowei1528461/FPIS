"""Deterministic Nanhu main-roundabout traffic curriculum, using XODR routes."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from global_planner import GlobalPlanner
from global_planner.routing import route_through
from .geometry import Box,overlap


STAGES=(('warmup',0,0,0,0,1.8,2.8,.10),
        ('easy',2,5,60,120,1.6,2.5,.20),
        ('medium',6,10,140,260,1.35,2.2,.30),
        ('hard',12,18,300,480,1.1,1.8,.40),
        ('challenge',20,28,520,760,.95,1.5,.50))
SETTINGS=dict(spacing=.5,control_spacing=2.0,max_deviation=.5,
              max_snap_distance=2.0,max_connection_gap=2.0,vehicle_width=1.8,margin=.2,max_curvature=.25)


def difficulty_parameters(index,count=500):
    if count<=0 or not 0<=index<count:
        raise ValueError('Invalid curriculum index/count')
    stage=min(4,index*5//count)
    first=(stage*count+4)//5
    last=((stage+1)*count+4)//5-1
    fraction=(index-first)/max(1,last-first)
    name,n0,n1,f0,f1,tau,gap,sigma=STAGES[stage]
    return dict(stage=name,stage_index=stage+1,
        initial_npcs=round(n0+(n1-n0)*fraction),
        total_flow_vph=round(f0+(f1-f0)*fraction),max_speed_mps=5.0,
        tau_s=tau,min_gap_m=gap,sigma=sigma,
        conflict_route_probability=0 if stage==0 else .2+.15*stage)


def xy_point(planner,road,station):
    lane=planner.map.lanes[str(road)+':0:-1']
    a=lane.at(station)
    b=lane.at(min(station+.1,lane.length))
    return dict(x=a[0],y=-a[1],yaw=-math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))


def route_request(planner,entry,exit,start_s=8,goal_s=25):
    settings=copy.deepcopy(SETTINGS)
    if exit=='9': settings.update(connection_blend=3.0,max_deviation=1.0)
    return dict(input_frame='carla',start=xy_point(planner,entry,start_s),
        via=[xy_point(planner,'68',25)] if (entry,exit)==('14','9') else [],
        goal=xy_point(planner,exit,goal_s),settings=settings)


def build_route_catalog(planner):
    catalog=[]
    for entry,group,layer,exits in (
            ('13','northeast','inner',('21','46')),
            ('14','northeast','outer',('22','49','9')),
            ('43','southwest','inner',('21','46')),
            ('44','southwest','outer',('22','49','9'))):
        for exit in exits:
            exit_group='southwest' if exit in ('21','22') else 'northwest' if exit=='9' else 'northeast'
            request=route_request(planner,entry,exit)
            route=planner.plan(request)
            catalog.append(dict(id='%s_%s_to_%s'%(group,layer,exit_group),
                entry_group=group,exit_group=exit_group,lane=layer,
                entry_road=entry,exit_road=exit,request=request,
                road_sequence=route['road_sequence'],length_m=route['summary']['length_m']))
    return catalog


def read_network(path):
    root=ET.parse(path).getroot()
    lanes={edge.get('id'):edge.find('lane') for edge in root.findall('edge')
           if edge.get('function')!='internal'}
    connections={(c.get('from'),c.get('to')) for c in root.findall('connection')}
    return lanes,connections


def lane_point(lane,position):
    points=[tuple(map(float,p.split(',')))[:2] for p in lane.get('shape').split()]
    lengths=[math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(points,points[1:])]
    station=max(0,min(float(lane.get('length')),position))/float(lane.get('length'))*sum(lengths)
    for a,b,length in zip(points,points[1:],lengths):
        if station<=length and length>0:
            t=station/length
            return (a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]))
        station-=length
    return points[-1]


def network_lane_point(net_file,edge,position):
    lanes,_=read_network(net_file)
    return lane_point(lanes[str(edge)],position)


def spawn_box(lane,position):
    x,y=lane_point(lane,position)
    a,b=lane_point(lane,position-.05),lane_point(lane,position+.05)
    yaw=math.atan2(b[1]-a[1],b[0]-a[0])
    # SUMO position is the front bumper, while collision boxes use the center.
    # Reserve the largest NPC dimensions plus 0.5 m clearance on every side.
    return Box(x-2.7*math.cos(yaw),y-2.7*math.sin(yaw),6.4,3.0,yaw)


def traffic_route_pool(planner,catalog,lanes,connections):
    pool={c['id']:list(c['road_sequence']) for c in catalog}
    # Include circulating traffic already inside the ring at time zero.
    for start,goals in (('69',('21','46')),('65',('21','46')),
                        ('17',('21','46')),('66',('21','46')),
                        ('68',('22','49','9')),('53',('22','49','9')),
                        ('18',('22','49','9')),('20',('22','49','9'))):
        for goal in goals:
            request=dict(input_frame='carla',start=xy_point(planner,start,8),goal=xy_point(planner,goal,25))
            anchors=[planner.map.anchor(request[k],'carla',2) for k in ('start','goal')]
            route=route_through(planner.map,anchors)
            roads=[]
            for key in route['lane_sequence']:
                road=planner.map.lanes[key].road_id
                if not roads or roads[-1]!=road: roads.append(road)
            pool['circulate_%s_to_%s'%(start,goal)]=roads
    for name,roads in pool.items():
        if set(roads)-set(lanes) or any(pair not in connections for pair in zip(roads,roads[1:])):
            raise ValueError('SUMO network does not support XODR route '+name)
    return pool


def relative(path,directory):
    return Path(os.path.relpath(path,directory)).as_posix()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_xml(path,root):
    # Python 3.7+ compatibility; indentation is cosmetic.
    if hasattr(ET,'indent'): ET.indent(root)
    ET.ElementTree(root).write(str(path),encoding='utf-8',xml_declaration=True)


def traffic_xml(template,pool,lanes,request,case,parameters,rng):
    root=ET.Element('routes')
    types=[]
    for original in template.findall('vType'):
        if original.get('id') in ('egoType','broken_car'): continue
        element=copy.deepcopy(original)
        element.set('color','0,255,0')
        for key,value in (('maxSpeed',5),('tau',parameters['tau_s']),
                          ('minGap',parameters['min_gap_m']),('sigma',parameters['sigma'])):
            element.set(key,str(value))
        root.append(element);types.append(element.get('id'))
    if not types: raise ValueError('Traffic template has no NPC vTypes')
    for name,roads in pool.items():
        ET.SubElement(root,'route',id=name,edges=' '.join(roads))
    if parameters['initial_npcs']==0: return root
    by_edge={}
    for name,roads in pool.items(): by_edge.setdefault(roads[0],[]).append(name)
    candidates=[]
    for edge,names in by_edge.items():
        length=float(lanes[edge].get('length'))
        for number in range(max(0,int((length-16)/9.5)+1)):
            position=8+number*9.5
            x,y=lane_point(lanes[edge],position)
            if math.hypot(x-request['start']['x'],y+request['start']['y'])<18: continue
            # Prefer traffic sharing roads with the ego as the course advances.
            shared=[name for name in names if set(pool[name]) & set(case['road_sequence'])]
            preferred=rng.random()<parameters['conflict_route_probability']
            name=rng.choice(shared if shared and preferred else names)
            candidates.append((rng.random()-(1 if preferred and shared else 0),x,y,position,name,edge))
    occupied=[]
    for _,x,y,position,name,edge in sorted(candidates):
        box=spawn_box(lanes[edge],position)
        if any(overlap(box,other) for other in occupied): continue
        occupied.append(box)
        ET.SubElement(root,'vehicle',id='npc_%03d'%len(occupied),type=rng.choice(types),
            route=name,depart='0',departLane='0',departPos='%.6f'%position,
            departSpeed='%.3f'%rng.uniform(1,3),color='0,255,0')
        if len(occupied)==parameters['initial_npcs']: break
    if len(occupied)!=parameters['initial_npcs']:
        raise ValueError('Not enough separated NPC spawn slots')
    # A single flow per entry avoids accidentally multiplying the desired total.
    entries=('13','14','43','44')
    for index,entry in enumerate(entries):
        options=[name for name,roads in pool.items() if roads[0]==entry]
        shared=[name for name in options if set(pool[name]) & set(case['road_sequence'])]
        use_shared=shared and rng.random()<parameters['conflict_route_probability']
        ET.SubElement(root,'flow',id='flow_'+entry,type=rng.choice(types),
            route=rng.choice(shared if use_shared else options),begin=str(5+index),end='180',
            vehsPerHour=str(parameters['total_flow_vph']/len(entries)),
            departLane='0',departPos='base',departSpeed='desired',color='0,255,0')
    return root


def generate_curriculum(map_dir,output,count=500,seed=42,progress=None):
    if count<5: raise ValueError('count must be at least 5 for five stages')
    map_dir=Path(map_dir).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    # Do not leave an old manifest claiming partially regenerated data is valid.
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        raise ValueError('Output already has manifest.json; use a new output directory')
    planner=GlobalPlanner(map_dir/'carla_huandao_map1.xodr')
    catalog=build_route_catalog(planner)
    net_file=map_dir/'nanhu.net.xml'
    lanes,connections=read_network(net_file)
    # Spawn guard uses SUMO XY directly, so reject incompatible shifted networks.
    offset=ET.parse(net_file).getroot().find('location').get('netOffset')
    if any(abs(float(v))>1e-6 for v in offset.split(',')):
        raise ValueError('Nanhu curriculum requires zero SUMO netOffset')
    pool=traffic_route_pool(planner,catalog,lanes,connections)
    template=ET.parse(map_dir/'nanhu.rou.xml').getroot()
    scenes=[]
    for index in range(count):
        rng=random.Random(seed+index)
        case=catalog[index%len(catalog)]
        parameters=difficulty_parameters(index,count)
        fallback=False
        for attempt in range(1,9):
            request=route_request(planner,case['entry_road'],case['exit_road'],
                                  rng.uniform(8,16),rng.uniform(20,28))
            try:
                planned=planner.plan(request)
                break
            except ValueError:
                # Knot phase changes with XY; reject perturbations that fail
                # curvature/corridor checks instead of exporting a bad path.
                continue
        else:
            request=copy.deepcopy(case['request']);planned=planner.plan(request);fallback=True
        name='scene_%04d_%s'%(index+1,parameters['stage'])
        write_json(output/(name+'.route.json'),request)
        traffic=traffic_xml(template,pool,lanes,request,case,parameters,rng)
        write_xml(output/(name+'.rou.xml'),traffic)
        cfg=ET.Element('configuration');inputs=ET.SubElement(cfg,'input')
        ET.SubElement(inputs,'net-file',value=relative(net_file,output))
        ET.SubElement(inputs,'route-files',value=name+'.rou.xml')
        timing=ET.SubElement(cfg,'time')
        for key,value in (('begin','0'),('end','1000'),('step-length','0.1')):
            ET.SubElement(timing,key,value=value)
        write_xml(output/(name+'.sumocfg'),cfg)
        scenes.append(dict(scene_id=index+1,seed=seed+index,stage=parameters['stage'],
            route_case=case['id'],entry_group=case['entry_group'],exit_group=case['exit_group'],
            request=name+'.route.json',sumo_cfg=name+'.sumocfg',parameters=parameters,
            route_sampling_attempts=attempt,route_fallback=fallback,
            route_length_m=planned['summary']['length_m'],road_sequence=planned['road_sequence']))
        if progress and ((index+1)%25==0 or index+1==count): progress(index+1,count)
    manifest=dict(schema_version='nanhu_curriculum/1.0',scope='right_main_roundabout',
        count=count,seed=seed,map=dict(xodr_sha256=hashlib.sha256((map_dir/'carla_huandao_map1.xodr').read_bytes()).hexdigest(),
        net_sha256=hashlib.sha256(net_file.read_bytes()).hexdigest()),
        colors=dict(ego='255,0,0',npc='0,255,0'),route_catalog=catalog,scenes=scenes)
    write_json(output/'route_catalog.json',catalog)
    write_json(manifest_path,manifest)
    return manifest
