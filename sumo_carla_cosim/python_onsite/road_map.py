"""Static XODR driving-lane polygons for the CARLA-coordinate dashboard."""
import hashlib
import math
from pathlib import Path

from global_planner.xodr import polynomial,reference


def build_road_map(map_data,resolution=2.0):
    if not math.isfinite(resolution) or resolution<=0:
        raise ValueError('Map display resolution must be positive and finite')
    result=dict(schema_version='road_map/1.0',coordinate_frame='carla',
                position_unit='m',lanes=[],bounds=None)
    if map_data is None:return result
    points=[]
    for lane in map_data.lanes.values():
        count=max(1,int(math.ceil(lane.length/resolution)))
        centerline=[];left=[];right=[]
        road=map_data.roads[lane.road_id]
        for i in range(count+1):
            x,y,_,road_s,width=lane.at(lane.length*i/count)
            heading=reference(road,road_s)[2]+map_data.offset[3]
            roll=polynomial(road.findall('./lateralProfile/superelevation'),road_s)
            half=width*math.cos(roll)/2
            dx,dy=-math.sin(heading)*half,math.cos(heading)*half
            centerline.append([x,-y])
            left.append([x+dx,-(y+dy)])
            right.append([x-dx,-(y-dy)])
        polygon=left+right[::-1]
        if not all(math.isfinite(v) for p in polygon for v in p):
            raise ValueError('Non-finite XODR map geometry')
        points.extend(polygon)
        result['lanes'].append(dict(id=lane.key,road_id=lane.road_id,
            lane_id=lane.lane_id,centerline=centerline,polygon=polygon))
    if points:
        result['bounds']=dict(min_x=min(p[0] for p in points),max_x=max(p[0] for p in points),
            min_y=min(p[1] for p in points),max_y=max(p[1] for p in points))
    source=Path(map_data.filename)
    result['source']=dict(type='OpenDRIVE',name=source.name,
                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return result
