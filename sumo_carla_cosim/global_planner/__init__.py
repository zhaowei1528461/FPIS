"""XODR topology -> directed A* -> lane centerlines -> smooth global path."""
import csv
import hashlib
import json
import math
from pathlib import Path
from .xodr import OpenDriveMap
from .routing import route_through
from .smoothing import smooth


class GlobalPlanner:
    def __init__(self,xodr_file,resolution=0.5):
        self.map = OpenDriveMap(xodr_file,resolution)

    def plan(self,request):
        frame = request.get('input_frame','map')
        if frame not in ('map','carla'):
            raise ValueError('Unsupported input frame: '+str(frame))
        settings = request.get('settings',{})
        max_snap = float(settings.get('max_snap_distance',5.0))
        max_gap = float(settings.get('max_connection_gap',2.0))
        if not math.isfinite(max_snap) or max_snap<=0 or not math.isfinite(max_gap) or max_gap<0:
            raise ValueError('Invalid snap distance or connection gap')
        items = [request['start']]+list(request.get('via',[]))+[request['goal']]
        anchors = [self.map.anchor(item,frame,max_snap) for item in items]
        route = route_through(self.map,anchors,max_gap,float(settings.get('connection_blend',0)))
        kwargs = {key:float(settings[key]) for key in (
            'spacing','control_spacing','max_deviation','vehicle_width','margin','max_curvature','smoothing_weight')
                  if key in settings}
        points,diagnostics = smooth(route,**kwargs)
        if route['blended_connections']:
            # Blending may remove a backwards digitization spike, but may never
            # leave the ORIGINAL connected lane corridors. Validate at 0.1 m.
            width=float(settings.get('vehicle_width',1.8))
            margin=float(settings.get('margin',.2))
            max_deviation=float(settings.get('max_deviation',.35))
            def closest(point):
                candidates={point['lane_key']}
                for join in route['blended_connections']:
                    if math.hypot(point['x']-join['x'],point['y']-join['y'])<=join['radius']+4:
                        candidates.update((join['from_lane'],join['to_lane']))
                choices=[]
                for key in candidates:
                    lane=self.map.lanes[key]
                    center=lane.at(lane.project_station(point['x'],point['y']))
                    choices.append((math.hypot(point['x']-center[0],point['y']-center[1]),key,center[4]))
                error,key,lane_width=min(choices)
                if error>min(max_deviation,lane_width/2-width/2-margin)-.01:
                    raise ValueError('Blended path exceeds original XODR lane corridor: xy=(%.3f, %.3f), lane=%s, deviation=%.3f, limit=%.3f'%
                                     (point['x'],point['y'],key,error,min(max_deviation,lane_width/2-width/2-margin)))
                return key,error
            largest=0.0
            for a,b in zip(points,points[1:]):
                count=max(1,int(math.ceil((b['s']-a['s'])/.1)))
                for i in range(count):
                    t=i/count
                    q=dict(x=a['x']+t*(b['x']-a['x']),y=a['y']+t*(b['y']-a['y']),lane_key=a['lane_key'])
                    _,error=closest(q);largest=max(largest,error)
            for point in points:
                point['lane_key'],error=closest(point);largest=max(largest,error)
            diagnostics['max_original_centerline_deviation_m']=largest
            diagnostics['blended_connections']=route['blended_connections']
        for point in points:
            lane = self.map.lanes[point['lane_key']]
            geometry = lane.at(lane.project_station(point['x'],point['y']))
            point.update(road_id=lane.road_id,lane_id=lane.lane_id,section=lane.section,
                         road_s=geometry[3],lane_width=geometry[4])
        for anchor,index in zip(anchors,diagnostics['anchor_point_indices']):
            lane = self.map.lanes[anchor['lane_key']]
            points[index].update(lane_key=lane.key,road_id=lane.road_id,lane_id=lane.lane_id,
                section=lane.section,road_s=anchor['road_s'],z=anchor['z'],
                lane_width=lane.at(anchor['station'])[4])
        roads = []
        for key in route['lane_sequence']:
            road = self.map.lanes[key].road_id
            if not roads or roads[-1]!=road:
                roads.append(road)
        return dict(schema_version='global_path/1.0',status='passed',
            source=dict(type='OpenDRIVE',file=self.map.filename,
                        sha256=hashlib.sha256(Path(self.map.filename).read_bytes()).hexdigest()),
            coordinate_frame=dict(name='map',handedness='right',position_unit='m',
                yaw_unit='rad',yaw_zero='+x',yaw_positive='counterclockwise',
                curvature_unit='1/m',carla_conversion='x=x_map; y=-y_map; yaw_deg=-degrees(yaw_map)'),
            request=request,anchors=anchors,lane_sequence=route['lane_sequence'],
            road_sequence=roads,
            map_diagnostics=dict(rejected_connections=route['rejected_connections']),
            summary=dict(point_count=len(points),length_m=points[-1]['s'],
                astar_cost_m=route['astar_cost_m'],max_connection_gap_m=route['max_connection_gap_m'],
                driving_lane_count=len(self.map.lanes)),smoothing=diagnostics,points=points)


def export_route(route,directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'global_route.json').write_text(json.dumps(route,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (directory/'global_path_xy.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['x','y'])
        writer.writerows((p['x'],p['y']) for p in route['points'])
    fields = ['x','y','z','yaw','kappa','s','road_id','lane_id','section','road_s','lane_width','lane_key']
    with (directory/'global_path.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(route['points'])
