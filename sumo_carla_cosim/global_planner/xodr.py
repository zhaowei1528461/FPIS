"""OpenDRIVE lane geometry and directed connectivity (Python standard library)."""
import bisect
from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def polynomial(records, s, key='s', default=0.0):
    if not records:
        return default
    choices = [r for r in records if float(r.get(key, '0')) <= s + 1e-9]
    if not choices:
        raise ValueError('Polynomial record does not cover s=%s' % s)
    record = choices[-1]
    ds = s - float(record.get(key, '0'))
    return sum(float(record.get(name, '0')) * ds**i
               for i, name in enumerate(('a', 'b', 'c', 'd')))


def reference(road, s):
    geometries = road.findall('./planView/geometry')
    starts = [float(g.get('s')) for g in geometries]
    index = min(len(geometries)-1, max(0, bisect.bisect_right(starts, s + 1e-9)-1))
    g = geometries[index]
    ds = min(float(g.get('length')), max(0.0, s-float(g.get('s'))))
    x, y, heading = (float(g.get(k)) for k in ('x', 'y', 'hdg'))
    primitive = list(g)[0]
    if primitive.tag == 'line':
        u, v, tangent = ds, 0.0, 0.0
    elif primitive.tag == 'arc':
        curvature = float(primitive.get('curvature'))
        if abs(curvature) < 1e-12:
            u, v, tangent = ds, 0.0, 0.0
        else:
            tangent = curvature*ds
            u, v = math.sin(tangent)/curvature, (1-math.cos(tangent))/curvature
    elif primitive.tag == 'spiral':
        k0, k1 = float(primitive.get('curvStart')), float(primitive.get('curvEnd'))
        rate = (k1-k0)/float(g.get('length'))
        # Simpson integration of the clothoid's unit tangent.
        n = max(2, int(math.ceil(ds/0.05/2))*2)
        step = ds/n
        u = v = 0.0
        for j in range(n+1):
            q = j*step
            angle = k0*q + 0.5*rate*q*q
            weight = 1 if j in (0,n) else 4 if j%2 else 2
            u += weight*math.cos(angle)*step/3
            v += weight*math.sin(angle)*step/3
        tangent = k0*ds + 0.5*rate*ds*ds
    else:
        raise ValueError('Unsupported OpenDRIVE geometry: %s' % primitive.tag)
    return (x+u*math.cos(heading)-v*math.sin(heading),
            y+u*math.sin(heading)+v*math.cos(heading), heading+tangent)


@dataclass
class Lane:
    key: str
    road_id: str
    section: int
    lane_id: int
    direction: int
    s0: float
    s1: float
    samples: list
    stations: list
    element: object
    junction: str

    @property
    def length(self):
        return self.stations[-1]

    def at(self, station):
        station = max(0.0, min(self.length, station))
        if station<=0:
            return self.samples[0]
        if station>=self.length:
            return self.samples[-1]
        i = max(0, min(len(self.samples)-2, bisect.bisect_right(self.stations, station)-1))
        length = self.stations[i+1]-self.stations[i]
        ratio = (station-self.stations[i])/length if length else 0.0
        return tuple(a+(b-a)*ratio for a,b in zip(self.samples[i],self.samples[i+1]))

    def project_station(self,x,y):
        best = (float('inf'),0.0)
        for i,(a,b) in enumerate(zip(self.samples,self.samples[1:])):
            dx,dy = b[0]-a[0],b[1]-a[1]
            norm = dx*dx+dy*dy
            if norm<1e-16:
                continue
            ratio = max(0.0,min(1.0,((x-a[0])*dx+(y-a[1])*dy)/norm))
            score = math.hypot(x-a[0]-ratio*dx,y-a[1]-ratio*dy)
            if score<best[0]:
                best = (score,self.stations[i]+ratio*math.sqrt(norm))
        return best[1]

    def road_to_station(self, road_s):
        for i, (a,b) in enumerate(zip(self.samples,self.samples[1:])):
            if min(a[3],b[3])-1e-8 <= road_s <= max(a[3],b[3])+1e-8:
                ratio = (road_s-a[3])/(b[3]-a[3])
                return self.stations[i]+ratio*(self.stations[i+1]-self.stations[i])
        raise ValueError('Road position is outside lane %s' % self.key)

    def slice(self, start, end):
        return [self.at(start)] + [p for p,s in zip(self.samples,self.stations)
                                  if start+1e-8 < s < end-1e-8] + [self.at(end)]


class OpenDriveMap:
    def __init__(self, filename, resolution=0.5):
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError('Map resolution must be positive')
        self.filename = str(Path(filename).resolve())
        self.root = ET.parse(self.filename).getroot()
        if self.root.tag != 'OpenDRIVE':
            raise ValueError('Expected an OpenDRIVE XODR file')
        self.roads = {r.get('id'):r for r in self.root.findall('road')}
        self.lanes = {}
        self.successors = {}
        self.warnings = []
        offset = self.root.find('./header/offset')
        self.offset = tuple(float(offset.get(k,'0')) if offset is not None else 0.0
                            for k in ('x','y','z','hdg'))
        for road_id, road in self.roads.items():
            sections = road.findall('./lanes/laneSection')
            for index, section in enumerate(sections):
                if section.get('singleSide','false')=='true':
                    raise ValueError('singleSide lane sections are not supported')
                s0 = float(section.get('s'))
                s1 = float(sections[index+1].get('s')) if index+1 < len(sections) else float(road.get('length'))
                all_lanes = {int(l.get('id')):l for l in section.findall('./left/lane')+section.findall('./right/lane')}
                for lane_id, element in all_lanes.items():
                    if element.get('type') != 'driving':
                        continue
                    if element.find('border') is not None:
                        raise ValueError('Lane border records are unsupported; supply width records')
                    direction = (1 if lane_id < 0 else -1) * (-1 if road.get('rule','RHT') == 'LHT' else 1)
                    if element.get('direction','standard')=='reverse':
                        direction *= -1
                    elif element.get('direction','standard')!='standard':
                        raise ValueError('Unsupported lane direction: '+element.get('direction'))
                    count = max(1, int(math.ceil((s1-s0)/resolution)))
                    queries = {s0+(s1-s0)*i/count for i in range(count+1)}
                    # Keep piecewise geometry and polynomial boundaries as samples.
                    for path, attr, base in [('./planView/geometry','s',0),('./lanes/laneOffset','s',0)]:
                        queries.update(float(g.get(attr))+base for g in road.findall(path)
                                       if s0 < float(g.get(attr))+base < s1)
                    for other in all_lanes.values():
                        queries.update(s0+float(w.get('sOffset')) for w in other.findall('width')
                                       if s0 < s0+float(w.get('sOffset')) < s1)
                    samples = [self._center(road, section, all_lanes, lane_id, s) for s in sorted(queries)]
                    if direction < 0:
                        samples.reverse()
                    stations = [0.0]
                    for a,b in zip(samples,samples[1:]):
                        stations.append(stations[-1]+distance(a,b))
                    if stations[-1] <= 1e-8:
                        continue
                    key = '%s:%d:%d' % (road_id,index,lane_id)
                    self.lanes[key] = Lane(key, road_id,index,lane_id,direction,s0,s1,
                                           samples,stations,element,road.get('junction','-1'))
        if not self.lanes:
            raise ValueError('XODR contains no supported driving lanes')
        self.successors = {key:set() for key in self.lanes}
        self._connect()

    def _center(self, road, section, lanes, lane_id, s):
        x,y,heading = reference(road,s)
        local_s = s-float(section.get('s'))
        side = 1 if lane_id > 0 else -1
        lateral = polynomial(road.findall('./lanes/laneOffset'),s)
        for inner_id in range(1,abs(lane_id)):
            inner = lanes.get(side*inner_id)
            if inner is None:
                raise ValueError('Missing inner lane %s' % (side*inner_id))
            lateral += side*polynomial(inner.findall('width'),local_s,'sOffset')
        width = polynomial(lanes[lane_id].findall('width'),local_s,'sOffset')
        if width < 0:
            raise ValueError('Negative lane width')
        lateral += side*width/2
        roll = polynomial(road.findall('./lateralProfile/superelevation'),s)
        z = polynomial(road.findall('./elevationProfile/elevation'),s) + lateral*math.sin(roll)
        x -= lateral*math.sin(heading)*math.cos(roll)
        y += lateral*math.cos(heading)*math.cos(roll)
        ox,oy,oz,angle = self.offset
        return (ox+x*math.cos(angle)-y*math.sin(angle),
                oy+x*math.sin(angle)+y*math.cos(angle), z+oz, s, width)

    def _boundary_lane(self, road_id, lane_id, contact, entering):
        road = self.roads.get(road_id)
        if road is None or contact not in ('start','end'):
            return None
        boundary_section = 0 if contact=='start' else len(road.findall('./lanes/laneSection'))-1
        candidates = [l for l in self.lanes.values() if l.road_id == road_id and l.lane_id == lane_id]
        candidates = [l for l in candidates if l.section==boundary_section]
        if not candidates:
            return None
        lane = min(candidates,key=lambda l:l.section) if contact == 'start' else max(candidates,key=lambda l:l.section)
        expected = (lane.direction > 0) == (contact == 'start')
        return lane if expected == entering else None

    def _connect(self):
        for lane in self.lanes.values():
            link_name = 'successor' if lane.direction > 0 else 'predecessor'
            lane_link = lane.element.find('./link/'+link_name)
            if lane_link is None:
                continue
            target_id = int(lane_link.get('id'))
            sections = self.roads[lane.road_id].findall('./lanes/laneSection')
            next_section = lane.section+lane.direction
            target = None
            if 0 <= next_section < len(sections):
                target = self.lanes.get('%s:%d:%d' % (lane.road_id,next_section,target_id))
                if target is not None and target.direction != lane.direction:
                    target = None
            else:
                road_link = self.roads[lane.road_id].find('./link/'+link_name)
                if road_link is not None and road_link.get('elementType') == 'road':
                    target = self._boundary_lane(road_link.get('elementId'), target_id,
                                                  road_link.get('contactPoint','start'), True)
            if target is not None:
                self.successors[lane.key].add(target.key)
        for junction in self.root.findall('junction'):
            for connection in junction.findall('connection'):
                incoming, connecting = connection.get('incomingRoad'),connection.get('connectingRoad')
                contact = connection.get('contactPoint','start')
                for link in connection.findall('laneLink'):
                    source_id,target_id = int(link.get('from')),int(link.get('to'))
                    target = self._boundary_lane(connecting,target_id,contact,True)
                    if target is None:
                        continue
                    for end in ('start','end'):
                        source = self._boundary_lane(incoming,source_id,end,False)
                        if source is not None:
                            road_link = self.roads[incoming].find('./link/'+('predecessor' if end=='start' else 'successor'))
                            if road_link is not None and road_link.get('elementType')=='junction' and road_link.get('elementId')==junction.get('id'):
                                self.successors[source.key].add(target.key)

    def anchor(self, item, frame='map', max_snap=5.0):
        frame = item.get('frame',frame)
        if frame not in ('map','carla'):
            raise ValueError('Unsupported input frame: %s (use map or carla)' % frame)
        if 'road_id' in item:
            road_id,lane_id,s = str(item['road_id']),int(item['lane_id']),float(item['s'])
            if not math.isfinite(s):
                raise ValueError('Anchor position must be finite')
            candidates = [l for l in self.lanes.values() if l.road_id==road_id and l.lane_id==lane_id
                          and l.s0-1e-8 <= s <= l.s1+1e-8]
            if not candidates:
                raise ValueError('Position outside driving lane: road=%s lane=%s s=%s' % (road_id,lane_id,s))
            lane = max(candidates,key=lambda l:l.section)
            station = lane.road_to_station(s)
            snap = 0.0
        else:
            x,y = float(item['x']),float(item['y'])
            yaw = item.get('yaw')
            if frame == 'carla':
                y = -y
                yaw = -math.radians(float(yaw)) if yaw is not None else None
            if not all(math.isfinite(v) for v in (x,y)) or (yaw is not None and not math.isfinite(float(yaw))):
                raise ValueError('Anchor coordinates must be finite')
            best = None
            for candidate in self.lanes.values():
                for i,(a,b) in enumerate(zip(candidate.samples,candidate.samples[1:])):
                    dx,dy = b[0]-a[0],b[1]-a[1]
                    norm = dx*dx+dy*dy
                    if norm < 1e-16:
                        continue
                    ratio = max(0.0,min(1.0,((x-a[0])*dx+(y-a[1])*dy)/norm))
                    deviation = math.hypot(x-a[0]-ratio*dx,y-a[1]-ratio*dy)
                    if deviation > max_snap:
                        continue
                    difference = abs(math.atan2(math.sin(math.atan2(dy,dx)-float(yaw)),
                                                math.cos(math.atan2(dy,dx)-float(yaw)))) if yaw is not None else 0.0
                    if difference > math.pi/2:
                        continue
                    score = deviation+2*difference
                    if best is None or score < best[0]:
                        best = (score,candidate,candidate.stations[i]+ratio*math.sqrt(norm),deviation)
            if best is None:
                raise ValueError('Cannot snap anchor to a driving lane within %.2f m' % max_snap)
            _,lane,station,snap = best
        point = lane.at(station)
        return dict(lane_key=lane.key,road_id=lane.road_id,lane_id=lane.lane_id,
                    section=lane.section,road_s=point[3],station=station,
                    x=point[0],y=point[1],z=point[2],snap_distance_m=snap)
