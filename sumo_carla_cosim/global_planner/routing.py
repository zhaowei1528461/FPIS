"""A* on directed lane segments, split at the requested anchor positions."""
import bisect
import heapq
import itertools
import math
from .xodr import distance


def astar(graph, positions, start, goal):
    serial = itertools.count()
    queue = [(distance(positions[start],positions[goal]),next(serial),0.0,start)]
    costs = {start:0.0}
    previous = {}
    while queue:
        _,_,cost,current = heapq.heappop(queue)
        if cost > costs[current]+1e-9:
            continue
        if current == goal:
            result = []
            while current != start:
                parent,edge = previous[current]
                result.append(edge)
                current = parent
            return list(reversed(result)),cost
        for target,edge in graph.get(current,[]):
            candidate = cost+edge['cost']
            if candidate < costs.get(target,float('inf'))-1e-9:
                costs[target] = candidate
                previous[target] = (current,edge)
                estimate = candidate+distance(positions[target],positions[goal])
                heapq.heappush(queue,(estimate,next(serial),candidate,target))
    raise ValueError('No directed route between %s and %s' % (start,goal))


def route_through(map_data, anchors, max_gap=2.0, connection_blend=0.0):
    if not math.isfinite(connection_blend) or not 0<=connection_blend<=5:
        raise ValueError('connection_blend must be between 0 and 5 m')
    cuts = {key:{0.0,lane.length} for key,lane in map_data.lanes.items()}
    for anchor in anchors:
        cuts[anchor['lane_key']].add(anchor['station'])
    positions,graph = {},{}
    for key,values in cuts.items():
        lane = map_data.lanes[key]
        values = sorted(values)
        for station in values:
            node = (key,station)
            positions[node] = lane.at(station)
            graph[node] = []
        for start,end in zip(values,values[1:]):
            graph[(key,start)].append(((key,end),dict(lane_key=key,
                geometry=lane.slice(start,end),cost=end-start,kind='lane')))
    rejected_connections = []
    for key,targets in map_data.successors.items():
        lane = map_data.lanes[key]
        for target_key in sorted(targets):
            target = map_data.lanes[target_key]
            a,b = lane.at(lane.length),target.at(0.0)
            gap = distance(a,b)
            if gap > max_gap:
                # The topology is authoritative; a distant connection cannot
                # be silently replaced with an invented drivable straight line.
                rejected_connections.append(dict(from_lane=key,to_lane=target_key,gap_m=gap))
                continue
            graph[(key,lane.length)].append(((target_key,0.0),dict(
                lane_key=target_key,geometry=[a,b],cost=gap,kind='connection')))
    raw,keys,anchor_stations = [],[],[0.0]
    total_cost = 0.0
    connection_gaps = []
    joins=[]
    def append(point,key):
        if raw and distance(raw[-1],point) < 1e-8:
            return
        raw.append(point)
        keys.append(key)
    first = anchors[0]
    append(map_data.lanes[first['lane_key']].at(first['station']),first['lane_key'])
    route_keys = [first['lane_key']]
    for start,end in zip(anchors,anchors[1:]):
        try:
            edges,cost = astar(graph,positions,(start['lane_key'],start['station']),
                               (end['lane_key'],end['station']))
        except ValueError as error:
            if rejected_connections:
                raise ValueError('%s; rejected XODR connections with geometry gaps: %s' %
                                 (error,rejected_connections)) from error
            raise
        total_cost += cost
        for edge in edges:
            source_key=route_keys[-1]
            source_index=len(raw)-1
            if route_keys[-1] != edge['lane_key']:
                route_keys.append(edge['lane_key'])
            if edge['kind']=='connection':
                connection_gaps.append(edge['cost'])
            for point in edge['geometry']:
                append(point,edge['lane_key'])
            if edge['kind']=='connection':
                joins.append((source_key,edge['lane_key'],source_index,len(raw)-1))
        anchor_stations.append(sum(distance(a,b) for a,b in zip(raw,raw[1:])))
    if len(raw)<2:
        raise ValueError('Route has zero length; specify distinct start/goal or a via point')
    stations = [0.0]
    for a,b in zip(raw,raw[1:]):
        stations.append(stations[-1]+distance(a,b))
    blended=[]
    if connection_blend:
        removed=set()
        anchor_indices=[min(range(len(stations)),key=lambda i:abs(stations[i]-s)) for s in anchor_stations]
        for source_key,target_key,source_index,target_index in joins:
            source,target=map_data.lanes[source_key],map_data.lanes[target_key]
            a,b=source.at(source.length),target.at(0)
            before,after=source.at(max(0,source.length-1)),target.at(min(1,target.length))
            gx,gy=b[0]-a[0],b[1]-a[1]
            backwards=(gx*(a[0]-before[0])+gy*(a[1]-before[1])<-.1 or
                       gx*(after[0]-b[0])+gy*(after[1]-b[1])<-.1)
            if not backwards or distance(a,b)<.2: continue
            center=stations[target_index]
            indices={i for i,s in enumerate(stations) if abs(s-center)<=connection_blend}
            if indices.intersection(anchor_indices):
                raise ValueError('Anchor too close to backwards XODR connection for blending')
            removed.update(indices)
            blended.append(dict(from_lane=source_key,to_lane=target_key,x=b[0],y=b[1],radius=connection_blend))
        if removed:
            keep=[i for i in range(len(raw)) if i not in removed]
            new_raw=[raw[i] for i in keep]
            new_stations=[0.0]
            for a,b in zip(new_raw,new_raw[1:]): new_stations.append(new_stations[-1]+distance(a,b))
            lookup={old:new for new,old in enumerate(keep)}
            anchor_stations=[new_stations[lookup[i]] for i in anchor_indices]
            raw,keys,stations=new_raw,[keys[i] for i in keep],new_stations
    return dict(raw=raw,keys=keys,stations=stations,anchor_stations=anchor_stations,
                lane_sequence=route_keys,astar_cost_m=total_cost,
                rejected_connections=rejected_connections,
                max_connection_gap_m=max(connection_gaps,default=0.0),blended_connections=blended)


def raw_at(route,station):
    stations,points = route['stations'],route['raw']
    i = max(0,min(len(stations)-2,bisect.bisect_right(stations,station)-1))
    ratio = (station-stations[i])/(stations[i+1]-stations[i])
    values = tuple(a+(b-a)*ratio for a,b in zip(points[i],points[i+1]))
    # Across lane boundaries, road-s belongs to one road, so do not interpolate
    # a station from the end of one road to the beginning of the next road.
    key = route['keys'][i+1]
    if route['keys'][i] != key:
        values = values[:3]+(points[i+1][3],min(points[i][4],points[i+1][4]))
    return values,key,i
