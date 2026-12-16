"""Read-only SI/map-frame trajectory adapters for the legacy risk evaluator."""
import bisect
import copy
import math
import numpy as np
from .geometry import clamp,wrap


def ctra_pose(x,y,yaw,speed,acceleration,yaw_rate,t):
    """Stable exact CTRA integral, including stopping and near-zero turns."""
    if acceleration<0:t=min(t,speed/-acceleration)
    theta=yaw_rate*t
    if abs(theta)<1e-3:
        a=1-theta**2/6+theta**4/120
        b=theta/2-theta**3/24+theta**5/720
        c=.5-theta**2/8+theta**4/144
        d=theta/3-theta**3/30+theta**5/840
    else:
        a=math.sin(theta)/theta;b=(1-math.cos(theta))/theta
        c=a+(math.cos(theta)-1)/theta**2
        d=(math.sin(theta)-theta*math.cos(theta))/theta**2
    dx=speed*t*a+acceleration*t*t*c
    dy=speed*t*b+acceleration*t*t*d
    return (x+dx*math.cos(yaw)-dy*math.sin(yaw),
            y+dx*math.sin(yaw)+dy*math.cos(yaw),wrap(yaw+theta),max(0.,speed+acceleration*t))


def _distance(speed,acceleration,t):
    if acceleration<0:t=min(t,speed/-acceleration)
    return max(0.,speed*t+.5*acceleration*t*t)


def _arrival(speed,acceleration,distance,upper):
    low=0.
    for _ in range(45):
        mid=(low+upper)/2
        if _distance(speed,acceleration,mid)<distance:low=mid
        else:upper=mid
    return (low+upper)/2


def _trajectory(identifier,shape,times,pose,offset=(0.,0.)):
    positions=[];headings=[];speeds=[]
    for t in times:
        x,y,yaw,v=pose(float(t))
        positions.append((x+offset[0]*math.cos(yaw)-offset[1]*math.sin(yaw),
                          y+offset[0]*math.sin(yaw)+offset[1]*math.cos(yaw)))
        headings.append(yaw);speeds.append(v)
    result=dict(id=str(identifier),type='vehicle',pos_list=np.asarray(positions,dtype=float),
        orientation_list=np.asarray(headings,dtype=float),v_list=np.asarray(speeds,dtype=float),
        shape=shape,dt=float(times[0]))
    for key in ('pos_list','orientation_list','v_list'):
        if not np.isfinite(result[key]).all():raise ValueError('Nonfinite predicted %s for actor %s'%(key,identifier))
    return result


def _geometric_pose(position,t,fallback_yaw):
    # Differentiate the actual corrected geometry, not the station speed.
    epsilon=1e-4
    a=max(0.,t-epsilon);b=t+epsilon
    x,y=position(t);before=position(a);after=position(b)
    vx,vy=(after[0]-before[0])/(b-a),(after[1]-before[1])/(b-a)
    speed=math.hypot(vx,vy)
    return x,y,math.atan2(vy,vx) if speed>1e-7 else fallback_yaw,speed


def _hermite(a,b,da,db,u,width):
    return (2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*width*da+(-2*u**3+3*u*u)*b+(u**3-u*u)*width*db


def _spatial_curve(points,stations,headings=None):
    """C1 interpolation prevents offset/bbox jumps at polyline knots."""
    segment_headings=[math.atan2(b[1]-a[1],b[0]-a[0]) for a,b in zip(points,points[1:])]
    scales=[math.hypot(b[0]-a[0],b[1]-a[1])/(sb-sa) for a,b,sa,sb in zip(points,points[1:],stations,stations[1:])]
    if headings is None:
        headings=[segment_headings[0]]+[a+.5*wrap(b-a) for a,b in zip(segment_headings,segment_headings[1:])]+[segment_headings[-1]]
    magnitudes=[scales[0]]+[(a+b)/2 for a,b in zip(scales,scales[1:])]+[scales[-1]]
    tangents=[(v*math.cos(h),v*math.sin(h)) for v,h in zip(magnitudes,headings)]
    def at(station):
        if station<stations[0] or station>stations[-1]:
            k=0 if station<stations[0] else -1
            delta=station-stations[k]
            return points[k][0]+delta*tangents[k][0],points[k][1]+delta*tangents[k][1],headings[k],points[k][4]
        i=max(0,min(len(points)-2,bisect.bisect_right(stations,station)-1))
        width=stations[i+1]-stations[i];u=(station-stations[i])/width
        a,b=points[i:i+2];ta,tb=tangents[i:i+2]
        x=_hermite(a[0],b[0],ta[0],tb[0],u,width)
        y=_hermite(a[1],b[1],ta[1],tb[1],u,width)
        dx=(6*u*u-6*u)*a[0]/width+(3*u*u-4*u+1)*ta[0]+(-6*u*u+6*u)*b[0]/width+(3*u*u-2*u)*tb[0]
        dy=(6*u*u-6*u)*a[1]/width+(3*u*u-4*u+1)*ta[1]+(-6*u*u+6*u)*b[1]/width+(3*u*u-2*u)*tb[1]
        return x,y,math.atan2(dy,dx),a[4]+u*(b[4]-a[4])
    return at


def _clean_samples(original):
    """Remove <=0.35 m digitization reversals, also across lane joins."""
    samples=[]
    for sample in original:
        if samples and math.hypot(sample[0]-samples[-1][0],sample[1]-samples[-1][1])<1e-8:continue
        samples.append(sample)
        while len(samples)>=3:
            a,b,c=samples[-3:];ux,uy=b[0]-a[0],b[1]-a[1];vx,vy=c[0]-b[0],c[1]-b[1]
            if ux*vx+uy*vy>=0 or min(math.hypot(ux,uy),math.hypot(vx,vy))>.35:break
            # Only local backtracks; retain the original lane endpoints.
            del samples[-2]
    compact=[]
    for sample in samples:
        if compact and math.hypot(sample[0]-compact[-1][0],sample[1]-compact[-1][1])<1e-8:
            compact[-1]=sample
        else:compact.append(sample)
    return compact


def _sample_stations(samples):
    stations=[0.]
    for a,b in zip(samples,samples[1:]):stations.append(stations[-1]+math.hypot(b[0]-a[0],b[1]-a[1]))
    return stations


def _resample(samples):
    """Uniform <=0.5 m spacing avoids curvature spikes at tiny XODR knots."""
    if len(samples)<2:return samples
    stations=_sample_stations(samples);length=stations[-1]
    if length<1e-8:return samples[:1]
    count=max(1,int(math.ceil(length/.5)));result=[]
    for index in range(count+1):
        distance=length*index/count
        i=max(0,min(len(samples)-2,bisect.bisect_right(stations,distance)-1))
        ratio=(distance-stations[i])/(stations[i+1]-stations[i])
        result.append(tuple(a+ratio*(b-a) for a,b in zip(samples[i],samples[i+1])))
    return result


def _prediction_lane(lane):
    result=copy.copy(lane);result.samples=_resample(_clean_samples(lane.samples))
    result.stations=_sample_stations(result.samples)
    return result


class MapCtraPredictor:
    """CTRA timing/trend constrained to one directed connected lane chain."""
    def __init__(self,map_data,settings):
        self.map=map_data;self.settings=settings;self.cells={};self.segments=[]
        if map_data is None:return
        self.lanes={key:_prediction_lane(lane) for key,lane in map_data.lanes.items()}
        self.cleaned_lanes={key for key,lane in self.lanes.items() if len(lane.samples)!=len(map_data.lanes[key].samples)}
        for key,lane in sorted(self.lanes.items()):
            for i,(a,b) in enumerate(zip(lane.samples,lane.samples[1:])):
                length=math.hypot(b[0]-a[0],b[1]-a[1])
                if length<1e-8:continue
                index=len(self.segments)
                self.segments.append((key,a,b,lane.stations[i],length))
                for ix in range(math.floor(min(a[0],b[0])/10),math.floor(max(a[0],b[0])/10)+1):
                    for iy in range(math.floor(min(a[1],b[1])/10),math.floor(max(a[1],b[1])/10)+1):
                        self.cells.setdefault((ix,iy),[]).append(index)

    def _match(self,ob):
        radius=self.settings.max_snap_distance_m;indices=set()
        for ix in range(math.floor((ob.x-radius)/10),math.floor((ob.x+radius)/10)+1):
            for iy in range(math.floor((ob.y-radius)/10),math.floor((ob.y+radius)/10)+1):
                indices.update(self.cells.get((ix,iy),()))
        best=None
        for index in sorted(indices):
            key,a,b,station,length=self.segments[index]
            ux,uy=(b[0]-a[0])/length,(b[1]-a[1])/length
            along=clamp((ob.x-a[0])*ux+(ob.y-a[1])*uy,0.,length)
            x,y=a[0]+along*ux,a[1]+along*uy
            error=math.hypot(ob.x-x,ob.y-y);yaw=math.atan2(uy,ux)
            difference=abs(wrap(ob.yaw-yaw));width=self.lanes[key].at(station+along)[4]
            lateral=-(ob.x-x)*uy+(ob.y-y)*ux
            residual=(ob.x-x)*ux+(ob.y-y)*uy
            if (error>radius or difference>=math.pi/2 or abs(residual)>.1 or
                    abs(lateral)>max(0.,(width-ob.width)/2)+1e-6):continue
            candidate=(error+self.settings.heading_weight_m*difference,key,index,station+along,lateral,yaw)
            if best is None or candidate[:3]<best[:3]:best=candidate
        return best

    @staticmethod
    def _heading(lane,station):
        a=lane.at(max(0.,station-.05));b=lane.at(min(lane.length,station+.05))
        return math.atan2(b[1]-a[1],b[0]-a[0])

    def _chain(self,ob,match,required,horizon):
        _,key,_,station,_,_=match
        points=[];stations=[];sequence=[];reason='';travelled=0.
        while True:
            lane=self.lanes[key];sequence.append(key)
            for p in lane.slice(station,lane.length):
                if points:
                    step=math.hypot(p[0]-points[-1][0],p[1]-points[-1][1])
                    if step<1e-8:continue
                    travelled+=step
                points.append(p);stations.append(travelled)
            if travelled>=required:break
            candidates=[]
            for target in sorted(self.map.successors.get(key,())):
                nxt=self.lanes[target];a=lane.at(lane.length);b=nxt.at(0)
                gap=math.hypot(a[0]-b[0],a[1]-b[1]);heading=self._heading(lane,lane.length)
                if gap>self.settings.max_connection_gap_m:continue
                if (b[0]-a[0])*math.cos(heading)+(b[1]-a[1])*math.sin(heading)<-.1:continue
                look=min(5.,nxt.length);point=nxt.at(look)
                when=_arrival(ob.speed,ob.acceleration,travelled+gap+look,horizon)
                raw=ctra_pose(ob.x,ob.y,ob.yaw,ob.speed,ob.acceleration,ob.yaw_rate,when)
                score=math.hypot(point[0]-raw[0],point[1]-raw[1])+self.settings.heading_weight_m*abs(wrap(self._heading(nxt,look)-raw[2]))
                candidates.append((score,target))
            if not candidates:
                reason='map_connection' if self.map.successors.get(key) else 'map_end';break
            if len(sequence)>=512:reason='map_cycle_limit';break
            _,key=min(candidates);station=0.
        points=_resample(_clean_samples(points))
        return points,_sample_stations(points),sequence,reason

    def predict(self,ob,times):
        try:ob.validate()
        except ValueError as error:raise ValueError('Risk actor %s: %s'%(ob.id,error)) from error
        times=np.asarray(times,dtype=float)
        raw=lambda t:ctra_pose(ob.x,ob.y,ob.yaw,ob.speed,ob.acceleration,ob.yaw_rate,t)
        shape=dict(length=ob.length,width=ob.width)
        details=dict(actor_id=ob.id,lane_sequence=[],fallback_reason='map_unmatched',map_constrained_steps=0)
        match=self._match(ob) if self.map is not None else None
        if match is None:return _trajectory(ob.id,shape,times,raw),details
        _,_,_,_,initial_offset,initial_heading=match
        stop_time=ob.speed/-ob.acceleration if ob.acceleration<0 else math.inf
        forward=max(.05,math.cos(wrap(ob.yaw-initial_heading)))
        required=_distance(ob.speed,ob.acceleration,float(times[-1])+.01)*forward+.1
        points,stations,sequence,reason=self._chain(ob,match,required,float(times[-1]))
        if len(points)<2:return _trajectory(ob.id,shape,times,raw),dict(details,lane_sequence=sequence,fallback_reason=reason or 'map_end')
        center=_spatial_curve(points,stations)
        x0,y0,h0,_=center(0.)
        residual=(ob.x-(x0-initial_offset*math.sin(h0)),ob.y-(y0+initial_offset*math.cos(h0)))
        def mapped_position(t):
            t=min(t,stop_time)
            distance=_distance(ob.speed,ob.acceleration,t)*forward
            x,y,heading,width=center(distance)
            rx,ry,_,_=raw(t)
            offset=-(rx-x)*math.sin(heading)+(ry-y)*math.cos(heading)
            decay=math.exp(-_distance(ob.speed,ob.acceleration,t)/(max(1.,ob.speed)*self.settings.lateral_relaxation_s))
            offset=initial_offset+(offset-initial_offset)*decay
            bound=max(0.,(width-ob.width)/2)
            offset=clamp(offset,-bound,bound)
            return x-offset*math.sin(heading)+residual[0]*decay,y+offset*math.cos(heading)+residual[1]*decay
        end=stations[-1]
        boundary=_arrival(ob.speed,ob.acceleration,end/forward,float(times[-1])+.01)
        has_fallback=_distance(ob.speed,ob.acceleration,float(times[-1]))*forward>end+1e-8
        if has_fallback:
            bx,by=mapped_position(boundary)
            epsilon=1e-4;px,py=mapped_position(max(0.,boundary-epsilon))
            heading=math.atan2(by-py,bx-px) if math.hypot(bx-px,by-py)>1e-8 else raw(boundary)[2]
            raw_boundary=raw(boundary);rotation=wrap(heading-raw_boundary[2])
        def position(t):
            t=min(t,stop_time)
            if has_fallback and t>boundary:
                rx,ry,rh,rv=raw(t);dx,dy=rx-raw_boundary[0],ry-raw_boundary[1]
                return bx+dx*math.cos(rotation)-dy*math.sin(rotation),by+dx*math.sin(rotation)+dy*math.cos(rotation)
            return mapped_position(t)
        stop_heading=_geometric_pose(position,max(0.,stop_time-.001),raw(stop_time)[2])[2] if stop_time<=times[-1] else None
        def pose(t):
            if t>=stop_time:return (*position(stop_time),stop_heading,0.)
            return _geometric_pose(position,t,wrap(raw(t)[2]+rotation) if has_fallback and t>boundary else raw(t)[2])
        details.update(lane_sequence=sequence,fallback_reason=(reason or 'map_end') if has_fallback else '',
            map_geometry_cleaned=any(key in self.cleaned_lanes for key in sequence),
            map_constrained_steps=int(sum(_distance(ob.speed,ob.acceleration,float(t))*forward<=end+1e-8 for t in times)))
        return _trajectory(ob.id,shape,times,pose),details


def ego_prediction(controller,decision,ego,times):
    """Apply longitudinal timing to the actually selected tracking geometry."""
    ego.validate();trajectory=controller.previous_trajectory
    if not trajectory:raise ValueError('Ego risk prediction has no current longitudinal trajectory')
    grid=[p.t for p in trajectory]
    if times[-1]>grid[-1]+1e-8:raise ValueError('Risk horizon exceeds current ego plan')
    def station(t):
        if t>grid[-1]:return trajectory[-1].s+(t-grid[-1])*trajectory[-1].speed
        i=max(0,min(len(trajectory)-2,bisect.bisect_right(grid,t)-1))
        a,b=trajectory[i:i+2];ratio=clamp((t-a.t)/(b.t-a.t),0.,1.)
        return _hermite(a.s,b.s,a.speed,b.speed,ratio,b.t-a.t)
    path=decision.path;extrapolated=False;endpoint=False
    reference=getattr(controller,'reference',None)
    if not path and not decision.tracking_failed and reference is not None and decision.station>=reference.length-1e-5:
        heading=reference.at(reference.length)['yaw'];s0=decision.station
        path=[dict(s=s0+ds,x=ego.x+ds*math.cos(heading),y=ego.y+ds*math.sin(heading),yaw=heading) for ds in (0.,1.)]
        endpoint=extrapolated=True
    if path:
        stations=[p['s'] for p in path]
        if len(path)<2 or any(b<=a for a,b in zip(stations,stations[1:])):
            raise ValueError('Invalid selected ego risk path stations')
        spatial=_spatial_curve([(p['x'],p['y'],0,0,0) for p in path],stations,[p['yaw'] for p in path])
        def position(t):
            nonlocal extrapolated
            s=station(t)
            if s>stations[-1] or s<stations[0]:extrapolated=True
            return spatial(s)[:2]
        source='endpoint_tangent' if endpoint else 'cached_tracking_path' if decision.tracking_fallback else 'tracking_path'
        heading_at=lambda t:spatial(station(t))[2]
    else:
        if not decision.tracking_failed:raise ValueError('Missing selected ego risk path without tracking failure')
        cfg=controller.config
        curvature=math.tan(math.radians(-decision.steer*controller.carla_max_steer))/(cfg.lf+cfg.lr)
        def position(t):
            distance=max(0.,station(t)-station(0));angle=curvature*distance
            if abs(curvature)<1e-8:dx,dy=distance,0.
            else:dx,dy=math.sin(angle)/curvature,(1-math.cos(angle))/curvature
            return ego.x+dx*math.cos(ego.yaw)-dy*math.sin(ego.yaw),ego.y+dx*math.sin(ego.yaw)+dy*math.cos(ego.yaw)
        source='control_hold'
        heading_at=lambda t:wrap(ego.yaw+curvature*max(0.,station(t)-station(0)))
    offset=(ego.center_offset_x,ego.center_offset_y)
    def oriented_pose(t):return _geometric_pose(position,t,heading_at(t))
    def pose(t):
        x,y,yaw,_=oriented_pose(t)
        # Bbox rotation changes the center's geometric speed as well.
        def center(q):
            px,py,heading,_=oriented_pose(q)
            return px+offset[0]*math.cos(heading)-offset[1]*math.sin(heading),py+offset[0]*math.sin(heading)+offset[1]*math.cos(heading)
        if offset==(0.,0.):_,_,_,speed=_geometric_pose(position,t,ego.yaw)
        else:_,_,_,speed=_geometric_pose(center,t,yaw)
        return x,y,yaw,speed
    result=_trajectory('ego',dict(length=ego.length,width=ego.width),times,pose,offset)
    return result,dict(ego_source=source,ego_extrapolated=extrapolated)
