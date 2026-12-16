"""Reference-line interpolation and signed Frenet projection."""
import bisect
import math
from .geometry import clamp,wrap


class ReferencePath:
    def __init__(self,route):
        if route.get('coordinate_frame',{}).get('name')!='map':
            raise ValueError('Controller requires a right-handed map-frame route')
        self.points=[dict(p) for p in route['points']]
        if len(self.points)<3:
            raise ValueError('At least three reference points required')
        self.stations=[p['s'] for p in self.points]
        for p in self.points:
            if not all(math.isfinite(float(p[k])) for k in ('x','y','yaw','kappa','s','lane_width')):
                raise ValueError('Nonfinite reference point')
            if p['lane_width']<=0:
                raise ValueError('Nonpositive lane width')
        if abs(self.stations[0])>1e-6 or any(b<=a for a,b in zip(self.stations,self.stations[1:])):
            raise ValueError('Reference s must start at zero and increase')
        for a,b in zip(self.points,self.points[1:]):
            b['yaw']=a['yaw']+wrap(b['yaw']-a['yaw'])
            if math.hypot(b['x']-a['x'],b['y']-a['y'])<1e-8:
                raise ValueError('Duplicate reference position')
        self.length=self.stations[-1]

    def at(self,station):
        station=clamp(station,0,self.length)
        i=max(0,min(len(self.points)-2,bisect.bisect_right(self.stations,station)-1))
        a,b=self.points[i:i+2]
        ratio=(station-a['s'])/(b['s']-a['s'])
        return {k:float(a.get(k,0))+(float(b.get(k,0))-float(a.get(k,0)))*ratio
                for k in ('x','y','z','yaw','kappa','s','lane_width')}

    def project(self,x,y,yaw=None,near=None,extend=False):
        lo,hi=0,len(self.points)-1
        if near is not None:
            lo=max(0,near-20);hi=min(hi,near+150)
        best=None
        for i in range(lo,hi):
            a,b=self.points[i:i+2]
            dx,dy=b['x']-a['x'],b['y']-a['y']
            norm=dx*dx+dy*dy
            ratio=clamp(((x-a['x'])*dx+(y-a['y'])*dy)/norm,0,1)
            px,py=a['x']+ratio*dx,a['y']+ratio*dy
            error=math.hypot(x-px,y-py)
            station=a['s']+ratio*(b['s']-a['s'])
            heading=a['yaw']+ratio*(b['yaw']-a['yaw'])
            score=error+(0.5*abs(wrap(yaw-heading)) if yaw is not None else 0)
            if best is None or score<best[0]:
                best=(score,station,i,error)
        _,station,index,error=best
        if near is not None and error>8:
            return self.project(x,y,yaw,extend=extend)
        point=self.at(station)
        lateral=-(x-point['x'])*math.sin(point['yaw'])+(y-point['y'])*math.cos(point['yaw'])
        longitudinal=(x-point['x'])*math.cos(point['yaw'])+(y-point['y'])*math.sin(point['yaw'])
        if extend and (station<=1e-7 or station>=self.length-1e-7):
            station+=longitudinal
        return station,lateral,index,point
