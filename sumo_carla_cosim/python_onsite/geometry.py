"""OBB SAT / six-point distance and CTRA prediction, ported from C++ helpers."""
from dataclasses import dataclass
import math


def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))


def clamp(value,low,high):
    return max(low,min(high,value))


@dataclass
class Box:
    x: float
    y: float
    length: float
    width: float
    yaw: float

    def axes(self):
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        return ((c,s),(-s,c))


def overlap(a,b):
    axes_a,axes_b=a.axes(),b.axes()
    for lx,ly in axes_a+axes_b:
        offset=abs((b.x-a.x)*lx+(b.y-a.y)*ly)
        ra=a.length/2*abs(axes_a[0][0]*lx+axes_a[0][1]*ly)+a.width/2*abs(axes_a[1][0]*lx+axes_a[1][1]*ly)
        rb=b.length/2*abs(axes_b[0][0]*lx+axes_b[0][1]*ly)+b.width/2*abs(axes_b[1][0]*lx+axes_b[1][1]*ly)
        if offset>ra+rb+1e-12:
            return False
    return True


def six_points(box):
    u,v=box.axes()
    return [(box.x+dx*u[0]+dy*v[0],box.y+dx*u[1]+dy*v[1])
            for dy in (-box.width/2,box.width/2) for dx in (-box.length/2,box.length/2,0)]


def six_point_distance(a,b):
    return math.sqrt(min((x-u)**2+(y-v)**2 for x,y in six_points(a) for u,v in six_points(b)))


def predict_ctra(x,y,yaw,speed,acceleration,yaw_rate,t):
    if acceleration<0:
        t=min(t,speed/-acceleration)
    final_yaw=yaw+yaw_rate*t
    if abs(yaw_rate)<1e-6:
        travelled=speed*t+.5*acceleration*t*t
        return x+travelled*math.cos(yaw),y+travelled*math.sin(yaw),final_yaw,max(0.0,speed+acceleration*t)
    omega=yaw_rate
    dx=speed/omega*(math.sin(final_yaw)-math.sin(yaw))
    dy=-speed/omega*(math.cos(final_yaw)-math.cos(yaw))
    dx+=acceleration*(t*math.sin(final_yaw)/omega+(math.cos(final_yaw)-math.cos(yaw))/(omega*omega))
    dy+=acceleration*(-t*math.cos(final_yaw)/omega+(math.sin(final_yaw)-math.sin(yaw))/(omega*omega))
    return x+dx,y+dy,final_yaw,max(0.0,speed+acceleration*t)
