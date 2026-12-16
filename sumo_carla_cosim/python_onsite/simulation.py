"""Offline bicycle replay to validate the Python control loop without CARLA."""
from dataclasses import asdict,replace
import math
import time
from .models import EgoState
from .geometry import Box,overlap,predict_ctra,wrap
from .coordinates import resolve_spawn_xy


def offline_episode(controller,route,steps=1800,dt=.1,obstacles=(),observer=None,realtime=False):
    first=route['points'][0]
    spawn=resolve_spawn_xy(route)
    ego=EgoState(spawn['x'],-spawn['y'],-math.radians(spawn['yaw_deg']),0.0)
    obstacles=list(obstacles)
    trace=[]
    collision=False
    goal=False
    peak_lateral=0.0
    decision=None
    for step in range(steps):
        started=time.monotonic()
        decision=controller.step(ego,obstacles,dt)
        if observer is not None:observer(ego,obstacles,decision,controller,step*dt)
        peak_lateral=max(peak_lateral,abs(decision.lateral))
        row=asdict(decision)
        row.pop('path')
        row.update(x=ego.x,y=ego.y,yaw=ego.yaw,speed=ego.vx)
        trace.append(row)
        if decision.goal and ego.vx<.2:
            goal=True
            break
        acceleration=3.5*decision.throttle-6*decision.brake-.12*ego.vx
        speed=max(0,ego.vx+acceleration*dt)
        wheel_angle=math.radians(-decision.steer*controller.carla_max_steer)
        yaw_rate=(ego.vx+speed)/2/(controller.config.lf+controller.config.lr)*math.tan(wheel_angle)
        yaw=ego.yaw+yaw_rate*dt
        travelled=(ego.vx+speed)/2*dt
        ego=replace(ego,x=ego.x+travelled*math.cos(ego.yaw+yaw_rate*dt/2),
                    y=ego.y+travelled*math.sin(ego.yaw+yaw_rate*dt/2),
                    yaw=wrap(yaw),vx=speed,yaw_rate=yaw_rate,ax=acceleration)
        updated=[]
        for obstacle in obstacles:
            x,y,h,v=predict_ctra(obstacle.x,obstacle.y,obstacle.yaw,obstacle.speed,
                                  obstacle.acceleration,obstacle.yaw_rate,dt)
            updated.append(replace(obstacle,x=x,y=y,yaw=h,speed=v))
        obstacles=updated
        ego_box=Box(ego.x,ego.y,ego.length,ego.width,ego.yaw)
        if any(overlap(ego_box,Box(o.x,o.y,o.length,o.width,o.yaw)) for o in obstacles):
            collision=True
            break
        if realtime:time.sleep(max(0,dt-(time.monotonic()-started)))
    return dict(status='passed' if goal and not collision else 'collision' if collision else 'timeout',
        mode='offline_bicycle',episode_id=controller.episode_id,steps=len(trace),
        goal_reached=goal,collision=collision,max_abs_lateral_m=peak_lateral,
        final_speed_mps=ego.vx,final_station_m=decision.station if decision else 0,
        planning_mean_ms=sum(r['planning_time_ms'] for r in trace)/max(1,len(trace)),
        trace=trace)
