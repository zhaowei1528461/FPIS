"""Versioned 31-D traffic + 32-D route observations and transparent reward."""
import math
from .geometry import clamp,wrap

SCHEMA='nanhu_rl/1.0'
LOOKAHEAD=(5.,10.,15.,20.,30.,40.)


def encode_observation(ego,obstacles,reference,previous_action,near=None,*,longitudinal_ttc=False):
    ego.validate()
    s,d,index,ref=reference.project(ego.x,ego.y,ego.yaw,near)
    cosine,sine=math.cos(ego.yaw),math.sin(ego.yaw)
    traffic=[];ttc=math.inf
    lead_station=math.inf
    lead_ttc=None
    ego_route_speed=ego.vx*math.cos(wrap(ego.yaw-ref['yaw']))
    for obstacle in obstacles:
        obstacle.validate()
        dx,dy=obstacle.x-ego.x,obstacle.y-ego.y
        if math.hypot(dx,dy)>80:continue
        x,y=cosine*dx+sine*dy,-sine*dx+cosine*dy
        heading=wrap(obstacle.yaw-ego.yaw)
        vx,vy=obstacle.speed*math.cos(heading),obstacle.speed*math.sin(heading)
        traffic.append((dx*dx+dy*dy,obstacle.id,(x/100,y/100,vx/10,vy/10,heading/math.pi)))
        if x>0 and abs(y)<(ego.width+obstacle.width)/2+.5:
            gap=x-(ego.length+obstacle.length)/2
            if gap<=0:ttc=0.
            elif ego.vx-vx>1e-3:ttc=min(ttc,gap/(ego.vx-vx))
        if longitudinal_ttc:
            ob_station,ob_lateral,ob_index,ob_ref=reference.project(obstacle.x,obstacle.y,
                obstacle.yaw,index,extend=True)
            # A projection at a truncated search boundary may be clipped along the lane.
            if ob_index in (index-20,index+149):
                ob_station,ob_lateral,_,ob_ref=reference.project(obstacle.x,obstacle.y,
                    obstacle.yaw,extend=True)
            ob_heading=wrap(obstacle.yaw-ob_ref['yaw'])
            if (s<ob_station<=reference.length and ob_station<lead_station
                    and abs(ob_lateral)<=ob_ref['lane_width']/2 and abs(ob_heading)<math.pi/4):
                lead_station=ob_station
                closing_speed=ego_route_speed-obstacle.speed*math.cos(ob_heading)
                net_gap=max(0.,ob_station-s-(ego.length+obstacle.length)/2)
                lead_ttc=net_gap/closing_speed if closing_speed>1e-3 else None
    traffic.sort(key=lambda item:(item[0],item[1]))
    state=[ego.vx/10]
    for _,_,values in traffic[:6]:state.extend(values)
    state.extend([0.]*(31-len(state)))
    remaining=max(0.,reference.length-s)
    # Only extend an endpoint-local projection. A global endpoint-plane test
    # can falsely mark an earlier part of a roundabout as past the goal.
    remaining_signed=remaining
    if s>=reference.length-1e-6:
        last=reference.points[-1]
        remaining_signed=-((ego.x-last['x'])*math.cos(last['yaw'])+
                           (ego.y-last['y'])*math.sin(last['yaw']))
    route=[d/5,wrap(ego.yaw-ref['yaw'])/math.pi,s/reference.length,
           remaining/300,ref['kappa']*10,previous_action,ego.yaw_rate,min(6,len(traffic))/6]
    for distance in LOOKAHEAD:
        point=reference.at(s+distance)
        dx,dy=point['x']-ego.x,point['y']-ego.y
        route.extend(((cosine*dx+sine*dy)/50,(-sine*dx+cosine*dy)/50,
                      wrap(point['yaw']-ego.yaw)/math.pi,point['kappa']*10))
    if not all(math.isfinite(v) for v in state+route):raise ValueError('Nonfinite RL observation')
    metrics=dict(station=s,lateral=d,index=index,lane_width=ref['lane_width'],
        remaining=remaining,progress=s/reference.length,neighbor_count=len(traffic),
        remaining_signed=remaining_signed,goal_overshoot_m=max(0.,-remaining_signed),
        curvature=ref['kappa'],lateral_accel_estimate=ego.vx**2*abs(ref['kappa']),
        min_ttc_s=ttc if math.isfinite(ttc) else None,longitudinal_ttc_s=lead_ttc)
    return dict(state=state,route=route),metrics


def reward_and_cost(config,before,after,ego,action,previous_action,reason,dt,predicted_risk=0.):
    cfg=config.reward
    delta=clamp(after['station']-before['station'],-2*config.max_target_speed*dt,2*config.max_target_speed*dt)
    stop_gate=(1-clamp(after['remaining']/cfg.stop_distance,0.,1.))**2
    curve_excess=max(0.,ego.vx**2*abs(after['curvature'])/cfg.curve_comfort_accel-1.)
    ttc=after.get('longitudinal_ttc_s')
    ttc_penalty=0. if ttc is None else cfg.longitudinal_ttc_weight*dt*clamp(1.-ttc/cfg.longitudinal_ttc_s,0.,1.)
    parts=dict(progress=cfg.progress*delta,
        speed=cfg.speed*max(0,ego.vx)/config.max_target_speed*(1-stop_gate)*dt,
        curve=-cfg.curve*curve_excess**2*dt,
        stop_speed=-cfg.stop_speed*stop_gate*(abs(ego.vx)/config.max_target_speed)**2*dt,
        longitudinal_ttc=-ttc_penalty,
        time=-cfg.time*dt,lateral=-cfg.lateral*(after['lateral']/max(1,after['lane_width']/2))**2*dt,
        action_change=-cfg.action_change*(action-previous_action)**2,
        goal=cfg.goal/max(1.,abs(ego.vx)) if reason=='goal' else 0.,
        collision=-cfg.collision if reason=='collision' else 0.,
        offroad=-cfg.offroad if reason=='offroad' else 0.,
        goal_overshoot=-cfg.goal_overshoot if reason=='goal_overshoot' else 0.,
        timeout=-cfg.timeout if reason in ('time_limit','stalled','tracking_failure') else 0.)
    if not math.isfinite(predicted_risk):raise ValueError('Nonfinite predicted trajectory risk cost')
    cost=1. if reason in ('collision','offroad') else clamp(predicted_risk,0,1)
    return float(sum(parts.values())),float(cost),parts
