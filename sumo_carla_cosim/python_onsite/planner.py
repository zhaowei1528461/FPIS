"""Python port of the active forward-driving Poly_planner_onsite pipeline.

Source: ros2_shanghai/src/planning_wl/{src/AutoDrive_onsite.cpp,
include/planning_wl/poly_planner_onsite.hpp,common_function*.cpp}.
Migration differences and unsupported scenario branches are documented in
PYTHON_ONSITE.md. No ROS process or C++ controller is used at runtime.
"""
import math
from pathlib import Path
import time
from .models import PlannerConfig,Decision
from .reference import ReferencePath
from .trajectory import quartic,quintic,evaluate,discretize,bounded_quartic
from .geometry import Box,overlap,predict_ctra,six_point_distance,clamp,wrap
from .control import BrakeLUT,LongitudinalControl,SteeringFilter,feedforward,lqr_feedback
from .protocol import VehicleControlMapper,integer


class TrackingError(ValueError):
    """Expected geometric infeasibility, distinct from programming/RPC errors."""
    def __init__(self,message,**details):
        super().__init__(message)
        self.details=dict(message=message,**details)


class OnsiteController:
    def __init__(self,config=None,brake_lut=None,carla_max_steer_deg=40.0,
                 terminal_speed_control=False):
        self.config=config or PlannerConfig()
        self.config.validate()
        self.lut=BrakeLUT(brake_lut or Path(__file__).parent/'assets/brake_lut_speed_pressure.csv')
        self.carla_max_steer=carla_max_steer_deg
        self.terminal_speed_control=bool(terminal_speed_control)
        self.reference=None

    def reset(self,route,episode_id=1):
        reference=ReferencePath(route)
        self.reference=reference
        self.episode_id=integer(episode_id,minimum=1)
        self.step_id=0
        self.previous_trajectory=None
        self.match_index=None
        self.last_speed_limit=self.config.desired_speed
        self.spatial_profile=None
        self.spatial_profile_length=0.0
        self.tracking_fallback_elapsed=0.0
        self.steer_filter=SteeringFilter()
        self.longitudinal=LongitudinalControl(self.lut,self.config)
        self.mapper=VehicleControlMapper(self.carla_max_steer,self.config.brake_full_scale)

    def _obstacles(self,ego,obstacles,station,lateral):
        result=[]
        for obstacle in obstacles:
            obstacle.validate()
            if math.hypot(obstacle.x-ego.x,obstacle.y-ego.y)>80:
                continue
            s,d,_,point=self.reference.project(obstacle.x,obstacle.y,extend=True)
            if s-station < -15 or s-station > 65 or abs(d-lateral)>12:
                continue
            heading=wrap(obstacle.yaw-point['yaw'])
            if abs(heading)<.06:
                heading=0.0
            elif abs(abs(heading)-math.pi)<.07:
                heading=math.pi
            result.append(dict(actor=obstacle,s=s,d=d,heading=heading))
        return result

    def _speed_limit(self,ego,station,lateral,obstacles,dt,upstream):
        cfg=self.config
        ahead=[abs(p['kappa']) for p in self.reference.points
               if station<=p['s']<=station+10+max(0,ego.vx)]
        mean=sum(ahead)/len(ahead) if ahead else abs(self.reference.at(station)['kappa'])
        lateral_acc=(cfg.lateral_accel_tight if any(k>.12 for k in ahead) else
                     cfg.lateral_accel_medium if any(k>.07 for k in ahead) else cfg.lateral_accel_gentle)
        curve=clamp(math.sqrt(lateral_acc/max(mean,1e-6)),1,cfg.desired_speed)
        smoothed=.6*curve+.4*self.last_speed_limit
        smoothed=clamp(smoothed,self.last_speed_limit-cfg.max_deceleration*dt,
                       self.last_speed_limit+cfg.max_acceleration*dt)
        self.last_speed_limit=smoothed
        cap=min(cfg.desired_speed,cfg.road_speed_limit,1.1*smoothed)
        for item in obstacles:
            obstacle=item['actor']
            if 0<item['s']-station<50 and abs(item['d']-lateral)<2:
                gap=item['s']-station-ego.length/2-obstacle.length/2
                desired_gap=2+max(0,ego.vx)*1.2
                relative_speed=obstacle.speed*math.cos(item['heading'])-ego.vx
                follow=0.0 if gap<2 else .9*(ego.vx+.8*(gap-desired_gap)+relative_speed)
                cap=min(cap,max(0,follow))
        remaining=max(0,self.reference.length-station-cfg.goal_distance)
        cap=min(cap,math.sqrt(2*cfg.max_deceleration*remaining))
        if upstream is not None:
            cap=min(cap,max(0,float(upstream.get('target_speed',cap))))
        return max(0,cap)

    def _predict(self,items,times,width):
        result=[]
        for item in items:
            ob=item['actor']
            prediction=[]
            for t in times:
                s,d,yaw,_=predict_ctra(item['s'],item['d'],item['heading'],ob.speed,
                                      ob.acceleration,ob.yaw_rate,t)
                prediction.append(Box(s,clamp(d,-3*width,3*width),ob.length,ob.width,yaw))
            result.append((item,prediction))
        return result

    def _collision_and_cost(self,trajectory,predicted,ego):
        cost=0.0
        for item,boxes in predicted:
            ob=item['actor']
            broad_radius=(math.hypot(ego.length,ego.width)+math.hypot(ob.length,ob.width))/2
            for i,(point,box) in enumerate(zip(trajectory,boxes)):
                dx,dy=point.s-box.x,point.d-box.y
                if dx*dx+dy*dy > (broad_radius+5)**2:
                    continue
                ego_box=Box(point.s,point.d,ego.length,ego.width,
                            math.atan2(point.d_dot,max(point.speed,1e-6)))
                if dx*dx+dy*dy <= broad_radius*broad_radius and overlap(ego_box,box):
                    return True,0.0
                if i>0:
                    distance=six_point_distance(ego_box,box)
                    cost+=math.exp(-distance*distance)
        return False,cost

    def _candidates(self,ego,station,lateral,speed,cap,items,upstream):
        cfg=self.config
        speed_targets=[i*cfg.velocity_step for i in range(int(cap/cfg.velocity_step)+1)]
        if cap>0 and (not speed_targets or cap-speed_targets[-1]>.01):
            speed_targets.append(cap)
        width=self.reference.at(station)['lane_width']
        lateral_targets=[0.0]
        if upstream is not None:
            requested=float(upstream.get('target_lateral',0.0))
            lateral_targets=[requested-1,requested,requested+1]
        elif ego.left_lanes>0 and any(o['actor'].kind in (16,17,25) and 0<o['s']-station<30 for o in items):
            lateral_targets.append(width)
        times=[cfg.horizon*i/max(1,int(round(cfg.horizon/cfg.trajectory_dt)))
               for i in range(max(1,int(round(cfg.horizon/cfg.trajectory_dt)))+1)]
        predicted=self._predict(items,times,width)
        all_count=feasible_count=safe_count=0
        best=None
        measured_heading=wrap(ego.yaw-self.reference.at(station)['yaw'])
        measured_lateral_speed=ego.vx*math.sin(measured_heading)+ego.vy*math.cos(measured_heading)
        for target_speed in speed_targets:
            longitudinal=quartic(station,max(0,speed),0,target_speed,0,cfg.horizon)
            for target_d in lateral_targets:
                vy0=measured_lateral_speed
                lat=quintic(lateral,vy0,0,target_d,0,0,cfg.horizon)
                points=discretize(longitudinal,lat,cfg.horizon,cfg.trajectory_dt)
                all_count+=1
                feasible=True
                for p in points:
                    lane_width=self.reference.at(p.s)['lane_width']
                    left=lane_width*(ego.left_lanes+.5)-ego.width/2-cfg.lateral_margin
                    right=-lane_width*(ego.right_lanes+.5)+ego.width/2+cfg.lateral_margin
                    if (p.speed < -1e-6 or p.acceleration>cfg.max_acceleration+1e-6 or
                        p.acceleration < -cfg.max_deceleration-1e-6 or
                        abs(p.jerk)>cfg.max_jerk+1e-6 or p.s>self.reference.length+1e-6 or
                        p.d<right-1e-6 or p.d>left+1e-6):
                        feasible=False
                        break
                if not feasible or points[-1].speed>cap+.2+1e-6:
                    continue
                feasible_count+=1
                collides,safety_cost=self._collision_and_cost(points,predicted,ego)
                if collides:
                    continue
                safe_count+=1
                center=sum(1-math.cos(2*math.pi*p.d/width) for p in points)
                consistency=0.0
                if self.previous_trajectory is not None:
                    consistency=sum(abs(p.d-q.d) for p,q in zip(points[1:-3:2],self.previous_trajectory[1:-3:2]))
                efficiency=1/(abs(points[-1].s-points[0].s)+.5)
                cost=cfg.weight_center*center+cfg.weight_obstacle*safety_cost+cfg.weight_consistency*consistency+cfg.weight_efficiency*efficiency
                if best is None or cost<best[0]:
                    best=(cost,points,target_d,vy0)
        return best,(all_count,feasible_count,safe_count)

    def _tracking(self,ego,station,lateral,target,vy0,dt):
        cfg=self.config
        length=min(self.reference.length-station,clamp(max(0,ego.vx)*4,10,30))
        if length<=1e-5:
            rate=self._steer_rate_limit(ego.vx) if self.terminal_speed_control else 0.
            return self.steer_filter.update(0.,cfg.steer_filter_seconds,dt,rate),[]
        slope=second=0.0
        if self.spatial_profile is not None:
            origin,previous=self.spatial_profile
            offset=station-origin
            if 0<=offset<=self.spatial_profile_length:
                slope=evaluate(previous,offset,1)
                second=evaluate(previous,offset,2)
        if abs(vy0)>2:
            slope=vy0/3
        coefficients=quintic(lateral,slope,second,target,0,0,length)
        path=self._tracking_path(ego,station,station,coefficients,length)
        steer=self._tracking_control(ego,path,dt)
        # A rejected candidate must never replace the last validated path.
        self.spatial_profile=(station,coefficients)
        self.spatial_profile_length=length
        return steer,path

    def _tracking_path(self,ego,station,origin,coefficients,length):
        cfg=self.config
        end=origin+length
        if station<origin-1e-6 or station>=end:
            raise TrackingError('Cached tracking domain exhausted',station=station,origin=origin,end=end)
        path=[]
        for i in range(51):
            sample=station+(end-station)*i/50
            offset=sample-origin
            ref=self.reference.at(sample)
            d=evaluate(coefficients,offset)
            dp=evaluate(coefficients,offset,1)
            ddp=evaluate(coefficients,offset,2)
            denominator=1-ref['kappa']*d
            left=ref['lane_width']*(ego.left_lanes+.5)-ego.width/2-cfg.lateral_margin
            right=-ref['lane_width']*(ego.right_lanes+.5)+ego.width/2+cfg.lateral_margin
            if not right-1e-6<=d<=left+1e-6:
                raise TrackingError('Tracking profile exceeds lane corridor',station=sample,
                    lateral=d,right=right,left=left)
            if denominator<=.1:
                raise TrackingError('Singular Frenet tracking path',station=sample,
                    lateral=d,denominator=denominator)
            delta=math.atan2(dp,denominator)
            kappa=((ddp+ref['kappa']*dp*math.tan(delta))*math.cos(delta)**2/denominator+ref['kappa'])*math.cos(delta)/denominator
            path.append(dict(x=ref['x']-math.sin(ref['yaw'])*d,
                y=ref['y']+math.cos(ref['yaw'])*d,yaw=ref['yaw']+delta,kappa=kappa,
                s=sample,d=d))
        return path

    def _steer_rate_limit(self,speed):
        cfg=self.config
        fraction=clamp((abs(speed)-cfg.steer_rate_low_speed_mps)/
            (cfg.steer_rate_high_speed_mps-cfg.steer_rate_low_speed_mps),0.,1.)
        return cfg.steer_rate_low_speed_deg_s+fraction*(
            cfg.steer_rate_high_speed_deg_s-cfg.steer_rate_low_speed_deg_s)

    def _tracking_control(self,ego,path,dt):
        cfg=self.config
        ed=ed_dot=ephi=ephi_dot=curvature=0.0
        for weight,index in zip((.2,.3,.3,.1,.1),(2,4,6,8,10)):
            ref=path[index]
            es=math.cos(ref['yaw'])*(ego.x-ref['x'])+math.sin(ref['yaw'])*(ego.y-ref['y'])
            error_d=-math.sin(ref['yaw'])*(ego.x-ref['x'])+math.cos(ref['yaw'])*(ego.y-ref['y'])
            heading=ref['yaw']+ref['kappa']*es
            difference=wrap(ego.yaw-heading)
            speed=(ego.vx*math.cos(difference)-ego.vy*math.sin(difference))/max(.1,1-ref['kappa']*error_d)
            ed+=weight*error_d
            ed_dot+=weight*(ego.vy*math.cos(difference)+ego.vx*math.sin(difference))
            ephi+=weight*math.sin(difference)
            ephi_dot+=weight*(ego.yaw_rate-ref['kappa']*speed)
            curvature+=weight*ref['kappa']
        angle=feedforward(ego.vx,curvature,cfg)+lqr_feedback(ed,ed_dot,ephi,ephi_dot)
        angle=clamp(angle,-cfg.max_steer_deg,cfg.max_steer_deg)
        rate=self._steer_rate_limit(ego.vx) if self.terminal_speed_control else 0.
        return self.steer_filter.update(angle,cfg.steer_filter_seconds,dt,rate)

    def _reuse_tracking(self,ego,station,lateral,dt):
        if self.spatial_profile is None:
            raise TrackingError('No validated tracking cache')
        origin,coefficients=self.spatial_profile
        remaining=origin+self.spatial_profile_length-station
        if station<origin-1e-6 or remaining<max(1.,abs(ego.vx)*dt):
            raise TrackingError('Cached tracking domain exhausted',remaining_m=remaining)
        cached_lateral=evaluate(coefficients,station-origin)
        error=abs(lateral-cached_lateral)
        if error>self.config.tracking_fallback_max_error_m:
            raise TrackingError('Too far from cached tracking path',error_m=error)
        path=self._tracking_path(ego,station,origin,coefficients,self.spatial_profile_length)
        heading_error=abs(wrap(ego.yaw-path[0]['yaw']))
        if heading_error>math.pi/4:
            raise TrackingError('Cached tracking heading mismatch',heading_error_rad=heading_error)
        return self._tracking_control(ego,path,dt),path

    def _track_rl(self,ego,station,lateral,vy0,dt,invalid_state):
        diagnostics={}
        try:
            if invalid_state:
                raise TrackingError('Invalid RL tracking state',station=station,lateral=lateral)
            steer,path=self._tracking(ego,station,lateral,0.,vy0,dt)
        except TrackingError as error:
            diagnostics['candidate']=error.details
            self.tracking_fallback_elapsed+=dt
            if not invalid_state and self.tracking_fallback_elapsed<=self.config.tracking_fallback_seconds+1e-9:
                try:
                    steer,path=self._reuse_tracking(ego,station,lateral,dt)
                    return steer,path,True,False,diagnostics
                except TrackingError as fallback_error:
                    diagnostics['fallback']=fallback_error.details
            else:
                diagnostics['fallback']=dict(message='Fallback time limit or invalid current state')
            # The caller executes its regular final tick, then truncates using
            # the actual post-action state. No extra tick or AEB is inserted.
            return self.steer_filter.last_output,[],False,True,diagnostics
        self.tracking_fallback_elapsed=0.0
        return steer,path,False,False,diagnostics

    def _terminal_step(self,ego,station,lateral,ref,difference,dt,decision):
        """Track the policy's terminal speed; obstacles never select this action."""
        if decision is None or 'target_speed' not in decision:
            raise ValueError('RL terminal-speed control requires target_speed')
        requested=float(decision['target_speed'])
        if requested<0:
            raise ValueError('RL terminal target_speed must be nonnegative')
        cfg=self.config
        invalid_state=(abs(lateral)>cfg.max_tracking_error or abs(difference)>math.pi/2 or
                       1-ref['kappa']*lateral<=.1)
        speed=(max(0.,ego.vx) if invalid_state else max(0.,
            (ego.vx*math.cos(difference)-ego.vy*math.sin(difference))/(1-ref['kappa']*lateral)))
        longitudinal,terminal=bounded_quartic(station,speed,requested,cfg.horizon,
            cfg.max_acceleration,cfg.max_deceleration,cfg.max_jerk)
        vy0=ego.vx*math.sin(difference)+ego.vy*math.cos(difference)
        lateral_profile=quintic(lateral,vy0,0.,0.,0.,0.,cfg.horizon)
        points=discretize(longitudinal,lateral_profile,cfg.horizon,cfg.trajectory_dt)
        steer,path,fallback,failed,diagnostics=self._track_rl(
            ego,station,lateral,vy0,dt,invalid_state)
        target=max(0.,points[min(len(points)-1,int(round(4/cfg.trajectory_dt)))].speed)
        result=Decision(self.episode_id,self.step_id,station=station,lateral=lateral,
            requested_terminal_speed=requested,terminal_speed=terminal,
            physical_limited=abs(terminal-requested)>1e-6,speed_limit=terminal,
            target_speed=target,steer_deg=steer,path=path,
            reason='tracking_failure' if failed else 'planned',
            tracking_fallback=fallback,tracking_failed=failed,
            tracking_fallback_elapsed_s=self.tracking_fallback_elapsed,
            tracking_diagnostics=diagnostics,steer_raw_deg=self.steer_filter.raw_input,
            steer_smoothed_deg=self.steer_filter.smoothed_output,
            steer_rate_limit_deg_s=self._steer_rate_limit(ego.vx),
            steer_rate_limited=self.steer_filter.rate_limited if not failed else False,
            candidates_all=1,candidates_feasible=1)
        self.step_id+=1
        result.brake_bar=self.longitudinal.pressure(ego.vx,target)
        control=self.mapper.convert(dict(steer_deg=steer,target_speed=target,
            brake_bar=result.brake_bar,mode=10,no_solution=0,emergency=0,goal=0),ego.vx,dt)
        result.throttle,result.brake,result.steer=control['throttle'],control['brake'],control['steer']
        self.previous_trajectory=points
        return result

    def step(self,ego,obstacles,dt=.1,decision=None):
        if self.reference is None:
            raise RuntimeError('Call reset(route, episode_id) before step')
        ego.validate()
        if not math.isfinite(dt) or dt<=0:
            raise ValueError('dt must be positive and finite')
        if decision is not None and not all(math.isfinite(float(v)) for v in decision.values()):
            raise ValueError('Nonfinite upstream decision')
        if decision is not None and (integer(decision.get('episode_id',self.episode_id),minimum=1)!=self.episode_id or
                integer(decision.get('step_id',self.step_id))!=self.step_id):
            raise ValueError('Stale upstream decision episode/step')
        start=time.perf_counter()
        s,d,index,ref=self.reference.project(ego.x,ego.y,ego.yaw,self.match_index)
        self.match_index=index
        difference=wrap(ego.yaw-ref['yaw'])
        if self.terminal_speed_control:
            result=self._terminal_step(ego,s,d,ref,difference,dt,decision)
            result.planning_time_ms=(time.perf_counter()-start)*1000
            return result
        result=Decision(self.episode_id,self.step_id,station=s,lateral=d)
        self.step_id+=1
        for obstacle in obstacles:
            obstacle.validate()
        current_box=Box(ego.x,ego.y,ego.length,ego.width,ego.yaw)
        actual_collision=any(overlap(current_box,Box(o.x,o.y,o.length,o.width,o.yaw)) for o in obstacles)
        if actual_collision:
            result.emergency=result.no_solution=True
            result.reason='current_vehicle_overlap'
        elif abs(d)>self.config.max_tracking_error or abs(difference)>math.pi/2 or 1-ref['kappa']*d<=.1:
            result.emergency=True
            result.reason='invalid_tracking_state'
        elif self.reference.length-s<=self.config.goal_distance and math.hypot(
                ego.x-self.reference.points[-1]['x'],ego.y-self.reference.points[-1]['y'])<3:
            result.goal=True
            result.reason='goal'
        else:
            items=self._obstacles(ego,obstacles,s,d)
            cap=self._speed_limit(ego,s,d,items,dt,decision)
            result.speed_limit=cap
            speed=(ego.vx*math.cos(difference)-ego.vy*math.sin(difference))/max(.1,1-ref['kappa']*d)
            best,counts=self._candidates(ego,s,d,speed,cap,items,decision)
            result.candidates_all,result.candidates_feasible,result.candidates_safe=counts
            if best is None:
                result.emergency=result.no_solution=True
                result.reason='no_safe_trajectory'
            else:
                _,points,target,vy0=best
                self.previous_trajectory=points
                result.target_lateral=target
                result.target_speed=max(0,points[min(len(points)-1,int(round(4/self.config.trajectory_dt)))].speed)
                result.brake_bar=self.longitudinal.pressure(ego.vx,result.target_speed)
                try:
                    result.steer_deg,result.path=self._tracking(ego,s,d,target,vy0,dt)
                    result.reason='planned'
                except ValueError:
                    self.spatial_profile=None
                    result.emergency=result.no_solution=True
                    result.target_speed=0.0
                    result.reason='invalid_tracking_path'
        if result.emergency or result.goal:
            result.brake_bar=self.config.brake_full_scale
        control=self.mapper.convert(dict(steer_deg=result.steer_deg,target_speed=result.target_speed,
            brake_bar=result.brake_bar,mode=10,no_solution=int(result.no_solution),
            emergency=int(result.emergency),goal=int(result.goal)),ego.vx,dt)
        result.throttle,result.brake,result.steer=control['throttle'],control['brake'],control['steer']
        result.planning_time_ms=(time.perf_counter()-start)*1000
        return result
