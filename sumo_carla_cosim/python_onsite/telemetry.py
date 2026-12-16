"""Bounded, read-only display data; CARLA XY at the display boundary."""
from collections import deque
import copy
import math
import threading


def read_wheel_angles(actor,carla):
    result=dict(front_left_physics_deg=None,front_right_physics_deg=None)
    for key,name in (('front_left_physics_deg','FL_Wheel'),('front_right_physics_deg','FR_Wheel')):
        try:
            value=float(actor.get_wheel_steer_angle(getattr(carla.VehicleWheelLocation,name)))
            if math.isfinite(value):result[key]=value
        except (AttributeError,RuntimeError,ValueError,TypeError,NotImplementedError):
            pass
    return result


def selected_plan(controller,decision):
    if decision.emergency or decision.goal or decision.reason!='planned':return []
    if decision.tracking_fallback:
        return [dict(x=p['x'],y=p['y'],z=controller.reference.at(p['s'])['z'])
                for p in decision.path]
    result=[]
    for point in controller.previous_trajectory or []:
        # The reference has no geometry beyond its end. Omit that portion
        # instead of drawing every permitted overshoot sample at one point.
        if point.s>controller.reference.length:
            break
        ref=controller.reference.at(point.s)
        result.append(dict(x=ref['x']-math.sin(ref['yaw'])*point.d,
                           y=ref['y']+math.cos(ref['yaw'])*point.d,z=ref['z'],t=point.t))
    return result


def build_snapshot(controller,ego,obstacles,decision,time_s,wheel_angles=None,*,obstacle_predictions=()):
    planned=selected_plan(controller,decision)
    tracking=decision.path if planned else []
    steering=dict(command_deg=decision.steer_deg,carla_command=decision.steer,
                  front_left_physics_deg=None,front_right_physics_deg=None)
    steering.update(wheel_angles or {})
    if getattr(controller,'terminal_speed_control',False):
        steering.update(raw_command_deg=decision.steer_raw_deg,
            smoothed_command_deg=decision.steer_smoothed_deg,
            rate_limit_deg_s=decision.steer_rate_limit_deg_s,
            rate_limited=decision.steer_rate_limited)
    terminal_fields=(dict(requested_terminal_speed_mps=decision.requested_terminal_speed,
        planned_terminal_speed_mps=decision.terminal_speed,physical_limited=decision.physical_limited,
        tracking_fallback=decision.tracking_fallback,tracking_failed=decision.tracking_failed,
        tracking_fallback_elapsed_s=decision.tracking_fallback_elapsed_s,
        tracking_diagnostics=dict(decision.tracking_diagnostics))
        if getattr(controller,'terminal_speed_control',False) else {})
    return dict(time_s=float(time_s),ego=dict(x=ego.x,y=-ego.y,yaw_deg=-math.degrees(ego.yaw),
        speed_mps=ego.vx,length=getattr(ego,'length',4.5),width=getattr(ego,'width',1.8)),
        planned=[[p['x'],-p['y']] for p in planned],tracking=[[p['x'],-p['y']] for p in tracking],
        obstacles=[dict(id=o.id,x=o.x,y=-o.y,yaw_deg=-math.degrees(o.yaw),length=o.length,width=o.width)
                   for o in obstacles],
        obstacle_predictions=[dict(id=p['id'],points=[[float(x),-float(y)] for x,y in p['pos_list']])
                              for p in obstacle_predictions],
        steering=steering,target_speed_mps=decision.target_speed,
        lateral_m=decision.lateral,station_m=decision.station,emergency=decision.emergency,
        reason=decision.reason,throttle=decision.throttle,brake=decision.brake,
        planning_ms=decision.planning_time_ms,planning_horizon_s=controller.config.horizon,**terminal_fields)


class TelemetryBuffer:
    def __init__(self,history_limit=600,trail_limit=1000):
        self.lock=threading.Lock()
        self.history=deque(maxlen=history_limit);self.trail=deque(maxlen=trail_limit)
        self.route_id=0;self.global_points=[];self.current={};self.metadata={}
        self.episode_id=None;self.status='waiting'
        self.last_history_sample=-float('inf')
        self.inference_history=deque(maxlen=history_limit)
        self.policy_inference=None;self.last_inference_sample=-float('inf')

    def reset(self,route,episode_id,metadata=None):
        with self.lock:
            self.route_id+=1;self.episode_id=episode_id
            self.global_points=[[p['x'],-p['y']] for p in route['points']]
            self.metadata=copy.deepcopy(metadata or {})
            self.current={};self.history.clear();self.trail.clear();self.status='initializing'
            self.last_history_sample=-float('inf')
            self.inference_history.clear();self.policy_inference=None
            self.last_inference_sample=-float('inf')

    def update(self,snapshot):
        with self.lock:
            self.current=copy.deepcopy(snapshot);self.status='running'
            if self.policy_inference is not None:
                frame=self.policy_inference['input_frame']
                if frame not in (snapshot.get('transition_frame'),snapshot.get('planning_frame')):
                    self.policy_inference=None
            steer=snapshot['steering'];ego=snapshot['ego'];now=snapshot['time_s']
            # At most 20 Hz so 600 samples cover 30 s even with dt < 0.05.
            if now-self.last_history_sample>=.05-1e-9:
                self.history.append(dict(time_s=now,command_deg=steer['command_deg'],
                    speed_mps=ego['speed_mps'],target_speed_mps=snapshot['target_speed_mps']))
                self.last_history_sample=now
            while self.history and now-self.history[0]['time_s']>30:self.history.popleft()
            self.trail.append([ego['x'],ego['y']])

    def record_policy_timing(self,packet):
        duration=float(packet['duration_ms']);now=float(packet['time_s'])
        if not math.isfinite(duration) or duration<0 or not math.isfinite(now):
            raise ValueError('Policy timing must be finite and nonnegative')
        if int(packet['batch_size'])<1 or packet['phase'] not in ('train','eval'):
            raise ValueError('Invalid policy timing batch or phase')
        with self.lock:
            if packet['episode_id']!=self.episode_id:return False
            frame=self.current.get('transition_frame')
            if frame is not None and frame!=packet['input_frame']:return False
            self.policy_inference=copy.deepcopy(packet)
            if now-self.last_inference_sample>=.05-1e-9:
                self.inference_history.append(dict(time_s=now,duration_ms=duration))
                self.last_inference_sample=now
            while self.inference_history and now-self.inference_history[0]['time_s']>30:
                self.inference_history.popleft()
            return True

    def finish(self,status):
        with self.lock:
            self.status=status
            self.current['planned']=[];self.current['tracking']=[]
            self.current['obstacle_predictions']=[]

    def route(self):
        with self.lock:return dict(route_id=self.route_id,coordinate_frame='carla',points=list(self.global_points))

    def state(self):
        with self.lock:
            result=copy.deepcopy(self.current)
            result.update(route_id=self.route_id,episode_id=self.episode_id,status=self.status,
                coordinate_frame='carla',metadata=copy.deepcopy(self.metadata),
                history=list(self.history),trail=list(self.trail))
            result['policy_inference']=copy.deepcopy(self.policy_inference)
            result['inference_history']=list(self.inference_history)
            return result
