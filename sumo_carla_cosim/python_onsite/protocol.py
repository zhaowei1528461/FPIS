"""Wire v1. SI/map coordinates; explicit steering degrees and brake bar."""
import math

VERSION=1
MAX_ID=2**53-1
STATE_FIELDS=('sim_time','x','y','yaw','vx','vy','yaw_rate','ax','ay','lane_width','right_lanes','left_lanes')
CONTROL_FIELDS=('steer_deg','target_speed','brake_bar','mode','no_solution','emergency','goal','station','lateral')
OBSTACLE_FIELDS=('id','x','y','yaw','speed','length','width')
ROUTE_FIELDS=('x','y','yaw','kappa','s','lane_width')


def integer(value,name='identifier',minimum=0):
    number=float(value)
    if not math.isfinite(number) or not number.is_integer() or not minimum<=number<=MAX_ID:
        raise ValueError('Invalid '+name)
    return int(number)


def finite_array(values):
    try:
        values=[float(v) for v in values]
    except (TypeError,ValueError) as error:
        raise ValueError('Numeric array required') from error
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite wire value')
    if not values or values[0]!=VERSION:
        raise ValueError('Unsupported bridge protocol version')
    return values


def parse_route_array(values):
    a=finite_array(values)
    if len(a)<3:
        raise ValueError('Truncated route')
    episode,count=integer(a[1],minimum=1),integer(a[2],'point count',3)
    if count>100000 or len(a)!=3+len(ROUTE_FIELDS)*count:
        raise ValueError('Invalid route length')
    points=[dict(zip(ROUTE_FIELDS,a[3+i*6:3+(i+1)*6])) for i in range(count)]
    if abs(points[0]['s'])>1e-6 or any(p['lane_width']<=0 for p in points):
        raise ValueError('Route must start at s=0 and have positive lane widths')
    if any(b['s']<=p['s'] or math.hypot(b['x']-p['x'],b['y']-p['y'])<1e-8
           for p,b in zip(points,points[1:])):
        raise ValueError('Route station/positions must progress')
    return dict(episode_id=episode,points=points)


def route_array(episode_id,route):
    values=[VERSION,integer(episode_id,minimum=1),len(route['points'])]
    for point in route['points']:
        values.extend(point[k] for k in ROUTE_FIELDS)
    parse_route_array(values)
    return [float(v) for v in values]


def parse_state_array(values):
    a=finite_array(values)
    if len(a)!=15:
        raise ValueError('State requires 15 fields')
    state=dict(episode_id=integer(a[1],minimum=1),step_id=integer(a[2]))
    state.update(zip(STATE_FIELDS,a[3:]))
    if state['lane_width']<=0 or state['sim_time']<0:
        raise ValueError('Invalid lane width / simulation time')
    for key in ('left_lanes','right_lanes'):
        state[key]=integer(state[key],key)
    return state


def state_array(state):
    a=[VERSION,state['episode_id'],state['step_id']]+[state[k] for k in STATE_FIELDS]
    parse_state_array(a)
    return [float(v) for v in a]


def obstacle_array(episode_id,step_id,obstacles):
    a=[VERSION,episode_id,step_id,len(obstacles)]
    for item in obstacles:
        a.extend(item[k] for k in OBSTACLE_FIELDS)
    parse_obstacle_array(a)
    return [float(v) for v in a]


def parse_obstacle_array(values):
    a=finite_array(values)
    if len(a)<4:
        raise ValueError('Truncated obstacle frame')
    episode,step,count=integer(a[1],minimum=1),integer(a[2]),integer(a[3],'obstacle count')
    if count>10000 or len(a)!=4+7*count:
        raise ValueError('Invalid obstacle length')
    obstacles=[dict(zip(OBSTACLE_FIELDS,a[4+i*7:4+(i+1)*7])) for i in range(count)]
    for obstacle in obstacles:
        obstacle['id']=integer(obstacle['id'],'actor id')
        if obstacle['speed']<0 or min(obstacle['length'],obstacle['width'])<=0:
            raise ValueError('Invalid obstacle size/speed')
    return dict(episode_id=episode,step_id=step,obstacles=obstacles)


def parse_control_array(values):
    a=finite_array(values)
    if len(a)!=12:
        raise ValueError('Control requires 12 fields')
    result=dict(episode_id=integer(a[1],minimum=1),step_id=integer(a[2]))
    result.update(zip(CONTROL_FIELDS,a[3:]))
    if result['target_speed']<0 or result['brake_bar']<0:
        raise ValueError('Invalid speed/brake command')
    return result


def control_array(control):
    a=[VERSION,control['episode_id'],control['step_id']]+[control[k] for k in CONTROL_FIELDS]
    parse_control_array(a)
    return [float(v) for v in a]


def state_from_carla_values(episode,step,sim_time,values,lane_width,right_lanes,left_lanes):
    yaw=-math.radians(values['yaw_deg'])
    cosine,sine=math.cos(yaw),math.sin(yaw)
    vx,vy=values['vx'],-values['vy']
    ax,ay=values['ax'],-values['ay']
    return dict(episode_id=episode,step_id=step,sim_time=sim_time,
        x=values['x'],y=-values['y'],yaw=yaw,
        vx=vx*cosine+vy*sine,vy=-vx*sine+vy*cosine,
        ax=ax*cosine+ay*sine,ay=-ax*sine+ay*cosine,
        yaw_rate=-math.radians(values['yaw_rate_deg']),lane_width=lane_width,
        right_lanes=right_lanes,left_lanes=left_lanes)


class ControlGate:
    def begin_episode(self,episode):
        self.episode=integer(episode,minimum=1)
        self.step=None
        self.last=None

    def expect(self,step):
        self.step=integer(step)
        self.last=None

    def accept(self,control):
        control=parse_control_array(control_array(control))
        if control['episode_id']!=self.episode or control['step_id']!=self.step or self.last is not None:
            return False
        self.last=control
        return True


class VehicleControlMapper:
    def __init__(self,max_steer_deg=40.0,brake_full_scale=25.0,kp=.4,ki=.05):
        if min(max_steer_deg,brake_full_scale)<=0:
            raise ValueError('Control scales must be positive')
        self.max_steer=max_steer_deg
        self.brake_scale=brake_full_scale
        self.kp,self.ki=kp,ki
        self.integral=0.0

    def convert(self,command,speed,dt):
        if not all(math.isfinite(float(v)) for v in command.values()) or not math.isfinite(speed) or dt<=0:
            raise ValueError('Invalid control values')
        stop=command['mode']<=0 or command['emergency']>.5 or command['no_solution']>.5
        if stop or command['goal']>.5:
            self.integral=0.0
            return dict(throttle=0.0,brake=1.0,steer=0.0)
        error=command['target_speed']-speed
        self.integral=max(-5.0,min(5.0,self.integral+error*dt))
        acceleration=self.kp*error+self.ki*self.integral
        brake=max(0.0,min(1.0,command['brake_bar']/self.brake_scale))
        throttle=max(0.0,min(.7,acceleration))
        if brake>0:
            throttle=0.0
            self.integral=0.0
        elif acceleration<0:
            brake=min(1.0,-acceleration)
        return dict(throttle=throttle,brake=brake,
                    steer=max(-1.0,min(1.0,-command['steer_deg']/self.max_steer)))
