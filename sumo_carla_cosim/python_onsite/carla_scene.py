"""Read physical ego and kinematic SUMO NPCs using one map/SI convention."""
import math
from .models import EgoState,Obstacle
from .protocol import state_from_carla_values
from .geometry import wrap


class NpcKinematics:
    """Timestamped mirror headings; duplicate samples retain the last estimate."""
    def __init__(self):self.history={}

    def update(self,identifier,yaw,now):
        if not all(math.isfinite(value) for value in (yaw,now)):
            raise ValueError('Nonfinite NPC heading/time: %s'%identifier)
        old=self.history.get(identifier)
        if old is not None and now==old[0]:return old[2]
        rate=wrap(yaw-old[1])/(now-old[0]) if old is not None and now>old[0] else 0.
        self.history[identifier]=(now,yaw,rate)
        return rate

    def prune(self,identifiers):
        for key in set(self.history)-set(identifiers):del self.history[key]


def adjacent_count(waypoint,left,carla):
    count=0
    current=waypoint
    if current is None:
        return 0
    forward=waypoint.transform.get_forward_vector()
    seen=set()
    for _ in range(10):
        current=current.get_left_lane() if left else current.get_right_lane()
        if current is None or current.lane_type!=carla.LaneType.Driving:
            break
        key=(current.road_id,current.section_id,current.lane_id)
        direction=current.transform.get_forward_vector()
        if key in seen or forward.x*direction.x+forward.y*direction.y<.5:
            break
        seen.add(key)
        count+=1
    return count


def read_scene(ego,world,sync,traci,carla,step_length,kinematics=None,sim_time=None):
    pose=ego.get_transform()
    velocity=ego.get_velocity()
    acceleration=ego.get_acceleration()
    angular=ego.get_angular_velocity()
    waypoint=world.get_map().get_waypoint(pose.location)
    width=waypoint.lane_width if waypoint is not None else 3.5
    right=adjacent_count(waypoint,False,carla)
    left=adjacent_count(waypoint,True,carla)
    converted=state_from_carla_values(1,0,0,dict(x=pose.location.x,y=pose.location.y,
        yaw_deg=pose.rotation.yaw,vx=velocity.x,vy=velocity.y,vz=velocity.z,
        ax=acceleration.x,ay=acceleration.y,yaw_rate_deg=angular.z),width,right,left)
    state=EgoState(converted['x'],converted['y'],converted['yaw'],converted['vx'],
        converted['vy'],converted['yaw_rate'],converted['ax'],converted['ay'],
        2*ego.bounding_box.extent.x,2*ego.bounding_box.extent.y,left,right,
        ego.bounding_box.location.x,-ego.bounding_box.location.y)
    shadow_ids={carla_id:sumo_id for sumo_id,carla_id in sync.sumo2carla_ids.items()}
    obstacles=[]
    seen=set()
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.id==ego.id:
            continue
        transform=actor.get_transform()
        if transform.location.distance(pose.location)>80:
            continue
        extent=actor.bounding_box.extent
        center=transform.transform(actor.bounding_box.location)
        yaw=-math.radians(transform.rotation.yaw)
        if actor.id in shadow_ids:
            # Teleported CARLA NPCs usually have zero get_velocity(). SUMO is
            # authoritative for their speed, so never infer stopped traffic.
            speed=traci.vehicle.getSpeed(shadow_ids[actor.id])
            longitudinal_acceleration=traci.vehicle.getAcceleration(shadow_ids[actor.id])
            yaw_rate=kinematics.update(actor.id,yaw,sim_time) if kinematics is not None else 0.
            seen.add(actor.id)
        else:
            v=actor.get_velocity()
            speed=math.hypot(v.x,v.y)
            a=actor.get_acceleration()
            longitudinal_acceleration=(v.x*a.x+v.y*a.y)/speed if speed>1e-6 else (
                a.x*math.cos(-yaw)+a.y*math.sin(-yaw))
            yaw_rate=-math.radians(actor.get_angular_velocity().z)
        obstacles.append(Obstacle(actor.id,center.x,-center.y,
                         yaw,max(0,speed),2*extent.x,2*extent.y,
                         acceleration=longitudinal_acceleration,yaw_rate=yaw_rate))
        obstacles[-1].validate()
    if kinematics is not None:kinematics.prune(seen)
    return state,obstacles
