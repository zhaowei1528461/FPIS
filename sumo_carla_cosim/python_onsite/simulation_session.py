"""Step-level simulator ownership, physical session lifecycle and bicycle test backend."""
from dataclasses import dataclass,replace
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import tempfile
import threading

from .background_driving import SumoBackgroundDriving
from .models import EgoState
from .coordinates import resolve_spawn_xy
from .geometry import Box,overlap,wrap,predict_ctra


@dataclass
class SimulationFrame:
    ego: object
    obstacles: list
    frame: int
    sim_time: float
    collision: bool=False
    on_driving_lane: bool=True
    wheels: dict=None


def overlapping(ego,obstacles):
    box=Box(ego.x,ego.y,ego.length,ego.width,ego.yaw)
    return any(overlap(box,Box(o.x,o.y,o.length,o.width,o.yaw)) for o in obstacles)


class EndpointLease:
    """An OS lease; leave the inode in place so concurrent lockers cannot split."""
    def __init__(self,host,port):
        endpoint=socket.gethostbyname(host)
        digest=hashlib.sha256(('%s:%s'%(endpoint,port)).encode()).hexdigest()[:16]
        self.path=Path(tempfile.gettempdir())/('nanhu_cosim_'+digest+'.lock');self.file=None

    def acquire(self):
        stream=self.path.open('a+b')
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            import os
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            stream.close();raise RuntimeError('CARLA endpoint already owned by another Nanhu environment') from error
        self.file=stream

    def close(self):
        if self.file is not None:self.file.close();self.file=None


class BicycleSession:
    max_steer=40.
    def __init__(self,config,planner_config):
        self.config,self.planner_config=config,planner_config;self.active=False

    def reset(self,route,scene,seed,episode):
        pose=resolve_spawn_xy(route)
        self.ego=EgoState(pose['x'],-pose['y'],-math.radians(pose['yaw_deg']),0)
        self.obstacles=[];self.frame=0;self.active=True
        return self.sample()

    def sample(self):
        return SimulationFrame(self.ego,list(self.obstacles),self.frame,self.frame*self.config.dt,
                               collision=overlapping(self.ego,self.obstacles))

    def _advance_ego(self,decision):
        if not self.active:raise RuntimeError('Session is not reset')
        dt=self.config.dt;ego=self.ego
        acceleration=3.5*decision.throttle-6*decision.brake-.12*ego.vx
        speed=max(0,ego.vx+acceleration*dt)
        angle=math.radians(-decision.steer*self.max_steer)
        yaw_rate=(ego.vx+speed)/2/(self.planner_config.lf+self.planner_config.lr)*math.tan(angle)
        travelled=(ego.vx+speed)/2*dt
        self.ego=replace(ego,x=ego.x+travelled*math.cos(ego.yaw+yaw_rate*dt/2),
            y=ego.y+travelled*math.sin(ego.yaw+yaw_rate*dt/2),yaw=wrap(ego.yaw+yaw_rate*dt),
            vx=speed,yaw_rate=yaw_rate,ax=acceleration)

    def advance(self,decision):
        self._advance_ego(decision)
        dt=self.config.dt
        updated=[]
        for o in self.obstacles:
            x,y,h,v=predict_ctra(o.x,o.y,o.yaw,o.speed,o.acceleration,o.yaw_rate,dt)
            updated.append(replace(o,x=x,y=y,yaw=h,speed=v))
        self.obstacles=updated;self.frame+=1
        return self.sample()

    def close(self):self.active=False


_PROCESS_LOCK=threading.Lock()
_PROCESS_OWNER=None


class CarlaSession(SumoBackgroundDriving):
    """Own exactly one global TraCI connection in this process, and one CARLA port."""
    def __init__(self,config,planner_config):
        self.config,self.planner_config=config,planner_config
        from .carla_scene import NpcKinematics
        self._npc_kinematics=NpcKinematics()
        self.simulation=self.sumo=self.sync=self.ego=self.sensor=None
        self.original_settings=self.temporary=self.recorder=self.lease=None
        self.carla=self.traci=None;self.max_steer=40.;self.cleanup_errors=[]
        self.imu_sensor=None;self.frame_fence=None
        self._closed=False

    def reset(self,route,scene,seed,episode):
        global _PROCESS_OWNER
        self._npc_kinematics.history.clear()
        if self._closed:raise RuntimeError('Create a fresh CarlaSession after close')
        self._spawn_context=dict(scene_id=scene.get('scene_id'),seed=int(seed),episode=int(episode),
            host=str(self.config.host),port=int(self.config.port))
        with _PROCESS_LOCK:
            if _PROCESS_OWNER is not None:raise RuntimeError('Only one physical TraCI environment per process; use process workers and distinct CARLA ports')
            _PROCESS_OWNER=self
        try:
            self.lease=EndpointLease(self.config.host,self.config.port);self.lease.acquire()
            from run_nanhu_cosim import prepare_sumo
            _,self.traci=prepare_sumo()
            import carla
            self.carla=carla
            from cosim.carla_simulation import CarlaSimulation
            from cosim.sumo_simulation import SumoSimulation
            from cosim.synchronization import SimulationSynchronization
            from .initialization import configure_physics,settle_vehicle
            from .rl_sensors import FrameFence,SynchronizedCollisionRecorder
            from .sumo_inputs import prepare_background_config
            client=carla.Client(self.config.host,self.config.port);client.set_timeout(self.config.timeout)
            if client.get_client_version()!=client.get_server_version():raise RuntimeError('CARLA client/server versions differ')
            self.simulation=CarlaSimulation(self.config.host,self.config.port,self.config.dt,
                str(self.config.path(self.config.map_dir)/'carla_huandao_map1.xodr'),timeout=self.config.timeout)
            world=self.simulation.world
            self.original_settings=configure_physics(world,self.config.dt,no_rendering_mode=self.config.no_rendering)
            random.seed(seed)
            library=self.simulation.blueprint_library;candidates=library.filter(self.config.ego_blueprint)
            if not candidates:raise ValueError('Ego blueprint unavailable: '+self.config.ego_blueprint)
            blueprint=candidates[0];blueprint.set_attribute('role_name','hero')
            if blueprint.has_attribute('color'):blueprint.set_attribute('color','255,0,0')
            pose=resolve_spawn_xy(route);first=route['points'][0]
            location=carla.Location(pose['x'],pose['y'],first.get('z',0))
            waypoint=world.get_map().get_waypoint(location)
            if waypoint is None or math.hypot(waypoint.transform.location.x-location.x,waypoint.transform.location.y-location.y)>2:
                raise RuntimeError('CARLA route-start projection is invalid or over 2 m away')
            ground=waypoint.transform.location.z
            transform=carla.Transform(carla.Location(location.x,location.y,ground+self.config.spawn_clearance),
                carla.Rotation(yaw=pose['yaw_deg'],pitch=waypoint.transform.rotation.pitch,roll=waypoint.transform.rotation.roll))
            self.ego=world.try_spawn_actor(blueprint,transform)
            if self.ego is None:raise RuntimeError('Ego spawn failed')
            self.ego.apply_control(carla.VehicleControl(brake=1.))
            self.recorder=SynchronizedCollisionRecorder();self.frame_fence=FrameFence()
            self.sensor=world.spawn_actor(library.find('sensor.other.collision'),carla.Transform(),attach_to=self.ego)
            self.sensor.listen(self.recorder.record)
            imu=library.find('sensor.other.imu')
            if imu.has_attribute('sensor_tick'):imu.set_attribute('sensor_tick','0.0')
            self.imu_sensor=world.spawn_actor(imu,carla.Transform(),attach_to=self.ego)
            self.imu_sensor.listen(self.frame_fence.record)
            self.temporary=tempfile.TemporaryDirectory(prefix='nanhu_rl_sumo_')
            cfg=scene.get('sumo_cfg_path') or self.config.path(self.config.map_dir)/'nanhu.sumocfg'
            net=self.config.path(self.config.map_dir)/'nanhu.net.xml' if scene.get('sumo_cfg_path') else None
            background=prepare_background_config(cfg,Path(self.temporary.name),net_file=net)
            self.sumo=SumoSimulation(str(background),self.config.dt,sumo_gui=self.config.sumo_gui,seed=seed)
            self.sync=SimulationSynchronization(self.sumo,self.simulation)
            angles=[w.max_steer_angle for w in self.ego.get_physics_control().wheels if w.max_steer_angle>1]
            self.max_steer=sum(angles)/len(angles) if angles else 40.
            try:
                self.initialization=settle_vehicle(self.sync,self.ego,world,self.recorder,self.config.dt,
                    ground,self.config.settle_timeout,realtime=False)
            except RuntimeError as error:
                self._check_mirror_spawns('reset',error)
                raise
            self._check_mirror_spawns('reset')
            self.runtime_info=self.sumo.runtime_info
            return self.sample()
        except BaseException:
            self.close();raise

    def sample(self):
        from .carla_scene import read_scene
        from .telemetry import read_wheel_angles
        world=self.simulation.world
        snapshot=world.get_snapshot()
        self.frame_fence.wait(snapshot.frame,self.config.sensor_timeout_s)
        self.recorder.wait_callbacks(self.config.collision_grace_s)
        if self.recorder.has_initial_dynamic_contact():raise RuntimeError('Late dynamic contact invalidates initialization')
        ego,obstacles=read_scene(self.ego,world,self.sync,self.traci,self.carla,self.config.dt,
            kinematics=self._npc_kinematics,sim_time=snapshot.timestamp.elapsed_seconds)
        with self.recorder.lock:
            collided=any(event['frame']<=snapshot.frame for event in self.recorder.driving_events)
        waypoint=world.get_map().get_waypoint(self.ego.get_location(),project_to_road=False)
        wheels=read_wheel_angles(self.ego,self.carla) if self.config.dashboard else None
        if world.get_snapshot().frame!=snapshot.frame:
            raise RuntimeError('CARLA advanced while reading state; another client may be ticking this world')
        return SimulationFrame(ego,obstacles,snapshot.frame,snapshot.timestamp.elapsed_seconds,
            collided or overlapping(ego,obstacles),waypoint is not None,wheels)

    def _check_mirror_spawns(self,stage,cause=None):
        if self.sync.spawn_failures:
            self.sync._invalid=True
            details=dict(getattr(self,'_spawn_context',{}),stage=stage,
                count=self.sync.spawn_failures,
                failures=getattr(self.sync,'spawn_failure_details',[]))
            failure=RuntimeError('SUMO NPC mirror spawn failure invalidates training episode: '+
                                 json.dumps(details,sort_keys=True))
            if cause is not None:raise failure from cause
            raise failure

    def advance(self,decision):
        if self.sync is None:raise RuntimeError('Session is not reset')
        self.recorder.check_late()
        self.ego.apply_control(self.carla.VehicleControl(throttle=decision.throttle,brake=decision.brake,steer=decision.steer))
        try:
            self.sync.tick()
        except RuntimeError as error:
            self._check_mirror_spawns('advance',error)
            raise
        self._check_mirror_spawns('advance')
        if self.recorder.has_initial_dynamic_contact():raise RuntimeError('Late vehicle contact during initialization invalidates reset')
        return self.sample()

    def controllable_ids(self):
        return set(self.sync.sumo2carla_ids.values())

    def _background_target(self, actor_id, releasing=False):
        if self.sync is None:
            return None
        sumo_id = next((key for key, value in self.sync.sumo2carla_ids.items()
                        if value == actor_id), None)
        if sumo_id is None or sumo_id not in self.traci.vehicle.getIDList():
            return None
        return self.traci.vehicle, sumo_id

    def command_background_acceleration(self, actor_id, acceleration):
        """Command a SUMO-owned mirror for one tick, keeping SUMO safety modes."""
        target = self._background_target(actor_id)
        if target is None:
            return False
        vehicle, sumo_id = target
        vehicle.setAcceleration(sumo_id, float(acceleration), self.config.dt)
        return True

    def background_contact(self, actor_id, frame):
        """Match contact to the selected vehicle, including the OBB fallback."""
        with self.recorder.lock:
            contact = any(e['frame'] == frame.frame and e['other_actor'] == actor_id
                          for e in self.recorder.driving_events)
        return contact or overlapping(frame.ego, [npc for npc in frame.obstacles if npc.id == actor_id])

    def finalize_frame(self,frame,terminal=False):
        collided=self.recorder.finalize(frame.frame,self.config.terminal_grace_s if terminal else 0)
        if self.recorder.has_initial_dynamic_contact():raise RuntimeError('Late dynamic contact invalidates initialization')
        return replace(frame,collision=frame.collision or collided)

    def close(self):
        global _PROCESS_OWNER
        if self._closed:return
        pending_error=None
        if self.recorder is not None and hasattr(self.recorder,'check_late'):
            try:self.recorder.check_late()
            except RuntimeError as error:pending_error=error
        try:
            from .initialization import cleanup_episode
            if self.frame_fence is not None:self.frame_fence.close()
            if self.imu_sensor is not None:
                for name,operation in (('imu.stop',self.imu_sensor.stop),('imu.destroy',self.imu_sensor.destroy)):
                    try:operation()
                    except Exception as error:self.cleanup_errors.append(dict(resource=name,error=str(error)))
                self.imu_sensor=None
            if self.carla is not None:
                self.cleanup_errors.extend(cleanup_episode(self.ego,self.sensor,self.sync,self.sumo,self.traci,
                    self.simulation,self.original_settings,lambda:self.carla.VehicleControl(brake=1.)))
            if self.recorder is not None and hasattr(self.recorder,'check_late'):
                try:self.recorder.check_late()
                except RuntimeError as error:pending_error=error
        finally:
            self.simulation=self.sumo=self.sync=self.ego=self.sensor=None
            self.carla=self.traci=None;self.original_settings=None
            try:
                if self.temporary is not None:
                    directory=Path(self.temporary.name).resolve()
                    if directory.parent!=Path(tempfile.gettempdir()).resolve() or not directory.name.startswith('nanhu_rl_sumo_'):
                        raise RuntimeError('Unexpected temporary SUMO directory')
                    self.temporary.cleanup()
            except Exception as error:
                self.cleanup_errors.append(dict(resource='temporary',error=str(error)))
            finally:
                self.temporary=None
                try:
                    if self.lease is not None:self.lease.close()
                finally:
                    self.lease=None
                    with _PROCESS_LOCK:
                        if _PROCESS_OWNER is self:_PROCESS_OWNER=None
                    self._closed=True;self.recorder=None;self.frame_fence=None
        if pending_error is not None:raise pending_error
        if self.cleanup_errors:raise RuntimeError('CARLA/SUMO cleanup failed: '+str(self.cleanup_errors))
