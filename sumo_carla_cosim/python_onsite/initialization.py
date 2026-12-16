"""Separate spawn/settling contacts from frame-accurate driving collisions."""
import math
import threading
import time


def configure_physics(world,dt,no_rendering_mode=None):
    original=world.get_settings()
    settings=world.get_settings()
    settings.synchronous_mode=True
    settings.fixed_delta_seconds=dt
    settings.substepping=True
    settings.max_substep_delta_time=.01
    settings.max_substeps=max(10,int(math.ceil(dt/.01)))
    if no_rendering_mode is not None:settings.no_rendering_mode=bool(no_rendering_mode)
    world.apply_settings(settings)
    return original


class CollisionRecorder:
    def __init__(self):
        self.initialization_events=[]
        self.driving_events=[]
        self.start_frame=None
        self.lock=threading.Lock()

    def arm(self,frame):
        with self.lock:
            self.start_frame=int(frame)
            # Also handles callers arming against a known earlier snapshot.
            for event in self.initialization_events:
                if event['frame']>self.start_frame:
                    event['phase']='driving'
                    self.driving_events.append(event)
            self.initialization_events[:]=[e for e in self.initialization_events if e['frame']<=self.start_frame]

    def record(self,event):
        other=event.other_actor
        impulse=event.normal_impulse
        item=dict(frame=int(event.frame),timestamp=float(event.timestamp),
            other_actor=int(other.id),other_type=str(getattr(other,'type_id','unknown')),
            normal_impulse=dict(x=impulse.x,y=impulse.y,z=impulse.z),
            normal_impulse_norm=math.sqrt(impulse.x**2+impulse.y**2+impulse.z**2))
        pose=getattr(event,'transform',None)
        if pose is not None:
            item['ego_pose_carla']=dict(x=pose.location.x,y=pose.location.y,z=pose.location.z,
                yaw_deg=pose.rotation.yaw,pitch_deg=pose.rotation.pitch,roll_deg=pose.rotation.roll)
        with self.lock:
            if self.start_frame is None or item['frame']<=self.start_frame:
                item['phase']='initialization'
                self.initialization_events.append(item)
            else:
                item['phase']='driving'
                self.driving_events.append(item)

    def has_initial_dynamic_contact(self):
        with self.lock:
            return any(e['other_type'].startswith(('vehicle.','walker.')) for e in self.initialization_events)


class SpawnStability:
    def __init__(self,dt,minimum_seconds=1.0,stable_seconds=.3):
        self.dt=dt
        self.minimum_ticks=max(1,int(math.ceil(minimum_seconds/dt-1e-9)))
        self.stable_ticks=max(3,int(math.ceil(stable_seconds/dt-1e-9)))
        self.samples=0
        self.streak=0
        self.last=None

    def update(self,sample,ground_z):
        self.samples+=1
        speed=math.sqrt(sample['vx']**2+sample['vy']**2+sample['vz']**2)
        stable=(all(math.isfinite(v) for v in sample.values()) and speed<.08 and
                abs(sample['pitch'])<15 and abs(sample['roll'])<15 and
                ground_z-.5<=sample['z']<=ground_z+2)
        if self.last is not None and abs(sample['z']-self.last['z'])>.01:
            stable=False
        self.streak=self.streak+1 if stable else 0
        self.last=dict(sample)
        return self.samples>=self.minimum_ticks and self.streak>=self.stable_ticks


class InitializationError(RuntimeError):
    def __init__(self,message,details):
        super().__init__(message)
        self.details=details


def physical_sample(ego):
    pose=ego.get_transform()
    velocity=ego.get_velocity()
    return dict(x=pose.location.x,y=pose.location.y,z=pose.location.z,
        yaw=pose.rotation.yaw,pitch=pose.rotation.pitch,roll=pose.rotation.roll,
        vx=velocity.x,vy=velocity.y,vz=velocity.z)


def settle_vehicle(sync,ego,world,recorder,dt,ground_z,maximum_seconds=3.0,follow=None,realtime=False):
    monitor=SpawnStability(dt)
    details=dict(status='settling',ground_z=ground_z,samples=[])
    for _ in range(max(1,int(math.ceil(maximum_seconds/dt)))):
        started=time.monotonic()
        sync.tick()
        snapshot=world.get_snapshot()
        sample=physical_sample(ego)
        sample['frame']=snapshot.frame
        details['samples'].append(sample)
        if follow is not None:
            follow()
        if realtime:
            time.sleep(max(0.0,dt-(time.monotonic()-started)))
        ready=monitor.update(sample,ground_z)
        if recorder.has_initial_dynamic_contact():
            details['status']='spawn_collision'
            raise InitializationError('Ego contacted a vehicle/walker while settling',details)
        if ready:
            details.update(status='settled',driving_start_frame=snapshot.frame,
                           elapsed_sim_seconds=monitor.samples*dt)
            recorder.arm(snapshot.frame)
            return details
    details['status']='spawn_not_settled'
    raise InitializationError('Ego did not settle near the road surface; inspect initialization samples and contacts',details)


def cleanup_episode(ego,sensor,sync,sumo,traci,simulation,original_settings,brake_factory):
    errors=[]
    def attempt(name,operation):
        try:
            operation()
        except Exception as error:
            errors.append(dict(resource=name,error='%s: %s'%(type(error).__name__,error)))
    try:
        if ego is not None:
            attempt('ego.brake',lambda:ego.apply_control(brake_factory()) if ego.is_alive else None)
        if sensor is not None:
            attempt('sensor.stop',sensor.stop)
            attempt('sensor.destroy',sensor.destroy)
        if sync is not None:
            attempt('sync.close',sync.close)
        if ego is not None:
            attempt('ego.destroy',lambda:ego.destroy() if ego.is_alive else None)
        if sumo is not None:
            attempt('sumo.close',sumo.close)
        elif traci is not None:
            attempt('traci.close',lambda:traci.close() if traci.isLoaded() else None)
    finally:
        if simulation is not None and original_settings is not None:
            attempt('world.restore_settings',lambda:simulation.world.apply_settings(original_settings))
    return errors


def reconcile_collisions(report,recorder):
    if recorder is None:
        return
    with recorder.lock:
        report['collisions']=list(recorder.driving_events)
        report['initialization_collisions']=list(recorder.initialization_events)
    if report['collisions']:
        report.update(status='collision',goal_reached=False)
    elif any(e['other_type'].startswith(('vehicle.','walker.')) for e in report['initialization_collisions']):
        report.update(status='spawn_collision',goal_reached=False)
