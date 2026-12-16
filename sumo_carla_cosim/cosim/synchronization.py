"""Vehicle lifecycle and bidirectional ticks extracted from CoScenarioManager.

SUMO owns its traffic. External CARLA vehicles may be controlled by a later
algorithm/ROS client; this module only mirrors their poses into SUMO.
Only this client should advance either simulator.
"""
import math
import json
import logging
from cosim.bridge_helper import BridgeHelper
from cosim.constants import INVALID_ACTOR_ID


class SimulationSynchronization:
    def __init__(self, sumo, carla, tls_manager='none'):
        self.sumo, self.carla = sumo, carla
        self.tls_manager = tls_manager
        self.sumo2carla_ids = {}
        self.carla2sumo_ids = {}
        self.mirrored_ids = set()
        self.spawn_failures = 0
        self.spawn_failure_details = []
        self._closed = False
        self._invalid = False
        self._retired_carla_ids = set()
        self.origin_settings = carla.world.get_settings()
        settings = carla.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = sumo.step_length
        carla.world.apply_settings(settings)
        BridgeHelper.blueprint_library = carla.blueprint_library
        BridgeHelper.offset = sumo.get_net_offset()
        if tls_manager == 'carla':
            sumo.switch_off_traffic_lights()
        elif tls_manager == 'sumo':
            carla.switch_off_traffic_lights()

    def _record_spawn_failure(self,sumo_id,actor,blueprint,pose,stage,error):
        location=getattr(pose,'location',None)
        rotation=getattr(pose,'rotation',None)
        position=(dict(x=float(location.x),y=float(location.y),z=float(location.z),
                       yaw_deg=float(rotation.yaw)) if location is not None and rotation is not None else None)
        vclass=getattr(actor,'vclass',None)
        detail=dict(sumo_id=str(sumo_id),sumo_type=str(getattr(actor,'type_id','unknown')),
            vclass=str(getattr(vclass,'value',vclass)),blueprint=getattr(blueprint,'id',None),
            pose_carla=position,stage=stage,error=str(error))
        self.spawn_failures+=1
        if not hasattr(self,'spawn_failure_details'):self.spawn_failure_details=[]
        self.spawn_failure_details.append(detail)
        logging.error('SUMO NPC mirror spawn failed: %s',json.dumps(detail,sort_keys=True))

    def tick(self, external=None):
        if getattr(self,'_closed',False) or getattr(self,'_invalid',False):
            raise RuntimeError('Co-simulation episode is closed or invalid; reset before ticking')
        # The task bridge supplies CARLA-centre poses and measured speeds for
        # externally controlled vehicles, whose CARLA physics are disabled.
        staged = set()
        if external is not None:
            for carla_id, sumo_id in self.carla2sumo_ids.items():
                if carla_id in external:
                    actor = self.carla.get_actor(carla_id)
                    if actor is not None and getattr(actor, 'is_alive', True):
                        self._sync_external(sumo_id, actor, external[carla_id])
                        staged.add((carla_id, sumo_id))
        self.sumo.tick()
        orphaned=set()
        for carla_id,sumo_id in list(self.carla2sumo_ids.items()):
            if sumo_id in self.sumo.destroyed_actors:
                self.carla2sumo_ids.pop(carla_id)
                orphaned.add(carla_id)
        candidates=(self.sumo.spawned_actors - self.sumo.destroyed_actors -
                    set(self.carla2sumo_ids.values()) - set(self.sumo2carla_ids))
        for sumo_id in sorted(candidates):
            # get_actor reads TraCI variables directly; no vehicle subscription
            # results are consumed, so do not maintain an unused second channel.
            actor = self.sumo.get_actor(sumo_id)
            blueprint = BridgeHelper.get_carla_blueprint(actor, sync_color=True)
            if blueprint is None:
                self._record_spawn_failure(sumo_id,actor,None,None,'blueprint_mapping',
                    'No compatible CARLA blueprint')
                continue
            pose = BridgeHelper.get_carla_transform(actor.transform, actor.extent)
            try:
                carla_id = self.carla.spawn_actor(blueprint, pose)
            except RuntimeError as error:
                self._record_spawn_failure(sumo_id,actor,blueprint,pose,'carla_rpc',error)
                self._invalid=True
                raise RuntimeError('SUMO NPC mirror creation failed: '+
                    json.dumps(self.spawn_failure_details[-1],sort_keys=True)) from error
            if carla_id == INVALID_ACTOR_ID:
                self._record_spawn_failure(sumo_id,actor,blueprint,pose,'carla_spawn',
                    getattr(self.carla,'last_spawn_error',None) or 'CARLA returned INVALID_ACTOR_ID')
            else:
                self.sumo2carla_ids[sumo_id] = carla_id
                self.mirrored_ids.add(sumo_id)
        for sumo_id in sorted(self.sumo.destroyed_actors):
            if sumo_id in self.sumo2carla_ids:
                carla_id=self.sumo2carla_ids.pop(sumo_id)
                self._retired_carla_ids=getattr(self,'_retired_carla_ids',set()) | {carla_id}
                self.carla.destroy_actor(carla_id)
                self._retired_carla_ids.discard(carla_id)
        for sumo_id, carla_id in list(self.sumo2carla_ids.items()):
            actor = self.sumo.get_actor(sumo_id)
            pose = BridgeHelper.get_carla_transform(actor.transform, actor.extent)
            try:
                present=self.carla.synchronize_vehicle(carla_id, pose)
            except RuntimeError:
                self.sumo2carla_ids.pop(sumo_id,None);self._invalid=True
                self._retired_carla_ids=getattr(self,'_retired_carla_ids',set()) | {carla_id}
                raise
            if not present:
                self.sumo2carla_ids.pop(sumo_id,None);self._invalid=True
                self._retired_carla_ids=getattr(self,'_retired_carla_ids',set()) | {carla_id}
                raise RuntimeError('CARLA mirror disappeared: %s' % carla_id)

        self.carla.tick()
        snapshot_ids=getattr(self.carla,'actor_ids',None)
        mirror_ids=set(self.sumo2carla_ids.values())
        lost=(mirror_ids-set(snapshot_ids) if snapshot_ids is not None else
              mirror_ids & self.carla.destroyed_actors)
        if lost:
            self.sumo2carla_ids={s:c for s,c in self.sumo2carla_ids.items() if c not in lost}
            self._retired_carla_ids=getattr(self,'_retired_carla_ids',set()) | lost
            self._invalid=True
            raise RuntimeError('CARLA mirrors disappeared during tick: %s'%sorted(lost))
        candidates=((self.carla.spawned_actors | orphaned) - self.carla.destroyed_actors -
                    set(self.sumo2carla_ids.values()) - set(self.carla2sumo_ids))
        if external is not None:
            candidates.intersection_update(external)
        for carla_id in sorted(candidates):
            actor = self.carla.get_actor(carla_id)
            if actor is None or not getattr(actor,'is_alive',True):
                continue
            type_id = BridgeHelper.get_sumo_vtype(actor)
            if type_id is not None:
                sumo_id = self.sumo.spawn_actor(type_id, actor.attributes.get('color'))
                if sumo_id == INVALID_ACTOR_ID:
                    raise RuntimeError('Could not mirror CARLA actor %s' % carla_id)
                self.carla2sumo_ids[carla_id] = sumo_id
        for carla_id in sorted(self.carla.destroyed_actors):
            if carla_id in self.carla2sumo_ids:
                self.sumo.destroy_actor(self.carla2sumo_ids.pop(carla_id))
        for carla_id, sumo_id in list(self.carla2sumo_ids.items()):
            actor = self.carla.get_actor(carla_id)
            if actor is None or not getattr(actor,'is_alive',True):
                self.carla2sumo_ids.pop(carla_id,None)
                self.sumo.destroy_actor(sumo_id)
                continue
            if (carla_id, sumo_id) not in staged:
                self._sync_external(sumo_id, actor, external.get(carla_id) if external is not None else None)

        common = self.sumo.traffic_light_ids & self.carla.traffic_light_ids
        for landmark in sorted(common):
            if self.tls_manager == 'carla':
                state = BridgeHelper.get_sumo_traffic_light_state(
                    self.carla.get_traffic_light_state(landmark))
                self.sumo.synchronize_traffic_light(landmark, state)
            elif self.tls_manager == 'sumo':
                state = BridgeHelper.get_carla_traffic_light_state(
                    self.sumo.get_traffic_light_state(landmark))
                self.carla.synchronize_traffic_light(landmark, state)

    def _sync_external(self, sumo_id, actor, state):
        if state is None:
            transform = actor.get_transform()
            velocity = actor.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
        else:
            transform, speed = state
        pose = BridgeHelper.get_sumo_transform(transform, actor.bounding_box.extent)
        self.sumo.synchronize_vehicle(sumo_id, pose, speed=speed)

    def close(self):
        if getattr(self,'_closed',False):return
        self._closed=True
        carla_ids=sorted(set(self.sumo2carla_ids.values()) | getattr(self,'_retired_carla_ids',set()))
        sumo_ids=list(self.carla2sumo_ids.values())
        self.sumo2carla_ids.clear();self.carla2sumo_ids.clear()
        self._retired_carla_ids=set()
        errors=[]
        operations=[('carla.%s'%i,lambda i=i:self.carla.destroy_actor(i)) for i in carla_ids]
        operations += [('sumo.%s'%i,lambda i=i:self.sumo.destroy_actor(i)) for i in sumo_ids]
        operations += [('world.settings',lambda:self.carla.world.apply_settings(self.origin_settings)),
                       ('carla.close',self.carla.close)]
        for name,operation in operations:
            try:operation()
            except Exception as error:errors.append('%s: %s'%(name,error))
        if errors:raise RuntimeError('Co-simulation cleanup failed: '+'; '.join(errors))
