"""RL interaction core: a policy action advances the real co-simulation."""
from dataclasses import asdict
import json
import math
import random
import time

from global_planner import GlobalPlanner
from .models import PlannerConfig
from .planner import OnsiteController
from .reference import ReferencePath
from .rl_config import load_config
from .rl_features import SCHEMA,encode_observation,reward_and_cost
from .curriculum_runtime import load_curriculum
from .simulation_session import BicycleSession,CarlaSession
from .telemetry import build_snapshot
from .trajectory_risk import TrajectoryRisk


class NanhuCosimEnv:
    """Gymnasium-style reset/step without requiring a Gym installation.

    Action: one finite float in [-1, 1], mapping to a desired speed in [0, 6].
    reset -> (observation, info); step -> (observation, reward, terminal, truncated, info).
    Cost lives in info and is exposed as a top-level scalar by the Embodied adapter.
    """
    action_shape=(1,)
    observation_shapes=dict(state=(31,),route=(32,))

    def __init__(self,config=None,session_factory=None):
        self.config=load_config(config)
        self._rng=random.Random(self.config.seed)
        self._planner=GlobalPlanner(self.config.path(self.config.map_dir)/'carla_huandao_map1.xodr')
        settings={}
        if self.config.planner_config:
            settings=json.loads(self.config.path(self.config.planner_config).read_text(encoding='utf-8'))
        settings['desired_speed']=self.config.max_target_speed
        self.planner_config=PlannerConfig(**settings);self.planner_config.validate()
        self._risk=TrajectoryRisk(self.config.risk,self.config.reward.risk_cost_weight,
            self._planner.map,self.planner_config.horizon)
        if self.config.curriculum:
            course=load_curriculum(self.config.path(self.config.curriculum),self.config.path(self.config.map_dir))
            self._all_scenes=course['scenes']
            unknown=set(self.config.route_cases)-{s['route_case'] for s in self._all_scenes}
            if unknown:raise ValueError('Unknown route cases: '+', '.join(sorted(unknown)))
            subset=[s for s in self._all_scenes if s['scene_id']>=self.config.start_scene
                and (not self.config.stop_scene or s['scene_id']<=self.config.stop_scene)
                and (not self.config.route_cases or s['route_case'] in self.config.route_cases)]
            self._scenes=subset[self.config.scene_offset::self.config.scene_stride]
            if not self._scenes:raise ValueError('No scenes match requested curriculum selection')
        else:
            self._all_scenes=self._scenes=[dict(scene_id=0,seed=self.config.seed,stage='custom',route_case='custom_xy',
                request_path=str(self.config.path(self.config.request)),parameters=dict(initial_npcs=0,total_flow_vph=0))]
        if self.config.backend=='sumo' and session_factory is None:
            from .sumo_session import SumoSession
            session_factory=SumoSession
        self._session_factory=session_factory or (BicycleSession if self.config.backend=='bicycle' else CarlaSession)
        self._session=None;self._dashboard=None;self._done=True;self._resets=0
        self._selection_index=0;self._normal_scene_mode=self.config.scene_mode
        self._steps=0;self._agent_steps=0;self._scene=None;self._last_info={};self._episode_open=False
        self.background_adversary = None

    @property
    def info(self):return dict(self._last_info)

    def _plan(self,request):return self._planner.plan(request)

    def _release_session(self):
        session,self._session=self._session,None
        if session is not None:
            try:session.close()
            except Exception as error:
                self._done=True
                self._last_info.update(invalid_episode=True,release_error=str(error))
                if self._dashboard:self._dashboard.buffer.finish('failed')
                if self.config.log_dir:
                    try:
                        folder=self.config.path(self.config.log_dir);folder.mkdir(parents=True,exist_ok=True)
                        with (folder/'invalid_episodes.jsonl').open('a',encoding='utf-8') as stream:
                            stream.write(json.dumps(self._last_info,allow_nan=False)+'\n')
                    except OSError:pass
                raise

    def _choose_scene(self,options):
        if 'scene_id' in options:
            scene_id=int(options['scene_id'])
            matches=[s for s in self._all_scenes if s['scene_id']==scene_id]
            if not matches:raise ValueError('Unknown scene_id')
            return matches[0],0
        number=self._selection_index//self.config.episodes_per_scene
        epoch=number//len(self._scenes)
        if epoch and not self.config.repeat_curriculum:raise RuntimeError('Curriculum exhausted; repeat_curriculum is false')
        scene=self._rng.choice(self._scenes) if self.config.scene_mode=='random' else self._scenes[number%len(self._scenes)]
        return scene,epoch

    def reset(self,seed=None,options=None):
        try:
            if self._episode_open:self._write_episode('reset_before_done')
        finally:
            self._release_session();self._done=True
        if seed is not None:self._rng.seed(int(seed))
        scene,epoch=self._choose_scene(options or {})
        if self.config.backend=='bicycle' and any(scene.get('parameters',{}).get(k,0) for k in ('initial_npcs','total_flow_vph')):
            raise ValueError('Bicycle backend cannot simulate SUMO traffic; select a warmup scene')
        request=json.loads(self.config.path(scene['request_path']).read_text(encoding='utf-8'))
        route=self._plan(request)
        episode_seed=int(scene['seed'] if seed is None else seed)
        episode_id=self._resets+1
        if self.config.dashboard and self._dashboard is None:
            from .live_display import LiveDashboard
            self._dashboard=LiveDashboard(self.config.dashboard_port,self.config.open_browser,
                                          map_data=self._planner.map).start()
        if self._dashboard:
            self._dashboard.buffer.reset(route,episode_id,dict(scene_id=scene['scene_id'],stage=scene['stage'],
                route_case=scene['route_case'],mode={'bicycle':'offline_bicycle','sumo':'sumo_bicycle',
                    'carla':'carla_physics'}[self.config.backend]))
        try:
            self._session=self._session_factory(self.config,self.planner_config)
            frame=self._session.reset(route,scene,episode_seed,episode_id)
            self.controller=OnsiteController(self.planner_config,carla_max_steer_deg=self._session.max_steer,
                terminal_speed_control=True)
            self.controller.reset(route,episode_id)
            self.reference=ReferencePath(route)
            obs,metrics=encode_observation(frame.ego,frame.obstacles,self.reference,0.,
                longitudinal_ttc=self.config.reward.longitudinal_ttc_weight>0)
            if frame.collision:raise RuntimeError('Reset frame already contains a vehicle collision')
            if self.config.log_dir:
                from global_planner import export_route
                export_route(route,self.config.path(self.config.log_dir)/('episode_%06d'%episode_id))
        except BaseException:
            self._release_session()
            if self._dashboard:self._dashboard.buffer.finish('failed')
            raise
        self._scene=scene;self._route=route;self._frame=frame;self._metrics=metrics
        self._seed=episode_seed;self._epoch=epoch;self._resets+=1
        if not options or 'scene_id' not in options:self._selection_index+=1
        self._steps=self._agent_steps=0;self._previous_action=0.;self._idle_s=0.
        self._total_reward=self._total_cost=0.;self._done=False;self._episode_open=True
        self._total_longitudinal_ttc_reward=0.
        self._last_risk=dict(raw_risk=0.,weighted_risk=0.,source_frame=None,source_time_s=None,
            horizon_s=self.config.risk.horizon_s,dt_s=self.config.risk.dt_s,npc_count=0,
            map_matched_count=0,map_fallback_count=0,npcs=[],ego_source='reset',ego_extrapolated=False,
            raw_risk_sum=0.,weighted_risk_sum=0.,executed_ticks=0)
        self._last_info=self._info('reset',0.,0.,{})
        if hasattr(self.background_adversary, 'on_scenario_reset'):
            self.background_adversary.on_scenario_reset(
                self.info, self.reference, self._planner.map, self.config.dt, self.config.action_repeat)
        if self._dashboard:
            from .models import Decision
            snapshot=build_snapshot(self.controller,frame.ego,frame.obstacles,
                Decision(episode_id,0,reason='reset'),0,frame.wheels)
            snapshot.update(transition_frame=frame.frame,planning_frame=None)
            self._publish_dashboard(snapshot)
        return obs,dict(self._last_info)

    def _publish_dashboard(self, snapshot):
        if hasattr(self.background_adversary,'interaction_snapshot'):
            snapshot['interaction']=self.background_adversary.interaction_snapshot()
        self._dashboard.buffer.update(snapshot)

    def _info(self,reason,cost,target,parts):
        return dict(schema_version=SCHEMA,scene_id=self._scene['scene_id'],stage=self._scene['stage'],
            route_case=self._scene['route_case'],seed=self._seed,curriculum_epoch=self._epoch,
            episode=self._resets,step=self._steps,agent_step=self._agent_steps,frame=self._frame.frame,
            sim_time=self._frame.sim_time,reason=reason,cost=float(cost),
            requested_speed_mps=float(target),station_m=self._metrics['station'],
            lateral_m=self._metrics['lateral'],progress=self._metrics['progress'],
            remaining_signed_m=self._metrics['remaining_signed'],
            goal_overshoot_m=self._metrics['goal_overshoot_m'],
            curvature_inv_m=self._metrics['curvature'],
            lateral_accel_estimate_mps2=self._metrics['lateral_accel_estimate'],
            min_ttc_s=self._metrics['min_ttc_s'],longitudinal_ttc_s=self._metrics['longitudinal_ttc_s'],
            arrive_dest=int(reason=='goal'),
            reward_components=dict(parts),trajectory_risk=dict(self._last_risk),backend=self.config.backend,
            no_rendering=self.config.no_rendering,action_mapping_max_mps=self.config.max_target_speed)

    def step(self,action):
        if self._done or self._session is None:raise RuntimeError('Call reset() before step(), including after episode end')
        try:
            if len(action)!=1 or (hasattr(action,'shape') and tuple(action.shape)!=(1,)):raise ValueError('Action must have shape (1,)')
            value=float(action[0])
        except (TypeError,IndexError) as error:raise ValueError('Action must have shape (1,)') from error
        if not math.isfinite(value) or not -1<=value<=1:raise ValueError('Action must be finite and within [-1, 1]')
        target=(value+1)/2*self.config.max_target_speed
        total_reward=total_cost=0.;parts_sum={};executed=0;terminal=truncated=False
        raw_risk_sum=weighted_risk_sum=0.
        self._agent_steps+=1
        try:
            for _ in range(self.config.action_repeat):
                started=time.monotonic();before=self._metrics;prior_frame=self._frame
                decision=self.controller.step(prior_frame.ego,prior_frame.obstacles,self.config.dt,
                    decision=dict(episode_id=self._resets,step_id=self.controller.step_id,target_speed=target))
                obstacle_predictions=[] if self._dashboard else None
                risk=self._risk.compute(self.controller,decision,prior_frame,
                    predictions_out=obstacle_predictions)
                ppo_actor = None
                if self.background_adversary is not None:
                    ppo_actor = self.background_adversary.before_step(prior_frame,self._session)
                frame=self._session.advance(decision)
                if frame.frame!=prior_frame.frame+1:raise RuntimeError('Co-simulation did not advance exactly one frame')
                if abs((frame.sim_time-prior_frame.sim_time)-self.config.dt)>max(1e-5,self.config.dt*1e-3):
                    raise RuntimeError('Co-simulation time delta differs from configured dt')
                self._frame=frame;self._steps+=1;executed+=1
                obs,metrics=encode_observation(frame.ego,frame.obstacles,self.reference,value,before['index'],
                    longitudinal_ttc=self.config.reward.longitudinal_ttc_weight>0)
                self._metrics=metrics
                progress=metrics['station']-before['station']
                self._idle_s=self._idle_s+self.config.dt if abs(frame.ego.vx)<.1 and progress<.01 else 0.
                last=self._route['points'][-1]
                goal=(metrics['remaining']<=self.planner_config.goal_distance and
                      math.hypot(frame.ego.x-last['x'],frame.ego.y-last['y'])<3)
                outside=(not frame.on_driving_lane or abs(metrics['lateral'])>
                    max(.1,metrics['lane_width']/2-frame.ego.width/2)+self.config.offroad_margin_m)
                overshot=metrics['goal_overshoot_m']>self.config.goal_overshoot_tolerance_m
                reason=('collision' if frame.collision else 'offroad' if outside else
                        'goal_overshoot' if overshot else 'goal' if goal else
                        'tracking_failure' if decision.tracking_failed else
                        'time_limit' if self._steps>=self.config.max_steps else
                        'stalled' if self.config.idle_timeout_s and self._idle_s>=self.config.idle_timeout_s else 'running')
                if hasattr(self._session,'finalize_frame'):
                    frame=self._session.finalize_frame(frame,terminal=reason!='running')
                    self._frame=frame
                    if frame.collision:reason='collision'
                terminal=reason in ('collision','offroad','goal','goal_overshoot')
                truncated=reason in ('time_limit','stalled','tracking_failure')
                if hasattr(self.background_adversary, 'after_transition'):
                    self.background_adversary.after_transition(
                        frame, self._session, terminal, truncated, reason, metrics)
                elif self.background_adversary is not None:
                    self.background_adversary.after_step(frame,self._session,done=terminal or truncated)
                reward,cost,parts=reward_and_cost(self.config,before,metrics,frame.ego,value,self._previous_action,reason,self.config.dt,
                    predicted_risk=risk['weighted_risk'])
                raw_risk_sum+=risk['raw_risk'];weighted_risk_sum+=risk['weighted_risk']
                self._last_risk=dict(risk,transition_frame=frame.frame,raw_risk_sum=raw_risk_sum,
                    weighted_risk_sum=weighted_risk_sum,executed_ticks=executed)
                self._previous_action=value;total_reward+=reward;total_cost+=cost
                for key,item in parts.items():parts_sum[key]=parts_sum.get(key,0.)+item
                if self._dashboard:
                    # Display the new physical pose, retaining the exact source
                    # frame of the plan/command that produced this transition.
                    snapshot=build_snapshot(self.controller,frame.ego,frame.obstacles,
                        decision,self._steps*self.config.dt,frame.wheels,
                        obstacle_predictions=obstacle_predictions)
                    snapshot['transition_frame']=frame.frame
                    snapshot['planning_frame']=prior_frame.frame
                    snapshot['steering_phase']='executed'
                    snapshot['requested_speed_mps']=target
                    snapshot['policy_action']=value;snapshot['rl_reward']=reward;snapshot['rl_cost']=cost
                    snapshot['ppo_controlled_actor_id']=ppo_actor
                    snapshot['reward_components']=dict(parts)
                    snapshot['longitudinal_ttc_s']=metrics['longitudinal_ttc_s']
                    snapshot['trajectory_risk']=dict(self._last_risk)
                    self._publish_dashboard(snapshot)
                if self.config.realtime:time.sleep(max(0,self.config.dt-(time.monotonic()-started)))
                if terminal or truncated:break
        except BaseException:
            self._done=True
            try:self._write_episode('simulator_error')
            finally:
                try:self._release_session()
                finally:
                    if self._dashboard:self._dashboard.buffer.finish('failed')
            raise
        self._done=terminal or truncated
        self._total_reward+=total_reward;self._total_cost+=total_cost
        self._total_longitudinal_ttc_reward+=parts_sum['longitudinal_ttc']
        self._last_info=self._info(reason,total_cost,target,parts_sum)
        self._last_info.update(executed_ticks=executed,transition_dt=executed*self.config.dt,
            applied_control=dict(steer=decision.steer,throttle=decision.throttle,brake=decision.brake),
            controller_target_speed_mps=decision.target_speed,safety_override=bool(decision.emergency),
            requested_terminal_speed_mps=decision.requested_terminal_speed,
            planned_terminal_speed_mps=decision.terminal_speed,physical_limited=decision.physical_limited)
        self._last_info.update(tracking_fallback=decision.tracking_fallback,
            tracking_failed=decision.tracking_failed,
            tracking_fallback_elapsed_s=decision.tracking_fallback_elapsed_s,
            tracking_diagnostics=dict(decision.tracking_diagnostics),
            steer_command_deg=decision.steer_deg,steer_raw_deg=decision.steer_raw_deg,
            steer_smoothed_deg=decision.steer_smoothed_deg,
            steer_rate_limit_deg_s=decision.steer_rate_limit_deg_s,
            steer_rate_limited=decision.steer_rate_limited)
        self._last_info['planner_limited']=decision.physical_limited
        if self._done:
            try:self._write_episode(reason)
            except BaseException:
                self._release_session()
                if self._dashboard:self._dashboard.buffer.finish('failed')
                raise
            if self._dashboard:
                from copy import copy
                final_decision=copy(decision);final_decision.reason=reason
                final_decision.goal=reason=='goal';final_decision.emergency=reason in ('collision','offroad')
                snapshot=build_snapshot(self.controller,frame.ego,frame.obstacles,final_decision,
                    self._steps*self.config.dt,frame.wheels)
                snapshot.update(transition_frame=frame.frame,requested_speed_mps=target,
                    planning_frame=prior_frame.frame,steering_phase='executed',
                    policy_action=value,rl_reward=total_reward,rl_cost=total_cost,
                    reward_components=dict(parts_sum),ppo_controlled_actor_id=ppo_actor)
                snapshot['trajectory_risk']=dict(self._last_risk)
                self._publish_dashboard(snapshot)
                self._dashboard.buffer.finish('passed' if reason=='goal' else reason)
        return obs,float(total_reward),bool(terminal),bool(truncated),dict(self._last_info)

    def _write_episode(self,reason):
        if not self._episode_open:return
        self._episode_open=False
        if self.config.log_dir:
            folder=self.config.path(self.config.log_dir);folder.mkdir(parents=True,exist_ok=True)
            summary=dict(self._last_info,reason=reason,episode_reward=self._total_reward,
                         episode_cost=self._total_cost,episode_longitudinal_ttc_reward=self._total_longitudinal_ttc_reward,
                         steps=self._steps,config=asdict(self.config))
            with (folder/'episodes.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(summary,allow_nan=False)+'\n')

    def get_scenario_count(self):return len(self._scenes)
    def get_baseline_scenes(self):
        return [{key:scene[key] for key in ('scene_id','seed','stage','route_case')}
                for scene in self._all_scenes if scene['scene_id']>0]
    def get_current_scenario(self):return dict(self._scene or {})
    def set_scenario_mode(self,mode):
        if mode not in ('sweep','normal','sequential','random'):raise ValueError('Unsupported scenario mode')
        self.config.scene_mode='sequential' if mode=='sweep' else self._normal_scene_mode if mode=='normal' else mode
        if mode=='sweep':self._selection_index=0
        return dict(mode=self.config.scene_mode,scene_count=len(self._scenes))

    def close(self):
        try:
            try:
                if self._episode_open:self._write_episode('closed_before_done')
            finally:self._release_session()
        finally:
            self._done=True
            if self._dashboard is not None:self._dashboard.close();self._dashboard=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
