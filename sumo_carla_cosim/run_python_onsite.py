"""All-Python XODR planning + Onsite decision/control + SUMO/CARLA episodes.

python run_python_onsite.py --offline --episodes 2
python run_python_onsite.py --gui --follow --realtime --episodes 2
"""
import argparse
from dataclasses import asdict
import json
import math
import random
from pathlib import Path
import sys
import tempfile
import time
from global_planner import GlobalPlanner,export_route
from python_onsite import OnsiteController,PlannerConfig,Obstacle
from python_onsite.simulation import offline_episode
from python_onsite.sumo_inputs import prepare_background_config
from python_onsite.coordinates import resolve_spawn_xy
from python_onsite.curriculum_runtime import load_curriculum,select_scenes
from python_onsite.telemetry import build_snapshot,read_wheel_angles
from python_onsite.simulation_session import EndpointLease


def physical_episode(args,route,config,episode_id,output):
    from run_nanhu_cosim import prepare_sumo
    _,traci=prepare_sumo()
    import carla
    from cosim.carla_simulation import CarlaSimulation
    from cosim.sumo_simulation import SumoSimulation
    from cosim.synchronization import SimulationSynchronization
    from python_onsite.carla_scene import read_scene
    from python_onsite.initialization import (
        CollisionRecorder,InitializationError,configure_physics,settle_vehicle,physical_sample,
        cleanup_episode,reconcile_collisions)
    simulation=sumo=sync=ego=sensor=None
    original_settings=None
    recorder=None
    dashboard=getattr(args,'dashboard_viewer',None)
    overlay=None
    endpoint_lease=EndpointLease(args.host,args.port)
    lease_acquired=False
    report=dict(mode='carla_physics',episode_id=episode_id,status='failed',steps=0,
                goal_reached=False,collisions=[],max_abs_lateral_m=0.0,trace=[])
    with tempfile.TemporaryDirectory(prefix='onsite_sumo_') as temporary:
        try:
            endpoint_lease.acquire()
            lease_acquired=True
            preflight=carla.Client(args.host,args.port)
            preflight.set_timeout(args.timeout)
            if preflight.get_client_version()!=preflight.get_server_version():
                raise RuntimeError('CARLA client/server versions differ')
            simulation=CarlaSimulation(args.host,args.port,args.dt,
                str(args.map_dir/'carla_huandao_map1.xodr'),timeout=args.timeout)
            # Freeze the physics clock before spawning or waiting for SUMO.
            render_car=getattr(args,'render_carla',False) or args.draw_path or args.follow
            original_settings=configure_physics(simulation.world,args.dt,no_rendering_mode=not render_car)
            client_version=simulation.client.get_client_version()
            if simulation.client.get_server_version()!=client_version:
                raise RuntimeError('CARLA client/server versions differ')
            report['carla_version']=client_version
            report['seed']=getattr(args,'episode_seed',args.seed+episode_id-1)
            random.seed(report['seed'])
            library=simulation.blueprint_library
            candidates=library.filter(args.ego_blueprint)
            if not candidates:
                raise ValueError('Ego blueprint unavailable: '+args.ego_blueprint)
            blueprint=candidates[0]
            blueprint.set_attribute('role_name','hero')
            if blueprint.has_attribute('color'):
                blueprint.set_attribute('color','255,0,0')
            first=route['points'][0]
            xy_spawn=resolve_spawn_xy(route)
            start=carla.Location(x=xy_spawn['x'],y=xy_spawn['y'],z=first.get('z',0))
            waypoint=simulation.world.get_map().get_waypoint(start)
            if waypoint is None:
                raise RuntimeError('No CARLA driving waypoint at route start')
            projected=waypoint.transform.location
            if math.hypot(projected.x-start.x,projected.y-start.y)>2:
                raise RuntimeError('CARLA route-start projection is over 2 m away; check map alignment')
            ground_z=projected.z
            spawn=carla.Transform(carla.Location(x=start.x,y=start.y,z=ground_z+args.spawn_clearance),
                                  carla.Rotation(yaw=xy_spawn['yaw_deg'],
                                      pitch=waypoint.transform.rotation.pitch,roll=waypoint.transform.rotation.roll))
            report['spawn']=dict(x=spawn.location.x,y=spawn.location.y,z=spawn.location.z,
                waypoint_z=ground_z,clearance=args.spawn_clearance,
                source=xy_spawn['source'],input_frame=xy_spawn['input_frame'],
                centerline_distance_m=xy_spawn['centerline_distance_m'])
            print('[SPAWN XY] carla_x=%.6f; carla_y=%.6f; yaw_deg=%.3f; source=%s' %
                  (spawn.location.x,spawn.location.y,spawn.rotation.yaw,xy_spawn['source']))
            ego=simulation.world.try_spawn_actor(blueprint,spawn)
            if ego is None:
                raise RuntimeError('Ego spawn failed at the global-route start')
            ego.apply_control(carla.VehicleControl(brake=1.0))
            def follow():
                if args.follow:
                    simulation.world.get_spectator().set_transform(carla.Transform(
                        ego.get_location()+carla.Location(z=50),carla.Rotation(pitch=-90)))
            follow()
            recorder=CollisionRecorder()
            report['collisions']=recorder.driving_events
            report['initialization_collisions']=recorder.initialization_events
            sensor=simulation.world.spawn_actor(library.find('sensor.other.collision'),carla.Transform(),attach_to=ego)
            sensor.listen(recorder.record)
            background=prepare_background_config(getattr(args,'sumo_cfg',args.map_dir/'nanhu.sumocfg'),Path(temporary))
            sumo=SumoSimulation(str(background),args.dt,sumo_gui=args.gui,seed=report['seed'])
            report['sumo_runtime']=sumo.runtime_info
            sync=SimulationSynchronization(sumo,simulation)
            angles=[wheel.max_steer_angle for wheel in ego.get_physics_control().wheels if wheel.max_steer_angle>1]
            max_steer=sum(angles)/len(angles) if angles else 40.0
            controller=OnsiteController(config,carla_max_steer_deg=max_steer)
            controller.reset(route,episode_id)
            if args.draw_path:
                from python_onsite.live_display import CarlaOverlay
                overlay=CarlaOverlay(simulation.world,carla,route,ground_z)
            collisions=report['collisions']
            report['initialization']=settle_vehicle(sync,ego,simulation.world,recorder,args.dt,
                                                   ground_z,args.settle_timeout,follow,args.realtime)
            print('[EGO ready] frame=%s; initialization_contacts=%s' %
                  (recorder.start_frame,len(recorder.initialization_events)))
            for step in range(args.steps):
                started=time.monotonic()
                if recorder.has_initial_dynamic_contact():
                    report['status']='spawn_collision'
                    break
                if collisions:
                    report['status']='collision'
                    break
                state,obstacles=read_scene(ego,simulation.world,sync,traci,carla,args.dt)
                decision=controller.step(state,obstacles,args.dt)
                wheels=read_wheel_angles(ego,carla) if dashboard or overlay else {}
                row=asdict(decision);row.pop('path')
                row.update(x=state.x,y=state.y,yaw=state.yaw,speed=state.vx,obstacle_count=len(obstacles))
                row['physics']=physical_sample(ego)
                row['frame']=simulation.world.get_snapshot().frame
                if dashboard or overlay:
                    row['steering']=dict(command_deg=decision.steer_deg,carla_command=decision.steer,**wheels)
                if dashboard:
                    dashboard.buffer.update(build_snapshot(controller,state,obstacles,decision,step*args.dt,wheels))
                if overlay:overlay.draw(step*args.dt,state,decision,controller,wheels)
                report['trace'].append(row)
                report['steps']=step+1
                report['max_abs_lateral_m']=max(report['max_abs_lateral_m'],abs(decision.lateral))
                if collisions:
                    report['status']='collision'
                    break
                ego.apply_control(carla.VehicleControl(throttle=decision.throttle,brake=decision.brake,steer=decision.steer))
                if decision.goal and abs(state.vx)<.2:
                    report.update(status='passed',goal_reached=True)
                    break
                follow()
                sync.tick()
                if args.realtime:
                    time.sleep(max(0,args.dt-(time.monotonic()-started)))
            else:
                report['status']='timeout'
            if sync.spawn_failures:
                report.update(status='failed',error='SUMO NPC mirrors failed to spawn')
            report['npc_spawn_failures']=sync.spawn_failures
            report['final_speed_mps']=report['trace'][-1]['speed'] if report['trace'] else 0
        except InitializationError as error:
            report.update(status=error.details['status'],initialization=error.details,error=str(error))
        except Exception as error:
            report.update(status='failed',error='%s: %s' % (type(error).__name__,error))
            print(report['error'],file=sys.stderr)
        finally:
            try:
                errors=cleanup_episode(ego,sensor,sync,sumo,traci if lease_acquired else None,simulation,original_settings,
                                       lambda:carla.VehicleControl(brake=1.0))
                if errors:
                    report['cleanup_errors']=errors
                    if report['status']=='passed':
                        report.update(status='failed',goal_reached=False)
                reconcile_collisions(report,recorder)
            finally:endpoint_lease.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=Path(__file__).resolve().parent
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--request',type=Path,nargs='+',default=[base/'examples/nanhu_route_carla.json'])
    inputs.add_argument('--curriculum',type=Path,help='Ordered generated manifest.json')
    parser.add_argument('--start-scene',type=int,default=1,help='First scene id (1-based)')
    parser.add_argument('--route-case',nargs='+',help='Select named route cases from curriculum')
    parser.add_argument('--map-dir',type=Path,default=base.parent/'nanhu_map')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--offline-obstacles',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--steps',type=int,default=1800)
    parser.add_argument('--dt',type=float,default=.1)
    parser.add_argument('--desired-speed',type=float,default=None)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=2000)
    parser.add_argument('--timeout',type=float,default=60)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--ego-blueprint',default='vehicle.lincoln.mkz_2017')
    parser.add_argument('--spawn-clearance',type=float,default=.5)
    parser.add_argument('--settle-timeout',type=float,default=3.0)
    parser.add_argument('--gui',action='store_true')
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--realtime',action='store_true')
    parser.add_argument('--draw-path',action='store_true')
    parser.add_argument('--render-carla',action='store_true',help='Enable CARLA rendering; off by default for web-only monitoring')
    parser.add_argument('--dashboard',action='store_true',help='Live route/trajectory/steering browser display')
    parser.add_argument('--dashboard-port',type=int,default=8765,help='Loopback dashboard port; 0 chooses a free port')
    parser.add_argument('--no-open-browser',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('reports/python_onsite.json'))
    args=parser.parse_args()
    if not 0<=args.dashboard_port<=65535:
        parser.error('dashboard-port must be between 0 and 65535')
    if args.start_scene!=1 and not args.curriculum:
        parser.error('--start-scene requires --curriculum')
    if args.route_case and not args.curriculum:
        parser.error('--route-case requires --curriculum')
    if args.episodes<=0 or args.steps<=0 or not math.isfinite(args.dt) or not 0<args.dt<=.1:
        parser.error('episodes/steps must be positive and 0 < dt <= 0.1')
    if not math.isfinite(args.spawn_clearance) or not 0<args.spawn_clearance<=2:
        parser.error('spawn-clearance must be between 0 and 2 m')
    if not math.isfinite(args.settle_timeout) or args.settle_timeout<1:
        parser.error('settle-timeout must be at least 1 simulated second')
    args.map_dir=args.map_dir.resolve()
    episodes=[]
    dashboard=None
    try:
        settings=json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
        if args.desired_speed is not None:
            settings['desired_speed']=args.desired_speed
        config=PlannerConfig(**settings);config.validate()
        obstacles=[Obstacle(**item) for item in json.loads(args.offline_obstacles.read_text(encoding='utf-8'))] if args.offline_obstacles else []
        scenes=select_scenes(load_curriculum(args.curriculum,args.map_dir),args.start_scene,args.episodes,args.route_case) if args.curriculum else None
        if scenes and args.offline and any(s['parameters']['initial_npcs'] or s['parameters']['total_flow_vph'] for s in scenes):
            raise ValueError('Traffic curriculum requires CARLA/SUMO; --offline supports warmup scenes only')
        planner=GlobalPlanner(args.map_dir/'carla_huandao_map1.xodr')
        if args.dashboard:
            from python_onsite.live_display import LiveDashboard
            dashboard=LiveDashboard(args.dashboard_port,not args.no_open_browser,map_data=planner.map)
            dashboard.start()
        args.dashboard_viewer=dashboard
        for index in range(args.episodes):
            scene=scenes[index] if scenes else None
            request_file=Path(scene['request_path']) if scene else args.request[index%len(args.request)]
            if scene:
                args.sumo_cfg=Path(scene['sumo_cfg_path'])
                args.episode_seed=scene['seed']
                print('[SCENE] id=%s; stage=%s; route=%s; seed=%s'%
                      (scene['scene_id'],scene['stage'],scene['route_case'],scene['seed']))
            request=json.loads(request_file.read_text(encoding='utf-8'))
            route=planner.plan(request)
            folder=args.output.parent/('scene_%04d'%scene['scene_id'] if scene else 'episode_%03d'%(index+1))
            export_route(route,folder)
            if dashboard:
                metadata=dict(mode='offline_bicycle' if args.offline else 'carla_physics')
                if scene:metadata.update({key:scene[key] for key in ('scene_id','stage','route_case')})
                dashboard.buffer.reset(route,index+1,metadata)
            if args.offline:
                controller=OnsiteController(config)
                controller.reset(route,index+1)
                def observe(state,items,decision,active_controller,time_s):
                    dashboard.buffer.update(build_snapshot(active_controller,state,items,decision,time_s))
                report=offline_episode(controller,route,args.steps,args.dt,obstacles,
                    observer=observe if dashboard else None,realtime=args.realtime)
            else:
                report=physical_episode(args,route,config,index+1,folder)
            if dashboard:dashboard.buffer.finish(report['status'])
            report['request_file']=str(request_file)
            report['colors']=dict(ego='255,0,0',npc='0,255,0')
            if scene:
                report['curriculum']={key:scene[key] for key in ('scene_id','stage','route_case','seed','entry_group','exit_group','parameters')}
                report['sumo_cfg_file']=str(args.sumo_cfg)
                episode_file=folder/'episode_report.json'
                episode_file.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                report={key:value for key,value in report.items() if key!='trace'}
                report['episode_report_file']=str(episode_file)
            episodes.append(report)
            if scene:
                args.output.write_text(json.dumps(dict(status='running',episodes=episodes),indent=2,allow_nan=False)+'\n',encoding='utf-8')
            print(json.dumps({key:value for key,value in report.items() if key!='trace'},indent=2,allow_nan=False))
    except Exception as error:
        episodes.append(dict(status='failed',error='%s: %s'%(type(error).__name__,error)))
        print(episodes[-1]['error'],file=sys.stderr)
        if dashboard:dashboard.buffer.finish('failed')
    finally:
        if dashboard:dashboard.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(status='passed' if episodes and all(e['status']=='passed' for e in episodes) else 'failed',episodes=episodes)
    args.output.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return 0 if payload['status']=='passed' else 1


if __name__=='__main__':
    sys.exit(main())
