"""Standalone map smoke test; does not import OpenCDA, Dreamer or ROS.

python run_nanhu_cosim.py --check-only
python run_nanhu_cosim.py --sumo-only --output sumo_report.json
python run_nanhu_cosim.py --gui --output cosim_report.json
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET
from cosim.sumo_logging import sumo_log_options


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def check_map(map_dir):
    cfg = map_dir / 'nanhu.sumocfg'
    xodr = map_dir / 'carla_huandao_map1.xodr'
    config = ET.parse(str(cfg)).getroot()
    net_path = cfg.parent / config.find('.//net-file').get('value')
    net = ET.parse(str(net_path)).getroot()
    roads = ET.parse(str(xodr)).getroot().findall('road')
    if not roads:
        raise ValueError('OpenDRIVE contains no roads')
    edges = {edge.get('id') for edge in net.findall('edge')}
    connections = {(item.get('from'), item.get('to'))
                   for item in net.findall('connection')}
    routes = {}
    for filename in config.find('.//route-files').get('value').split(','):
        route_file = cfg.parent / filename.strip()
        for route in ET.parse(str(route_file)).getroot().findall('route'):
            sequence = route.get('edges').split()
            if not sequence or set(sequence) - edges:
                raise ValueError('Route %s references unknown edges' % route.get('id'))
            for pair in zip(sequence, sequence[1:]):
                if pair not in connections:
                    raise ValueError('Route %s has no connection %s -> %s' %
                                     (route.get('id'), pair[0], pair[1]))
            routes[route.get('id')] = sequence
    step = float(config.find('.//step-length').get('value'))
    if step <= 0:
        raise ValueError('step-length must be positive')
    return dict(cfg=str(cfg), xodr=str(xodr), step_length=step,
                road_count=len(roads), routes=routes,
                net_offset=[float(v) for v in
                            net.find('location').get('netOffset').split(',')])


def prepare_sumo():
    from cosim.sumo_compat import load_sumo_tools
    return load_sumo_tools()


def run(args, report):
    sumolib, traci = prepare_sumo()
    sumo = carla_sim = sync = None
    started = False
    report.update(departed=0, arrived=0, collisions=0, teleports=0,
                  peak_vehicles=0, ego_seen=False, ego_distance_m=0.0,
                  steps_completed=0)
    previous_ego = None
    start = time.monotonic()
    try:
        if args.sumo_only:
            traci.start([sumolib.checkBinary('sumo-gui' if args.gui else 'sumo'),
                         '-c', report['cfg'], '--step-length', str(report['step_length']),
                         '--seed', str(args.seed)] + sumo_log_options() +
                        (['--start', '--quit-on-end'] if args.gui else []))
            started = True
        else:
            # Import only after preflight: file checks and SUMO-only need no CARLA.
            import carla
            from cosim.carla_simulation import CarlaSimulation
            from cosim.sumo_simulation import SumoSimulation
            from cosim.synchronization import SimulationSynchronization
            from cosim.bridge_helper import BridgeHelper
            # Fail on a missing server before starting SUMO.
            client = carla.Client(args.host, args.port)
            client.set_timeout(args.timeout)
            report['carla_client_version'] = client.get_client_version()
            report['carla_server_version'] = client.get_server_version()
            if report['carla_client_version'] != report['carla_server_version']:
                raise RuntimeError('CARLA client/server versions differ')
            carla_sim = CarlaSimulation(args.host, args.port, report['step_length'],
                                        report['xodr'], timeout=args.timeout)
            sumo = SumoSimulation(report['cfg'], report['step_length'],
                                  sumo_gui=args.gui, seed=args.seed)
            started = True
            sync = SimulationSynchronization(sumo, carla_sim, args.tls_manager)
            report.update(max_sync_error_xy_m=0.0, road_samples=0, offroad_samples=0)
            import random
            random.seed(args.seed)
        for index in range(args.steps):
            tick_start = time.monotonic()
            if sync is None:
                traci.simulationStep()
            else:
                sync.tick()
                for sumo_id, carla_id in sync.sumo2carla_ids.items():
                    actor = sumo.get_actor(sumo_id)
                    expected = BridgeHelper.get_carla_transform(actor.transform, actor.extent)
                    actual = carla_sim.get_actor(carla_id).get_location()
                    error = math.hypot(expected.location.x - actual.x,
                                       expected.location.y - actual.y)
                    report['max_sync_error_xy_m'] = max(report['max_sync_error_xy_m'], error)
                    if index % 10 == 0:
                        report['road_samples'] += 1
                        if carla_sim.world.get_map().get_waypoint(
                                actual, project_to_road=False) is None:
                            report['offroad_samples'] += 1
                follow = sync.sumo2carla_ids.get('Auto')
                if args.follow and follow is not None:
                    loc = carla_sim.get_actor(follow).get_location()
                    carla_sim.world.get_spectator().set_transform(carla.Transform(
                        loc + carla.Location(z=55), carla.Rotation(pitch=-90)))
            ids = traci.vehicle.getIDList()
            report['departed'] += traci.simulation.getDepartedNumber()
            report['arrived'] += traci.simulation.getArrivedNumber()
            report['collisions'] += traci.simulation.getCollidingVehiclesNumber()
            report['teleports'] += traci.simulation.getStartingTeleportNumber()
            report['peak_vehicles'] = max(report['peak_vehicles'], len(ids))
            if 'Auto' in ids:
                report['ego_seen'] = True
                point = traci.vehicle.getPosition('Auto')
                if previous_ego is not None:
                    report['ego_distance_m'] += math.hypot(
                        point[0] - previous_ego[0], point[1] - previous_ego[1])
                previous_ego = point
            report['steps_completed'] = index + 1
            if args.realtime:
                time.sleep(max(0.0, report['step_length'] - (time.monotonic() - tick_start)))
        report['simulation_time_s'] = traci.simulation.getTime()
        if not report['ego_seen'] or report['ego_distance_m'] < 1.0:
            raise RuntimeError('Auto did not move at least 1 m; run more steps or check routes')
        if report['collisions'] or report['teleports']:
            raise RuntimeError('SUMO reported collisions/teleports; inspect the scenario')
        if sync is not None:
            report['mirrored_vehicles'] = len(sync.mirrored_ids)
            report['spawn_failures'] = sync.spawn_failures
            if 'Auto' not in sync.mirrored_ids or sync.spawn_failures:
                raise RuntimeError('Missing Auto mirror or failed CARLA spawns')
            if report['max_sync_error_xy_m'] > 0.25:
                raise RuntimeError('CARLA/SUMO horizontal pose error exceeds 0.25 m')
            if not report['road_samples'] or report['offroad_samples']:
                raise RuntimeError('Some mirrored positions are outside CARLA driving lanes; check map alignment')
    finally:
        report['wall_time_s'] = round(time.monotonic() - start, 3)
        # Always close SUMO even if CARLA cleanup fails.
        try:
            if sync is not None:
                sync.close()
            elif carla_sim is not None:
                carla_sim.close()
        finally:
            if started:
                traci.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map-dir', type=Path,
                        default=Path(__file__).resolve().parent.parent / 'nanhu_map')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--sumo-only', action='store_true')
    parser.add_argument('--steps', type=positive_int, default=1800)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=positive_int, default=2000)
    parser.add_argument('--timeout', type=float, default=60.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--realtime', action='store_true')
    parser.add_argument('--tls-manager', choices=['none', 'sumo', 'carla'], default='none')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = dict(stage='files' if args.check_only else 'sumo' if args.sumo_only else 'cosim',
                  status='failed', python=sys.version.split()[0])
    try:
        report.update(check_map(args.map_dir.resolve()))
        if not args.check_only:
            run(args, report)
        report['status'] = 'passed'
    except KeyboardInterrupt:
        report['error'] = 'Interrupted by user'
    except Exception as exc:
        report['error'] = '%s: %s' % (type(exc).__name__, exc)
        print(report['error'], file=sys.stderr)
    payload = json.dumps(report, indent=2, ensure_ascii=True)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + '\n', encoding='utf-8')
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
