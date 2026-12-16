"""Plan from an XODR map and a JSON start/via/goal request, without a simulator."""
import argparse
import json
from pathlib import Path
import sys
from global_planner import GlobalPlanner,export_route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xodr',type=Path,default=Path(__file__).resolve().parent.parent/'nanhu_map/carla_huandao_map1.xodr')
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('routes/nanhu'))
    parser.add_argument('--resolution',type=float,default=0.5)
    parser.add_argument('--plot',action='store_true',help='Optional matplotlib PNG preview')
    args = parser.parse_args()
    try:
        request = json.loads(args.request.read_text(encoding='utf-8'))
        planner = GlobalPlanner(args.xodr,args.resolution)
        route = planner.plan(request)
        export_route(route,args.output_dir)
        if args.plot:
            from global_planner.plotting import plot_route
            plot_route(planner.map,route,args.output_dir/'route_preview.png')
        print(json.dumps(dict(status='passed',road_sequence=route['road_sequence'],
              summary=route['summary'],smoothing=route['smoothing'],
              output_dir=str(args.output_dir.resolve())),indent=2,allow_nan=False))
        return 0
    except Exception as error:
        print('%s: %s' % (type(error).__name__,error),file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
