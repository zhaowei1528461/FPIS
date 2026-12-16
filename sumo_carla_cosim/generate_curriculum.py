"""Generate 500 portable SUMO/CARLA curriculum scenes from the Nanhu XODR."""
import argparse
from pathlib import Path
import sys
from python_onsite.curriculum import generate_curriculum


def main():
    base=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map-dir',type=Path,default=base.parent/'nanhu_map')
    parser.add_argument('--output-dir',type=Path,default=base/'scenarios/nanhu_curriculum')
    parser.add_argument('--count',type=int,default=500)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    try:
        manifest=generate_curriculum(args.map_dir,args.output_dir,args.count,args.seed,
            lambda done,total:print('[CURRICULUM] %d/%d validated'%(done,total),flush=True))
        print('Generated %d scenes, %d route cases: %s'%(manifest['count'],len(manifest['route_catalog']),
                                                     args.output_dir.resolve()/'manifest.json'))
        return 0
    except Exception as error:
        print('%s: %s'%(type(error).__name__,error),file=sys.stderr)
        return 1


if __name__=='__main__': sys.exit(main())
