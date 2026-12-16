"""Exercise the step-based Nanhu RL environment before connecting a learner."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

from python_onsite.rl_config import load_config
from python_onsite.rl_env import NanhuCosimEnv


def main():
    base=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=base/'examples/nanhu_rl_env.json')
    parser.add_argument('--backend',choices=('carla','bicycle'))
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--steps',type=int,help='Physical tick budget per episode')
    parser.add_argument('--start-scene',type=int)
    parser.add_argument('--policy',choices=('cruise','random'),default='cruise')
    parser.add_argument('--speed',type=float,default=5,help='Cruise policy desired speed in m/s')
    parser.add_argument('--dashboard',dest='dashboard',action='store_true',default=None)
    parser.add_argument('--no-dashboard',dest='dashboard',action='store_false')
    parser.add_argument('--dashboard-port',type=int)
    parser.add_argument('--no-open-browser',action='store_true')
    parser.add_argument('--realtime',action='store_true')
    parser.add_argument('--render-carla',action='store_true')
    parser.add_argument('--output',type=Path,default=base/'reports/rl_env_smoke.json')
    parser.add_argument('--log-dir',type=Path,help='Episode log directory; defaults beside the smoke result')
    args=parser.parse_args()
    if args.episodes<1:parser.error('episodes must be positive')
    summaries=[];samples=[];validation='passed';error_message=None
    try:
        config=load_config(args.config)
        for source,target in (('backend','backend'),('steps','max_steps'),('start_scene','start_scene'),
                              ('dashboard','dashboard'),('dashboard_port','dashboard_port')):
            value=getattr(args,source)
            if value is not None:setattr(config,target,value)
        if args.no_open_browser:config.open_browser=False
        if args.realtime:config.realtime=True
        if args.render_carla:config.no_rendering=False
        if config.log_dir is not None or args.log_dir is not None:
            config.log_dir=str((args.log_dir or args.output.parent/(args.output.stem+'_episodes')).resolve())
        config.validate()
        if not math.isfinite(args.speed) or not 0<=args.speed<=config.max_target_speed:
            raise ValueError('Cruise speed must be within configured action speed range')
        rng=random.Random(config.seed)
        with NanhuCosimEnv(config) as env:
            for episode in range(args.episodes):
                obs,info=env.reset();samples.append(dict(kind='reset',observation=obs,info=info))
                print('[RL reset] episode=%s scene=%s seed=%s'%(episode+1,info['scene_id'],info['seed']),flush=True)
                episode_reward=episode_cost=0.
                while True:
                    action=[rng.uniform(-1,1) if args.policy=='random' else 2*args.speed/config.max_target_speed-1]
                    obs,reward,terminal,truncated,info=env.step(action)
                    assert len(obs['state'])==31 and len(obs['route'])==32
                    assert all(math.isfinite(v) for v in obs['state']+obs['route'])
                    assert math.isfinite(reward) and math.isfinite(info['cost'])
                    episode_reward+=reward;episode_cost+=info['cost']
                    if info['step']==1:samples.append(dict(kind='transition',action=action,observation=obs,
                        reward=reward,terminated=terminal,truncated=truncated,info=info))
                    if info['step']%100==0:print('[RL step] scene=%s tick=%s speed=%.2f progress=%.3f'%(
                        info['scene_id'],info['step'],obs['state'][0]*10,info['progress']),flush=True)
                    if terminal or truncated:break
                summaries.append(dict(info,episode_reward=episode_reward,episode_cost=episode_cost,
                                      terminated=terminal,truncated=truncated))
                print(json.dumps(summaries[-1],indent=2,allow_nan=False),flush=True)
    except Exception as error:
        validation='failed';error_message='%s: %s'%(type(error).__name__,error)
        print(error_message,file=sys.stderr)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(validation_status=validation,episodes=summaries,
        goal_count=sum(s['arrive_dest'] for s in summaries),error=error_message)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    args.output.with_name(args.output.stem+'_samples.json').write_text(json.dumps(samples,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return 0 if validation=='passed' else 1


if __name__=='__main__':sys.exit(main())
