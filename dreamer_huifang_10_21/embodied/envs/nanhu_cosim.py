"""Dreamer/Embodied adapter for the independent Nanhu SUMO/CARLA environment."""
import os
from pathlib import Path
import sys

import embodied
import numpy as np


class NanhuCosim(embodied.Env):
    def __init__(self,task='nanhu',config=None,config_file='',project_dir='',worker_index=0,
                 env_amount=1,env_mode='train',host=None,port=None,eval_port=3000,port_stride=10,
                 backend=None,dashboard=None,dashboard_port=8765,open_browser=False,episode_log_dir='',**kwargs):
        mode=kwargs.pop('mode',env_mode)
        for key in ('platform','danger_output_dir','repeat','render','obs_key'):
            kwargs.pop(key,None)
        for key in ('danger_enabled','danger_generation_enabled'):
            if kwargs.pop(key,False):raise NotImplementedError('Danger mining is not part of the Nanhu cosim adapter')
        if kwargs:raise TypeError('Unsupported Nanhu environment options: '+', '.join(sorted(kwargs)))
        if task not in ('nanhu','None'):raise ValueError('Unsupported cosim task: '+str(task))
        root=Path(project_dir or os.environ.get('NANHU_COSIM_ROOT') or
                  Path(__file__).resolve().parents[3]/'sumo_carla_cosim').resolve()
        if not (root/'python_onsite/rl_env.py').is_file():
            raise FileNotFoundError('Nanhu project not found; set env.cosim.project_dir or NANHU_COSIM_ROOT: '+str(root))
        if str(root) not in sys.path:sys.path.insert(0,str(root))
        from python_onsite.rl_config import load_config
        from python_onsite.rl_env import NanhuCosimEnv
        source=config if config is not None else Path(config_file or root/'examples/nanhu_rl_env.json')
        if isinstance(source,Path) and not source.is_absolute():source=root/source
        settings=load_config(source)
        worker_index,env_amount=int(worker_index),int(env_amount)
        if env_amount<1 or not 0<=worker_index<env_amount:raise ValueError('Invalid worker index/count')
        if env_amount>1 and int(port_stride)<2:raise ValueError('Independent CARLA workers need distinct RPC ports')
        settings.port=(int(eval_port) if mode=='eval' else int(port or settings.port))+worker_index*int(port_stride)
        settings.host=host or settings.host
        if backend is not None:settings.backend=backend
        if dashboard is not None:settings.dashboard=bool(dashboard)
        settings.dashboard=settings.dashboard and worker_index==0 and mode!='eval'
        settings.dashboard_port=int(dashboard_port);settings.open_browser=bool(open_browser)
        settings.scene_offset=worker_index;settings.scene_stride=env_amount
        if episode_log_dir:settings.log_dir=str(Path(episode_log_dir).resolve())
        if settings.log_dir:settings.log_dir=str(settings.path(settings.log_dir)/('%s_worker_%d'%(mode,worker_index)))
        self._env=NanhuCosimEnv(settings.validate());self._done=True;self._info={};self.repeat=1
        self._evaluation_state=None;self._eval_selection_index=0;self._eval_rng_state=None
        self._next_scene=None

    @property
    def obs_space(self):
        spaces=dict(state=embodied.Space(np.float32,(31,)),route=embodied.Space(np.float32,(32,)),
            reward=embodied.Space(np.float32),cost=embodied.Space(np.float32),
            is_first=embodied.Space(bool),is_last=embodied.Space(bool),is_terminal=embodied.Space(bool),
            arrive_dest=embodied.Space(bool))
        for key in ('log_scene_id','log_step','log_requested_speed','log_target_speed','log_lateral',
                    'log_progress','log_planner_limited'):
            spaces[key]=embodied.Space(np.float32)
        return spaces

    @property
    def act_space(self):
        return dict(action=embodied.Space(np.float32,(1,),-1.,1.),reset=embodied.Space(bool))

    @property
    def info(self):return dict(self._info)

    def step(self,action):
        if bool(action.get('reset',False)) or self._done:
            if self._next_scene is None:
                state,self._info=self._env.reset()
            else:
                scene_id,seed=self._next_scene
                state,self._info=self._env.reset(seed=seed,options={'scene_id':scene_id})
                self._next_scene=None
            self._done=False
            return self._obs(state,0.,True,False,False)
        state,reward,terminal,truncated,self._info=self._env.step(action['action'])
        self._done=terminal or truncated
        return self._obs(state,reward,False,self._done,terminal)

    def _obs(self,state,reward,first,last,terminal):
        info=self._info
        result=dict(state=np.asarray(state['state'],np.float32),route=np.asarray(state['route'],np.float32),
            reward=np.float32(reward),cost=np.float32(info.get('cost',0)),is_first=np.bool_(first),
            is_last=np.bool_(last),is_terminal=np.bool_(terminal),arrive_dest=np.bool_(info.get('arrive_dest',0)))
        result.update({key:np.float32(value) for key,value in dict(
            log_scene_id=info['scene_id'],log_step=info['step'],log_requested_speed=info.get('requested_speed_mps',0),
            log_target_speed=info.get('controller_target_speed_mps',0),log_lateral=info['lateral_m'],
            log_progress=info['progress'],log_planner_limited=info.get('planner_limited',False)).items()})
        return result

    def get_scenario_count(self):return self._env.get_scenario_count()
    def get_baseline_scenes(self):return self._env.get_baseline_scenes()
    def get_episode_reason(self):return self._info['reason']
    def prepare_stage2_episode(self,scene_id,seed,adversary=None,episode_index=0):
        if not self._done:
            raise RuntimeError('Stage 2 scenes can only be changed at an episode boundary')
        if self._env.config.backend!='carla':
            raise ValueError('Stage 2 background-vehicle PPO requires CARLA/SUMO')
        self._next_scene=(int(scene_id),int(seed))
        self._env.background_adversary=adversary
        self._env._resets=int(episode_index)

    def record_policy_timing(self,packet):
        """Display the decision latency for the current input observation."""
        if self._done or self._env._dashboard is None:return dict(recorded=False)
        info=self._info
        packet=dict(packet,input_frame=int(info['frame']),episode_id=int(info['episode']),
                    time_s=self._env._steps*self._env.config.dt)
        recorded=self._env._dashboard.buffer.record_policy_timing(packet)
        if recorded:self._info['policy_inference']=dict(packet)
        return dict(recorded=recorded)
    def get_current_scenario(self):return self._env.get_current_scenario()
    def set_scenario_mode(self,mode):return self._env.set_scenario_mode(mode)
    def set_danger_mining(self,active,**kwargs):
        if active:raise NotImplementedError('The old SUMO danger miner has not been ported to this environment')
        return dict(enabled=False,supported=False)
    def begin_evaluation(self):
        """Borrow the physical worker only after its training terminal row."""
        if self._evaluation_state is not None:raise RuntimeError('Evaluation is already active')
        if not self._done:raise RuntimeError('Finish the training episode before evaluation')
        core=self._env
        core._release_session()
        self._evaluation_state=dict(selection=core._selection_index,rng=core._rng.getstate(),
            scene_mode=core.config.scene_mode,log_dir=core.config.log_dir)
        core._selection_index=self._eval_selection_index
        if self._eval_rng_state is not None:core._rng.setstate(self._eval_rng_state)
        else:core._rng.seed(core.config.seed)
        if core.config.log_dir:core.config.log_dir=str(core.config.path(core.config.log_dir)/'evaluation')
        self._done=True
        return dict(worker_reused=True,port=core.config.port)

    def end_evaluation(self):
        saved=self._evaluation_state
        if saved is None:raise RuntimeError('Evaluation is not active')
        core=self._env
        try:
            try:
                if core._episode_open:core._write_episode('evaluation_interrupted')
            finally:core._release_session()
        finally:
            self._eval_selection_index=core._selection_index;self._eval_rng_state=core._rng.getstate()
            core._selection_index=saved['selection'];core._rng.setstate(saved['rng'])
            core.config.scene_mode=saved['scene_mode'];core.config.log_dir=saved['log_dir']
            core._done=True;self._done=True;self._evaluation_state=None
        return dict(worker_reused=True,port=core.config.port)
    def start(self,gui=False):
        if gui:raise ValueError('Use the browser dashboard; this adapter does not start a SUMO GUI')
    def render(self):return None
    def close(self):self._done=True;self._env.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
