"""Portable configuration for the step-based Nanhu training environment."""
from dataclasses import dataclass,field,fields
import json
import math
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]


@dataclass
class RewardConfig:
    progress: float=0.1
    speed: float=.2
    time: float=.3
    lateral: float=0
    action_change: float=.2
    goal: float=100.0
    collision: float=100.0
    offroad: float=100.0
    timeout: float=60
    risk_ttc_s: float=2.0
    risk_cost_weight: float=.5
    longitudinal_ttc_s: float=2.0
    longitudinal_ttc_weight: float=0.0
    curve: float=0.5
    curve_comfort_accel: float=1.2
    stop_speed: float=2.0
    stop_distance: float=15.0
    goal_overshoot: float=100.0



@dataclass
class RiskConfig:
    horizon_s: float=3.0
    dt_s: float=.1
    max_snap_distance_m: float=5.
    max_connection_gap_m: float=2.
    heading_weight_m: float=2.
    lateral_relaxation_s: float=.5

    def validate(self):
        for item in fields(self):
            value=float(getattr(self,item.name))
            if not math.isfinite(value) or value<=0:raise ValueError('Invalid trajectory risk '+item.name)
        ratio=self.horizon_s/self.dt_s
        if ratio<1 or abs(ratio-round(ratio))>1e-8:raise ValueError('Risk horizon must contain an integer number of samples')
        return self


@dataclass
class RLEnvConfig:
    backend: str='carla'
    map_dir: str=None
    curriculum: str='scenarios/nanhu_curriculum/manifest.json'
    request: str=None
    planner_config: str=None
    start_scene: int=1
    stop_scene: int=0
    route_cases: list=field(default_factory=list)
    scene_mode: str='sequential'
    repeat_curriculum: bool=True
    episodes_per_scene: int=1
    scene_offset: int=0
    scene_stride: int=1
    seed: int=42
    host: str='127.0.0.1'
    port: int=2000
    timeout: float=60.0
    dt: float=.1
    max_steps: int=1800
    action_repeat: int=1
    max_target_speed: float=6.0
    idle_timeout_s: float=30.0
    offroad_margin_m: float=.3
    goal_overshoot_tolerance_m: float=3.0
    no_rendering: bool=True
    sumo_gui: bool=False
    ego_blueprint: str='vehicle.lincoln.mkz_2017'
    spawn_clearance: float=.5
    settle_timeout: float=3.0
    sensor_timeout_s: float=.5
    collision_grace_s: float=.01
    terminal_grace_s: float=.1
    dashboard: bool=False
    dashboard_port: int=8765
    open_browser: bool=False
    realtime: bool=False
    log_dir: str=None
    reward: RewardConfig=field(default_factory=RewardConfig)
    risk: RiskConfig=field(default_factory=RiskConfig)

    def path(self,value):
        return (PROJECT/Path(value)).resolve() if value is not None else None

    def validate(self):
        if isinstance(self.risk,dict):self.risk=RiskConfig(**self.risk)
        self.risk.validate()
        if self.map_dir is None:
            bundled = (PROJECT/'scenarios/nanhu_curriculum/manifest.json',
                       PROJECT/'scenarios/nanhu_roundabout_eval5/manifest.json')
            self.map_dir = 'scenarios/nanhu_course_map' if self.path(self.curriculum) in bundled else '../nanhu_map'
        for key in ('map_dir','curriculum','request','planner_config','log_dir'):
            value=getattr(self,key)
            if isinstance(value,Path):setattr(self,key,str(value))
        for key in ('repeat_curriculum','no_rendering','sumo_gui','dashboard','open_browser','realtime'):
            if not isinstance(getattr(self,key),bool):raise ValueError(key+' must be a boolean')
        if self.backend not in ('carla','bicycle','sumo'):raise ValueError('backend must be carla, bicycle or sumo')
        if self.backend=='sumo' and not self.curriculum:raise ValueError('SUMO traffic requires a Nanhu curriculum')
        if self.scene_mode not in ('sequential','random'):raise ValueError('Invalid scene_mode')
        for key in ('port','max_steps','action_repeat','start_scene','episodes_per_scene','scene_stride'):
            value=getattr(self,key)
            if isinstance(value,bool) or int(value)!=value or value<1:raise ValueError('Invalid '+key)
            setattr(self,key,int(value))
        for key in ('stop_scene','scene_offset','dashboard_port','seed'):
            value=getattr(self,key)
            if isinstance(value,bool) or int(value)!=value or value<0:raise ValueError('Invalid '+key)
            setattr(self,key,int(value))
        if not 0<=self.scene_offset<self.scene_stride:raise ValueError('Invalid scene_offset')
        if not 0<=self.dashboard_port<=65535 or not 1<=self.port<=65535:raise ValueError('Invalid port')
        for key in ('dt','max_target_speed','timeout','spawn_clearance','settle_timeout',
                    'goal_overshoot_tolerance_m'):
            value=float(getattr(self,key))
            if not math.isfinite(value) or value<=0:raise ValueError('Invalid '+key)
        if self.dt>.1 or self.spawn_clearance>2 or self.settle_timeout<1:raise ValueError('Invalid physics timing/clearance')
        for key in ('idle_timeout_s','offroad_margin_m','collision_grace_s','terminal_grace_s'):
            value=float(getattr(self,key))
            if not math.isfinite(value) or value<0:raise ValueError('Invalid '+key)
        if not math.isfinite(self.sensor_timeout_s) or self.sensor_timeout_s<=0:raise ValueError('Invalid sensor timeout')
        if self.terminal_grace_s<self.collision_grace_s:raise ValueError('Terminal grace must cover ordinary collision grace')
        for item in fields(self.reward):
            value=float(getattr(self.reward,item.name))
            if not math.isfinite(value) or value<0:raise ValueError('Invalid reward '+item.name)
        if self.reward.risk_ttc_s<=0 or self.reward.risk_cost_weight>1:raise ValueError('Invalid risk cost settings')
        if self.reward.longitudinal_ttc_s<=0:raise ValueError('Longitudinal TTC threshold must be positive')
        if self.reward.curve_comfort_accel<=0 or self.reward.stop_distance<=0:
            raise ValueError('Curve comfort acceleration and stop distance must be positive')
        if bool(self.curriculum)==bool(self.request):raise ValueError('Specify exactly one curriculum or request')
        if self.stop_scene and self.stop_scene<self.start_scene:raise ValueError('Invalid scene range')
        return self


def load_config(value=None,**overrides):
    if isinstance(value,RLEnvConfig):
        import copy
        config=copy.deepcopy(value)
        allowed={item.name for item in fields(config)}
        for key,item in overrides.items():
            if key not in allowed:raise TypeError('Unknown RL config field: '+key)
            setattr(config,key,item)
        return config.validate()
    if isinstance(value,(str,Path)):
        path=Path(value)
        if not path.is_absolute():path=PROJECT/path
        value=json.loads(path.read_text(encoding='utf-8'))
    data=dict(value or {});data.update(overrides)
    if data.get('request') and 'curriculum' not in data:data['curriculum']=None
    reward=data.get('reward')
    if isinstance(reward,dict):data['reward']=RewardConfig(**reward)
    return RLEnvConfig(**data).validate()
