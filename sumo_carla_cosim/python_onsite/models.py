"""SI units in a right-handed map frame; yaw positive counterclockwise."""
from dataclasses import dataclass,field
import math


@dataclass
class EgoState:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float=0.0
    yaw_rate: float=0.0
    ax: float=0.0
    ay: float=0.0
    length: float=4.5
    width: float=1.8
    left_lanes: int=0
    right_lanes: int=0
    # Local right-handed bbox-center offset, used only at the risk boundary.
    center_offset_x: float=0.0
    center_offset_y: float=0.0

    def validate(self):
        if not all(math.isfinite(float(v)) for v in vars(self).values()):
            raise ValueError('Nonfinite ego state')
        if min(self.length,self.width)<=0 or min(self.left_lanes,self.right_lanes)<0:
            raise ValueError('Invalid ego dimensions / lane counts')


@dataclass
class Obstacle:
    id: int
    x: float
    y: float
    yaw: float
    speed: float
    length: float
    width: float
    kind: int=1
    acceleration: float=0.0
    yaw_rate: float=0.0

    def validate(self):
        if not all(math.isfinite(float(v)) for v in vars(self).values()):
            raise ValueError('Nonfinite obstacle state')
        if min(self.length,self.width)<=0 or self.speed<0:
            raise ValueError('Invalid obstacle dimensions / speed')


@dataclass
class PlannerConfig:
    desired_speed: float=4.0
    horizon: float=5.0
    trajectory_dt: float=.1
    velocity_step: float=.2
    max_acceleration: float=3.0
    max_deceleration: float=3.0
    max_jerk: float=1000.0
    road_speed_limit: float=10.0
    lateral_margin: float=.15
    goal_distance: float=1.0
    max_tracking_error: float=5.0
    weight_center: float=20.0
    weight_obstacle: float=100.0
    weight_consistency: float=.1
    weight_efficiency: float=200000.0
    max_steer_deg: float=42.0
    steer_filter_seconds: float=.3
    steer_rate_low_speed_mps: float=2.0
    steer_rate_high_speed_mps: float=6.0
    steer_rate_low_speed_deg_s: float=60.0
    steer_rate_high_speed_deg_s: float=20.0
    tracking_fallback_seconds: float=.3
    tracking_fallback_max_error_m: float=.5
    brake_full_scale: float=25.0
    mass: float=1890.0
    lf: float=1.62
    lr: float=1.23
    cornering_front: float=110000.0
    cornering_rear: float=108000.0
    lateral_accel_tight: float=.5
    lateral_accel_medium: float=.6
    lateral_accel_gentle: float=.7

    def validate(self):
        if not all(math.isfinite(float(v)) for v in vars(self).values()):
            raise ValueError('Nonfinite planner configuration')
        if min(self.desired_speed,self.horizon,self.trajectory_dt,self.velocity_step,
               self.max_acceleration,self.max_deceleration,self.max_jerk,
               self.road_speed_limit,self.max_steer_deg,self.brake_full_scale,
               self.lateral_accel_tight,self.lateral_accel_medium,self.lateral_accel_gentle)<=0:
            raise ValueError('Planner rates and limits must be positive')
        if self.trajectory_dt>self.horizon or min(self.lateral_margin,self.goal_distance,self.steer_filter_seconds)<0:
            raise ValueError('Invalid horizon / margins')
        if (not 0<=self.steer_rate_low_speed_mps<self.steer_rate_high_speed_mps or
                not 0<self.steer_rate_high_speed_deg_s<=self.steer_rate_low_speed_deg_s or
                self.tracking_fallback_seconds<0 or self.tracking_fallback_max_error_m<=0):
            raise ValueError('Invalid steering rate schedule / tracking fallback limits')


@dataclass
class Decision:
    episode_id: int
    step_id: int
    steer_deg: float=0.0
    target_speed: float=0.0
    brake_bar: float=0.0
    throttle: float=0.0
    brake: float=0.0
    steer: float=0.0
    emergency: bool=False
    no_solution: bool=False
    goal: bool=False
    station: float=0.0
    lateral: float=0.0
    speed_limit: float=0.0
    requested_terminal_speed: float=0.0
    terminal_speed: float=0.0
    physical_limited: bool=False
    tracking_fallback: bool=False
    tracking_failed: bool=False
    tracking_fallback_elapsed_s: float=0.0
    tracking_diagnostics: dict=field(default_factory=dict)
    steer_raw_deg: float=0.0
    steer_smoothed_deg: float=0.0
    steer_rate_limit_deg_s: float=0.0
    steer_rate_limited: bool=False
    target_lateral: float=0.0
    candidates_all: int=0
    candidates_feasible: int=0
    candidates_safe: int=0
    reason: str=''
    planning_time_ms: float=0.0
    path: list=field(default_factory=list)
