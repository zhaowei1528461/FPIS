"""Quartic longitudinal and quintic lateral polynomials from Poly_planner_onsite."""
from dataclasses import dataclass
import math


def evaluate(coefficients,t,derivative=0):
    return sum(value*math.factorial(i)/math.factorial(i-derivative)*t**(i-derivative)
               for i,value in enumerate(coefficients) if i>=derivative)


def quartic(s0,v0,a0,vt,at,duration):
    dv=vt-v0-a0*duration
    da=at-a0
    return [s0,v0,a0/2,dv/duration**2-da/(3*duration),
            (da*duration-2*dv)/(4*duration**3)]


def bounded_quartic(s0,v0,vt,duration,max_acceleration,max_deceleration,max_jerk):
    """Closest reachable terminal speed for a quartic with zero end accelerations.

    v(t)=v0+dv*(3*u*u-2*u*u*u), u=t/T. Its peak acceleration is
    1.5*abs(dv)/T and peak jerk is 6*abs(dv)/T**2. These bounds cover
    the entire polynomial, rather than only its discretized samples.
    """
    if (not all(math.isfinite(v) for v in
            (s0,v0,vt,duration,max_acceleration,max_deceleration,max_jerk)) or
            min(duration,max_acceleration,max_deceleration,max_jerk)<=0 or min(v0,vt)<0):
        raise ValueError('Invalid terminal-speed trajectory inputs')
    jerk_delta=max_jerk*duration**2/6
    increase=min(2*max_acceleration*duration/3,jerk_delta)
    decrease=min(2*max_deceleration*duration/3,jerk_delta)
    terminal=max(0.,max(v0-decrease,min(v0+increase,vt)))
    return quartic(s0,v0,0.,terminal,0.,duration),terminal


def quintic(p0,dp0,ddp0,pt,dpt,ddpt,duration):
    a=pt-p0-dp0*duration-ddp0/2*duration**2
    b=dpt-dp0-ddp0*duration
    c=ddpt-ddp0
    return [p0,dp0,ddp0/2,10*a/duration**3-4*b/duration**2+c/(2*duration),
            -15*a/duration**4+7*b/duration**3-c/duration**2,
            6*a/duration**5-3*b/duration**4+c/(2*duration**3)]


@dataclass
class TrajectoryPoint:
    t: float
    s: float
    speed: float
    acceleration: float
    jerk: float
    d: float
    d_dot: float
    d_ddot: float


def discretize(longitudinal,lateral,horizon,dt):
    count=max(1,int(round(horizon/dt)))
    return [TrajectoryPoint(t,*[evaluate(longitudinal,t,j) for j in range(4)],
                              *[evaluate(lateral,t,j) for j in range(3)])
            for t in [horizon*i/count for i in range(count+1)]]
