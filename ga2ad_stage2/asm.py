"""Event-based switching and activation from GA2AD Box 2 / Eq. 21."""
from dataclasses import dataclass
import math


def activation_value(risk_bv, risk_env, k=3.):
    if not all(math.isfinite(x) for x in (risk_bv, risk_env, k)):
        raise ValueError('activation inputs must be finite')
    if not (0 <= risk_bv <= 2 and 0 <= risk_env <= 2 and k > 0):
        raise ValueError('risk must lie in [0,2] and k must be positive')
    x = k * (risk_bv - risk_env)
    sigmoid = 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
    return risk_env * sigmoid


def activation_flag(value, lower=.1, upper=.9):
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower < upper <= 2):
        raise ValueError('activation bounds require 0 <= lower < upper <= 2')
    return lower < value < upper


@dataclass
class AdaptiveSwitch:
    threshold: float = .02
    cc: int = 1
    cr: float = 1.

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 < self.threshold <= 1:
            raise ValueError('ASM threshold must lie in (0,1]')
        self.cr = max(1., self.threshold + 1.)

    @property
    def phase(self):
        return 'TV' if self.cr > self.threshold else 'BV'

    def end_episode(self, collision, activated):
        previous = self.phase
        qualified = bool(collision and activated)
        if qualified:
            self.cr = 1. / self.cc
            self.cc = 0
        self.cc += 1
        return {'qualified_collision': qualified, 'next_phase': self.phase,
                'switch_reason': ('qualified_collision' if previous != self.phase
                                  else 'qualified_collision_no_switch' if qualified else 'no_qualified_collision')}
