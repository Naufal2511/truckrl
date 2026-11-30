"""Parameters for the fatigue-aware long-haul simulator.

All times are in hours, distances in km, money in USD.  Defaults are rough,
order-of-magnitude choices documented in README.md; every experiment should
sweep the ones that drive conclusions (accident model, accident cost).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class FatigueParams:
    # Driving pushes F toward 1:  F <- F + (1-F)(1-exp(-a dt))
    a_drive: float = 0.10
    a_work: float = 0.05      # loading / unloading / incident handling
    a_idle: float = 0.03      # awake, waiting for a time window
    # Rest decays F:  F <- F exp(-b r)
    b_rest: float = 0.30
    b_break: float = 0.30
    night_mult: float = 1.3   # build-up is faster at night (circadian low)
    F0: float = 0.05


@dataclass(frozen=True)
class AccidentParams:
    """Hazard per driving hour:
        lambda = base_rate * road_risk * exp(kappa F) * night(c, lit) * traffic(hour)
    """
    model: str = "combined"
    base_rate: float = 4e-5       # fresh driver, daytime, lit road
    kappa: float = 3.0            # fatigue sensitivity
    night_lit: float = 1.4
    night_unlit: float = 2.0
    use_traffic: bool = False
    delay_min: float = 1.0        # an accident/incident delays the truck
    delay_mean: float = 3.0


def accident_preset(name: str) -> AccidentParams:
    """The accident-model family from the literature survey (Change 8)."""
    presets = {
        "combined": AccidentParams(),
        "fatigue": AccidentParams(model="fatigue", night_lit=1.0, night_unlit=1.0),
        "night": AccidentParams(model="night", kappa=0.0, night_lit=2.0, night_unlit=3.0,
                                base_rate=8e-5),
        "traffic": AccidentParams(model="traffic", kappa=0.0, night_lit=1.0, night_unlit=1.0,
                                  use_traffic=True, base_rate=8e-5),
        "flat": AccidentParams(model="flat", kappa=0.0, night_lit=1.0, night_unlit=1.0,
                               base_rate=1e-4),
    }
    return presets[name]


@dataclass(frozen=True)
class CostParams:
    time_per_hour: float = 40.0     # driver + equipment time
    per_km: float = 0.6             # fuel, tyres, tolls
    late_fixed: float = 300.0       # per late delivery
    late_per_hour: float = 100.0
    accident: float = 200_000.0     # cost of one crash
    fatigue_weight: float = 0.0     # optional shaping, lambda_F * F * dt while driving
    accident_mode: str = "expected"  # "expected": charge C*p (low variance); "sampled": C*1[crash]
    truncation_penalty: float = 5_000.0


@dataclass(frozen=True)
class NoiseParams:
    speed_sd: float = 0.10          # relative sd of segment speed
    speed_lo: float = 0.6
    speed_hi: float = 1.15
    service_sd: float = 0.20
    service_lo: float = 0.5
    service_hi: float = 1.8


@dataclass(frozen=True)
class EnvConfig:
    rules: str = "none"             # "none" (phase 1), "us", "eu"
    fatigue: FatigueParams = field(default_factory=FatigueParams)
    accident: AccidentParams = field(default_factory=AccidentParams)
    costs: CostParams = field(default_factory=CostParams)
    noise: NoiseParams = field(default_factory=NoiseParams)
    rest_hours: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 9.0, 10.0, 11.0)
    night_start: float = 20.0
    night_end: float = 6.0
    substep: float = 0.25           # integration step for fatigue / hazard
    max_hours: float = 24.0 * 9     # truncate runaway episodes
    # hide a rest that is as long as a reduced daily rest but cannot count as one (EU: a 9 or 10 h rest
    # after the three reduced rests are used up). Off by default so earlier results reproduce.
    mask_dead_rest: bool = False
    # "usd": the cost model of this project. "paper": the route cost of Alcaraz et al. (2022),
    # pallets delivered late (service finished after the window) + rest reductions + driving extensions.
    objective: str = "usd"

    def with_(self, **kw) -> "EnvConfig":
        return replace(self, **kw)
