"""Baseline policies. A policy is any callable `policy(sim, state) -> action`."""
from __future__ import annotations

import math

import numpy as np

from .sim import ARRIVED, BREAK, DRIVE0, ENROUTE, READY, SERVE, Simulator, State


def fastest_road(sim: Simulator, s: State) -> int:
    roads = sim.inst.legs[s.stop]
    return int(np.argmin([r.mean_time for r in roads]))


def _serve_or_rest_while_waiting(sim: Simulator, s: State, rest_h: float, rest_when_waiting: bool) -> int:
    """At a stop: if the window opens later than a full rest and we have been
    up for a while, sleep through the wait (Goel & Kok's normal form)."""
    wait = sim.inst.stops[s.stop].tw_open - s.t
    if rest_when_waiting and wait >= rest_h and s.window_since_rest > 2.0:
        return sim.rest_action(rest_h)
    return SERVE


class RegulationDriver:
    """Drives as much as the active rule set allows on the fastest road, takes the
    break when only the break clock binds, otherwise the minimum qualifying rest.
    In the 'none' environment this driver never rests."""

    def __init__(self, rest_when_waiting: bool = True, use_reduced_rest: bool = True, use_extension: bool = True):
        self.rest_when_waiting = rest_when_waiting
        self.use_reduced_rest = use_reduced_rest
        self.use_extension = use_extension

    def __call__(self, sim: Simulator, s: State) -> int:
        r = sim.rules
        if s.phase == ARRIVED:
            return _serve_or_rest_while_waiting(sim, s, r.min_rest, self.rest_when_waiting)
        at_extension = (not self.use_extension and r.extended_drive is not None and not s.ext_today
                        and s.drive_since_rest >= r.max_drive - 1e-6)
        if sim.can_drive(s) and not at_extension:
            return fastest_road(sim, s) if s.phase == READY else DRIVE0
        # daily driving limit that actually applies now: the extended one only if an extension is
        # in use today or still available and this driver uses extensions
        lim = r.max_drive
        if (r.extended_drive is not None and self.use_extension and (s.ext_today or s.ext_left > 0)):
            lim = r.extended_drive
        # break only if the break clock is the sole reason we cannot drive; if the daily limit or the
        # duty window is also exhausted, a break is wasted time and the daily rest is due
        only_break = (r.break_after is not None and s.drive_since_break >= r.break_after - 1e-6
                      and (lim is None or s.drive_since_rest < lim - 0.05)
                      and (r.window is None or s.window_since_rest < r.window - 0.05))
        if only_break:
            return BREAK
        if self.use_reduced_rest and r.reduced_rest is not None and s.red_left > 0:
            return sim.rest_action(r.reduced_rest)
        return sim.rest_action(r.min_rest)


class FixedRestDriver:
    """Rests `rest_h` hours at the first decision point after `every_h` hours of
    driving since the last rest; optional `break_every` driving hours -> break.
    every_h = inf gives the never-rest driver. Respects masks if rules are active."""

    def __init__(self, every_h: float, rest_h: float = 10.0, break_every: float | None = None,
                 rest_when_waiting: bool = True):
        self.every_h, self.rest_h, self.break_every = every_h, rest_h, break_every
        self.rest_when_waiting = rest_when_waiting

    def __call__(self, sim: Simulator, s: State) -> int:
        if s.phase == ARRIVED:
            return _serve_or_rest_while_waiting(sim, s, self.rest_h, self.rest_when_waiting)
        if s.drive_since_rest >= self.every_h - 1e-6 or not sim.can_drive(s):
            if not sim.can_drive(s) and sim.rules.break_after is not None \
                    and s.drive_since_break >= sim.rules.break_after - 1e-6 \
                    and s.drive_since_rest < self.every_h - 1e-6:
                return BREAK
            return sim.rest_action(self.rest_h)
        if self.break_every is not None and s.drive_since_break >= self.break_every - 1e-6:
            return BREAK
        return fastest_road(sim, s) if s.phase == READY else DRIVE0


class RandomLegal:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def __call__(self, sim: Simulator, s: State) -> int:
        return int(self.rng.choice(sim.legal_actions(s)))
