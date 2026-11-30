"""Phase B tools shared by every sequencing method.

* surrogate_cost(): one run of the rule-based driver with all noise at its mean.
  Deterministic and about 1-2 ms, used as the training signal and search objective.
* stochastic_cost(): mean over paired noise seeds; the final evaluation metric.
* HOSClock: a cheap closed-form schedule (drive, mandatory breaks and rests at mean
  speed) used by the learned models for arrival-time features and the PIP-style mask.
* Baselines: window order, nearest neighbour, local search (2-opt + relocate), and
  one-step rollout over the window-order heuristic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import EnvConfig
from .policies import FixedRestDriver, RegulationDriver
from .rules import RULESETS
from .sequencing import SeqInstance, by_window, nearest_neighbour
from .sim import DONE, Noise, Simulator, run_episode, sample_noise

Order = tuple[int, ...]


def _driver(rules: str):
    return FixedRestDriver(8) if rules == "none" else RegulationDriver()


def surrogate_cost(si: SeqInstance, order: Order, rules: str = "us") -> float:
    sim = Simulator(si.to_instance(tuple(order)), EnvConfig(rules=rules))
    s, pol, z = sim.reset(), _driver(rules), Noise()
    while s.phase != DONE:
        s, _ = sim.step(s, pol(sim, s), z)
    return s.cost


def stochastic_cost(si: SeqInstance, order: Order, rules: str = "us", runs: int = 16, seed: int = 0) -> dict:
    sim = Simulator(si.to_instance(tuple(order)), EnvConfig(rules=rules))
    out = dict(cost=0.0, exp_acc=0.0, late_h=0.0, truncated=0.0)
    for k in range(runs):
        s, _ = run_episode(sim, _driver(rules), np.random.default_rng([seed, k]))
        out["cost"] += s.cost; out["exp_acc"] += s.exp_accidents
        out["late_h"] += s.late_hours; out["truncated"] += s.truncated
    return {k: v / runs for k, v in out.items()}


# ------------------------------------------------------------------ HOS clock
@dataclass
class HOSClock:
    """Closed-form driving schedule at mean speed on road 0 (no fatigue, no noise)."""
    t: float
    drive: float = 0.0
    window: float = 0.0
    since_break: float = 0.0

    def copy(self) -> "HOSClock":
        return HOSClock(self.t, self.drive, self.window, self.since_break)

    def drive_for(self, hours: float, rules: str) -> None:
        r = RULESETS[rules]
        max_drive = r.max_drive if r.max_drive is not None else 8.0     # "none": the fixed-8 h driver
        window = r.window if r.window is not None else math.inf
        brk = r.break_after if r.break_after is not None else math.inf
        rest = r.min_rest
        left = hours
        while left > 1e-9:
            can = min(max_drive - self.drive, window - self.window, brk - self.since_break)
            if can <= 1e-9:
                if self.since_break >= brk - 1e-9 and self.drive < max_drive - 1e-9 and self.window < window - 1e-9:
                    self.t += r.break_len; self.window += r.break_len; self.since_break = 0.0
                else:
                    self.t += rest; self.drive = self.window = self.since_break = 0.0
                continue
            d = min(can, left)
            self.t += d; self.drive += d; self.window += d; self.since_break += d; left -= d

    def visit(self, si: SeqInstance, frm: int, to: int, rules: str) -> float:
        """Drive frm -> to, wait for the window, serve. Returns the arrival time."""
        self.drive_for(si.roads(frm, to)[0].mean_time, rules)
        arrive = self.t
        wait = max(0.0, si.tw[to][0] - self.t)
        self.t += wait + si.service[to]
        self.window += wait + si.service[to]
        if wait > 0:
            self.since_break = 0.0
        return arrive


def start_clock(si: SeqInstance) -> HOSClock:
    return HOSClock(si.departure + si.service[0], window=si.service[0])


# ------------------------------------------------------------------ baselines
def local_search(si: SeqInstance, order: Order, rules: str = "us", max_evals: int = 5000,
                 cache: dict | None = None) -> tuple[Order, float, int]:
    """Best-improvement 2-opt + relocate on the surrogate until a local optimum."""
    cache = {} if cache is None else cache

    def f(o):
        if o not in cache:
            cache[o] = surrogate_cost(si, o, rules)
        return cache[o]

    cur, best, evals = tuple(order), f(tuple(order)), 1
    n = len(cur)
    while evals < max_evals:
        cands = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                cands.append(cur[:i] + cur[i:j + 1][::-1] + cur[j + 1:])
        for i in range(n):
            rest = cur[:i] + cur[i + 1:]
            for j in range(n):
                if j != i:
                    cands.append(rest[:j] + (cur[i],) + rest[j:])
        scored = [(f(c), c) for c in set(cands)]
        evals += len(scored)
        c_best, o_best = min(scored)
        if c_best >= best - 1e-6:
            break
        cur, best = o_best, c_best
    return cur, best, evals


def rollout_order(si: SeqInstance, rules: str = "us") -> tuple[Order, float]:
    """One-step rollout (Bertsekas) over the window-order heuristic: at each position,
    try every remaining stop next, complete the route by window order, keep the best."""
    left, prefix = set(range(1, si.n + 1)), ()
    best_c = math.inf
    while left:
        best = None
        for j in left:
            rest = sorted(left - {j}, key=lambda k: si.tw[k])
            c = surrogate_cost(si, prefix + (j, *rest), rules)
            if best is None or c < best[0]:
                best = (c, j)
        best_c, j = best
        prefix += (j,)
        left.remove(j)
    return prefix, best_c


BASELINES = {
    "window_order": lambda si, rules: by_window(si),
    "nearest_neighbour": lambda si, rules: nearest_neighbour(si),
    "window_order+LS": lambda si, rules: local_search(si, by_window(si), rules)[0],
    "rollout(window_order)": lambda si, rules: rollout_order(si, rules)[0],
}


# ------------------------------------------------------------------ PyVRP (HGS) baseline
def leg_duration(si: SeqInstance, i: int, j: int, rules: str) -> float:
    """Hours to drive i -> j for a driver who starts the leg fresh, including the breaks and
    rests the rules force within the leg (the 'HOS-inflated' travel time)."""
    c = HOSClock(0.0)
    c.drive_for(si.roads(i, j)[0].mean_time, rules)
    return c.t


def pyvrp_order(si: SeqInstance, rules: str = "us", seconds: float = 1.0, seed: int = 0) -> Order:
    """Hybrid genetic search (PyVRP, Wouda et al. 2024) on a single-truck open VRPTW.

    PyVRP has no hours-of-service rules, so each leg's duration is its HOS-inflated
    driving time from a fresh clock; rests that span several legs are not seen. The
    objective is $0.6/km + $40/h (one unit = $1/3), as in the simulator. Windows are hard
    in PyVRP (violations are penalised during the search), soft in our simulator."""
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime

    m = Model()
    locs = [m.add_location(float(x), float(y)) for x, y in si.xy]
    depot = m.add_depot(locs[0])
    for k in range(1, si.n + 1):
        lo, hi = si.tw[k]
        m.add_client(locs[k], service_duration=round(60 * si.service[k]),
                     tw_early=max(0, round(60 * (lo - si.departure - si.service[0]))),
                     tw_late=max(0, round(60 * (hi - si.departure - si.service[0]))))
    m.add_vehicle_type(1, start_depot=depot, end_depot=depot, unit_distance_cost=1, unit_duration_cost=2)
    for i in range(si.n + 1):
        for j in range(si.n + 1):
            if i == j:
                continue
            if j == 0:                                  # open route: returning is free
                m.add_edge(locs[i], locs[j], distance=0, duration=0)
            else:
                m.add_edge(locs[i], locs[j], distance=round(1.8 * si.roads(i, j)[0].km),
                           duration=round(60 * leg_duration(si, i, j, rules)))
    res = m.solve(stop=MaxRuntime(seconds), seed=seed, display=False)
    # clients were added for locations 1..n in order, so client idx c is location c + 1
    order = tuple(int(a.idx) + 1 for r in res.best.routes() for a in r if a.is_client())
    assert sorted(order) == list(range(1, si.n + 1)), order
    return order


BASELINES["PyVRP (HGS, 1 s)"] = lambda si, rules: pyvrp_order(si, rules, 1.0)
