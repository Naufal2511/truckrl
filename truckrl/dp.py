"""Exact dynamic programming on a discretised (aggregated) version of the simulator.

Continuous state variables (time, fatigue, regulation clocks, position inside a
segment) are snapped to a grid; speed and service-time noise are replaced by
3-point Gauss-Hermite quadrature; the crash cost enters through its expectation
(C_A * p) and the crash *delay* is ignored (p is ~1e-3 per segment). Because
every action advances time, the problem is acyclic and a memoised expectimax
over reachable grid states solves it exactly for the aggregated model.

The resulting greedy policy is then evaluated in the full stochastic simulator,
which is the reference "optimal" policy for RQ2.
"""
from __future__ import annotations

import math
import sys
import threading
from dataclasses import dataclass

from .sim import DONE, DRIVE0, DRIVE1, SERVE, Noise, Simulator, State

_GH_NODES = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
_GH_W = (1 / 6, 2 / 3, 1 / 6)


@dataclass(frozen=True)
class Grid:
    dt: float = 0.25      # hours
    dF: float = 0.02
    dclock: float = 0.25  # hours
    dkm: float = 5.0


def _snap(x: float, d: float) -> float:
    return round(x / d) * d


class DPSolver:
    def __init__(self, sim: Simulator, grid: Grid = Grid()):
        self.sim, self.grid = sim, grid
        self.V: dict[tuple, float] = {}
        self._busy: set[tuple] = set()
        self.n_expanded = 0

    def snap(self, s: State) -> tuple[tuple, State]:
        g = self.grid
        r = State(t=_snap(s.t, g.dt), stop=s.stop, phase=s.phase, F=_snap(s.F, g.dF), road=s.road,
                  seg=s.seg, seg_km_left=_snap(s.seg_km_left, g.dkm),
                  drive_since_rest=_snap(s.drive_since_rest, g.dclock),
                  window_since_rest=_snap(s.window_since_rest, g.dclock),
                  drive_since_break=_snap(s.drive_since_break, g.dclock),
                  nondrive_streak=min(_snap(s.nondrive_streak, g.dclock), 1.0),
                  ext_left=s.ext_left, red_left=s.red_left, ext_today=s.ext_today)
        # The grid point starts with zeroed accounting. Without this, step() would return the whole
        # pending lateness of every unserved late stop (a level) at every step instead of its increment,
        # charging lateness again at each decision once a window has closed.
        self.sim.refresh_cost(r)
        if self.sim.rules.name == "none":       # clocks do not affect dynamics without rules
            key = (r.stop, r.phase, r.road, r.seg, r.seg_km_left, r.t, r.F)
        else:
            key = (r.stop, r.phase, r.road, r.seg, r.seg_km_left, r.t, r.F, r.drive_since_rest,
                   r.window_since_rest, r.drive_since_break, r.nondrive_streak, r.ext_left,
                   r.red_left, r.ext_today)
        return key, r

    def _noises(self, a: int):
        if a in (DRIVE0, DRIVE1):
            return [(w, Noise(z_speed=z)) for z, w in zip(_GH_NODES, _GH_W)]
        if a == SERVE:
            return [(w, Noise(z_service=z)) for z, w in zip(_GH_NODES, _GH_W)]
        return [(1.0, Noise())]

    def q(self, rep: State, a: int) -> float:
        tot = 0.0
        for w, nz in self._noises(a):
            s1, c = self.sim.step(rep, a, nz)
            tot += w * (c + self.value(s1))
        return tot

    def value(self, s: State) -> float:
        if s.phase == DONE:
            return 0.0
        key, rep = self.snap(s)
        v = self.V.get(key)
        if v is not None:
            return v
        if key in self._busy:              # snapping produced a cycle: forbid this branch
            return math.inf
        self._busy.add(key)
        self.n_expanded += 1
        v = min(self.q(rep, a) for a in self.sim.legal_actions(rep))
        self._busy.discard(key)
        self.V[key] = v
        return v

    def solve(self) -> float:
        """Value of the initial state. Runs in a thread with a large stack."""
        out = {}
        sys.setrecursionlimit(1_000_000)
        threading.stack_size(512 * 1024 * 1024)
        th = threading.Thread(target=lambda: out.setdefault("v", self.value(self.sim.reset())))
        th.start()
        th.join()
        return out["v"]


class DPPolicy:
    """Greedy one-step policy w.r.t. the DP values (states off-grid are snapped)."""

    def __init__(self, solver: DPSolver):
        self.solver = solver

    def __call__(self, sim: Simulator, s: State) -> int:
        legal = sim.legal_actions(s)
        if len(legal) == 1:
            return legal[0]
        _, rep = self.solver.snap(s)
        qs = {a: self.solver.q(rep, a) for a in legal}
        return min(qs, key=qs.get)
