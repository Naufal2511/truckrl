"""Phase B network inputs and route moves, without PyTorch.

Shared by the trained models (truckrl/seq_models.py, PyTorch) and their numpy port (truckrl/seq_numpy.py),
so both see exactly the same features.
"""
from __future__ import annotations

import math

import numpy as np

from .sequencing import SeqInstance
from .seq_tools import start_clock

T_SCALE = 72.0


# ------------------------------------------------------------------ features
def static_features(si: SeqInstance, aug: int = 0, side: float = 1400.0) -> np.ndarray:
    xy = si.xy / side
    x, y = xy[:, 0], xy[:, 1]
    sym = [(x, y), (y, x), (1 - x, y), (y, 1 - x), (x, 1 - y), (1 - y, x), (1 - x, 1 - y), (1 - y, 1 - x)][aug]
    f = np.zeros((si.n + 1, 6), dtype=np.float32)
    f[:, 0], f[:, 1] = sym
    for k in range(si.n + 1):
        lo, hi = si.tw[k]
        f[k, 2] = (lo - si.departure) / T_SCALE
        f[k, 3] = min((hi - si.departure) / T_SCALE, 3.0) if math.isfinite(hi) else 3.0
        f[k, 4] = si.service[k] / 2.0
    f[0, 5] = 1.0
    return f


# ------------------------------------------------------------------ construction state
class Build:
    """One partial route under construction (python-side state for one rollout)."""

    def __init__(self, si: SeqInstance, rules: str):
        self.si, self.rules = si, rules
        self.clock, self.cur = start_clock(si), 0
        self.left, self.order = set(range(1, si.n + 1)), []

    def step(self, j: int):
        self.clock.visit(self.si, self.cur, j, self.rules)
        self.cur = j
        self.left.discard(j)
        self.order.append(j)

    def dyn(self, pip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-node dynamic features (N, 4), global features (5,), and the feasibility mask."""
        si, n = self.si, self.si.n
        f = np.zeros((n + 1, 4), dtype=np.float32)
        after = {}
        for j in self.left:
            c = self.clock.copy()
            arr = c.visit(si, self.cur, j, self.rules)
            after[j] = c
            f[j, 0] = np.clip((si.tw[j][1] - arr) / 24.0, -3, 3) if math.isfinite(si.tw[j][1]) else 3.0
            f[j, 1] = np.clip((si.tw[j][0] - arr) / 24.0, -3, 3)
            f[j, 2] = si.roads(self.cur, j)[0].mean_time / 11.0
            f[j, 3] = 1.0
        mask = np.zeros(n + 1, dtype=bool)
        for j in self.left:
            mask[j] = True
        if pip and len(self.left) > 1:
            ok = mask.copy()
            for j in self.left:
                for k in self.left - {j}:
                    c = after[j].copy()
                    if c.visit(si, j, k, self.rules) > si.tw[k][1]:
                        ok[j] = False
                        break
            if ok.any():                         # soft windows: if every move dooms a stop, allow all
                mask = ok
        c = self.clock
        g = np.array([(c.t - si.departure) / T_SCALE, c.drive / 11.0, c.window / 14.0,
                      c.since_break / 8.0, len(self.left) / n], dtype=np.float32)
        return f, g, mask


# ------------------------------------------------------------------ improvement moves
def moves(n: int) -> list[tuple[int, int, int]]:
    """(kind, i, j): kind 0 = 2-opt reverse positions i..j, kind 1 = relocate position i to j."""
    m = [(0, i, j) for i in range(n - 1) for j in range(i + 1, n)]
    m += [(1, i, j) for i in range(n) for j in range(n) if j != i]
    return m


def apply_move(order: tuple, mv) -> tuple:
    kind, i, j = mv
    if kind == 0:
        return order[:i] + order[i:j + 1][::-1] + order[j + 1:]
    rest = order[:i] + order[i + 1:]
    return rest[:j] + (order[i],) + rest[j:]


def tour_features(si: SeqInstance, order: tuple, rules: str) -> np.ndarray:
    """Per-node features of the current route (N, 4): position, lateness, slack, wait."""
    f = np.zeros((si.n + 1, 4), dtype=np.float32)
    c, prev = start_clock(si), 0
    for p, k in enumerate(order):
        arr = c.visit(si, prev, k, rules)
        lo, hi = si.tw[k]
        f[k, 0] = (p + 1) / si.n
        f[k, 1] = np.clip(max(0.0, arr - hi) / 24.0, 0, 3)
        f[k, 2] = np.clip((hi - arr) / 24.0, -3, 3)
        f[k, 3] = np.clip(max(0.0, lo - arr) / 24.0, 0, 3)
        prev = k
    return f
