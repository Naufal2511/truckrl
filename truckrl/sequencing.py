"""Phase B: stop-sequencing instances (the planner also chooses the visiting order).

A SeqInstance is a depot plus n customers at fixed coordinates, each with a time window
and a service time. For any visiting order, `to_instance(order)` builds an ordinary
fixed-order Instance that the existing simulator and drivers run unchanged. The two
roads between each pair of locations (interstate / rural, as in make_instance) are
seeded by the pair, so a leg looks the same in every order that uses it.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .instance import Instance, Road, Stop, _reference_windows, _split

CIRCUITY = 1.2          # road km per straight-line km


@dataclass(frozen=True)
class SeqInstance:
    xy: np.ndarray                   # (n+1, 2) km; row 0 is the depot
    service: tuple[float, ...]       # per location (depot = loading)
    tw: tuple[tuple[float, float], ...]
    departure: float
    seed: int
    name: str = "seq"

    @property
    def n(self) -> int:
        return len(self.xy) - 1

    def km(self, i: int, j: int) -> float:
        return float(np.linalg.norm(self.xy[i] - self.xy[j])) * CIRCUITY

    def roads(self, i: int, j: int) -> tuple[Road, Road]:
        rng = np.random.default_rng([self.seed, min(i, j), max(i, j)])
        L = max(self.km(i, j), 30.0)
        a = Road("interstate", _split(L, 110.0, 95.0, 0.35, 1.0, rng))
        b = Road("rural", _split(L * rng.uniform(0.72, 0.85), 90.0, 85.0, 0.05, 1.6, rng))
        return a, b

    def to_instance(self, order: tuple[int, ...]) -> Instance:
        path = (0, *order)
        stops = [Stop("depot", self.departure, math.inf, self.service[0])]
        stops += [Stop(f"c{k}", *self.tw[k], self.service[k]) for k in order]
        legs = tuple(self.roads(a, b) for a, b in zip(path, path[1:]))
        return Instance(tuple(stops), legs, self.departure, f"{self.name}:{'-'.join(map(str, order))}")

    def route_km(self, order: tuple[int, ...]) -> float:
        path = (0, *order)
        return sum(self.roads(a, b)[0].km for a, b in zip(path, path[1:]))


def make_seq_instance(rng: np.random.Generator, n: int = 6, side_km: float = 1400.0,
                      tw_width: tuple[float, float] = (12.0, 36.0), slack: tuple[float, float] = (0.0, 12.0),
                      seed: int | None = None, name: str = "seq", tw_mode: str = "independent") -> SeqInstance:
    """Customers uniform in a side_km square, depot at a random point.

    tw_mode="independent" (default): each window opens at a uniform time between the
    earliest possible arrival (direct drive from the depot) and the end of a nearest-
    neighbour reference schedule (US HOS rules on road 0) plus slack. No order is
    embedded in the windows, so distance and timing genuinely trade off.
    tw_mode="reference": windows around the schedule of one random order (as in
    make_instance); window ordering then recovers that order and is trivially optimal."""
    seed = int(rng.integers(2**31)) if seed is None else seed
    xy = rng.uniform(0.0, side_km, size=(n + 1, 2))
    departure = float(rng.uniform(5.0, 9.0))
    service = (1.0, *[float(rng.uniform(0.5, 2.0)) for _ in range(n)])
    open_tw = tuple((0.0, math.inf) for _ in range(n + 1))
    tmp = SeqInstance(xy, service, open_tw, departure, seed, name)
    ref = tuple(int(k) + 1 for k in rng.permutation(n)) if tw_mode == "reference" else nearest_neighbour(tmp)
    inst = tmp.to_instance(ref)
    stops = _reference_windows(list(inst.stops), list(inst.legs), departure, rng, tw_width, slack)
    tw = [(departure, math.inf)] + [None] * n
    if tw_mode == "reference":
        for k, st in zip(ref, stops[1:]):
            tw[k] = (st.tw_open, st.tw_close)
    else:
        end = stops[-1].tw_close
        for k in range(1, n + 1):
            earliest = departure + service[0] + tmp.roads(0, k)[0].mean_time
            open_ = float(rng.uniform(earliest, max(earliest, end)))
            tw[k] = (open_, open_ + float(rng.uniform(*tw_width)))
    return SeqInstance(xy, service, tuple(tw), departure, seed, name)


def all_orders(n: int):
    return itertools.permutations(range(1, n + 1))


def nearest_neighbour(si: SeqInstance) -> tuple[int, ...]:
    left, cur, order = set(range(1, si.n + 1)), 0, []
    while left:
        cur = min(left, key=lambda j: si.km(cur, j))
        order.append(cur)
        left.remove(cur)
    return tuple(order)


def by_window(si: SeqInstance) -> tuple[int, ...]:
    """Visit in order of window opening (ties by closing)."""
    return tuple(sorted(range(1, si.n + 1), key=lambda k: si.tw[k]))
