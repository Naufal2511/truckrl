"""Route instances: an ordered sequence of stops with time windows, and between
each pair of consecutive stops one or more alternative roads. Each road is a
sequence of segments that end at a rest area (a decision point).

Two sources:
  * make_instance(): synthetic instances (the 10-20 node networks of the proposal)
  * load_alcaraz_route(): the 19 real routes shipped with Alcaraz et al. (2022)
"""
from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Segment:
    km: float
    speed: float          # mean speed, km/h
    lit: bool             # road lighting
    risk: float = 1.0     # road-type crash multiplier (rural two-lane > interstate)


@dataclass(frozen=True)
class Road:
    name: str
    segments: tuple[Segment, ...]

    @property
    def km(self) -> float:
        return sum(s.km for s in self.segments)

    @property
    def mean_time(self) -> float:
        return sum(s.km / s.speed for s in self.segments)


@dataclass(frozen=True)
class Stop:
    name: str
    tw_open: float        # absolute hours since midnight of day 0
    tw_close: float
    service: float        # mean service (loading/unloading) time
    pallets: float = 0.0  # pallets delivered here (Alcaraz routes; used by the paper objective)


@dataclass(frozen=True)
class Instance:
    stops: tuple[Stop, ...]              # stops[0] is the origin (loading)
    legs: tuple[tuple[Road, ...], ...]   # legs[i]: roads from stops[i] to stops[i+1]
    departure: float
    name: str = "instance"

    @property
    def n_nodes(self) -> int:
        """Stops plus intermediate rest areas."""
        return len(self.stops) + sum(len(r.segments) - 1 for leg in self.legs for r in leg)


def _split(km: float, every: float, speed: float, lit_p: float, risk: float,
           rng: np.random.Generator) -> tuple[Segment, ...]:
    n = max(1, round(km / every))
    seg_km = km / n
    segs = []
    for i in range(n):
        urban = i == 0 or i == n - 1          # segments touching a city are lit
        lit = bool(urban or rng.random() < lit_p)
        segs.append(Segment(seg_km, speed, lit, risk))
    return tuple(segs)


def make_instance(rng: np.random.Generator, n_deliveries: int = 4,
                  leg_km: tuple[float, float] = (250.0, 850.0),
                  alt_roads: bool = True, tw_width: tuple[float, float] = (3.0, 8.0),
                  slack: tuple[float, float] = (0.0, 6.0), name: str = "synthetic") -> Instance:
    """Synthetic route. Road 0 is an interstate (longer, lit more often, safer);
    road 1 is a rural highway (shorter and faster, mostly unlit, riskier).

    Time windows are built around a reference schedule in which the driver uses
    road 0 at mean speed and follows US HOS rules, plus random slack, so every
    instance is feasible under US rules on average."""
    departure = float(rng.uniform(5.0, 9.0))
    stops = [Stop("origin", departure, math.inf, 1.0)]
    legs = []
    for i in range(n_deliveries):
        L = float(rng.uniform(*leg_km))
        a = Road("interstate", _split(L, 110.0, 95.0, 0.35, 1.0, rng))
        roads = [a]
        if alt_roads:
            roads.append(Road("rural", _split(L * rng.uniform(0.72, 0.85), 90.0, 85.0, 0.05, 1.6, rng)))
        legs.append(tuple(roads))
        stops.append(Stop(f"c{i + 1}", 0.0, 0.0, float(rng.uniform(0.5, 2.0))))
    stops = _reference_windows(stops, legs, departure, rng, tw_width, slack)
    return Instance(tuple(stops), tuple(legs), departure, name)


def _reference_windows(stops: list[Stop], legs: list[tuple[Road, ...]], departure: float,
                       rng: np.random.Generator, tw_width: tuple[float, float],
                       slack: tuple[float, float]) -> list[Stop]:
    """Time windows around a reference schedule: road 0 at mean speed under US HOS
    rules, plus random slack, so the instance is feasible under US rules on average."""
    stops = list(stops)
    t = departure + stops[0].service
    drive, window, since_break = 0.0, stops[0].service, 0.0
    for i, leg in enumerate(legs):
        remaining = leg[0].mean_time
        while remaining > 1e-9:
            can = min(11.0 - drive, 14.0 - window, 8.0 - since_break)
            if can <= 1e-9:
                if since_break >= 8.0 - 1e-9 and drive < 11.0 - 1e-9 and window < 14.0 - 1e-9:
                    t += 0.5; window += 0.5; since_break = 0.0
                else:
                    t += 10.0; drive = window = since_break = 0.0
                continue
            d = min(can, remaining)
            t += d; drive += d; window += d; since_break += d; remaining -= d
        arrive = t + float(rng.uniform(*slack))
        width = float(rng.uniform(*tw_width))
        open_ = arrive - float(rng.uniform(0.0, 0.5)) * width
        s = stops[i + 1]
        stops[i + 1] = Stop(s.name, open_, open_ + width, s.service)
        t = max(t, open_) + s.service
        window += s.service
    return stops


US_ROUTES = Path(__file__).resolve().parents[1] / "data" / "us_routes.json"


def load_us_routes(path: str | Path = US_ROUTES, split: str | None = None) -> list[dict]:
    """Raw US routes built by scripts/build_us_routes.py (FAF5 lanes, OSRM roads, NTAD rest areas).
    `split` = "train" / "test" / None (all)."""
    routes = json.loads(Path(path).read_text())["routes"]
    return [r for r in routes if split is None or r["split"] == split]


def us_route_instance(route: dict, rng: np.random.Generator | None = None, alt_roads: bool = True,
                      tw_width: tuple[float, float] = (3.0, 8.0),
                      slack: tuple[float, float] = (0.0, 6.0)) -> Instance:
    """Turn one US route into an Instance. Geography is fixed by the route; departure,
    service times and time windows are sampled as in make_instance() (seeded by the
    route id unless `rng` is given)."""
    rng = rng or np.random.default_rng(route["id"])
    departure = float(rng.uniform(5.0, 9.0))
    st = route["stops"]
    stops = [Stop(st[0]["name"], departure, math.inf, 1.0)]
    stops += [Stop(s["name"], 0.0, 0.0, float(rng.uniform(0.5, 2.0))) for s in st[1:]]
    legs = []
    for leg in route["legs"]:
        roads = leg if alt_roads else leg[:1]
        legs.append(tuple(Road(r["name"], tuple(Segment(s["km"], s["speed"], s["lit"], s["risk"])
                                                for s in r["segments"])) for r in roads))
    stops = _reference_windows(stops, legs, departure, rng, tw_width, slack)
    return Instance(tuple(stops), tuple(legs), departure, route["name"])


DEFAULT_MIX = {"us": 0.4, "synth": 0.3, "long": 0.3}


def parse_mix(spec: str) -> dict[str, float]:
    """'us=0.4,synth=0.3,long=0.3' -> weights normalised to sum to 1."""
    mix = {}
    for part in spec.split(","):
        kind, w = part.split("=")
        if kind not in DEFAULT_MIX:
            raise ValueError(f"unknown instance kind {kind!r} (expected one of {list(DEFAULT_MIX)})")
        mix[kind] = float(w)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mix weights must sum to a positive number")
    return {k: w / total for k, w in mix.items() if w > 0}


def mixed_instance_fn(mix: dict[str, float] | None = None, routes: list[dict] | None = None,
                      synth_deliveries: tuple[int, int] = (2, 8),
                      long_deliveries: tuple[int, int] = (5, 9),
                      long_leg_km: tuple[float, float] = (300.0, 900.0)):
    """Training-instance sampler that draws a different kind of trip each episode:

      us     one of the US *training* routes (fixed geography), with departure, service
             times and time windows resampled every episode
      synth  synthetic trip with a random number of deliveries in `synth_deliveries`
      long   long synthetic trip shaped like the Alcaraz routes (4-8k km, 5-9 deliveries)

    The US test routes and the Alcaraz routes are never drawn, so they stay held out.
    Returns `fn(rng) -> Instance` for TruckEnv(instance_fn=...)."""
    mix = dict(mix or DEFAULT_MIX)
    if "us" in mix:
        routes = routes if routes is not None else load_us_routes(split="train")
        if not routes:
            raise ValueError("no US training routes: run scripts/build_us_routes.py or drop 'us' from the mix")
    kinds, probs = list(mix), np.array(list(mix.values()))

    def fn(rng: np.random.Generator) -> Instance:
        kind = kinds[int(rng.choice(len(kinds), p=probs))]
        if kind == "us":
            return us_route_instance(routes[int(rng.integers(len(routes)))], rng=rng)
        if kind == "synth":
            n = int(rng.integers(synth_deliveries[0], synth_deliveries[1] + 1))
            return make_instance(rng, n_deliveries=n, name=f"synth{n}")
        n = int(rng.integers(long_deliveries[0], long_deliveries[1] + 1))
        return make_instance(rng, n_deliveries=n, leg_km=long_leg_km, name=f"long{n}")

    return fn


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """The Alcaraz route files only contain numpy arrays and floats; refuse anything else."""
    _ALLOWED = {"_reconstruct", "dtype", "ndarray", "scalar"}

    def find_class(self, module, name):
        if module.startswith("numpy") and name in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_alcaraz_route(route_id: int, routes_dir: str | Path = "external/mbrl-route/routes",
                       rng: np.random.Generator | None = None, alt_roads: bool = True,
                       speed: float = 80.0) -> Instance:
    """Convert one of the 19 real routes of Alcaraz et al. (2022) into an Instance.

    Their data gives the stop sequence, time windows (absolute hours), mean service
    times and leg distances. It has no road alternatives or lighting, so those are
    generated synthetically (seeded)."""
    rng = rng or np.random.default_rng(route_id)
    with open(Path(routes_dir) / f"route{route_id}.pickle", "rb") as f:
        d = _NumpyOnlyUnpickler(f).load()
    path, tw, s_times, dists, dep = d[0], d[1], d[2], d[3], float(d[4])
    names = [str(n) for n in d[7]]
    demands = d[5]                         # tenths of pallets; deliveries are positive in the file
    stops = []
    for k in range(len(path)):
        lo, hi = float(tw[k][0]), float(tw[k][1])
        if k == 0:
            lo = dep
        stops.append(Stop(names[k], lo, hi, float(s_times[k]), max(float(demands[k]), 0.0) / 10.0))
    legs = []
    for k, km in enumerate(dists):
        km = float(km)
        roads = [Road("main", _split(km, 110.0, speed, 0.35, 1.0, rng))]
        if alt_roads:
            roads.append(Road("alt", _split(km * rng.uniform(0.8, 0.9), 90.0, speed * 0.92, 0.05, 1.6, rng)))
        legs.append(tuple(roads))
    return Instance(tuple(stops), tuple(legs), dep, f"alcaraz-{route_id}")
