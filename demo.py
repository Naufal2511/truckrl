#!/usr/bin/env python
"""Interactive demo of both phases of the project, as a local web app.

Phase A (http://127.0.0.1:8765/): three drivers on the same trip with the same travel-time luck, on a map.
Phase B (http://127.0.0.1:8765/phaseb): the planner also chooses the delivery order; every routing method of
the report (simple rules, PyVRP, local search, the learned POMO+PIP / CaR / NeuOpt networks, learned starts +
local search, the exact optimum) runs live on a held-out instance, and each order is driven by the US driver.

    python demo.py                              # local app at http://127.0.0.1:8765 (opens the browser):
                                                #   pick a route, the rules, the crash model, the crash cost,
                                                #   the luck and the number of repeats, then Run
    python demo.py --phaseb                     # open on the Phase B page (pick 7, 10 or 15 deliveries and
                                                #   one of 30 held-out instances, then Run)
    python demo.py --phaseb --n 10 --instance 4 --out phaseb.html   # one Phase B instance as a page, no server
    python demo.py --route us:14 --rules eu     # start from another scenario
    python demo.py --route trip:3               # a held-out synthetic trip (no map: it has no geography)
    python demo.py --out demo.html              # write one scenario as a self-contained page instead (no server)
    python demo.py --route alcaraz:3 --rules eu --out alcaraz.html   # an Alcaraz et al. route (needs
                                                #   external/mbrl-route, see README)

For the chosen scenario it simulates the rule-following driver, our PPO policy and rollout, all with the same
random travel and unloading times, records what each one does (driving, breaks, rests, waiting, unloading),
its fatigue, crash risk and cost, and shows the three side by side: on an OpenStreetMap map for the US
freight routes, on a timeline, and in charts. It also repeats the trip --runs times with new travel-time luck
and shows the average differences with 95% confidence intervals, next to the report's results.

Routes: us:<id> are the 60 US freight routes of data/us_routes.json (FAF5 lanes, OSRM roads, NTAD rest areas;
ids 4, 9, 14, ..., 59 are held out from training), trip:<n> the held-out synthetic trips of the report.
The policies come from models/*.npz (the actor weights of the trained networks; numpy is enough to run them).
Synthetic trips use the fine-tuned PPO with rollout over it; real routes use the PPO trained on mixed trips
with rollout over the rule-following driver, as in the report. The map needs an internet connection for the
tiles (OpenStreetMap); everything else runs offline.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from truckrl.config import CostParams, EnvConfig, accident_preset  # noqa: E402
from truckrl.gym_env import FastPolicy  # noqa: E402
from truckrl.instance import load_alcaraz_route, load_us_routes, make_instance, us_route_instance  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import (ARRIVED, BREAK, DONE, DRIVE0, DRIVE1, ENROUTE, K_DRIVE, K_WORK, READY, REST0,  # noqa: E402
                         SERVE, Simulator, run_episode, sample_noise)

TEST_SEED0 = 10_000                     # the held-out synthetic trips of the report (E2)
N_TRIPS = 32
K_CRASH = 5                             # a work block that is the delay after a crash
RESULTS = ROOT / "results"
RULE_LABEL = {
    "none": "No hours-of-service rules",
    "us": "US rules: 11 h driving, 14 h duty window, 30-min break after 8 h, 10 h rest",
    "eu": "EU rules: 9 h driving (10 h twice a week), 45-min break after 4.5 h, 11 h rest (9 h three times)",
}
HAZARDS = {
    "combined": "Fatigue, night and road type (the model the policies were trained on)",
    "fatigue": "Fatigue only",
    "night": "Night only (fatigue does not matter)",
    "traffic": "Traffic only (riskiest in the afternoon rush)",
    "flat": "Flat: every hour of driving is equally risky",
}
CRASH_COSTS = [50_000, 200_000, 1_000_000, 5_000_000]
RUN_CHOICES = [0, 10, 30, 100]


@dataclass(frozen=True)
class Scenario:
    route: str = "us:4"         # us:<id>, trip:<n> or alcaraz:<id>
    rules: str = "us"
    hazard: str = "combined"
    crash: int = 200_000
    seed: int = 0
    runs: int = 30

    def check(self) -> "Scenario":
        src, _, rid = self.route.partition(":")
        if src not in ("us", "trip", "alcaraz") or not rid.isdigit():
            raise ValueError(f"route must look like us:4, trip:3 or alcaraz:3, not {self.route!r}")
        if src == "us" and int(rid) not in us_routes():
            raise ValueError(f"no US route {rid}; ids are 0..{max(us_routes())}")
        if self.rules not in RULE_LABEL:
            raise ValueError(f"rules must be one of {list(RULE_LABEL)}")
        if self.hazard not in HAZARDS:
            raise ValueError(f"hazard must be one of {list(HAZARDS)}")
        if not 1_000 <= self.crash <= 100_000_000:
            raise ValueError("crash cost must be between 1,000 and 100,000,000")
        if not 0 <= self.seed <= 10**9 or not 0 <= self.runs <= 500:
            raise ValueError("seed must be in 0..1e9 and runs in 0..500")
        return self

    @property
    def kind(self) -> str:
        return self.route.partition(":")[0]

    @property
    def rid(self) -> int:
        return int(self.route.partition(":")[2])

    def command(self) -> str:
        d = Scenario()
        parts = [f"--{k} {v}" for k, v in asdict(self).items() if v != getattr(d, k)]
        return " ".join(["python demo.py"] + parts)


# ------------------------------------------------------------------------------------------ setup
@lru_cache(maxsize=None)
def us_routes() -> dict:
    return {r["id"]: r for r in load_us_routes()}


@lru_cache(maxsize=None)
def us_geometry() -> dict:
    p = ROOT / "data" / "us_routes_geometry.json"
    return json.loads(p.read_text())["routes"] if p.exists() else {}


def place_name(raw: str) -> str:
    """'Jacksonville FL-GA  CFS Area (FL Part)' -> 'Jacksonville FL', 'Rest of KY' -> 'Rural KY'."""
    raw = re.sub(r"\s+", " ", raw.replace("CFS Area", "")).strip()
    if raw.startswith("Rest of "):
        return "Rural " + raw[8:]
    m = re.match(r"^(.*?) ([A-Z]{2})((?:-[A-Z]{2})*)(?: \(([A-Z]{2}) Part\))?$", raw)
    if not m:
        return raw
    city, first, _, part = m.groups()
    city = city.split("--")[0]
    return f"{city} ({part} side)" if part and part != first else f"{city} {first}"


def road_name(name: str, j: int) -> str:
    name = name.split(":", 1)[1].strip() if ":" in name else ""
    return name or ("the main road" if j == 0 else "the alternative road")


def config(sc: Scenario) -> EnvConfig:
    return EnvConfig(rules=sc.rules, accident=accident_preset(sc.hazard),
                     costs=replace(CostParams(), accident=float(sc.crash)))


def build_sim(sc: Scenario):
    """(simulator, trip description, is a real route)."""
    cfg = config(sc)
    if sc.kind == "us":
        r = us_routes()[sc.rid]
        names = [place_name(s["name"]) for s in r["stops"]]
        split = "held-out" if r["split"] == "test" else "training"
        return Simulator(us_route_instance(r), cfg), f"US freight route {sc.rid} ({split}): " + " → ".join(names), True
    if sc.kind == "alcaraz":
        d = ROOT / "external" / "mbrl-route" / "routes"
        if not d.exists():
            raise SystemExit("Alcaraz routes not found: clone https://github.com/jjalcaraz-upct/mbrl-route "
                             "into external/mbrl-route (see README)")
        return Simulator(load_alcaraz_route(sc.rid, routes_dir=d), cfg), f"Alcaraz et al. route {sc.rid} (Spain)", True
    inst = make_instance(np.random.default_rng(TEST_SEED0 + sc.rid), n_deliveries=3, name=f"test{sc.rid}")
    return Simulator(inst, cfg), f"Held-out synthetic trip {sc.rid}", False


def make_policies(rules: str, real: bool, k: int) -> dict:
    """The three drivers. k varies rollout's own random numbers between runs."""
    driver = FixedRestDriver(8.0) if rules == "none" else RegulationDriver()
    net = FastPolicy.load(ROOT / "models" / f"ppo_{'mixed' if real else 'ft'}_{rules}.npz")
    base = driver if real else net
    return {"driver": driver, "ppo": net, "rollout": RolloutPolicy(base, n_sims=16, seed=1_000 + k)}


def describe(rules: str, real: bool) -> list[dict]:
    drv = ("Rests every 8 h", "Rests 10 h after every 8 h of driving.") if rules == "none" else \
        (f"{rules.upper()} rule-following driver",
         "Drives as long as the rules allow, takes the mandatory break, rests the legal minimum.")
    ppo_desc = ("Neural network trained by reinforcement learning (PPO) on mixed trips; reacts instantly."
                if real else "Neural network trained by reinforcement learning (PPO), then fine-tuned; reacts instantly.")
    ro_base = "the rule-following driver" if real else "the PPO policy"
    return [
        dict(key="driver", label=drv[0], short="Driver", desc=drv[1], ours=False),
        dict(key="ppo", label="PPO (ours)", short="PPO", desc=ppo_desc, ours=True),
        dict(key="rollout", label="Rollout (ours)", short="Rollout",
             desc=f"At each stop, simulates every option 16 times, continuing with {ro_base}, "
                  "and changes plan only if another option is clearly better.", ours=True),
    ]


# ------------------------------------------------------------------------------------------ tracing
def position(sim: Simulator, s) -> float:
    """Progress along the trip in leg units: stop index + fraction of the current leg driven."""
    if s.phase != ENROUTE:
        return float(s.stop)
    road = sim.inst.legs[s.stop][s.road]
    done = sum(g.km for g in road.segments[:s.seg]) + road.segments[s.seg].km - s.seg_km_left
    return s.stop + max(0.0, min(1.0, done / road.km))


def action_label(sim: Simulator, s, a: int) -> str:
    if a in (DRIVE0, DRIVE1):
        if s.phase != READY:
            return "Keep driving"
        legs = sim.inst.legs[s.stop]
        return f"Leave on {road_name(legs[a].name, a)}" + (f" ({legs[a].km:,.0f} km)" if len(legs) > 1 else "")
    if a == SERVE:
        if s.stop == 0:
            return "Load the truck"
        return "Wait for the window, then unload" if s.t < sim.inst.stops[s.stop].tw_open else "Unload"
    if a == BREAK:
        return f"Take a {round(sim.rules.break_len * 60)}-min break"
    h = sim.rest_hours[a - REST0]
    return f"Rest {h:g} h"


def realized_cost(s) -> float:
    return s.cost_time + s.cost_km + s.cost_late + s.cost_acc


def trace(sim: Simulator, policy, rng: np.random.Generator) -> dict:
    """One episode with everything the page animates. The policy gets its own simulator, so the
    trips that rollout imagines are not recorded."""
    sim_pol = Simulator(sim.inst, sim.cfg)
    base_rate = sim.cfg.accident.base_rate
    sim.recorder = []
    s = sim.reset()
    blocks, F, decisions, stops, crashes = [], [[s.t, s.F]], [], [], []
    steps = [[s.t, 0.0, 0.0]]
    arrive: dict[int, float] = {}
    roads: dict[int, int] = {}
    rests = breaks = 0
    while s.phase != DONE:
        legal = sim.legal_actions(s)
        a = policy(sim_pol, s)
        if len(legal) > 1 and not (a in (DRIVE0, DRIVE1) and s.phase == ENROUTE):
            decisions.append([round(s.t, 3), action_label(sim, s, a), round(s.F, 3)])
        rests += a >= REST0
        breaks += a == BREAK
        n0, acc0, late0, phase0, stop0 = len(sim.recorder), s.accidents, s.late_hours, s.phase, s.stop
        x0 = position(sim, s)
        s, _ = sim.step(s, a, sample_noise(rng))
        x1 = position(sim, s)
        if s.phase == ENROUTE:
            roads.setdefault(s.stop, s.road)
        new = sim.recorder[n0:]
        for j, b in enumerate(new):
            kind = b["kind"]
            if kind == K_WORK and j > 0 and new[0]["kind"] == K_DRIVE and s.accidents > acc0:
                kind = K_CRASH
                crashes.append(round(b["t0"], 3))
            dt = b["t1"] - b["t0"]
            rate = b["hz"] / dt / base_rate if kind == K_DRIVE and dt > 0 else 0.0
            xa = x0 if kind == K_DRIVE else x1
            blocks.append([round(b["t0"], 4), round(b["t1"], 4), kind, round(xa, 4), round(x1, 4),
                           round(1.0 - math.exp(-b["hz"]), 8), round(rate, 2), b["lit"]])
            F.extend([round(t, 4), round(f, 4)] for t, f in b["pts"])
        steps.append([round(s.t, 4), round(realized_cost(s), 2), round(1000 * s.exp_accidents, 5)])
        if a == SERVE and phase0 == ARRIVED:
            works = [b for b in new if b["kind"] == K_WORK]
            stops.append(dict(k=stop0, arrive=arrive.get(stop0), start=round(works[0]["t0"] if works else s.t, 3),
                              end=round(s.t, 3), late=round(s.late_hours - late0, 2)))
        if s.phase == ARRIVED and s.stop not in arrive:
            arrive[s.stop] = round(s.t, 3)
    sim.recorder = None
    summary = dict(cost=round(s.cost, 1), cost_time=round(s.cost_time, 1), cost_km=round(s.cost_km, 1),
                   cost_late=round(s.cost_late, 1), cost_acc=round(s.cost_acc, 1),
                   crash_per_1000=round(1000 * s.exp_accidents, 3), late_hours=round(s.late_hours, 2),
                   n_late=s.n_late, duration=round(s.t - sim.inst.departure, 2), drive_hours=round(s.drive_hours, 2),
                   night_drive_hours=round(s.night_drive_hours, 2), km=round(s.km), max_F=round(s.max_F, 3),
                   rests=int(rests), breaks=int(breaks), truncated=bool(s.truncated), crashes=s.accidents)
    return dict(t_start=sim.inst.departure, t_end=round(s.t, 4), blocks=blocks, F=F, steps=steps,
                decisions=decisions, stops=stops, crashes=crashes, summary=summary,
                roads=[roads.get(k, 0) for k in range(len(sim.inst.legs))])


def trace_job(args) -> dict:
    sc, key = args
    sim, _, real = build_sim(sc)
    return trace(sim, make_policies(sc.rules, real, 0)[key], np.random.default_rng([sc.seed, 1, 0]))


# ------------------------------------------------------------------------------------------ many runs
def mc_job(args):
    sc, k = args
    sim, _, real = build_sim(sc)
    out = []
    for key, pol in make_policies(sc.rules, real, k).items():
        s, ev = run_episode(sim, pol, np.random.default_rng([sc.seed, 1, k]), record=True)
        out.append(dict(key=key, k=k, cost=s.cost, crash=1000 * s.exp_accidents, late=s.late_hours,
                        duration=s.t - sim.inst.departure, rests=sum(e[2] >= REST0 for e in ev),
                        breaks=sum(e[2] == BREAK for e in ev), truncated=bool(s.truncated)))
    return out


def t_half(x: np.ndarray) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def summarise_runs(res: list[dict], runs: int) -> dict:
    by = {}
    for r in res:
        by.setdefault(r["key"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["k"])
    ref = np.array([r["cost"] for r in by["driver"]])
    ref_crash = np.array([r["crash"] for r in by["driver"]])
    rows = []
    for key, v in by.items():
        c = np.array([r["cost"] for r in v])
        cr = np.array([r["crash"] for r in v])
        d = (c - ref) / ref.mean() * 100
        dc = (cr - ref_crash) / max(ref_crash.mean(), 1e-12) * 100
        rows.append(dict(key=key, cost=float(c.mean()), cost_ci=t_half(c), crash=float(cr.mean()), crash_ci=t_half(cr),
                         late=float(np.mean([r["late"] for r in v])), rests=float(np.mean([r["rests"] for r in v])),
                         breaks=float(np.mean([r["breaks"] for r in v])),
                         duration=float(np.mean([r["duration"] for r in v])),
                         truncated=float(np.mean([r["truncated"] for r in v])),
                         d_cost=float(d.mean()), d_cost_ci=t_half(d), d_crash=float(dc.mean()), d_crash_ci=t_half(dc),
                         wins=float(np.mean(c < ref - 1e-6)) if key != "driver" else None))
    return dict(runs=runs, rows=rows)


# ------------------------------------------------------------------------------------------ report numbers
HEADLINE_NAMES = {
    "fixed8": "Rests every 8 h (reference)", "us_driver": "US rule-following driver (reference)",
    "eu_driver": "EU rule-following driver (reference)", "never_rest": "Never rests",
    "rule": "Reference + break rule found by our rule search", "ppo": "PPO before fine-tuning",
    "ft": "PPO, fine-tuned (ours)", "api": "PPO trained to imitate rollout",
    "rollout(ppo)": "Rollout over PPO before fine-tuning", "rollout(ft)": "Rollout over fine-tuned PPO (ours)",
    "rollout(api)": "Rollout over imitation PPO", "rollout(fixed8)": "Rollout over the reference driver",
    "rollout(us_driver)": "Rollout over the reference driver", "rollout(eu_driver)": "Rollout over the reference driver",
    "dp": "Dynamic programming reference (near-optimal)",
}
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


def headline(rules: str) -> dict | None:
    """The held-out synthetic evaluation of the report (scripts/eval_improved.py), if it has been run."""
    p = RESULTS / "improved_summary.csv"
    if not p.exists():
        return None
    rows = [r for r in csv.DictReader(p.open()) if r["rules"] == rules]
    if not rows:
        return None
    out = [dict(label=HEADLINE_NAMES.get(r["policy"], r["policy"]), cost=float(r["cost"]),
                vs_driver=r["vs_driver"] or "reference", crash=float(r["crash_per_1000"]), late=float(r["late_h"]),
                ours=r["policy"] in ("ft", "rollout(ft)")) for r in rows]
    out.sort(key=lambda r: r["cost"])
    return dict(title="Across 32 held-out synthetic trips (the report's main experiment)",
                sub="10 runs per trip, every policy on the same random travel times. ± is a 95% confidence interval "
                    "over trips; negative = cheaper than the reference driver.", rows=out)


@lru_cache(maxsize=None)
def _us_eval(rules: str):
    import pandas as pd
    p = RESULTS / "us_test_mixed_eval.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    fix = RESULTS / "us_all_eu_eval.csv"          # the EU driver after the fix, and rollout over it
    if rules == "eu" and fix.exists():
        n = pd.read_csv(fix)
        df = pd.concat([df[~((df.rules == "eu") & df.policy.isin(["eu_driver", "rollout(eu_driver)"]))],
                        n[(n.rules == "eu") & n.instance.isin(set(df.instance))]])
    return df[df.rules == rules]


def us_report(rules: str, rid: int | None) -> dict | None:
    """How the same policies did on the 12 held-out US routes in the report (20 runs per route), and on
    this route if it is one of them."""
    from truckrl.stats import paired_pct
    df = _us_eval(rules)
    if df is None or df.empty:
        return None
    ref = REF[rules]
    names = {ref: HEADLINE_NAMES[ref], "ppo_s0": "PPO trained on mixed trips (ours)",
             f"rollout({ref})": "Rollout over the reference driver (ours)", "never_rest": "Never rests"}
    cost = {p: g.set_index(["instance", "run"]).cost for p, g in df.groupby("policy")}
    here = f"us-{rid}" if rid is not None and f"us-{rid}" in set(df.instance) else None
    rows = []
    for p, label in names.items():
        if p not in cost:
            continue
        g = df[df.policy == p]
        r = dict(label=label, cost=float(g.cost.mean()), crash=float(1000 * g.exp_accidents.mean()),
                 late=float(g.late_hours.mean()), timeouts=float(100 * g.truncated.mean()), ours=p != ref and p != "never_rest")
        r["vs_driver"] = "reference" if p == ref else fmt_pct(paired_pct(cost[p], cost[ref]))
        if here:
            a, b = cost[p].xs(here), cost[ref].xs(here)
            d = ((a - b) / b.mean() * 100).to_numpy()
            r["here_cost"] = float(a.mean())
            r["here_vs"] = "reference" if p == ref else f"{d.mean():+.1f}% ± {t_half(d):.1f}"
        rows.append(r)
    rows.sort(key=lambda r: r["cost"])
    return dict(title="Across the 12 held-out US routes (the report's transfer experiment)",
                sub="20 runs per route, every policy on the same random travel times. ± is a 95% confidence interval "
                    "over routes" + ("; the last two columns are this route only (± over its 20 runs)." if here else "."),
                rows=rows, here=bool(here))


def fmt_pct(r: dict) -> str:
    return f"{r['mean']:+.1f}% ± {r['ci']:.1f}" if math.isfinite(r["ci"]) else f"{r['mean']:+.1f}%"


# ------------------------------------------------------------------------------------------ the page
def map_data(sc: Scenario, sim: Simulator) -> dict | None:
    """Stops, roads (encoded polylines) and rest areas of a US route, for the Leaflet map."""
    if sc.kind != "us":
        return None
    r, geo = us_routes()[sc.rid], us_geometry().get(str(sc.rid))
    legs = []
    for k, leg in enumerate(r["legs"]):
        roads = []
        for j, road in enumerate(leg):
            pts = geo[k][j] if geo else None
            rests = [[s["end_lat"], s["end_lon"],
                      s["end_name"] or ("Truck stop (location assumed)" if s["end"] == "assumed" else "Rest area"),
                      s["end_highway"]] for s in road["segments"][:-1]]
            inst_road = sim.inst.legs[k][j]
            straight = [[r["stops"][k]["lat"], r["stops"][k]["lon"]]] + [[s["end_lat"], s["end_lon"]] for s in road["segments"]]
            roads.append(dict(name=road_name(road["name"], j), km=round(inst_road.km), hours=round(inst_road.mean_time, 2),
                              lit=round(sum(s.km for s in inst_road.segments if s.lit) / inst_road.km, 2),
                              poly=pts, line=None if pts else straight, rests=rests))
        legs.append(roads)
    return dict(stops=[[s["lat"], s["lon"]] for s in r["stops"]], legs=legs)


def catalog() -> dict:
    routes = []
    for rid, r in sorted(us_routes().items()):
        names = [place_name(s["name"]) for s in r["stops"]]
        km = sum(leg[0]["distance_km"] for leg in r["legs"])
        routes.append(dict(id=rid, test=r["split"] == "test", label=f"{names[0]} → {names[-1]}",
                           via=" → ".join(names[1:-1]), km=round(km)))
    return dict(us=routes, trips=N_TRIPS, alcaraz=(ROOT / "external" / "mbrl-route" / "routes").exists(),
                hazards=HAZARDS, crash_costs=CRASH_COSTS, runs=RUN_CHOICES, rules=RULE_LABEL)


def build_data(sc: Scenario, pool: ProcessPoolExecutor | None = None, live: bool = False, log=print) -> dict:
    t0 = time.time()
    sim, trip_name, real = build_sim(sc)
    inst = sim.inst
    log(f"{trip_name} | {RULE_LABEL[sc.rules]} | crash model {sc.hazard}, ${sc.crash:,} per crash | seed {sc.seed}")
    pols = describe(sc.rules, real)
    jobs = [(sc, p["key"]) for p in pols]
    traces = list(pool.map(trace_job, jobs)) if pool else [trace_job(j) for j in jobs]
    for p, tr in zip(pols, traces):
        p["trace"] = tr
        sm = tr["summary"]
        log(f"  {p['label']:32s} cost ${sm['cost']:>8,.0f}   expected crashes {sm['crash_per_1000']:.2f}/1000 trips   "
            f"late {sm['late_hours']:.1f} h   rests {sm['rests']}  breaks {sm['breaks']}")
    mc = None
    if sc.runs > 0:
        t1 = time.time()
        jobs = [(sc, k) for k in range(sc.runs)]
        res = [r for rows in (pool.map(mc_job, jobs) if pool else map(mc_job, jobs)) for r in rows]
        mc = summarise_runs(res, sc.runs)
        log(f"  repeated the trip {sc.runs} times with new travel-time luck in {time.time() - t1:.0f} s")

    legs_km = [leg[0].km for leg in inst.legs]
    cum = np.concatenate([[0.0], np.cumsum(legs_km)])
    stops = []
    for k, st in enumerate(inst.stops):
        name = place_name(st.name) if sc.kind == "us" else st.name
        if not real:
            name = "Depot" if k == 0 else f"Customer {k}"
        stops.append(dict(name=name, open=st.tw_open, close=st.tw_close if math.isfinite(st.tw_close) else None,
                          service=st.service, xd=float(cum[k] / cum[-1])))
    report = us_report(sc.rules, sc.rid if sc.kind == "us" else None) if real else headline(sc.rules)
    return dict(
        meta=dict(trip=trip_name, rules=sc.rules, rules_label=RULE_LABEL[sc.rules], real=real, seed=sc.seed,
                  km=round(float(cum[-1])), n_stops=len(inst.stops) - 1, night_start=sim.cfg.night_start,
                  night_end=sim.cfg.night_end, crash_cost=sim.cfg.costs.accident, hazard=sc.hazard,
                  hazard_label=HAZARDS[sc.hazard], time_cost=sim.cfg.costs.time_per_hour, km_cost=sim.cfg.costs.per_km,
                  late_cost=[sim.cfg.costs.late_fixed, sim.cfg.costs.late_per_hour], command=sc.command(),
                  live=live, seconds=round(time.time() - t0, 1)),
        scenario=asdict(sc), stops=stops, policies=pols, mc=mc, headline=report, map=map_data(sc, sim),
        catalog=catalog())


def render(data: dict, page: str = "demo_page.html") -> str:
    html = (ROOT / "truckrl" / page).read_text()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return html.replace("__DEMO_DATA__", blob)


# ------------------------------------------------------------------------------------------ Phase B
# The planner also chooses the delivery order. Every method of the report's routing benchmark (README Table 11) runs
# live on one of its held-out instances; each order is then driven by the US rule-following driver.
PB_SIZES = (7, 10, 15)
PB_INSTANCES = 30                       # held-out instances per size, as in README Table 11
PB_RUNS = 16                            # draws of travel-time luck per order, as in README Table 11
PB_RULES = "us"                         # the routing networks were trained under US rules
PB_OURS = "POMO+PIP top-4 + LS"
PB_CONTROL = "4 random starts + LS"


@dataclass(frozen=True)
class PhaseB:
    n: int = 7
    instance: int = 29                  # a held-out instance where the methods differ clearly; try any other

    def check(self) -> "PhaseB":
        if self.n not in PB_SIZES:
            raise ValueError(f"the number of deliveries must be one of {list(PB_SIZES)}")
        if not 0 <= self.instance < PB_INSTANCES:
            raise ValueError(f"instance must be in 0..{PB_INSTANCES - 1}")
        return self

    def command(self) -> str:
        return f"python demo.py --phaseb --n {self.n} --instance {self.instance}"


def pb_instance(n: int, idx: int):
    from truckrl.sequencing import make_seq_instance
    return make_seq_instance(np.random.default_rng([TEST_SEED0, n, idx]), n=n, seed=TEST_SEED0 + 1000 * n + idx,
                             name=f"test{n}_{idx}")


@lru_cache(maxsize=None)
def pb_nets():
    from truckrl.seq_methods import load_nets
    return load_nets(PB_RULES, "numpy")          # numpy port of the trained networks: same routes as PyTorch


def pb_job(args) -> dict:
    """One method on one instance: its order, compute time, the stochastic evaluation of README Table 11, and one replay."""
    import warnings
    from truckrl.seq_methods import solve
    from truckrl.seq_tools import stochastic_cost, surrogate_cost
    n, idx, name = args
    warnings.filterwarnings("ignore", module="pyvrp")
    si = pb_instance(n, idx)
    t0 = time.perf_counter()
    order = tuple(int(k) for k in solve(name, si, PB_RULES, pb_nets(), idx))
    secs = time.perf_counter() - t0
    ev = stochastic_cost(si, order, PB_RULES, runs=PB_RUNS, seed=idx)
    sim = Simulator(si.to_instance(order), EnvConfig(rules=PB_RULES))
    tr = trace(sim, RegulationDriver(), np.random.default_rng([idx, 0]))      # = the first of the 16 runs
    keep = ("t_start", "t_end", "blocks", "stops", "summary")
    return dict(key=name, order=list(order), seconds=round(secs, 3), cost=ev["cost"], crash=1000 * ev["exp_acc"],
                late=ev["late_h"], truncated=ev["truncated"], surrogate=surrogate_cost(si, order, PB_RULES),
                km=round(si.route_km(order)), trace={k: tr[k] for k in keep})


@lru_cache(maxsize=None)
def _pb_bench():
    import pandas as pd
    p = RESULTS / f"phaseb_bench_{PB_RULES}.csv"
    return pd.read_csv(p) if p.exists() else None


def pb_report(n: int, idx: int) -> dict | None:
    """The report's benchmark (results/phaseb_bench_us.csv): averages over the held-out instances of this size,
    and the report's own run on this instance."""
    from truckrl.seq_methods import METHODS
    df = _pb_bench()
    if df is None or not (df.n == n).any():
        return None
    d = df[df.n == n]
    rows = []
    for m, g in d.groupby("method"):
        if m not in METHODS:
            continue
        rows.append(dict(key=m, gap=float(100 * g.gap.mean()), gap_median=float(100 * g.gap.median()),
                         optimal=float(100 * (g.gap < 1e-3).mean()), late=float(g.late_h.mean()),
                         crash=float(1000 * g.exp_acc.mean()), seconds=float(g.seconds.mean())))
    rows.sort(key=lambda r: r["gap"])
    here = d[d.instance == idx]
    this = {r.method: dict(cost=float(r.cost), gap=float(100 * r.gap), seconds=float(r.seconds)) for r in here.itertuples()}
    # learned starts vs random starts for the same local search, instance by instance
    cost = d.pivot(index="instance", columns="method", values="cost")
    sur = d.pivot(index="instance", columns="method", values="surrogate")
    h2h, picks = None, {}
    if PB_OURS in cost and PB_CONTROL in cost:
        def count(p):
            x = (p[PB_OURS] - p[PB_CONTROL]) / p[PB_CONTROL] * 100
            return dict(better=int((x < -0.05).sum()), same=int((x.abs() <= 0.05).sum()), worse=int((x > 0.05).sum()))
        diff = (cost[PB_OURS] - cost[PB_CONTROL]) / cost[PB_CONTROL] * 100
        h2h = dict(**count(cost), surrogate=count(sur))
        picks = dict(learned_best=int(diff.idxmin()), random_best=int(diff.idxmax()),
                     learned_best_pct=float(-diff.min()), random_best_pct=float(diff.max()))
    return dict(n=n, instances=int(d.instance.nunique()), rows=rows, this=this, h2h=h2h, picks=picks,
                best_known=float(here.cost.min()) if len(here) else None,
                exact=bool((d.method == "optimum").any()))


def pb_verdict(rep: dict | None, live: dict, ref_word: str) -> list[str]:
    """The answer to 'is learning better?', in sentences, from the report's averages and this instance."""
    out = []
    if rep:
        R = {r["key"]: r for r in rep["rows"]}
        n_inst = rep["instances"]
        ours, ctrl = R.get(PB_OURS), R.get(PB_CONTROL)
        best_alone = min((r for k, r in R.items() if k in ("1: POMO+PIP", "2: CaR", "3: NeuOpt-lite")), key=lambda r: r["gap"])
        rank = [r["key"] for r in rep["rows"] if r["key"] != "optimum"].index(PB_OURS) + 1 if ours else None
        ref = "the optimum" if rep["exact"] else "the best route any method found"
        if ours:
            out.append(f"<b>Learned starts + local search</b> is {'the best method' if rank == 1 else f'number {rank}'} at this size: "
                       f"<b>{ours['gap']:.2f}%</b> above {ref} on average over the {n_inst} held-out instances, "
                       f"and exactly optimal on {ours['optimal']:.0f}% of them.")
        simple = [R[k] for k in ("window_order", "PyVRP (HGS, 1 s)") if k in R]
        if ours and simple:
            out.append("It is far better than a dispatcher's rule and a classic solver: earliest window first is "
                       f"{R['window_order']['gap']:.0f}% above" + (f", PyVRP {R['PyVRP (HGS, 1 s)']['gap']:.0f}% above" if 'PyVRP (HGS, 1 s)' in R else "") + ".")
        if ours and ctrl:
            speed = ctrl["seconds"] / ours["seconds"] if ours["seconds"] > 0 else float("nan")
            out.append(f"Against the <b>same local search from 4 random starts</b> ({ctrl['gap']:.2f}%), the quality is about the same; "
                       f"the learned starts get there in {ours['seconds']:.1f} s instead of {ctrl['seconds']:.1f} s "
                       f"({speed:.1f}× faster). That is the honest size of the gain from learning.")
            h = rep.get("h2h")
            if h:
                hs = h["surrogate"]
                out.append(f"Instance by instance, on the stochastic cost of these tables, learned starts found a cheaper route than "
                           f"random starts on {h['better']} of {n_inst}, the same on {h['same']} and a dearer one on {h['worse']} "
                           f"(on the deterministic surrogate cost the search optimises: {hs['better']}, {hs['same']} and {hs['worse']}). "
                           f"So the difference in quality is not robust; the time saving is.")
        out.append(f"The networks on their own, without search, are not enough: the best of them ({method_short(best_alone['key'])}) is "
                   f"{best_alone['gap']:.1f}% above. They beat PyVRP and the simple rules, not search.")
    L = {m["key"]: m for m in live}
    if PB_OURS in L and "window_order" in L:
        o, w = L[PB_OURS], L["window_order"]
        s = (f"On this instance: learned starts + local search is {o['gap']:+.2f}% from {ref_word} "
             f"in {o['seconds']:.2f} s; earliest window first is {w['gap']:+.1f}%")
        if PB_CONTROL in L:
            c = L[PB_CONTROL]
            s += f"; random starts + local search {c['gap']:+.2f}% in {c['seconds']:.2f} s"
        out.append(s + ".")
    return out


def method_short(key: str) -> str:
    from truckrl.seq_methods import METHODS
    return METHODS[key][1].replace(" (learned)", "").replace(" (ours)", "") if key in METHODS else key


def _log(*args) -> None:
    print(*args, flush=True)


def build_phaseb(pb: PhaseB, pool: ProcessPoolExecutor | None = None, live: bool = False, log=_log) -> dict:
    from truckrl.seq_methods import GROUPS, METHODS, have_pyvrp, method_names
    t0 = time.time()
    n, idx = pb.n, pb.instance
    si = pb_instance(n, idx)
    names = method_names(n)
    slow_first = ["optimum", PB_CONTROL, PB_OURS, "CaR + LS", "window_order+LS", "PyVRP (HGS, 1 s)"]
    names.sort(key=lambda m: slow_first.index(m) if m in slow_first else len(slow_first))
    log(f"Phase B: held-out instance {idx} with {n} deliveries | {RULE_LABEL[PB_RULES]} | {len(names)} methods")
    jobs = [(n, idx, m) for m in names]
    res = list(pool.map(pb_job, jobs)) if pool else [pb_job(j) for j in jobs]
    rep = pb_report(n, idx)
    live_best = min(r["cost"] for r in res)
    opt = next((r for r in res if r["key"] == "optimum"), None)
    if opt:
        ref_cost, ref_word = opt["cost"], "the optimum"
    else:
        ref_cost = min(live_best, rep["best_known"]) if rep and rep["best_known"] else live_best
        ref_word = "the best route known"
    for r in res:
        g, label, desc = METHODS[r["key"]]
        r.update(group=g, group_label=GROUPS[g], label=label, desc=desc, ours=g == "hybrid",
                 gap=100 * (r["cost"] / ref_cost - 1), report=(rep or {}).get("this", {}).get(r["key"]))
    res.sort(key=lambda r: r["cost"])
    for r in res:
        log(f"  {r['label']:38s} cost ${r['cost']:>8,.0f}   {r['gap']:+7.2f}% vs {ref_word}   {r['seconds']:6.2f} s   "
            f"order {'-'.join(map(str, r['order']))}")
    if rep:
        for row in rep["rows"]:
            g, label, _ = METHODS[row["key"]]
            row.update(label=label, group=g, ours=g == "hybrid")
    stops = [dict(id=k, x=float(si.xy[k][0]), y=float(si.xy[k][1]), open=si.tw[k][0],
                  close=si.tw[k][1] if math.isfinite(si.tw[k][1]) else None, service=si.service[k]) for k in range(n + 1)]
    cfg = EnvConfig(rules=PB_RULES)
    perms = math.factorial(n)
    return dict(
        meta=dict(n=n, instance=idx, rules=PB_RULES, rules_label=RULE_LABEL[PB_RULES], live=live, runs=PB_RUNS,
                  seconds=round(time.time() - t0, 1), command=pb.command(), side_km=1400, departure=si.departure,
                  night_start=cfg.night_start, night_end=cfg.night_end, crash_cost=cfg.costs.accident,
                  time_cost=cfg.costs.time_per_hour, km_cost=cfg.costs.per_km,
                  late_cost=[cfg.costs.late_fixed, cfg.costs.late_per_hour], perms=perms, ref_word=ref_word,
                  ref_cost=ref_cost, pyvrp=have_pyvrp(), backend=pb_nets().backend),
        stops=stops, methods=res, report=rep, verdict=pb_verdict(rep, res, ref_word), groups=GROUPS,
        catalog=dict(sizes=list(PB_SIZES), instances=PB_INSTANCES))


# ------------------------------------------------------------------------------------------ local app
def scenario_from_query(q: dict, base: Scenario) -> Scenario:
    def one(k, cast):
        return cast(q[k][0]) if k in q and q[k] and q[k][0] != "" else getattr(base, k)
    try:
        return Scenario(route=one("route", str), rules=one("rules", str), hazard=one("hazard", str),
                        crash=one("crash", lambda v: int(float(v))), seed=one("seed", int), runs=one("runs", int)).check()
    except (TypeError, ValueError) as e:
        raise ValueError(str(e)) from None


def phaseb_from_query(q: dict, base: PhaseB) -> PhaseB:
    try:
        n = int(q["n"][0]) if q.get("n") and q["n"][0] != "" else base.n
        i = int(q["instance"][0]) if q.get("instance") and q["instance"][0] != "" else base.instance
        return PhaseB(n=n, instance=i).check()
    except (TypeError, ValueError) as e:
        raise ValueError(str(e)) from None


def serve(sc0: Scenario, pb0: PhaseB, phaseb_first: bool, port: int, workers: int, open_browser: bool) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    cache: dict = {}
    locks = {Scenario: threading.Lock(), PhaseB: threading.Lock()}

    def get(sc) -> dict:
        with locks[type(sc)]:            # one scenario at a time: each one already uses every worker
            if sc not in cache:
                cache[sc] = build_phaseb(sc, pool, live=True) if isinstance(sc, PhaseB) else build_data(sc, pool, live=True)
                if len(cache) > 32:
                    cache.pop(next(iter(cache)))
            return cache[sc]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: str, ctype: str) -> None:
            b = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            phaseb = u.path in ("/phaseb", "/api/phaseb")
            if u.path not in ("/", "/index.html", "/api/run") and not phaseb:
                return self._send(404, "not found", "text/plain")
            try:
                q = parse_qs(u.query)
                sc = phaseb_from_query(q, pb0) if phaseb else scenario_from_query(q, sc0)
            except ValueError as e:
                return self._send(400, f"bad request: {e}", "text/plain")
            try:
                data = get(sc)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                return self._send(500, "the simulation failed: see the terminal", "text/plain")
            if u.path.startswith("/api/"):
                return self._send(200, json.dumps(data), "application/json")
            return self._send(200, render(data, "demo_phaseb.html" if phaseb else "demo_page.html"), "text/html")

        def log_message(self, *args):
            pass

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print("preparing the first scenario ...", flush=True)
    first, other = (pb0, sc0) if phaseb_first else (sc0, pb0)
    get(first)
    print(f"\ndemo running at {url}  (Ctrl+C to stop)\n"
          f"  Phase A, how to drive a given trip:      {url}\n"
          f"  Phase B, which order to deliver in:      {url}phaseb\n", flush=True)
    threading.Thread(target=lambda: get(other), daemon=True).start()     # warm the other page
    if open_browser:
        webbrowser.open(url + ("phaseb" if phaseb_first else ""))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
        if pool:
            pool.shutdown(cancel_futures=True)


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Scenario()
    ap.add_argument("--route", default=None, help=f"us:<id> (0..59), trip:<n> (0..{N_TRIPS - 1}) or alcaraz:<id> "
                                                  f"(default {d.route})")
    ap.add_argument("--trip", type=int, default=None, help="shorthand for --route trip:<n>")
    ap.add_argument("--rules", default=d.rules, choices=list(RULE_LABEL))
    ap.add_argument("--hazard", default=d.hazard, choices=list(HAZARDS), help="crash model (default: the trained one)")
    ap.add_argument("--crash", type=int, default=d.crash, help="cost of one crash in USD (default 200000)")
    ap.add_argument("--seed", type=int, default=d.seed, help="travel-time luck of the replay")
    ap.add_argument("--runs", type=int, default=d.runs, help="repeat the trip this many times for the summary (0: skip)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=None, help="write a self-contained page for this scenario instead of serving")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in a browser")
    g = ap.add_argument_group("Phase B (the planner also chooses the delivery order)")
    g.add_argument("--phaseb", action="store_true", help="open the Phase B page (with --out: write it)")
    g.add_argument("--n", type=int, default=PhaseB.n, choices=PB_SIZES, help="deliveries (default 7: exact optimum known)")
    g.add_argument("--instance", type=int, default=PhaseB.instance, help=f"held-out instance 0..{PB_INSTANCES - 1}")
    a = ap.parse_args()
    route = a.route or (f"trip:{a.trip}" if a.trip is not None else d.route)
    try:
        sc = Scenario(route=route, rules=a.rules, hazard=a.hazard, crash=a.crash, seed=a.seed, runs=a.runs).check()
        pb = PhaseB(n=a.n, instance=a.instance).check()
    except ValueError as e:
        raise SystemExit(str(e)) from None

    if a.out is None:
        return serve(sc, pb, a.phaseb, a.port, a.workers, not a.no_open)
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    try:
        data = build_phaseb(pb, pool) if a.phaseb else build_data(sc, pool)
    finally:
        if pool:
            pool.shutdown()
    out = Path(a.out).resolve()
    out.write_text(render(data, "demo_phaseb.html" if a.phaseb else "demo_page.html"))
    print(f"wrote {out}")
    if not a.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
