"""Compare with Alcaraz et al. (2022) on their own metric and routes.

    python scripts/compare_alcaraz.py --runs 100

The paper evaluates routes 1-6 of its route set (Tables 2-7; route files route1..route6
here, matched by total distance) under EU rules. Its route cost is

    cost = pallets delivered late + number of rest reductions + number of driving extensions

where a delivery is late if its service *finishes* after the window closes, and pallets are
the route file's demands / 10 (as in their route_environment_q.compute_trace_cost).
This script measures that metric for our policies in our simulator, alongside our own
dollar cost. The simulators differ (see README §6.7b), so this is an indicative comparison.
Writes results/alcaraz_paper_metric.csv (or alcaraz_paper_objective.csv with --objective paper).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.config import EnvConfig  # noqa: E402
from truckrl.instance import _NumpyOnlyUnpickler, load_alcaraz_route  # noqa: E402
from truckrl.policies import RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import ARRIVED, DONE, Simulator, sample_noise  # noqa: E402

ROUTES = (1, 2, 3, 4, 5, 6)
# Table 8 of the paper: mean route cost over 200 runs (base policy, DQN, rollout with S=10, depth 2)
PAPER = {"base policy": [18.9, 6.56, 0.178, 7.23, 0.27, 7.26],
         "DQN": [8.95, 6.11, 0.0675, 3.82, 0.37, 7.06],
         "rollout (MCTS, S=10, l=2)": [2.38, 1.35, 0.0075, 0.85, 0.016, 2.04]}


def pallets(route_id: int) -> np.ndarray:
    with open(Path("external/mbrl-route/routes") / f"route{route_id}.pickle", "rb") as f:
        d = _NumpyOnlyUnpickler(f).load()
    return np.maximum(np.array(d[5], float), 0.0) / 10.0      # deliveries are positive in the file


def episode(sim: Simulator, policy, rng, q: np.ndarray) -> dict:
    s = sim.reset()
    rules = sim.rules
    late_pallets, late_stops = 0.0, 0
    while s.phase != DONE:
        k, was_arrived = s.stop, s.phase == ARRIVED
        a = policy(sim, s)
        s, _ = sim.step(s, a, sample_noise(rng))
        if was_arrived and s.stop == k and s.phase != ARRIVED and not s.truncated:   # service of stop k finished
            if s.t > sim.inst.stops[k].tw_close:
                late_pallets += q[k]; late_stops += 1
    if s.truncated:                                               # unserved deliveries count as late
        first = s.stop if s.phase == ARRIVED else s.stop + 1
        late_pallets += q[first:].sum()
    reductions = rules.reduced_rest_uses - s.red_left
    extensions = rules.extended_drive_uses - s.ext_left
    return dict(paper_cost=late_pallets + reductions + extensions, late_pallets=late_pallets, late_stops=late_stops,
                reductions=reductions, extensions=extensions, cost_usd=s.cost, late_h=s.late_hours,
                exp_crash=s.exp_accidents, truncated=s.truncated)


def economical():
    """Like the paper's base policies 2/3: never extends driving or reduces a rest."""
    return RegulationDriver(use_reduced_rest=False, use_extension=False)


def make(name: str, mask: bool):
    if name == "EU driver":
        return lambda: RegulationDriver()
    if name == "economical driver":
        return economical
    if name == "rollout (EU driver)":
        return lambda: RolloutPolicy(RegulationDriver(), n_sims=16)
    if name == "rollout (economical driver)":
        return lambda: RolloutPolicy(economical(), n_sims=16)
    from sb3_contrib import MaskablePPO
    from truckrl.gym_env import PPOPolicy
    tag, seed = name.split(" s")
    model = MaskablePPO.load(f"results/models/ppo_eu_combined_{tag.split()[-1]}_s{seed}.zip", device="cpu")
    return lambda: PPOPolicy(model)


def job(args):
    route, name, mask, runs, objective = args
    import torch
    torch.set_num_threads(1)
    sim = Simulator(load_alcaraz_route(route), EnvConfig(rules="eu", mask_dead_rest=mask, objective=objective))
    q, mk = pallets(route), make(name, mask)
    rows = []
    for k in range(runs):
        r = episode(sim, mk(), np.random.default_rng([2022, route, k]), q)
        rows.append(dict(route=route, policy=name, run=k, **r))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--objective", default="usd", choices=["usd", "paper"],
                   help="cost the policies optimise: ours (usd) or the paper's route cost (head-to-head)")
    a = p.parse_args()
    if a.objective == "paper":
        pols = [("EU driver", False), ("economical driver", False),
                ("rollout (EU driver)", False), ("rollout (economical driver)", False)]
    else:
        pols = [("EU driver", False), ("rollout (EU driver)", False)]
        pols += [(f"PPO mixed s{k}", False) for k in range(3)] + [(f"PPO maskrest s{k}", True) for k in range(3)]
    jobs = [(r, n, m, a.runs, a.objective) for r in ROUTES for n, m in pols]
    jobs.sort(key=lambda j: not j[1].startswith("rollout"))       # start the slow ones first
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([row for rows in ex.map(job, jobs) for row in rows])
    out = "results/alcaraz_paper_metric.csv" if a.objective == "usd" else "results/alcaraz_paper_objective.csv"
    df.to_csv(out, index=False)
    df["family"] = df.policy.str.replace(r" s\d$", "", regex=True)
    per_route = df.groupby(["family", "route"]).paper_cost.mean().unstack()
    for name, vals in PAPER.items():
        per_route.loc[f"[paper] {name}"] = vals
    per_route["mean"] = per_route.mean(axis=1)
    print(f"Policies optimise: {a.objective}. Paper metric (late pallets + reductions + extensions), mean per route:")
    print(per_route.round(2).to_string())
    print("\nComponents (ours, mean over routes):")
    cols = ["late_pallets", "late_stops", "reductions", "extensions", "truncated"]
    if a.objective == "usd":                                      # in paper mode cost_usd is the paper cost again
        cols.insert(4, "cost_usd")
    print(df.groupby("family")[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
