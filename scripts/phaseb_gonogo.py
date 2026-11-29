"""Phase B go/no-go: how much does the visiting order matter under the risk-aware cost?

    python scripts/phaseb_gonogo.py --n 6 --instances 20 --runs 8

For each random sequencing instance and rule set, every visiting order (n! of them) is
run with the rule-based driver (fixed 8 h under no rules) on the same noise seeds.
Reported per instance:
  spread      median order cost / best order cost - 1   (how much the choice matters)
  dist_gap    cost of the shortest-distance order vs the best    (does distance suffice?)
  nn_gap      nearest neighbour vs best;   tw_gap  window-ordered vs best
  blind_gap   cost of the order that is best when crash risk is ignored, vs the best
              (the value of routing with the risk model; the Phase B novelty claim)
Writes results/phaseb_gonogo.csv (one row per instance x rules x order).
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.config import EnvConfig  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.sequencing import all_orders, by_window, make_seq_instance, nearest_neighbour  # noqa: E402
from truckrl.sim import Simulator, run_episode  # noqa: E402


def job(args):
    idx, n, runs, rules_list, tw_width, slack = args
    si = make_seq_instance(np.random.default_rng([2024, idx]), n=n, tw_width=tw_width, slack=slack, name=f"seq{idx}")
    rows = []
    for rules in rules_list:
        cfg = EnvConfig(rules=rules)
        for order in all_orders(n):
            sim = Simulator(si.to_instance(order), cfg)
            pol = FixedRestDriver(8) if rules == "none" else RegulationDriver()
            c = acc = late = cacc = 0.0
            for k in range(runs):
                s, _ = run_episode(sim, pol, np.random.default_rng([idx, k]))
                c += s.cost; acc += s.exp_accidents; late += s.late_hours; cacc += s.cost_acc
            rows.append(dict(instance=idx, rules=rules, order="-".join(map(str, order)),
                             km=si.route_km(order), cost=c / runs, cost_acc=cacc / runs, exp_acc=acc / runs, late_h=late / runs,
                             nn=order == nearest_neighbour(si), tw=order == by_window(si)))
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (i, rules), g in df.groupby(["instance", "rules"]):
        best = g.loc[g.cost.idxmin()]
        dist = g.loc[g.km.idxmin()]
        blind = g.loc[(g.cost - g.cost_acc).idxmin()]     # best order if crash risk is ignored
        out.append(dict(instance=i, rules=rules, best=best.cost,
                        spread=g.cost.median() / best.cost - 1,
                        dist_gap=dist.cost / best.cost - 1,
                        nn_gap=g[g.nn].cost.iloc[0] / best.cost - 1,
                        tw_gap=g[g.tw].cost.iloc[0] / best.cost - 1,
                        blind_gap=blind.cost / best.cost - 1,
                        blind_acc_vs_best=blind.exp_acc / max(best.exp_acc, 1e-12) - 1,
                        same_as_blind=best.order == blind.order,
                        same_as_dist=best.order == dist.order,
                        best_km_over_min=best.km / g.km.min() - 1,
                        best_acc_vs_dist=best.exp_acc / max(dist.exp_acc, 1e-12) - 1))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--rules", default="none,us,eu")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tw-width", default="12,36", help="window width range, hours")
    p.add_argument("--slack", default="0,12", help="reference-schedule slack range, hours")
    a = p.parse_args()
    rng_pair = lambda x: tuple(float(v) for v in x.split(","))  # noqa: E731
    jobs = [(i, a.n, a.runs, a.rules.split(","), rng_pair(a.tw_width), rng_pair(a.slack)) for i in range(a.instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(job, jobs) for r in rows])
    Path("results").mkdir(exist_ok=True)
    df.to_csv(f"results/phaseb_gonogo_n{a.n}_tw{a.tw_width.replace(',', '-')}.csv", index=False)
    s = summarise(df)
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    print(f"{a.instances} instances, n = {a.n} ({math.factorial(a.n)} orders), {a.runs} noise seeds, windows {a.tw_width} h, slack {a.slack} h\n")
    agg = s.groupby("rules").agg(spread=("spread", "median"), dist_gap=("dist_gap", "median"),
                                 dist_gap_max=("dist_gap", "max"), nn_gap=("nn_gap", "median"),
                                 tw_gap=("tw_gap", "median"), blind_gap=("blind_gap", "median"),
                                 blind_gap_max=("blind_gap", "max"), same_as_blind=("same_as_blind", "mean"),
                                 blind_acc_vs_best=("blind_acc_vs_best", "median"))
    print("medians over instances:")
    print(agg.map(pct).to_string())


if __name__ == "__main__":
    main()
