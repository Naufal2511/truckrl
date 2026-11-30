"""Benchmark Phase B methods on held-out sequencing instances (seeds >= 10_000).

    python scripts/phaseb_bench.py --sizes 7,10,15 --instances 30

Methods: exact optimum by enumeration on the surrogate (n <= 8), five baselines (incl. PyVRP), three
hybrids (learned starts + local search, with a random-start control), the three
learned candidates and POMO without the PIP mask (ablation). Every method's route is then
scored with the full stochastic simulator (16 paired noise seeds); gaps are against the
optimum (n <= 8) or the best route any method found. Writes results/phaseb_bench.csv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.sequencing import by_window, make_seq_instance  # noqa: E402
from truckrl.seq_tools import BASELINES, local_search, stochastic_cost, surrogate_cost  # noqa: E402

MODELS = Path("results/models")


def load(rules):
    import torch
    from truckrl.seq_models import Constructor, Encoder, Improver
    torch.set_num_threads(1)
    con = Constructor(); con.load_state_dict(torch.load(MODELS / f"phaseb_construct_{rules}.pt")); con.eval()
    car = Improver(con.enc); car.load_state_dict(torch.load(MODELS / f"phaseb_car_refine_{rules}.pt"), strict=False); car.eval()
    neu = Improver(Encoder()); neu.load_state_dict(torch.load(MODELS / f"phaseb_neuopt_{rules}.pt")); neu.eval()
    return con, car, neu


def pomo(con, si, rules, pip=True, aug=8):
    import torch
    from truckrl.seq_models import construct
    with torch.no_grad():
        orders, _, _ = construct(con, [si], rules, aug=aug, greedy=True, pip=pip)
    scored = sorted({(surrogate_cost(si, o, rules), o) for o in orders})
    return scored


def refine(model, si, starts, rules, steps, greedy):
    import torch
    from truckrl.seq_models import improve
    torch.manual_seed(0)
    with torch.no_grad():
        best, best_c, _, _ = improve(model, [si] * len(starts), starts, rules, steps, greedy=greedy)
    k = int(np.argmin(best_c))
    return best[k]


def job(args):
    idx, n, rules, runs = args
    warnings.filterwarnings("ignore", module="pyvrp")       # infeasible-window penalty warnings
    si = make_seq_instance(np.random.default_rng([10_000, n, idx]), n=n, seed=10_000 + 1000 * n + idx,
                           name=f"test{n}_{idx}")
    con, car, neu = load(rules)
    routes, secs = {}, {}

    def run(name, fn):
        t0 = time.perf_counter()
        routes[name] = tuple(fn())
        secs[name] = time.perf_counter() - t0

    if n <= 8:
        run("optimum", lambda: min(itertools.permutations(range(1, n + 1)), key=lambda o: surrogate_cost(si, o, rules)))
    for name, fn in BASELINES.items():
        run(name, lambda fn=fn: fn(si, rules))
    run("POMO (no PIP)", lambda: pomo(con, si, rules, pip=False)[0][1])
    run("1: POMO+PIP", lambda: pomo(con, si, rules)[0][1])
    run("2: CaR", lambda: refine(car, si, [o for _, o in pomo(con, si, rules)[:4]], rules, 10, greedy=True))
    run("3: NeuOpt-lite", lambda: refine(neu, si, [by_window(si)] * 4, rules, 5 * n, greedy=False))

    # hybrids: learned routes as starting points for the simulator-scored local search
    def multi_ls(starts):
        cache = {}
        return min((local_search(si, o, rules, cache=cache)[:2] for o in starts), key=lambda r: r[1])[0]

    def car_route():
        return refine(car, si, [o for _, o in pomo(con, si, rules)[:4]], rules, 10, greedy=True)

    run("CaR + LS", lambda: local_search(si, car_route(), rules)[0])
    run("POMO+PIP top-4 + LS", lambda: multi_ls([o for _, o in pomo(con, si, rules)[:4]]))
    rng = np.random.default_rng([idx, n, 7])
    run("4 random starts + LS", lambda: multi_ls([tuple(int(k) + 1 for k in rng.permutation(n)) for _ in range(4)]))
    rows = []
    for name, o in routes.items():
        sc = stochastic_cost(si, o, rules, runs=runs, seed=idx)
        rows.append(dict(n=n, instance=idx, method=name, seconds=secs[name],
                         surrogate=surrogate_cost(si, o, rules), **sc))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="7,10,15")
    p.add_argument("--instances", type=int, default=30)
    p.add_argument("--rules", default="us")
    p.add_argument("--runs", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    jobs = [(i, int(n), a.rules, a.runs) for n in a.sizes.split(",") for i in range(a.instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(job, jobs) for r in rows])
    ref = df[df.method == "optimum"].set_index(["n", "instance"]).cost
    best = df.groupby(["n", "instance"]).cost.min()
    df["gap"] = [c / (ref.get((n, i), best[(n, i)])) - 1 for n, i, c in zip(df.n, df.instance, df.cost)]
    out = Path("results") / f"phaseb_bench_{a.rules}.csv"
    df.to_csv(out, index=False)
    t = df.groupby(["n", "method"]).agg(gap_mean=("gap", "mean"), gap_median=("gap", "median"),
                                        optimal=("gap", lambda g: (g < 1e-3).mean()),
                                        late_h=("late_h", "mean"), exp_crash_per_1000=("exp_acc", lambda x: 1000 * x.mean()),
                                        seconds=("seconds", "mean"))
    t["gap_mean"] = (100 * t.gap_mean).round(2); t["gap_median"] = (100 * t.gap_median).round(2)
    t["optimal"] = (100 * t.optimal).round(0)
    print(f"gaps in % (n <= 8: vs exact optimum; larger n: vs best route found by any method) -> {out}")
    print(t.round(3).sort_values(["n", "gap_mean"]).to_string())


if __name__ == "__main__":
    main()
