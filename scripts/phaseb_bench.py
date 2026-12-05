"""Benchmark Phase B methods on held-out sequencing instances (seeds >= 10_000).

    python scripts/phaseb_bench.py --sizes 7,10,15 --instances 30
    python scripts/phaseb_bench.py --sizes 7 --instances 10 --backend numpy     # no PyTorch needed

The learned methods use the PyTorch checkpoints in results/models (written by scripts/phaseb_train.py) or
their numpy export in models/ (--backend numpy; the default 'auto' picks PyTorch when its checkpoints are
there). PyVRP is skipped if it is not installed.

Methods (truckrl/seq_methods.py): exact optimum by enumeration on the surrogate (n <= 8), five baselines
(incl. PyVRP), three hybrids (learned starts + local search, with a random-start control), the three learned
candidates and POMO without the PIP mask (ablation). Every method's route is then scored with the full
stochastic simulator (16 paired noise seeds); gaps are against the optimum (n <= 8) or the best route any
method found. Writes results/phaseb_bench_<rules>.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.sequencing import make_seq_instance  # noqa: E402
from truckrl.seq_methods import load_nets, method_names, solve  # noqa: E402
from truckrl.seq_tools import stochastic_cost, surrogate_cost  # noqa: E402


def job(args):
    idx, n, rules, runs, backend = args
    warnings.filterwarnings("ignore", module="pyvrp")       # infeasible-window penalty warnings
    si = make_seq_instance(np.random.default_rng([10_000, n, idx]), n=n, seed=10_000 + 1000 * n + idx,
                           name=f"test{n}_{idx}")
    nets = load_nets(rules, backend)
    routes, secs = {}, {}
    for name in method_names(n):
        t0 = time.perf_counter()
        routes[name] = tuple(solve(name, si, rules, nets, idx))
        secs[name] = time.perf_counter() - t0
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
    p.add_argument("--backend", default="auto", choices=["auto", "torch", "numpy"], help="for the learned methods")
    p.add_argument("--out", default=None, help="CSV to write (default results/phaseb_bench_<rules>.csv)")
    a = p.parse_args()
    print(f"learned methods: {load_nets(a.rules, a.backend).backend} backend")
    jobs = [(i, int(n), a.rules, a.runs, a.backend) for n in a.sizes.split(",") for i in range(a.instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([r for rows in ex.map(job, jobs) for r in rows])
    ref = df[df.method == "optimum"].set_index(["n", "instance"]).cost
    best = df.groupby(["n", "instance"]).cost.min()
    df["gap"] = [c / (ref.get((n, i), best[(n, i)])) - 1 for n, i, c in zip(df.n, df.instance, df.cost)]
    out = Path(a.out or Path("results") / f"phaseb_bench_{a.rules}.csv")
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
