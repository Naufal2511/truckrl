"""Held-out comparison of the original PPO and the policy-iteration model (scripts/distill.py).

    python scripts/eval_improved.py                 # about 20-30 min on 9 cores
    python scripts/eval_improved.py --quick

Test trips: the 8 E2 trips plus 24 more from the same generator (seeds 10_000..10_031, 3 deliveries),
so that confidence intervals over instances are not based on 8 instances only. Every policy sees the
E2 noise seeds; rollout policies get their own seed per (instance, run), so their internal simulations
are not the same in every episode. CIs are t-intervals over instances (truckrl/stats.py).

Policies per rule set: the reference driver, the best simple rule of scripts/rule_search.py, PPO (the E2
model), API (best accepted iteration of scripts/distill.py), FT (API after PPO fine-tuning,
scripts/finetune_ppo.py), rollout over the driver and over each network, and without rules never-rest
and the DP reference (with the corrected step cost). Models that do not exist are skipped.
Writes results/improved_eval.csv and results/improved_summary.csv.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rule_search import SimpleRule  # noqa: E402
from run_experiments import _big_stack, test_sims  # noqa: E402
from truckrl.dp import DPPolicy, DPSolver, Grid  # noqa: E402
from truckrl.evaluate import episode_metrics  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import run_episode  # noqa: E402
from truckrl.stats import paired_pct  # noqa: E402

M = Path("results/models")
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


def api_path(rules: str) -> Path | None:
    its = sorted(M.glob(f"api_{rules}_combined_it[0-9].zip"))
    return its[-1] if its else None


def policies(rules: str, sim):
    from sb3_contrib import MaskablePPO
    from truckrl.gym_env import FastPolicy
    driver = lambda: FixedRestDriver(8) if rules == "none" else RegulationDriver()  # noqa: E731
    out = {REF[rules]: lambda i, k: driver()}
    if rules == "none":
        out["never_rest"] = lambda i, k: FixedRestDriver(math.inf)
    best = pd.read_csv("results/rule_search_eval.csv").set_index("rules").loc[rules]
    out["rule"] = lambda i, k: SimpleRule(rules, float(best.break_every), float(best.rest_after))
    out[f"rollout({REF[rules]})"] = lambda i, k: RolloutPolicy(driver(), n_sims=16, seed=5_000_000 + 1000 * i + k)
    ppo = FastPolicy(MaskablePPO.load(M / f"ppo_{rules}_combined_s0.zip", device="cpu"))
    out["ppo"] = lambda i, k: ppo
    out["rollout(ppo)"] = lambda i, k: RolloutPolicy(ppo, n_sims=16, seed=1_000_000 + 1000 * i + k)
    for j, (name, p) in enumerate((("api", api_path(rules)), ("ft", M / f"ft_{rules}_combined.zip")), start=2):
        if p is not None and p.exists():
            pol = FastPolicy(MaskablePPO.load(p, device="cpu"))
            out[name] = lambda i, k, pol=pol: pol
            out[f"rollout({name})"] = lambda i, k, pol=pol, j=j: RolloutPolicy(pol, n_sims=16, seed=j * 1_000_000 + 1000 * i + k)
    return out


def job(args):
    import torch
    torch.set_num_threads(1)
    rules, idx, runs = args
    sim = test_sims(rules, idx + 1, 3)[idx]
    rows = []

    def run_all(pols):
        for name, make in pols.items():
            for k in range(runs):
                rng = np.random.default_rng([12345 + idx, 0, k])          # the E2 noise seeds
                s, ev = run_episode(sim, make(idx, k), rng, record=True)
                rows.append(dict(rules=rules, policy=name, instance_idx=idx, run=k, **episode_metrics(sim, s, ev)))

    run_all(policies(rules, sim))
    if rules == "none":
        def dp():
            solver = DPSolver(sim, Grid(dt=0.5, dF=0.04))
            solver.value(sim.reset())
            run_all({"dp": lambda i, k: DPPolicy(solver)})
        _big_stack(dp)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=32)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.instances, a.runs = 3, 2
    jobs = [(r, i, a.runs) for r in ("none", "us", "eu") for i in range(a.instances)]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame([row for rows in ex.map(job, jobs) for row in rows])
    out = "results/improved_eval" + ("_quick" if a.quick else "") + ".csv"
    df.to_csv(out, index=False)

    key = ["instance_idx", "run"]
    dp = df[(df.rules == "none") & (df.policy == "dp")].set_index(key).cost
    rows = []
    for (rules, pol), g in df.groupby(["rules", "policy"]):
        c = g.set_index(key).cost
        pick = lambda p: df[(df.rules == rules) & (df.policy == p)].set_index(key).cost  # noqa: E731
        row = dict(rules=rules, policy=pol, cost=c.mean(), crash_per_1000=1000 * g.exp_accidents.mean(),
                   late_h=g.late_hours.mean(), truncated=g.truncated.mean(), rests=g.n_rests.mean(),
                   breaks=g.n_breaks.mean())
        for ref_name, ref in (("vs_driver", pick(REF[rules])), ("vs_ppo", pick("ppo")), ("vs_dp_none", dp)):
            r = paired_pct(c, ref)
            row[ref_name] = f"{r['mean']:+.1f}% ± {r['ci']:.1f}" if r["n_inst"] > 1 and not c.equals(ref) else ""
        rows.append(row)
    summ = pd.DataFrame(rows).sort_values(["rules", "cost"])
    summ.to_csv(out.replace("_eval", "_summary"), index=False)
    pd.set_option("display.width", 220)
    print(f"{a.instances} test trips x {a.runs} runs; CIs over instances\n", summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
