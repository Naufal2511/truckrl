"""RQ4: do the regulation results hold under every crash-hazard model in the family?

    python scripts/robustness.py            # about 30-40 min on 8 cores
    python scripts/robustness.py --quick

For each accident model (combined, fatigue, night, traffic, flat) and on the 8 E2 instances with the E2 noise
seeds, run: the no-rules DP optimum; the rest-every-8-h, US and EU drivers; gated rollout over each driver;
and the simple rule from scripts/rule_search.py (US rules + a break every 2 h of driving). PPO was trained
only on the combined model, so PPO and rollout over PPO are not part of this check.

Writes results/robustness.csv (episodes) and results/robustness_summary.csv (paired gaps).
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
from run_experiments import dp_eval, test_sims  # noqa: E402
from truckrl.dp import Grid  # noqa: E402
from truckrl.evaluate import evaluate  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402

R = Path("results")
MODELS = ["combined", "fatigue", "night", "traffic", "flat"]
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


def job(args):
    model, rules, idx, runs, roll_runs = args
    sim = test_sims(rules, idx + 1, 3, accident=model)[idx]

    def ev(make, name, n):
        df = evaluate(make, [sim], n, seed=12345 + idx, name=name)
        df["instance_idx"] = idx
        return df

    if rules == "none":
        dfs = [dp_eval(sim, runs, Grid(dt=0.5, dF=0.04), idx),
               ev(lambda: FixedRestDriver(8), "fixed8", runs),
               ev(lambda: RolloutPolicy(FixedRestDriver(8), n_sims=16), "rollout(fixed8)", roll_runs)]
    else:
        dfs = [ev(lambda: RegulationDriver(), REF[rules], runs),
               ev(lambda: RolloutPolicy(RegulationDriver(), n_sims=16), f"rollout({REF[rules]})", roll_runs)]
        if rules == "us":
            dfs.append(ev(lambda: SimpleRule("us", 2.0, 10.0), "us + break every 2 h", runs))
    df = pd.concat(dfs)
    df["accident_model"] = model
    return df


def paired(a: pd.Series, b: pd.Series) -> str:
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 2:
        return ""
    x = (j.a - j.b) / j.b.mean() * 100
    return f"{x.mean():+.1f}% ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    n_inst, runs, roll_runs = (2, 4, 2) if a.quick else (8, 40, 20)
    jobs = [(m, r, i, runs, roll_runs) for m in MODELS for r in ("none", "us", "eu") for i in range(n_inst)]
    jobs.sort(key=lambda j: j[1] == "none")            # rollout-heavy rule-set jobs first
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.concat(ex.map(job, jobs))
    df.to_csv(R / "robustness.csv", index=False)

    key = ["instance_idx", "run"]
    rows = []
    for m, g in df.groupby("accident_model"):
        dp = g[(g.policy == "dp") & (g.rules == "none")].set_index(key).cost
        for (rules, pol), h in g.groupby(["rules", "policy"]):
            c = h.set_index(key).cost
            ref = g[(g.rules == rules) & (g.policy == REF[rules])].set_index(key).cost
            rows.append(dict(accident_model=m, rules=rules, policy=pol, cost=h.cost.mean(),
                             vs_reference_driver=paired(c, ref) if pol != REF[rules] else "—",
                             vs_no_rules_dp=paired(c, dp) if pol != "dp" else "—",
                             crash_per_1000=1000 * h.exp_accidents.mean(), late_h=h.late_hours.mean(),
                             truncated=h.truncated.mean()))
    out = pd.DataFrame(rows).sort_values(["accident_model", "rules", "cost"])
    out.to_csv(R / "robustness_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
