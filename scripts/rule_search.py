"""Turn the learned rest pattern into a rule a regulation could state, and test it.

    python scripts/rule_search.py            # a few minutes on 8 cores
    python scripts/rule_search.py --quick

scripts/rest_patterns.py shows that rollout over PPO differs from the rule-following drivers mainly by
(i) taking breaks more often and (ii) starting the daily rest after fewer hours of driving. This script
searches the matching rule family on 8 *training* instances (seeds 20,000+, disjoint from PPO training and
from the E2 test instances):

    the existing rule set, plus
      - a break (rule set's break length) after every B hours of driving, and
      - a daily rest (rule set's qualifying rest) after D hours of driving since the last daily rest.

B and D only use hours driven, which a tachograph or ELD already records, so the result reads as a law.
B = inf and D = inf is the reference driver. The best (B, D) on the training instances is then evaluated on
the 8 E2 test instances with the E2 noise seeds, so it is paired with every policy in results/e2_solvers.csv.

Writes results/rule_search_grid.csv and results/rule_search_eval.csv.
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

from rest_patterns import train_sims  # noqa: E402
from run_experiments import test_sims  # noqa: E402
from truckrl.evaluate import evaluate  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.sim import BREAK, Simulator  # noqa: E402

R = Path("results")
BREAK_EVERY = [2.0, 3.0, 4.0, math.inf]
REST_AFTER = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, math.inf]
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


class SimpleRule:
    """Reference driver plus 'break after B h of driving' and 'daily rest after D h of driving'."""

    def __init__(self, rules: str, break_every: float, rest_after: float):
        self.ref = FixedRestDriver(8) if rules == "none" else RegulationDriver()
        self.B, self.D = break_every, rest_after

    def __call__(self, sim: Simulator, s) -> int:
        legal = sim.legal_actions(s)
        if len(legal) == 1:
            return legal[0]
        if s.drive_since_rest >= self.D - 1e-6:
            a = sim.rest_action(sim.rules.min_rest)
            if a in legal:
                return a
        if s.drive_since_break >= self.B - 1e-6 and BREAK in legal:
            return BREAK
        return self.ref(sim, s)


def grid_job(args):
    rules, B, D, n_inst, runs = args
    df = evaluate(lambda: SimpleRule(rules, B, D), train_sims(rules, n_inst), runs, seed=777, name="rule")
    return dict(rules=rules, break_every=B, rest_after=D, cost=df.cost.mean(),
                cost_se=df.cost.std(ddof=1) / np.sqrt(len(df)), late_h=df.late_hours.mean(),
                crash_per_1000=1000 * df.exp_accidents.mean(), truncated=df.truncated.mean())


def test_job(args):
    rules, idx, runs, B, D = args
    sim = test_sims(rules, idx + 1, 3)[idx]
    df = evaluate(lambda: SimpleRule(rules, B, D), [sim], runs, seed=12345 + idx, name="best_rule")
    df["instance_idx"] = idx
    return df


def paired(a: pd.Series, b: pd.Series) -> str:
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    x = (j.a - j.b) / j.b.mean() * 100
    return f"{x.mean():+.1f}% ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    n_inst, runs, test_inst, test_runs = (2, 4, 2, 4) if a.quick else (8, 30, 8, 40)
    jobs = [(r, B, D, n_inst, runs) for r in ("none", "us", "eu") for B in BREAK_EVERY for D in REST_AFTER]
    with ProcessPoolExecutor(a.workers) as ex:
        grid = pd.DataFrame(ex.map(grid_job, jobs))
    grid.to_csv(R / "rule_search_grid.csv", index=False)
    for rules, g in grid.groupby("rules"):
        print(f"\n{rules}: mean training cost by (break every B h) x (daily rest after D h)")
        print(g.pivot(index="break_every", columns="rest_after", values="cost").round(0).to_string())

    ok = grid[grid.truncated < 0.01]
    best = ok.loc[ok.groupby("rules").cost.idxmin()].set_index("rules")
    print("\nbest rule per rule set (training instances):\n", best.round(2).to_string())

    jobs = [(r, i, test_runs, best.loc[r, "break_every"], best.loc[r, "rest_after"])
            for r in ("none", "us", "eu") for i in range(test_inst)]
    with ProcessPoolExecutor(a.workers) as ex:
        te = pd.concat(ex.map(test_job, jobs))

    e2 = pd.read_csv(R / "e2_solvers.csv")
    key = ["instance_idx", "run"]
    dp_none = e2[(e2.policy == "dp") & (e2.rules == "none")].set_index(key).cost
    rows = []
    for rules, g in te.groupby("rules"):
        c = g.set_index(key).cost
        pick = lambda pol: e2[(e2.rules == rules) & (e2.policy == pol)].set_index(key).cost  # noqa: E731
        rows.append(dict(rules=rules, break_every=best.loc[rules, "break_every"],
                         rest_after=best.loc[rules, "rest_after"], cost=g.cost.mean(),
                         vs_reference_driver=paired(c, pick(REF[rules])), vs_ppo=paired(c, pick("ppo")),
                         vs_rollout_ppo=paired(c, pick("rollout(ppo)")), vs_no_rules_dp=paired(c, dp_none),
                         late_h=g.late_hours.mean(), crash_per_1000=1000 * g.exp_accidents.mean(),
                         rests_per_trip=g.n_rests.mean(), breaks_per_trip=g.n_breaks.mean(),
                         truncated=g.truncated.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(R / "rule_search_eval.csv", index=False)
    print("\nbest rule on the E2 test instances (paired with E2, 95% CI):\n", out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
