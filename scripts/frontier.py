"""RQ1: the cost-vs-crash-risk frontier, with every policy of Table 2 placed against it.

    python scripts/frontier.py             # about 10-15 min on 8 cores
    python scripts/frontier.py --quick

The literature review planned to trace this frontier with constrained RL (accident limit swept). On the
E2 instances the no-rules DP is exact and fast (~11 s per instance), so we trace it directly instead:
solve DP for a sweep of crash costs C_A (a Lagrangian sweep), evaluate each DP policy with the E2 noise
seeds, and record operating cost (time + distance + lateness, i.e. cost without the crash term) against
expected crashes per 1000 trips. Every policy in results/e2_solvers.csv (C_A = USD 200k) is then plotted
as a point. A point on the curve is as good as any policy can be for some price of a crash; the horizontal
distance to the curve is what a policy pays in operating cost for its level of risk.

Writes results/frontier.csv and results/frontier.png.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_experiments import TEST_SEED0, dp_eval  # noqa: E402
from truckrl.config import CostParams, EnvConfig, accident_preset  # noqa: E402
from truckrl.dp import Grid  # noqa: E402
from truckrl.instance import make_instance  # noqa: E402
from truckrl.sim import Simulator  # noqa: E402

R = Path("results")
C_A = [0, 25_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000, 3_200_000]


def job(args):
    ca, idx, runs = args
    cfg = EnvConfig(rules="none", accident=accident_preset("combined"), costs=CostParams(accident=float(ca)))
    sim = Simulator(make_instance(np.random.default_rng(TEST_SEED0 + idx), n_deliveries=3, name=f"test{idx}"), cfg)
    df = dp_eval(sim, runs, Grid(dt=0.5, dF=0.04), idx)
    df["C_A"] = ca
    return df


def points(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(op_cost=df.cost - df.cost_acc)
    return df.groupby([c for c in ("rules", "policy", "C_A") if c in df.columns]).agg(
        op_cost=("op_cost", "mean"), op_se=("op_cost", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
        crash_per_1000=("exp_accidents", lambda x: 1000 * x.mean()),
        crash_se=("exp_accidents", lambda x: 1000 * x.std(ddof=1) / np.sqrt(len(x))),
        duration=("duration", "mean"), late_h=("late_hours", "mean"), n=("cost", "size")).reset_index()


def figure(fr: pd.DataFrame, pts: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fr = fr.sort_values("crash_per_1000")
    ax.plot(fr.op_cost, fr.crash_per_1000, color="#00b894", lw=2, marker="o", ms=8, zorder=3,
            label="Best possible, no rules (DP, crash cost swept)")
    for _, r in fr[fr.C_A.isin([0, 200_000, 800_000, 3_200_000])].iterrows():
        ax.annotate(f"${r.C_A / 1000:,.0f}k" if r.C_A < 1e6 else f"${r.C_A / 1e6:g}M", (r.op_cost, r.crash_per_1000),
                    xytext=(6, 4), textcoords="offset points", fontsize=8, color="#555555")
    style = {"fixed8": ("Rest every 8 h", "#8a8a8a", "s"), "fixed11": ("Rest every 11 h", "#8a8a8a", "s"),
             "never_rest": ("Never rest", "#8a8a8a", "s"),
             ("us", "us_driver"): ("US driver", "#8a8a8a", "^"), ("eu", "eu_driver"): ("EU driver", "#8a8a8a", "v"),
             ("none", "ppo"): ("PPO, no rules", "#257de0", "o"), ("us", "ppo"): ("PPO, US", "#257de0", "^"),
             ("eu", "ppo"): ("PPO, EU", "#257de0", "v"),
             ("none", "rollout(ppo)"): ("Rollout over PPO, no rules", "#f47230", "o"),
             ("us", "rollout(ppo)"): ("Rollout over PPO, US", "#f47230", "^"),
             ("eu", "rollout(ppo)"): ("Rollout over PPO, EU", "#f47230", "v")}
    for _, r in pts.iterrows():
        k = (r.rules, r.policy)
        s = style.get(k) or (style.get(r.policy) if r.rules == "none" else None)
        if s is None:
            continue
        lab, col, mk = s
        ax.plot(r.op_cost, r.crash_per_1000, mk, color=col, ms=9, mec="white", mew=1, zorder=4)
        off, ha = {("eu", "rollout(ppo)"): ((7, -12), "left"), ("us", "rollout(ppo)"): ((7, 5), "left")}.get(
            k, ((7, -10), "left"))
        ax.annotate(lab, (r.op_cost, r.crash_per_1000), xytext=off, textcoords="offset points", fontsize=8, ha=ha)
    ax.set_xlabel("operating cost per trip: time + distance + lateness (USD)")
    ax.set_ylabel("expected crashes per 1,000 trips")
    ax.set_title("Cost vs. crash risk: every policy against the best possible trade-off\n"
                 "(lower-left is better; points use crash cost USD 200k; curve labels = crash cost used by DP)", fontsize=10)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replot", action="store_true", help="reuse results/frontier.csv (no DP solves)")
    a = p.parse_args()
    n_inst, runs = (2, 4) if a.quick else (8, 40)
    cas = C_A[::3] if a.quick else C_A
    if a.replot:
        fr = pd.read_csv(R / "frontier.csv")
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            df = pd.concat(ex.map(job, [(ca, i, runs) for ca in cas for i in range(n_inst)]))
        df.to_csv(R / "frontier_runs.csv", index=False)
        fr = points(df.drop(columns=["rules"]).assign(rules="none"))
        fr.to_csv(R / "frontier.csv", index=False)
    print(fr.round(2).to_string(index=False))

    e2 = pd.read_csv(R / "e2_solvers.csv")
    # compare every policy on the same (instance, run) pairs: rollout policies ran fewer runs
    n_common = int(e2.groupby(["rules", "policy"]).run.nunique().min())
    e2 = e2[e2.run < n_common]
    pts = points(e2)
    pts.to_csv(R / "frontier_points.csv", index=False)
    figure(fr, pts, R / "frontier.png")

    # distance of each policy to the frontier, conservatively using only the DP points (no interpolation):
    #   equal cost: lowest crash rate any frontier point reaches without a higher operating cost
    #   equal risk: lowest operating cost any frontier point needs without a higher crash rate
    rows = []
    for _, r in pts.iterrows():
        if r.policy in ("bc", "dp_approx") or "plain" in r.policy:
            continue
        cheaper = fr[fr.op_cost <= r.op_cost]
        safer = fr[fr.crash_per_1000 <= r.crash_per_1000]
        best_crash = cheaper.crash_per_1000.min() if len(cheaper) else np.nan
        best_op = safer.op_cost.min() if len(safer) else np.nan
        rows.append(dict(rules=r.rules, policy=r.policy, crash_per_1000=r.crash_per_1000, op_cost=r.op_cost,
                         frontier_crash_at_equal_cost=best_crash,
                         excess_risk_pct=100 * (r.crash_per_1000 / best_crash - 1),
                         frontier_op_cost_at_equal_risk=best_op,
                         excess_op_cost_pct=100 * (r.op_cost / best_op - 1)))
    gap = pd.DataFrame(rows).sort_values(["rules", "excess_risk_pct"])
    gap.to_csv(R / "frontier_gaps.csv", index=False)
    pd.set_option("display.width", 200)
    print("\ndistance to the frontier:\n", gap.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
