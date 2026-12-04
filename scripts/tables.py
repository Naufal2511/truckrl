"""Recompute the paired comparisons quoted in the report from the saved evaluation CSVs.

    python scripts/tables.py

No simulation is run. Every CI is a 95% t-interval over instances (E2 trips or routes), see
truckrl/stats.py. On real routes the EU driver and rollout over it come from the reruns after the
fix to the EU driver's break rule (results/*_eu_eval.csv, *_eu_maskrest_eval.csv); the PPO rows come
from the original files, which that fix does not change. Rows are paired by (route, run): every file
uses noise seed 777 + route id for run k.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.instance import load_us_routes  # noqa: E402
from truckrl.stats import paired_pct, paired_str  # noqa: E402

R = Path("results")
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


def costs(df: pd.DataFrame, rules: str, policy: str, key=("route_id", "run")) -> pd.Series:
    g = df[(df.rules == rules) & (df.policy == policy)]
    return g.set_index(list(key)).cost


def e2():
    df = pd.read_csv(R / "e2_solvers.csv")
    key = ("instance_idx", "run")
    dp = costs(df, "none", "dp", key)
    print("\n=== E2 (8 trips; CI over trips)")
    rows = []
    for (rules, pol), g in df.groupby(["rules", "policy"]):
        c = g.set_index(list(key)).cost
        ref = costs(df, rules, REF[rules], key)
        rows.append(dict(rules=rules, policy=pol, cost=round(c.mean(), 1),
                         crash_per_1000=round(1000 * g.exp_accidents.mean(), 2),
                         vs_driver=paired_str(c, ref) if pol != REF[rules] else "",
                         vs_dp_none=paired_str(c, dp) if not (rules == "none" and pol == "dp") else ""))
    print(pd.DataFrame(rows).sort_values(["rules", "cost"]).to_string(index=False))
    us = lambda p: costs(df, "us", p, key)  # noqa: E731
    print("US dp_approx vs rollout(ppo):", paired_str(us("dp_approx"), us("rollout(ppo)")),
          " vs rollout(us_driver):", paired_str(us("dp_approx"), us("rollout(us_driver)")),
          " late h:", round(df[(df.rules == "us") & (df.policy == "dp_approx")].late_hours.mean(), 2))
    print("US rollout(ppo) vs rollout(us_driver):", paired_str(us("rollout(ppo)"), us("rollout(us_driver)")))
    print("US driver vs EU driver:", paired_str(us("us_driver"), costs(df, "eu", "eu_driver", key)))


def splice(old: str, new: str, rules: str = "eu") -> pd.DataFrame:
    """`old` with the rule-based driver and rollout over it replaced by the rows in `new`."""
    o, n = pd.read_csv(R / old), pd.read_csv(R / new)
    drop = (o.rules == rules) & o.policy.isin([REF[rules], f"rollout({REF[rules]})"])
    return pd.concat([o[~drop], n[n.rules == rules]])


def vs_driver(df: pd.DataFrame, rules: str, policy: str) -> dict:
    return paired_pct(costs(df, rules, policy), costs(df, rules, REF[rules]))


def seeds_cell(df: pd.DataFrame, rules: str) -> str:
    r = [vs_driver(df, rules, f"ppo_s{k}")["mean"] for k in range(3)]
    t = [100 * df[(df.rules == rules) & (df.policy == f"ppo_s{k}")].truncated.mean() for k in range(3)]
    return (f"{sum(r) / 3:+.1f}% [{min(r):+.1f}, {max(r):+.1f}]   time-outs "
            + " / ".join(f"{x:.0f}" for x in t) + "%")


def transfer():
    test_ids = [r["id"] for r in load_us_routes(split="test")]
    sets = {
        "US test routes (12)": dict(
            synth=splice("us_all_eval.csv", "us_all_eu_eval.csv"),
            mixed=splice("us_test_mixed_eval.csv", "us_all_eu_eval.csv"),
            mixlong=splice("us_test_eu_mixlong_eval.csv", "us_all_eu_eval.csv"),
            maskrest=splice("us_test_eu_maskrest_maskrest_eval.csv", "us_all_eu_maskrest_eval.csv")),
        "Alcaraz routes (19)": dict(
            synth=splice("alcaraz_eval.csv", "alcaraz_eu_eval.csv"),
            mixed=splice("alcaraz_mixed_eval.csv", "alcaraz_eu_eval.csv"),
            mixlong=splice("alcaraz_eu_mixlong_eval.csv", "alcaraz_eu_eval.csv"),
            maskrest=splice("alcaraz_eu_maskrest_maskrest_eval.csv", "alcaraz_eu_maskrest_eval.csv")),
    }
    for name, d in sets.items():
        if name.startswith("US"):
            d = {k: v[v.route_id.isin(test_ids)] for k, v in d.items()}
        print(f"\n=== {name}: paired % vs the rule-following driver (CI over routes)")
        for rules in ("none", "us", "eu"):
            line = [f"{rules:4s}", "PPO synthetic " + paired_str(costs(d['synth'], rules, 'ppo'),
                                                              costs(d['synth'], rules, REF[rules])),
                    "PPO mixed " + seeds_cell(d["mixed"], rules)]
            if rules != "none":
                ro = f"rollout({REF[rules]})"
                line.append("rollout " + paired_str(costs(d["mixed"], rules, ro), costs(d["mixed"], rules, REF[rules]))
                            + f"  time-outs {100 * d['mixed'][(d['mixed'].rules == rules) & (d['mixed'].policy == ro)].truncated.mean():.0f}%")
            print("  " + "  |  ".join(line))
        print("  EU (a) oversample long trips:", seeds_cell(d["mixlong"], "eu"))
        print("  EU (b) mask dead rests:      ", seeds_cell(d["maskrest"], "eu"))
        m = d["maskrest"]
        print("  EU (b) rollout over the driver, masked env:",
              paired_str(costs(m, "eu", "rollout(eu_driver)"), costs(m, "eu", "eu_driver")))
        for k in ("synth", "mixed"):
            g = d[k]
            drv = g[(g.rules == "eu") & (g.policy == "eu_driver")]
            print(f"  EU driver ({k} file): cost {drv.cost.mean():.0f}, breaks {drv.n_breaks.mean():.2f}, "
                  f"time-outs {100 * drv.truncated.mean():.0f}%")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    e2()
    transfer()
