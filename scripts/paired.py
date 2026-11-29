"""Paired (common-random-number) comparison of policies in an eval CSV.

    python scripts/paired.py results/alcaraz_eval.csv
Prints, per rule set, each policy's mean cost and its paired % difference
(95% CI) against the reference policy of that rule set.
"""
import sys

import pandas as pd

REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}

df = pd.read_csv(sys.argv[1])
key = ["route_id", "run"]
rows = []
for rules, g in df.groupby("rules"):
    ref = g[g.policy == REF[rules]].set_index(key)
    for pol, h in g.groupby("policy"):
        h = h.set_index(key)
        j = h.join(ref.add_suffix("_ref"), how="inner")
        d = (j.cost - j.cost_ref) / j.cost_ref.mean() * 100
        rows.append(dict(rules=rules, policy=pol, n=len(j), cost=h.cost.mean(),
                         vs_ref=f"{d.mean():+.1f}% ± {1.96 * d.std(ddof=1) / len(d) ** 0.5:.1f}" if pol != REF[rules] else "—",
                         late_h=h.late_hours.mean(), exp_crash_per_1000=1000 * h.exp_accidents.mean(),
                         mean_F=h.mean_F_driving.mean(), truncated=h.truncated.mean()))
print(pd.DataFrame(rows).sort_values(["rules", "cost"]).round(2).to_string(index=False))
