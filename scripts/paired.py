"""Paired (common-random-number) comparison of policies in an eval CSV.

    python scripts/paired.py results/alcaraz_eval.csv
Prints, per rule set, each policy's mean cost and its paired % difference
(95% CI over routes: each route contributes one mean paired difference) against the
reference policy of that rule set.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl.stats import paired_str  # noqa: E402

REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}

df = pd.read_csv(sys.argv[1])
key = ["route_id", "run"]
rows = []
for rules, g in df.groupby("rules"):
    ref = g[g.policy == REF[rules]].set_index(key)
    for pol, h in g.groupby("policy"):
        h = h.set_index(key)
        n = len(h.join(ref.cost.rename("cost_ref"), how="inner"))
        rows.append(dict(rules=rules, policy=pol, n=n, cost=h.cost.mean(),
                         vs_ref=paired_str(h.cost, ref.cost) if pol != REF[rules] else "—",
                         late_h=h.late_hours.mean(), exp_crash_per_1000=1000 * h.exp_accidents.mean(),
                         mean_F=h.mean_F_driving.mean(), truncated=h.truncated.mean()))
print(pd.DataFrame(rows).sort_values(["rules", "cost"]).round(2).to_string(index=False))
