"""Paired comparisons with the instance (route) as the unit of analysis.

Every evaluation runs each policy on the same instances and noise seeds, so costs are paired by
(instance, run). Runs on the same instance share that instance, so they are not independent draws:
treating all (instance, run) pairs as i.i.d. gives confidence intervals that are several times too
narrow for a claim about new instances. Here each instance contributes one mean paired difference,
and the CI is a t-interval over instances.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def paired_pct(a: pd.Series, b: pd.Series, level: int | str = 0) -> dict:
    """Mean paired % difference of `a` vs `b` (both indexed by (instance, run)) and the half-width of a
    95% t-interval over instances. Percentages are relative to b's overall mean cost."""
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if j.empty:
        return dict(mean=math.nan, ci=math.nan, n_inst=0, n_pairs=0)
    d = (j.a - j.b) / j.b.mean() * 100
    per_inst = d.groupby(level=level).mean()
    n = len(per_inst)
    half = float(stats.t.ppf(0.975, n - 1) * per_inst.std(ddof=1) / np.sqrt(n)) if n > 1 else math.nan
    return dict(mean=float(per_inst.mean()), ci=half, n_inst=n, n_pairs=len(d))


def fmt(r: dict) -> str:
    if r["n_inst"] == 0:
        return ""
    return f"{r['mean']:+.1f}% ± {r['ci']:.1f}" if math.isfinite(r["ci"]) else f"{r['mean']:+.1f}%"


def paired_str(a: pd.Series, b: pd.Series, level: int | str = 0) -> str:
    return fmt(paired_pct(a, b, level))
