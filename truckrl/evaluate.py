"""Evaluate policies on a set of instances with common random numbers."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .sim import BREAK, REST0, Simulator, run_episode


def episode_metrics(sim: Simulator, s, events) -> dict:
    rests = [(sim.rest_hours[a - REST0], dsr, F) for (_, _, a, dsr, F, _) in events if a >= REST0]
    breaks = sum(1 for e in events if e[2] == BREAK)
    return dict(
        cost=s.cost, cost_time=s.cost_time, cost_km=s.cost_km, cost_late=s.cost_late,
        cost_acc=s.cost_acc, exp_accidents=s.exp_accidents, accidents=s.accidents,
        late_hours=s.late_hours, n_late=s.n_late, duration=s.t - sim.inst.departure,
        drive_hours=s.drive_hours, night_drive_share=s.night_drive_hours / max(s.drive_hours, 1e-9),
        km=s.km, mean_F_driving=s.fatigue_drive_integral / max(s.drive_hours, 1e-9), max_F=s.max_F,
        n_rests=len(rests), rest_hours_total=sum(r[0] for r in rests), n_breaks=breaks,
        mean_drive_before_rest=float(np.mean([r[1] for r in rests])) if rests else math.nan,
        truncated=s.truncated, illegal=s.illegal,
    )


def evaluate(make_policy, sims: list[Simulator], n_runs: int, seed: int = 12345,
             name: str = "policy") -> pd.DataFrame:
    """`make_policy()` returns a fresh policy (so stateful ones like rollout are not shared).
    Run k on instance i uses noise seed (seed, i, k) for every policy -> CRN."""
    rows = []
    for i, sim in enumerate(sims):
        for k in range(n_runs):
            policy = make_policy()
            rng = np.random.default_rng([seed, i, k])
            s, ev = run_episode(sim, policy, rng, record=True)
            rows.append(dict(policy=name, instance=sim.inst.name, rules=sim.cfg.rules, run=k,
                             **episode_metrics(sim, s, ev)))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["policy", "rules"])
    out = g.agg(cost=("cost", "mean"), cost_se=("cost", lambda x: x.std(ddof=1) / math.sqrt(len(x))),
                duration=("duration", "mean"), late_hours=("late_hours", "mean"),
                n_late=("n_late", "mean"), exp_accidents=("exp_accidents", "mean"),
                p_crash_sampled=("accidents", lambda x: (x > 0).mean()),
                mean_F_driving=("mean_F_driving", "mean"), max_F=("max_F", "mean"),
                night_share=("night_drive_share", "mean"), n_rests=("n_rests", "mean"),
                drive_before_rest=("mean_drive_before_rest", "mean"),
                truncated=("truncated", "mean"), illegal=("illegal", "mean"))
    return out.sort_values("cost")
