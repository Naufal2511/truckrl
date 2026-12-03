"""RQ3: when and how long each policy rests, and the learned strategy written as a rule.

    python scripts/rest_patterns.py              # about 15-20 min on 8 cores
    python scripts/rest_patterns.py --quick      # smoke test

Part A (rest patterns). On the 8 held-out E2 instances, with the same noise seeds as E2, record every
decision point of the reference driver, PPO, rollout over PPO and (no rules only) the DP optimum. For every
rest: hours driven since the last daily rest, rest length, clock hour at the start, fatigue at the start, and
whether the driver was waiting at a customer. Distances between patterns are 1-D Wasserstein distances.

Part B (turning the pattern into a rule) is in scripts/rule_search.py. A first attempt that fitted a depth-3
decision tree to rollout's decisions did not work: unweighted it always predicts "keep driving", and with
balanced class weights it rests so often that most trips time out (results/rest_patterns_tree_attempt.log).

Writes results/rest_events.csv, rest_patterns.csv, rest_patterns.png.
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

from run_experiments import _big_stack, test_sims  # noqa: E402
from truckrl.config import EnvConfig, accident_preset  # noqa: E402
from truckrl.dp import DPPolicy, DPSolver, Grid  # noqa: E402
from truckrl.instance import make_instance  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import ARRIVED, BREAK, DONE, REST0, Simulator, sample_noise  # noqa: E402

R = Path("results")
TRAIN_SEED0 = 20_000                      # distillation instances: disjoint from PPO training and E2 test seeds
FEATURES = ["drive_since_rest", "drive_since_break", "on_duty_since_rest", "hour_of_day", "at_customer"]
REF = {"none": "fixed8", "us": "us_driver", "eu": "eu_driver"}


def train_sims(rules: str, n: int, deliveries: int = 3) -> list[Simulator]:
    cfg = EnvConfig(rules=rules, accident=accident_preset("combined"))
    return [Simulator(make_instance(np.random.default_rng(TRAIN_SEED0 + i), n_deliveries=deliveries,
                                    name=f"train{i}"), cfg) for i in range(n)]


def features(s) -> list[float]:
    return [s.drive_since_rest, s.drive_since_break, s.window_since_rest, s.t % 24.0, float(s.phase == ARRIVED)]


def category(sim: Simulator, a: int) -> str:
    if a < BREAK:
        return "continue"                 # drive (either road) or serve
    if a == BREAK:
        return "break"
    return "short rest" if sim.rest_hours[a - REST0] <= 4 else "long rest"


def episode(sim: Simulator, policy, rng) -> list[dict]:
    """One episode; one row per decision point where more than one action was legal."""
    s = sim.reset()
    rows = []
    while s.phase != DONE:
        legal = sim.legal_actions(s)
        a = policy(sim, s)
        if len(legal) > 1:
            f = features(s)
            rows.append(dict(zip(FEATURES, f), t=s.t, F=s.F, stop=s.stop, a=a, cat=category(sim, a),
                             rest_h=sim.rest_hours[a - REST0] if a >= REST0 else 0.0,
                             night=sim.is_night(s.t)))
        s, _ = sim.step(s, a, sample_noise(rng))
    for r in rows:
        r.update(cost=s.cost, truncated=s.truncated)
    return rows


def make_policy(name: str, rules: str, sim: Simulator, dp_solver=None):
    if name == REF[rules]:
        return FixedRestDriver(8) if rules == "none" else RegulationDriver()
    if name == "dp":
        return DPPolicy(dp_solver)
    from sb3_contrib import MaskablePPO
    from truckrl.gym_env import PPOPolicy
    model = MaskablePPO.load(f"results/models/ppo_{rules}_combined_s0.zip", device="cpu")
    return PPOPolicy(model) if name == "ppo" else RolloutPolicy(PPOPolicy(model), n_sims=16)


def record_job(args):
    split, rules, idx, name, runs = args
    sim = (test_sims(rules, idx + 1, 3) if split == "test" else train_sims(rules, idx + 1))[idx]
    solver = None
    if name == "dp":
        solver = DPSolver(sim, Grid(dt=0.5, dF=0.04))
        _big_stack(lambda: solver.value(sim.reset()))

    def go():
        out = []
        for k in range(runs):
            rng = np.random.default_rng([12345 + idx, 0, k])       # E2 seeds (instance idx, run k)
            for r in episode(sim, make_policy(name, rules, sim, solver), rng):
                out.append(dict(r, split=split, rules=rules, policy=name, instance_idx=idx, run=k))
        return out
    return _big_stack(go) if name == "dp" else go()


def wasserstein(a, b) -> float:
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b)) if len(a) and len(b) else math.nan


def summarize_rests(ev: pd.DataFrame) -> pd.DataFrame:
    dp_rest = ev[(ev.policy == "dp") & (ev.cat.str.contains("rest"))]
    rows = []
    for (rules, pol), g in ev.groupby(["rules", "policy"]):
        trips = g.groupby(["instance_idx", "run"]).ngroups
        rests = g[g.cat.str.contains("rest")]
        rows.append(dict(
            rules=rules, policy=pol, trips=trips,
            rests_per_trip=len(rests) / trips, breaks_per_trip=(g.cat == "break").sum() / trips,
            short_rests_per_trip=(g.cat == "short rest").sum() / trips,
            rest_h_per_trip=rests.rest_h.sum() / trips,
            median_drive_before_rest=rests.drive_since_rest.median(),
            mean_rest_len=rests.rest_h.mean(),
            share_rests_at_night=rests.night.mean(),
            share_rests_while_waiting=rests.at_customer.mean(),
            mean_F_at_rest=rests.F.mean(),
            W_drive_before_rest_vs_dp=wasserstein(rests.drive_since_rest, dp_rest.drive_since_rest),
            W_rest_len_vs_dp=wasserstein(rests.rest_h, dp_rest.rest_h)))
    return pd.DataFrame(rows)


def figure(ev: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"fixed8": "#8a8a8a", "us_driver": "#8a8a8a", "eu_driver": "#8a8a8a",
           "ppo": "#257de0", "rollout(ppo)": "#f47230", "dp": "#00b894"}
    lab = {"fixed8": "Rest every 8 h", "us_driver": "US driver", "eu_driver": "EU driver",
           "ppo": "PPO (ours)", "rollout(ppo)": "Rollout over PPO (ours)", "dp": "DP optimum"}
    order = {"none": ["fixed8", "ppo", "rollout(ppo)", "dp"], "us": ["us_driver", "ppo", "rollout(ppo)"],
             "eu": ["eu_driver", "ppo", "rollout(ppo)"]}
    titles = {"none": "No rules", "us": "US rules", "eu": "EU rules"}
    rests = ev[ev.cat.str.contains("rest")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex="row")
    rng = np.random.default_rng(0)
    for j, rules in enumerate(["none", "us", "eu"]):
        for i, (field, xl) in enumerate([("drive_since_rest", "hours driven since the last daily rest"),
                                         ("hod", "clock hour when the rest starts")]):
            ax = axes[i, j]
            pols = order[rules]
            for y, pol in enumerate(pols):
                g = rests[(rests.rules == rules) & (rests.policy == pol)]
                x = g.drive_since_rest if field == "drive_since_rest" else g.hour_of_day
                if not len(x):
                    continue
                ax.scatter(x, y + rng.uniform(-0.18, 0.18, len(x)), s=8, color=col[pol], alpha=0.35,
                           linewidths=0)
                ax.plot([np.median(x)], [y], marker="|", color="#222222", markersize=16, mew=2)
            if field == "hod":
                ax.axvspan(20, 24, color="#000000", alpha=0.06, lw=0)
                ax.axvspan(0, 6, color="#000000", alpha=0.06, lw=0)
                ax.set_xlim(0, 24)
                ax.set_xticks([0, 6, 12, 18, 24])
            ax.set_yticks(range(len(pols)))
            ax.set_yticklabels([lab[p] for p in pols])
            ax.set_ylim(-0.6, len(pols) - 0.4)
            ax.set_xlabel(xl, fontsize=9)
            ax.grid(axis="x", color="#e5e5e5", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(titles[rules], fontsize=11)
    fig.suptitle("When each policy rests (one dot per rest; bar = median; shaded = night 20:00-06:00)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    n_inst = 2 if a.quick else 8
    runs, roll_runs = (2, 1) if a.quick else (20, 10)
    pols = {"none": ["fixed8", "ppo", "rollout(ppo)", "dp"], "us": ["us_driver", "ppo", "rollout(ppo)"],
            "eu": ["eu_driver", "ppo", "rollout(ppo)"]}
    jobs = [("test", r, i, pol, roll_runs if pol == "rollout(ppo)" else runs)
            for r, ps in pols.items() for pol in ps for i in range(n_inst)]
    jobs.sort(key=lambda j: j[3] != "rollout(ppo)")             # slow jobs first
    with ProcessPoolExecutor(a.workers) as ex:
        ev = pd.DataFrame([r for rows in ex.map(record_job, jobs) for r in rows])
    ev.to_csv(R / "rest_events.csv", index=False)

    test = ev[ev.split == "test"]
    summ = summarize_rests(test)
    summ.to_csv(R / "rest_patterns.csv", index=False)
    print(summ.round(2).to_string(index=False))
    figure(test, R / "rest_patterns.png")


if __name__ == "__main__":
    main()
