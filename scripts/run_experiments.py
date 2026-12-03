"""Basic experiments.

  E1  Phase-1 sanity check: fixed "rest every H hours" rules under every accident
      model -- the best H should be interior (not 4 h, not never).
  E2  Solver comparison on held-out instances:
        none: never-rest, fixed-H, rollout(fixed-8), DP (aggregated optimum), PPO
        us/eu: regulation driver, rollout(regulation driver), PPO (if trained),
               DP under the rule set with --dp-rules us,eu (clocks on a coarser grid)

    python scripts/run_experiments.py --quick        # minutes, for a smoke test
    python scripts/run_experiments.py                # full basic run
    python scripts/run_experiments.py --skip-e1 --dp-rules none,us,eu   # + DP under US/EU rules
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.config import EnvConfig, accident_preset  # noqa: E402
from truckrl.dp import DPPolicy, DPSolver, Grid  # noqa: E402
from truckrl.evaluate import evaluate, summarize  # noqa: E402
from truckrl.instance import make_instance  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import Simulator  # noqa: E402

TEST_SEED0 = 10_000
OUT = Path("results")


def test_sims(rules: str, n: int, deliveries: int, accident: str = "combined") -> list[Simulator]:
    cfg = EnvConfig(rules=rules, accident=accident_preset(accident))
    return [Simulator(make_instance(np.random.default_rng(TEST_SEED0 + i), n_deliveries=deliveries,
                                    name=f"test{i}"), cfg) for i in range(n)]


def _big_stack(f):
    out = {}
    sys.setrecursionlimit(1_000_000)
    threading.stack_size(512 * 1024 * 1024)
    th = threading.Thread(target=lambda: out.setdefault("r", f()))
    th.start()
    th.join()
    return out["r"]


# ---------------------------------------------------------------- E1
def e1_job(args):
    accident, n_inst, runs, deliveries = args
    sims = test_sims("none", n_inst, deliveries, accident)
    dfs = [evaluate(lambda h=h: FixedRestDriver(h), sims, runs, name=f"fixed{h:g}")
           for h in (4, 6, 8, 11, 14, math.inf)]
    df = pd.concat(dfs)
    df["accident_model"] = accident
    return df


# ---------------------------------------------------------------- E2
def dp_eval(sim: Simulator, runs: int, grid: Grid, idx: int) -> pd.DataFrame:
    def go():
        solver = DPSolver(sim, grid)
        t = time.time()
        v0 = solver.value(sim.reset())
        # same seeds as the other policies on this instance (common random numbers)
        df = evaluate(lambda: DPPolicy(solver), [sim], runs, seed=12345 + idx, name="dp")
        df["dp_v0"] = v0
        df["dp_states"] = len(solver.V)
        df["dp_seconds"] = time.time() - t
        df["instance_idx"] = idx
        return df
    return _big_stack(go)


def e2_job(args):
    """One (rules, instance) cell: every policy on that instance with CRN."""
    rules, idx, runs, rollout_runs, deliveries, n_sims, do_dp, ppo_path = args
    sim = test_sims(rules, idx + 1, deliveries)[idx]
    dfs = []

    def ev(make, name, n):
        df = evaluate(make, [sim], n, seed=12345 + idx, name=name)  # same seeds for every policy (CRN)
        df["instance_idx"] = idx
        return df

    if rules == "none":
        dfs.append(ev(lambda: FixedRestDriver(math.inf), "never_rest", runs))
        for h in (8, 11):
            dfs.append(ev(lambda h=h: FixedRestDriver(h), f"fixed{h}", runs))
        dfs.append(ev(lambda: RolloutPolicy(FixedRestDriver(8), n_sims=n_sims), "rollout(fixed8)", rollout_runs))
        dfs.append(ev(lambda: RolloutPolicy(FixedRestDriver(8), n_sims=n_sims, z=0.0), "plain_rollout(fixed8)",
                      rollout_runs))
        if do_dp:
            df = dp_eval(sim, runs, Grid(dt=0.5, dF=0.04), idx)
            dfs.append(df)
    else:
        dfs.append(ev(lambda: RegulationDriver(), f"{rules}_driver", runs))
        dfs.append(ev(lambda: RolloutPolicy(RegulationDriver(), n_sims=n_sims, z=0.0),
                      f"plain_rollout({rules}_driver)", rollout_runs))
        dfs.append(ev(lambda: RolloutPolicy(RegulationDriver(), n_sims=n_sims), f"rollout({rules}_driver)",
                      rollout_runs))
    if ppo_path and Path(ppo_path).exists():
        from sb3_contrib import MaskablePPO
        from truckrl.gym_env import PPOPolicy
        model = MaskablePPO.load(ppo_path, device="cpu")
        bc_path = ppo_path.replace("ppo_", "bc_")
        if Path(bc_path).exists():
            bc = MaskablePPO.load(bc_path, device="cpu")
            dfs.append(ev(lambda: PPOPolicy(bc), "bc", runs))
        dfs.append(ev(lambda: PPOPolicy(model), "ppo", runs))
        dfs.append(ev(lambda: RolloutPolicy(PPOPolicy(model), n_sims=n_sims), "rollout(ppo)",
                      rollout_runs))
    return pd.concat(dfs)


def dp_job(args):
    """DP under a rule set. The regulation clocks are part of the state, so they are snapped
    to a coarser grid (dclock h, dkm km) to keep the state space at a few million states."""
    rules, idx, runs, deliveries, dclock = args
    sim = test_sims(rules, idx + 1, deliveries)[idx]
    df = dp_eval(sim, runs, Grid(dt=0.5, dF=0.04, dclock=dclock, dkm=10.0), idx)
    df["policy"] = "dp_approx"      # the coarse clock grid makes this an approximation, not the optimum
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--deliveries", type=int, default=3)
    p.add_argument("--skip-e1", action="store_true", help="reuse results/e1_fixed_rules.csv")
    p.add_argument("--dp-rules", default="none", help='rule sets to solve by DP, e.g. "none,us,eu"')
    p.add_argument("--dp-clock", type=float, default=1.0, help="DP grid step (h) for the regulation clocks")
    p.add_argument("--dp-workers", type=int, default=3, help="parallel DP jobs under rules (memory-bound)")
    a = p.parse_args()
    dp_rules = [r for r in a.dp_rules.split(",") if r]
    q = a.quick
    n_inst = 3 if q else 8
    runs = 10 if q else 40
    rollout_runs = 3 if q else 20
    n_sims = 6 if q else 16
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    with ProcessPoolExecutor(a.workers) as ex:
        # E1
        if a.skip_e1:
            e1 = pd.read_csv(OUT / "e1_fixed_rules.csv")
        else:
            jobs = [(m, n_inst, runs, a.deliveries) for m in ("combined", "fatigue", "night", "traffic", "flat")]
            e1 = pd.concat(ex.map(e1_job, jobs))
            e1.to_csv(OUT / "e1_fixed_rules.csv", index=False)
        tab = e1.groupby(["accident_model", "policy"]).cost.mean().unstack()
        print("\nE1  mean cost of fixed rest rules (phase 1, no regulation)\n", tab.round(0).to_string())
        print("best H per accident model:", tab.idxmin(axis=1).to_dict())

        # E2
        jobs = []
        for rules in ("none", "us", "eu"):
            ppo = f"results/models/ppo_{rules}_combined_s0.zip"
            for i in range(n_inst):
                jobs.append((rules, i, runs, rollout_runs, a.deliveries, n_sims,
                             rules == "none" and "none" in dp_rules, ppo))
        e2 = pd.concat(ex.map(e2_job, jobs))
    dp_jobs = [(r, i, runs, a.deliveries, a.dp_clock) for r in dp_rules if r != "none" for i in range(n_inst)]
    if dp_jobs:
        with ProcessPoolExecutor(a.dp_workers) as ex:
            e2 = pd.concat([e2, *ex.map(dp_job, dp_jobs)])
    e2.to_csv(OUT / "e2_solvers.csv", index=False)
    summ = summarize(e2)
    print("\nE2  solver comparison\n", summ.round(4).to_string())
    with open(OUT / "summary.md", "w") as f:
        f.write("# Basic experiment summary\n\n## E1 fixed rest rules (mean cost, phase 1)\n\n")
        f.write(tab.round(0).to_markdown() + "\n\n## E2 solver comparison\n\n")
        f.write(summ.round(4).to_markdown() + "\n")
    print(f"\nwrote results/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
