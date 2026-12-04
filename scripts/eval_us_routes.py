"""Evaluate the baseline drivers and the trained PPO policies on real routes.

    python scripts/eval_us_routes.py                       # US test routes, 20 noise seeds each
    python scripts/eval_us_routes.py --source alcaraz      # the 19 Alcaraz et al. (Spain) routes
    python scripts/eval_us_routes.py --rollout             # also rollout over the rule-based driver

The PPO models were trained on synthetic instances only, so this measures how well
they transfer. Writes results/<source>_eval.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.config import EnvConfig  # noqa: E402
from truckrl.evaluate import evaluate, summarize  # noqa: E402
from truckrl.instance import load_alcaraz_route, load_us_routes, us_route_instance  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import Simulator  # noqa: E402


def job(args):
    rules, source, route, runs, rollout_runs, n_sims, do_rollout, do_rollout_ppo, ppo_tag, seeds, mask_dead_rest = args
    inst = us_route_instance(route) if source == "us" else load_alcaraz_route(route["id"])
    sim = Simulator(inst, EnvConfig(rules=rules, mask_dead_rest=mask_dead_rest))
    seed = 777 + route["id"]

    def ev(make, name, n=runs):
        return evaluate(make, [sim], n, seed=seed, name=name)

    dfs = []
    if rules == "none":
        dfs.append(ev(lambda: FixedRestDriver(math.inf), "never_rest"))
        dfs.append(ev(lambda: FixedRestDriver(8), "fixed8"))
    else:
        dfs.append(ev(lambda: RegulationDriver(), f"{rules}_driver"))
        if do_rollout:
            dfs.append(ev(lambda: RolloutPolicy(RegulationDriver(), n_sims=n_sims), f"rollout({rules}_driver)",
                          rollout_runs))
    for k in seeds:
        ppo = Path(f"results/models/ppo_{rules}_combined{ppo_tag}_s{k}.zip")
        if not ppo.exists():
            continue
        from sb3_contrib import MaskablePPO
        from truckrl.gym_env import PPOPolicy
        model = MaskablePPO.load(str(ppo), device="cpu")
        name = "ppo" if seeds == [0] else f"ppo_s{k}"     # one seed keeps the old name
        dfs.append(ev(lambda: PPOPolicy(model), name))
        if do_rollout_ppo:
            dfs.append(ev(lambda: RolloutPolicy(PPOPolicy(model), n_sims=n_sims), f"rollout({name})", rollout_runs))
    df = pd.concat(dfs)
    df["route_id"] = route["id"]
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="us", choices=["us", "alcaraz"])
    p.add_argument("--split", default="test", help="US routes only: train, test or all")
    p.add_argument("--rules", default="none,us,eu")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--rollout", action="store_true", help="rollout over the rule-based driver")
    p.add_argument("--rollout-ppo", action="store_true", help="rollout over PPO (slow)")
    p.add_argument("--rollout-runs", type=int, default=20)
    p.add_argument("--n-sims", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ppo-tag", default="", help='e.g. "_mixed" for models from train_ppo.py --instances mixed')
    p.add_argument("--mask-dead-rest", action="store_true", help="EU: hide 9-10 h rests that can no longer qualify as daily rest")
    p.add_argument("--seeds", default="0", help="PPO training seeds to evaluate, e.g. 0,1,2")
    a = p.parse_args()
    seeds = [int(k) for k in a.seeds.split(",") if k.strip()]     # --seeds "" evaluates no PPO model
    routes = load_us_routes(split=None if a.split == "all" else a.split) if a.source == "us" else [dict(id=i) for i in range(19)]
    jobs = [(rules, a.source, r, a.runs, a.rollout_runs, a.n_sims, a.rollout, a.rollout_ppo, a.ppo_tag, seeds, a.mask_dead_rest)
            for rules in a.rules.split(",") for r in routes]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.concat(ex.map(job, jobs))
    Path("results").mkdir(exist_ok=True)
    out = f"results/{a.source}_eval.csv" if a.source == "alcaraz" else f"results/us_{a.split}_eval.csv"
    if a.rules != "none,us,eu":
        out = out.replace("_eval", "_" + a.rules.replace(",", "-") + "_eval")
    if a.ppo_tag:
        out = out.replace("_eval", a.ppo_tag + "_eval")
    if a.mask_dead_rest:
        out = out.replace("_eval", "_maskrest_eval")
    df.to_csv(out, index=False)
    cols = ["cost", "cost_se", "duration", "late_hours", "exp_accidents", "mean_F_driving", "truncated", "illegal"]
    print(f"{len(routes)} {a.source} routes x {a.runs} seeds -> {out}")
    print(summarize(df)[cols].round(3).to_string())


if __name__ == "__main__":
    main()
