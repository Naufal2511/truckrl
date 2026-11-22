"""Export per-policy trip traces (same instance, same noise) for the trip-replay page.

    python scripts/export_traces.py            # writes results/traces.json
"""
from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_experiments import test_sims  # noqa: E402
from truckrl.dp import DPPolicy, DPSolver, Grid  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import DONE, Simulator, sample_noise  # noqa: E402

KINDS = ["drive", "work", "wait", "break", "rest"]
N_INSTANCES = 4
SEEDS = (0, 1, 2)


def trace(sim_rec: Simulator, sim_pol: Simulator, policy, seed: int) -> dict:
    rng = np.random.default_rng([777, seed])
    sim_rec.recorder = []
    s = sim_rec.reset()
    decisions, crashes = [], []
    while s.phase != DONE:
        a = policy(sim_pol, s)
        n_legal = len(sim_rec.legal_actions(s))
        start = len(sim_rec.recorder)
        acc_before = s.accidents
        t_before = s.t
        s, _ = sim_rec.step(s, a, sample_noise(rng))
        if n_legal > 1:
            decisions.append(dict(t=round(t_before, 3), a=sim_rec.action_name(a), F=round(s.F, 3)))
        if s.accidents > acc_before:
            crashes.append(round(sim_rec.recorder[start]["t1"], 3))
    blocks, F = [], [[round(sim_rec.inst.departure, 3), round(sim_rec.cfg.fatigue.F0, 4)]]
    for b in sim_rec.recorder:
        blocks.append(dict(t0=round(b["t0"], 3), t1=round(b["t1"], 3), k=KINDS[b["kind"]],
                           lit=b["lit"], risk=b["risk"], p=round(1 - math.exp(-b["hz"]), 7)))
        F.extend([round(t, 3), round(f, 4)] for t, f in b["pts"])
    sim_rec.recorder = None
    return dict(blocks=blocks, F=F, decisions=decisions, crashes=crashes,
                summary=dict(cost=round(s.cost, 1), time=round(s.cost_time, 1), km=round(s.cost_km, 1),
                             late=round(s.cost_late, 1), acc=round(s.cost_acc, 1),
                             exp_acc=round(s.exp_accidents, 6), late_hours=round(s.late_hours, 2),
                             duration=round(s.t - sim_rec.inst.departure, 2), drive_h=round(s.drive_hours, 2),
                             max_F=round(s.max_F, 3), night_h=round(s.night_drive_hours, 2)))


def instance_json(sim: Simulator) -> dict:
    inst = sim.inst
    return dict(name=inst.name, departure=inst.departure,
                stops=[dict(name=st.name, open=st.tw_open, close=st.tw_close if math.isfinite(st.tw_close) else None,
                            service=st.service) for st in inst.stops],
                legs=[[dict(name=r.name, km=round(r.km, 1), hours=round(r.mean_time, 2),
                            lit=round(sum(x.km for x in r.segments if x.lit) / r.km, 2)) for r in leg]
                      for leg in inst.legs])


def load_ppo(rules):
    p = Path(f"results/models/ppo_{rules}_combined_s0.zip")
    if not p.exists():
        return None
    from sb3_contrib import MaskablePPO
    from truckrl.gym_env import PPOPolicy
    return PPOPolicy(MaskablePPO.load(p, device="cpu"))


def main():
    out = dict(policies=[], instances=[])
    ppo = {r: load_ppo(r) for r in ("none", "us", "eu")}
    specs = [  # (key, label, rules, family, factory)
        ("never_rest", "Never rests", "none", "rule", lambda sim: FixedRestDriver(math.inf)),
        ("fixed8", "Rests every 8 h", "none", "rule", lambda sim: FixedRestDriver(8)),
        ("us_driver", "US driver (max legal)", "us", "rule", lambda sim: RegulationDriver()),
        ("eu_driver", "EU driver (max legal)", "eu", "rule", lambda sim: RegulationDriver()),
        ("ppo_none", "PPO, no rules", "none", "learned", lambda sim: ppo["none"]),
        ("ppo_us", "PPO, US rules", "us", "learned", lambda sim: ppo["us"]),
        ("rollout_none", "Rollout over PPO, no rules", "none", "lookahead",
         lambda sim: RolloutPolicy(ppo["none"], n_sims=16)),
        ("rollout_us", "Rollout over PPO, US rules", "us", "lookahead",
         lambda sim: RolloutPolicy(ppo["us"], n_sims=16)),
        ("dp", "DP optimum, no rules", "none", "optimal", None),
    ]
    for key, label, rules, fam, _ in specs:
        out["policies"].append(dict(key=key, label=label, rules=rules, family=fam))
    sims_by_rules = {r: test_sims(r, N_INSTANCES, 3) for r in ("none", "us", "eu")}
    for i in range(N_INSTANCES):
        inst_out = instance_json(sims_by_rules["none"][i])
        inst_out["runs"] = {str(sd): {} for sd in SEEDS}
        dp_solver = None
        for key, label, rules, fam, factory in specs:
            base = sims_by_rules[rules][i]
            sim_rec, sim_pol = Simulator(base.inst, base.cfg), Simulator(base.inst, base.cfg)
            if key == "dp":
                dp_solver = DPSolver(sim_pol, Grid(dt=0.5, dF=0.04))
                pol = DPPolicy(dp_solver)
            else:
                if factory(sim_pol) is None:
                    continue
            for sd in SEEDS:
                p = pol if key == "dp" else factory(sim_pol)
                inst_out["runs"][str(sd)][key] = trace(sim_rec, sim_pol, p, sd)
            print(f"instance {i} {key}: cost {inst_out['runs']['0'][key]['summary']['cost']}", flush=True)
        out["instances"].append(inst_out)
    Path("results/traces.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote results/traces.json", Path("results/traces.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    sys.setrecursionlimit(1_000_000)
    threading.stack_size(512 * 1024 * 1024)
    th = threading.Thread(target=main)
    th.start()
    th.join()
