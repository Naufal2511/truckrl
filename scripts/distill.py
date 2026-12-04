"""Approximate policy iteration: distil gated rollout into the policy network (expert iteration).

    python scripts/distill.py --rules us                 # about 10-20 min on 9 cores
    python scripts/distill.py --rules us --quick         # smoke test
    python scripts/distill.py --rules us --loss ce --iters 1   # ablation: plain imitation, same labels

Why. Rollout over PPO is much better than PPO alone (Table 2: 3.6% vs 9.0% from the no-rules DP),
and rollout is exactly one step of policy iteration on its base policy (Bertsekas). PPO itself stays
close to the driver it was cloned from. So instead of more policy-gradient steps, we train the
network to *imitate the improved policy*:

    pi_0 = the trained PPO model (its first layer is widened to the look-ahead features, with the new
           weights at zero, so pi_0 acts exactly as before)
    for k = 1..K:
        run pi_{k-1} (with eps-random actions for coverage) on fresh training trips;
        at every state with more than one legal action, estimate Q(s, a) for every legal action by
            rollout over pi_{k-1} (16 simulations, common random numbers) and take the gated rollout
            action a* as the label;
        aggregate with the labels of earlier iterations (DAgger) and train pi_k from pi_{k-1};
        keep pi_k only if it beats pi_{k-1} on the validation trips (paired, CI over instances).

Loss. Plain cross-entropy on a* (--loss ce) treats every state alike. In most states the legal
actions cost almost the same (their rollout Q-values differ by a few dollars, inside the noise), so
the label is close to a coin flip and fitting it only moves the network away from pi_{k-1}; in a few
states the wrong action costs hundreds of dollars. With --loss wce (default) each state's
cross-entropy is weighted by the margin of the label over the best alternative,
    w(s) = min_{a != a*} Q(s, a) - Q(s, a*), clipped to [$1, 99th percentile], normalised to mean 1:
near-ties barely count, decisions that matter count a lot (a cost-sensitive classification
surrogate in the spirit of Lazaric et al. 2016). The mean regret over all other actions would not
do: every state has some disastrous legal action (a 14 h rest), so it measures that, not the choice. Training stops at the epoch with the lowest held-out regret,
sum_s max(Q(s, argmax pi(s)) - Q(s, a*), 0), which is the quantity the policy actually pays.

This is classification-based approximate policy iteration (Lagoudakis & Parr 2003) / expert
iteration (Anthony et al. 2017), with the rollout of Tesauro & Galperin (1997) as the expert. The
states come from the learner's own distribution, as in DAgger (Ross et al. 2011).

Instances: labels on synthetic trips seeded 40_000+, model selection on 16 validation trips seeded
30_000+; the E2 test trips (10_000+) and rule-search trips (20_000+) are never used here. Labels are
cached in results/models/labels/ (keyed by the base policy's weights), so losses can be compared on
the same labels. Writes results/models/api_<rules>_combined_it<k>.zip and results/distill_<rules>.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from truckrl.config import EnvConfig  # noqa: E402
from truckrl.evaluate import evaluate  # noqa: E402
from truckrl.gym_env import OBS_DIM, REWARD_SCALE, FastPolicy, TruckEnv, encode  # noqa: E402
from truckrl.instance import make_instance  # noqa: E402
from truckrl.rollout import RolloutPolicy  # noqa: E402
from truckrl.sim import DONE, Simulator, sample_noise  # noqa: E402
from truckrl.stats import paired_pct  # noqa: E402

VAL_SEED0, LABEL_SEED0 = 30_000, 40_000
MODELS = Path("results/models")
LABELS = MODELS / "labels"


def widen(old: MaskablePPO, cfg: EnvConfig, obs_dim: int = OBS_DIM) -> MaskablePPO:
    """A fresh MaskablePPO with `obs_dim` inputs and the same architecture and hyper-parameters, whose
    weights reproduce `old` exactly: weights of the new input columns are zero."""
    env = DummyVecEnv([lambda: TruckEnv(cfg, obs_dim=obs_dim)])
    new = MaskablePPO("MlpPolicy", env, gamma=old.gamma, gae_lambda=old.gae_lambda, n_steps=old.n_steps,
                      batch_size=old.batch_size, learning_rate=1e-4, ent_coef=old.ent_coef, clip_range=0.1,
                      policy_kwargs=dict(net_arch=[128, 128]), device="cpu", seed=0)
    src, dst = old.policy.state_dict(), new.policy.state_dict()
    for k, v in src.items():
        if dst[k].shape == v.shape:
            dst[k] = v.clone()
        else:                                    # first layer of pi / vf: pad the new inputs with zeros
            w = torch.zeros_like(dst[k])
            w[:, : v.shape[1]] = v
            dst[k] = w
    new.policy.load_state_dict(dst)
    return new


def trip(seed: int, deliveries: int):
    return make_instance(np.random.default_rng(seed), n_deliveries=deliveries, name=f"lab{seed}")


def label_job(args):
    """One episode of the learner; at every decision with a choice: rollout Q-values and the gated label."""
    rules, base, seed, eps, n_sims, deliveries = args
    sim = Simulator(trip(seed, deliveries), EnvConfig(rules=rules))
    expert = RolloutPolicy(base, n_sims=n_sims, seed=seed)
    rng = np.random.default_rng([seed, 1])
    s, rows, costs = sim.reset(), [], []
    while s.phase != DONE:
        legal = sim.legal_actions(s)
        if len(legal) > 1:
            m = sim.legal_mask(s)
            label = expert(sim, s)
            q = np.full(len(m), np.nan)
            for a_, v in expert.last_q.items():
                q[a_] = v
            rows.append((encode(sim, s), m, label, q, len(costs)))
        a = base(sim, s) if rng.random() > eps else int(rng.choice(legal))
        s, c = sim.step(s, a, sample_noise(rng))
        costs.append(c)
    togo = np.cumsum(costs[::-1])[::-1]               # cost from step i to the end
    return [(o, m, lab, q, -togo[i] * REWARD_SCALE) for o, m, lab, q, i in rows]


def fingerprint(model: MaskablePPO) -> str:
    h = hashlib.sha1()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()[:12]


def regret_of(logits: torch.Tensor, Q: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Per-state regret (in $) of the network's greedy action against the rollout label."""
    pick = logits.argmax(1)
    qa = Q.gather(1, pick[:, None]).squeeze(1)
    qs = Q.gather(1, A[:, None]).squeeze(1)
    return torch.clamp(qa - qs, min=0.0)


def train(model: MaskablePPO, data, epochs: int, lr: float, loss: str = "wce", batch: int = 512,
          seed: int = 0) -> dict:
    """Weighted (or plain) cross-entropy on masked logits + critic on returns. 10% of the states are
    held out; the weights of the epoch with the lowest held-out regret are kept (epoch 0 = no change)."""
    O, M, A, Q, R = (np.array(x) for x in zip(*data))
    O, M, A, R = torch.as_tensor(O).float(), torch.as_tensor(M), torch.as_tensor(A), torch.as_tensor(R).float()
    Q = torch.as_tensor(np.where(np.isnan(Q), np.inf, Q)).float()          # illegal actions: never picked
    qa = Q.gather(1, A[:, None])
    other = torch.where(torch.isfinite(Q), Q - qa, torch.full_like(Q, math.inf))
    other.scatter_(1, A[:, None], math.inf)
    margin = other.min(1).values                     # $ lost by the best alternative to the label (<0: gate kept base)
    w = torch.clamp(margin, min=1.0)
    w = torch.clamp(w, max=float(torch.quantile(w, 0.99)))
    w = w / w.mean() if loss == "wce" else torch.ones_like(w)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(A), generator=g)
    n_val = len(A) // 10
    va, tr = perm[:n_val], perm[n_val:]
    pol = model.policy

    def held_out():
        with torch.no_grad():
            logits = pol.get_distribution(O[va], action_masks=M[va].numpy()).distribution.logits
        return float(regret_of(logits, Q[va], A[va]).mean()), float((logits.argmax(1) == A[va]).float().mean())

    reg0, acc0 = held_out()
    best = dict(epoch=0, regret=reg0, acc=acc0, state={k: v.clone() for k, v in pol.state_dict().items()})
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(1, epochs + 1):
        order = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            v, logp, _ = pol.evaluate_actions(O[idx], A[idx], action_masks=M[idx].numpy())
            l = -(w[idx] * logp).mean() + 0.5 * ((v.flatten() - R[idx]) ** 2).mean()
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        sched.step()
        reg, acc = held_out()
        if reg < best["regret"]:
            best = dict(epoch=ep, regret=reg, acc=acc, state={k: v.clone() for k, v in pol.state_dict().items()})
    pol.load_state_dict(best["state"])
    return dict(loss=loss, n_labels=len(A), heldout_regret_start=reg0, heldout_regret=best["regret"],
                label_acc_start=acc0, label_acc=best["acc"], best_epoch=best["epoch"],
                majority_acc=float((A[va] == torch.mode(A[tr]).values).float().mean()),
                median_margin=float(margin.median()), share_margin_gt_10=float((margin > 10).float().mean()))


def validate(pols: dict, rules: str, n_inst: int, runs: int, deliveries: int) -> pd.DataFrame:
    sims = [Simulator(trip(VAL_SEED0 + i, deliveries), EnvConfig(rules=rules)) for i in range(n_inst)]
    dfs = []
    for name, p in pols.items():
        df = evaluate(lambda p=p: p, sims, runs, seed=VAL_SEED0, name=name)
        df["instance_idx"] = df.instance.str.replace("lab", "").astype(int)
        dfs.append(df)
    return pd.concat(dfs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="us", choices=["none", "us", "eu"])
    ap.add_argument("--init", default=None, help="start model (default results/models/ppo_<rules>_combined_s0.zip)")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=400, help="labelled episodes per iteration")
    ap.add_argument("--eps", type=float, default=0.1, help="share of random actions while collecting states")
    ap.add_argument("--n-sims", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loss", default="wce", choices=["wce", "ce"])
    ap.add_argument("--deliveries", type=int, default=3)
    ap.add_argument("--val-inst", type=int, default=16)
    ap.add_argument("--val-runs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.iters, a.episodes, a.epochs, a.val_inst, a.val_runs, a.n_sims = 1, 18, 5, 3, 4, 6
    torch.manual_seed(0)
    tag = ("" if a.loss == "wce" else f"_{a.loss}") + ("_quick" if a.quick else "")
    cfg = EnvConfig(rules=a.rules)
    init = a.init or str(MODELS / f"ppo_{a.rules}_combined_s0.zip")
    model = widen(MaskablePPO.load(init, device="cpu"), cfg)
    log, data = [], []
    best = FastPolicy(model)
    for it in range(1, a.iters + 1):
        t0 = time.time()
        seeds = [LABEL_SEED0 + 10_000 * it + e for e in range(a.episodes)]
        cache = LABELS / (f"{a.rules}_it{it}_{fingerprint(model)}_n{a.episodes}_e{a.eps}_s{a.n_sims}_d{a.deliveries}"
                          f"{'_quick' if a.quick else ''}.pkl")
        if cache.exists():
            new = pd.read_pickle(cache)
            print(f"labels from {cache}")
        else:
            jobs = [(a.rules, best, sd, a.eps, a.n_sims, a.deliveries) for sd in seeds]
            with ProcessPoolExecutor(a.workers) as ex:
                new = [row for rows in ex.map(job_wrapper, jobs, chunksize=4) for row in rows]
            LABELS.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(new, cache)
        data += new
        t_label = time.time() - t0
        cand = widen(MaskablePPO.load(init, device="cpu"), cfg)      # same architecture, then pi_{k-1}'s weights
        cand.policy.load_state_dict(model.policy.state_dict())
        stats = train(cand, data, a.epochs, a.lr, loss=a.loss, seed=it)
        val = validate({"prev": best, "cand": FastPolicy(cand)}, a.rules, a.val_inst, a.val_runs, a.deliveries)
        key = ["instance_idx", "run"]
        c = val[val.policy == "cand"].set_index(key).cost
        p = val[val.policy == "prev"].set_index(key).cost
        r = paired_pct(c, p)
        accept = r["mean"] < 0
        row = dict(rules=a.rules, iter=it, labels_new=len(new), labels_total=len(data), **stats,
                   val_cost_prev=p.mean(), val_cost_cand=c.mean(), val_vs_prev=r["mean"], val_ci=r["ci"],
                   accepted=accept, minutes_labelling=t_label / 60)
        log.append(row)
        print(pd.Series(row).to_string(), flush=True)
        if accept:
            model = cand
            best = FastPolicy(model)
            model.save(MODELS / f"api_{a.rules}_combined{tag}_it{it}")
        else:
            print(f"iteration {it} did not improve on validation; stopping")
            break
    pd.DataFrame(log).to_csv(Path("results") / f"distill_{a.rules}{tag}.csv", index=False)


def job_wrapper(args):
    torch.set_num_threads(1)
    return label_job(args)


if __name__ == "__main__":
    main()
