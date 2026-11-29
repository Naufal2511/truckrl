"""Train the three learned Phase B candidates on the surrogate cost (US rules by default).

    python scripts/phaseb_train.py --stage construct --batches 400     # candidate 1 (POMO + PIP)
    python scripts/phaseb_train.py --stage improve-shared --batches 300  # CaR refinement (shares 1's encoder)
    python scripts/phaseb_train.py --stage improve-own --batches 300     # candidate 3 (NeuOpt-lite)

Each batch draws one size n from --sizes and B fresh random instances (seeds disjoint from
the benchmark, which uses seeds >= 10_000). Models go to results/models/phaseb_*.pt.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from truckrl.sequencing import by_window, make_seq_instance  # noqa: E402
from truckrl.seq_models import Constructor, Encoder, Improver, construct, improve  # noqa: E402
from truckrl.seq_tools import surrogate_cost  # noqa: E402

OUT = Path("results/models")


def instances(rng, n, B, base):
    return [make_seq_instance(rng, n=n, seed=base + k, name=f"train{base + k}") for k in range(B)]


def train_construct(a, rng):
    model = Constructor()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    val = instances(np.random.default_rng(999), 7, 16, 9_000)
    val_ref = np.mean([surrogate_cost(si, by_window(si), a.rules) for si in val])
    t0 = time.time()
    for it in range(a.batches):
        n = int(rng.choice(a.sizes))
        insts = instances(rng, n, a.batch, 100_000 * (it + 1))
        orders, logp, group = construct(model, insts, a.rules, pip=True)
        cost = torch.as_tensor([surrogate_cost(insts[g], o, a.rules) for o, g in zip(orders, group)]) / 1000.0
        adv = torch.zeros_like(cost)
        for g in range(len(insts)):                       # POMO shared baseline per instance
            m = torch.as_tensor(group == g)
            adv[m] = (cost[m] - cost[m].mean()) / (cost[m].std() + 1e-6)
        loss = (adv * logp).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 25 == 0 or it == a.batches - 1:
            with torch.no_grad():
                o, _, g = construct(model, val, a.rules, greedy=True)
            c = [surrogate_cost(val[gi], oo, a.rules) for oo, gi in zip(o, g)]
            best = [min(cc for cc, gg in zip(c, g) if gg == k) for k in range(len(val))]
            print(f"[construct] it {it:4d} n={n:2d} train cost {cost.mean() * 1000:7.0f}  "
                  f"val best-of-starts {np.mean(best):7.0f} vs window order {val_ref:7.0f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    torch.save(model.state_dict(), OUT / f"phaseb_construct_{a.rules}.pt")


def train_improve(a, rng, shared: bool):
    if shared:
        con = Constructor()
        con.load_state_dict(torch.load(OUT / f"phaseb_construct_{a.rules}.pt"))
        enc = con.enc
        for p in enc.parameters():
            p.requires_grad_(False)
    else:
        enc = Encoder()
    model = Improver(enc)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    name = "car_refine" if shared else "neuopt"
    t0 = time.time()
    for it in range(a.batches):
        n = int(rng.choice(a.sizes))
        insts = instances(rng, n, a.batch, 100_000 * (it + 1) + 7)
        starts = []
        for k, si in enumerate(insts):                # half window order, half random routes
            starts.append(by_window(si) if k % 2 == 0 else tuple(int(x) + 1 for x in rng.permutation(n)))
        start_c = np.array([surrogate_cost(si, o, a.rules) for si, o in zip(insts, starts)])
        _, best_c, rew, logp = improve(model, insts, starts, a.rules, a.steps, frozen_enc=shared)
        ret = rew.flip(1).cumsum(1).flip(1)            # reward-to-go
        adv = ret - ret.mean(0, keepdim=True)
        loss = -(adv * logp).sum(1).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 25 == 0 or it == a.batches - 1:
            print(f"[{name}] it {it:4d} n={n:2d} improvement over start {100 * np.mean(1 - np.array(best_c) / start_c):5.1f}%  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    torch.save({k: v for k, v in model.state_dict().items() if shared is False or not k.startswith("enc.")},
               OUT / f"phaseb_{name}_{a.rules}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["construct", "improve-shared", "improve-own"])
    p.add_argument("--rules", default="us")
    p.add_argument("--batches", type=int, default=400)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--sizes", default="6,7,8,9,10")
    p.add_argument("--steps", type=int, default=16, help="improvement steps per episode")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.sizes = [int(x) for x in a.sizes.split(",")]
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "construct":
        train_construct(a, rng)
    else:
        train_improve(a, rng, shared=a.stage == "improve-shared")


if __name__ == "__main__":
    main()
