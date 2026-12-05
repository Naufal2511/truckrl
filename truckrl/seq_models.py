"""The three learned Phase B candidates (compact re-implementations; sources in the README, §4.2).

1. POMO + PIP   constructor: attention encoder + pointer decoder (Kool et al. 2019), trained
                with POMO's multi-start shared baseline and 8x symmetry augmentation (Kwon et
                al. 2020). A PIP-style preventative mask (Bi et al. 2024) hides a next stop whose
                visit would make some other unvisited window unreachable.
2. CaR          construct-and-refine (Bi et al. 2025/26): sample diverse routes from (1), then
                refine the best few with a short learned improvement policy that shares (1)'s
                encoder.
3. NeuOpt-lite  learned improvement (Ma et al. 2023): a policy picks a 2-opt or relocate move
                without scoring all moves; reward is the reduction of the best-so-far cost; the
                policy sees per-stop lateness/slack of the current route (the feature side of
                their GIRE scheme).

Deviations from the papers, stated in the write-up: smaller networks; HOS-aware arrival
features from a closed-form clock rather than learned; CaR's construction is not trained
jointly for diversity; NeuOpt uses 2-opt/relocate instead of flexible k-opt.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .sequencing import SeqInstance
from .seq_features import T_SCALE, Build, apply_move, moves, static_features, tour_features  # noqa: F401
from .seq_tools import surrogate_cost

D = 128


class Encoder(nn.Module):
    def __init__(self, layers: int = 3):
        super().__init__()
        self.inp = nn.Linear(6, D)
        layer = nn.TransformerEncoderLayer(D, 8, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x):                       # (B, N, 6) -> (B, N, D)
        return self.tf(self.inp(x))


class Constructor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.dyn = nn.Linear(4, D)
        self.q = nn.Linear(2 * D + 5, D)
        self.k = nn.Linear(D, D)

    def logits(self, h, cur, dyn, glob, mask):
        # h (B,N,D); cur (B,); dyn (B,N,4); glob (B,5); mask (B,N)
        ctx = torch.cat([h.mean(1), h[torch.arange(len(cur)), cur], glob], -1)
        keys = self.k(h + self.dyn(dyn))
        u = torch.einsum("bd,bnd->bn", self.q(ctx), keys) / math.sqrt(D)
        u = 10.0 * torch.tanh(u)
        return u.masked_fill(~mask, -1e9)


def construct(model: Constructor, insts: list[SeqInstance], rules: str, starts: str = "all",
              aug: int = 1, greedy: bool = False, pip: bool = True):
    """POMO rollouts. For each instance x augmentation, one rollout per first stop.
    Returns (orders, logp sum tensor, group index per rollout)."""
    builds, feats, group = [], [], []
    for gi, si in enumerate(insts):
        for a in range(aug):
            fs = static_features(si, a)
            for first in range(1, si.n + 1):
                b = Build(si, rules)
                builds.append(b); feats.append(fs); group.append(gi)
                b._first = first
    x = torch.as_tensor(np.stack(feats))
    h = model.enc(x)
    logp = torch.zeros(len(builds))
    n = insts[0].n
    for t in range(n):
        dyn, glob, mask = zip(*(b.dyn(pip) for b in builds))
        dyn, glob, mask = map(lambda z: torch.as_tensor(np.stack(z)), (dyn, glob, mask))
        cur = torch.as_tensor([b.cur for b in builds])
        lg = model.logits(h, cur, dyn, glob, mask)
        lp = torch.log_softmax(lg, -1)
        if t == 0:
            act = torch.as_tensor([b._first for b in builds])
        elif greedy:
            act = lg.argmax(-1)
        else:
            act = torch.multinomial(lp.exp(), 1).squeeze(1)
        if t > 0:
            logp = logp + lp.gather(1, act[:, None]).squeeze(1)
        for b, j in zip(builds, act.tolist()):
            b.step(j)
    return [tuple(b.order) for b in builds], logp, np.array(group)


# ------------------------------------------------------------------ improvement
class Improver(nn.Module):
    """Scores every candidate move from node embeddings of the nodes it touches."""

    def __init__(self, enc: Encoder):
        super().__init__()
        self.enc = enc                                # shared with the constructor (CaR)
        self.tour = nn.Linear(4, D)
        self.kind = nn.Embedding(2, D)
        self.score = nn.Sequential(nn.Linear(4 * D + 1, D), nn.ReLU(), nn.Linear(D, 1))

    def forward(self, h, order_idx, mv, gap):
        # h (B,N,D) with tour features added; order_idx (B,n) node ids by position; mv (M,3); gap (B,1)
        B = h.shape[0]
        pos_h = h.gather(1, order_idx[..., None].expand(-1, -1, D))                       # (B,n,D)
        pad = torch.cat([h[:, :1], pos_h, h[:, :1]], 1)                                   # depot at both ends
        kind, i, j = mv[:, 0], mv[:, 1], mv[:, 2]
        a, b = pad[:, i + 1], pad[:, j + 1]
        a_prev, b_next = pad[:, i], pad[:, j + 2]
        z = torch.cat([a + self.kind(kind), b, a_prev, b_next, gap[:, None, :].expand(-1, len(mv), -1)], -1)
        return self.score(z).squeeze(-1)                                                  # (B,M)


def improve(model: Improver, insts: list[SeqInstance], starts: list[tuple], rules: str, steps: int,
            greedy: bool = False, frozen_enc: bool = True):
    """Run `steps` learned moves from each start. Returns best orders, best costs,
    per-step rewards (B,T) and log-probs (B,T)."""
    B, n = len(insts), insts[0].n
    mv = torch.as_tensor(moves(n))
    with torch.set_grad_enabled(not frozen_enc and torch.is_grad_enabled()):
        h0 = model.enc(torch.as_tensor(np.stack([static_features(si) for si in insts])))
    cur = [tuple(s) for s in starts]
    cur_c = [surrogate_cost(si, o, rules) for si, o in zip(insts, cur)]
    best, best_c = list(cur), list(cur_c)
    rewards, logps = [], []
    for _ in range(steps):
        tf = torch.as_tensor(np.stack([tour_features(si, o, rules) for si, o in zip(insts, cur)]))
        h = h0 + model.tour(tf)
        idx = torch.as_tensor([list(o) for o in cur])
        gap = torch.as_tensor([[(c - b) / 1000.0] for c, b in zip(cur_c, best_c)], dtype=torch.float32)
        lg = model(h, idx, mv, gap)
        lp = torch.log_softmax(lg, -1)
        act = lg.argmax(-1) if greedy else torch.multinomial(lp.exp(), 1).squeeze(1)
        logps.append(lp.gather(1, act[:, None]).squeeze(1))
        r = []
        for b, a in enumerate(act.tolist()):
            cur[b] = apply_move(cur[b], tuple(mv[a].tolist()))
            cur_c[b] = surrogate_cost(insts[b], cur[b], rules)
            gain = max(0.0, best_c[b] - cur_c[b])
            if cur_c[b] < best_c[b]:
                best[b], best_c[b] = cur[b], cur_c[b]
            r.append(gain / 1000.0)
        rewards.append(r)
    return best, best_c, torch.as_tensor(rewards).T, torch.stack(logps, 1)
