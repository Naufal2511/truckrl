"""The three learned Phase B candidates (compact re-implementations, see docs/related_work.md).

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
from .seq_tools import HOSClock, start_clock, surrogate_cost

D = 128
T_SCALE = 72.0


# ------------------------------------------------------------------ features
def static_features(si: SeqInstance, aug: int = 0, side: float = 1400.0) -> np.ndarray:
    xy = si.xy / side
    x, y = xy[:, 0], xy[:, 1]
    sym = [(x, y), (y, x), (1 - x, y), (y, 1 - x), (x, 1 - y), (1 - y, x), (1 - x, 1 - y), (1 - y, 1 - x)][aug]
    f = np.zeros((si.n + 1, 6), dtype=np.float32)
    f[:, 0], f[:, 1] = sym
    for k in range(si.n + 1):
        lo, hi = si.tw[k]
        f[k, 2] = (lo - si.departure) / T_SCALE
        f[k, 3] = min((hi - si.departure) / T_SCALE, 3.0) if math.isfinite(hi) else 3.0
        f[k, 4] = si.service[k] / 2.0
    f[0, 5] = 1.0
    return f


class Encoder(nn.Module):
    def __init__(self, layers: int = 3):
        super().__init__()
        self.inp = nn.Linear(6, D)
        layer = nn.TransformerEncoderLayer(D, 8, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x):                       # (B, N, 6) -> (B, N, D)
        return self.tf(self.inp(x))


# ------------------------------------------------------------------ construction state
class Build:
    """One partial route under construction (python-side state for one rollout)."""

    def __init__(self, si: SeqInstance, rules: str):
        self.si, self.rules = si, rules
        self.clock, self.cur = start_clock(si), 0
        self.left, self.order = set(range(1, si.n + 1)), []

    def step(self, j: int):
        self.clock.visit(self.si, self.cur, j, self.rules)
        self.cur = j
        self.left.discard(j)
        self.order.append(j)

    def dyn(self, pip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-node dynamic features (N, 4), global features (5,), and the feasibility mask."""
        si, n = self.si, self.si.n
        f = np.zeros((n + 1, 4), dtype=np.float32)
        after = {}
        for j in self.left:
            c = self.clock.copy()
            arr = c.visit(si, self.cur, j, self.rules)
            after[j] = c
            f[j, 0] = np.clip((si.tw[j][1] - arr) / 24.0, -3, 3) if math.isfinite(si.tw[j][1]) else 3.0
            f[j, 1] = np.clip((si.tw[j][0] - arr) / 24.0, -3, 3)
            f[j, 2] = si.roads(self.cur, j)[0].mean_time / 11.0
            f[j, 3] = 1.0
        mask = np.zeros(n + 1, dtype=bool)
        for j in self.left:
            mask[j] = True
        if pip and len(self.left) > 1:
            ok = mask.copy()
            for j in self.left:
                for k in self.left - {j}:
                    c = after[j].copy()
                    if c.visit(si, j, k, self.rules) > si.tw[k][1]:
                        ok[j] = False
                        break
            if ok.any():                         # soft windows: if every move dooms a stop, allow all
                mask = ok
        c = self.clock
        g = np.array([(c.t - si.departure) / T_SCALE, c.drive / 11.0, c.window / 14.0,
                      c.since_break / 8.0, len(self.left) / n], dtype=np.float32)
        return f, g, mask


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
def moves(n: int) -> list[tuple[int, int, int]]:
    """(kind, i, j): kind 0 = 2-opt reverse positions i..j, kind 1 = relocate position i to j."""
    m = [(0, i, j) for i in range(n - 1) for j in range(i + 1, n)]
    m += [(1, i, j) for i in range(n) for j in range(n) if j != i]
    return m


def apply_move(order: tuple, mv) -> tuple:
    kind, i, j = mv
    if kind == 0:
        return order[:i] + order[i:j + 1][::-1] + order[j + 1:]
    rest = order[:i] + order[i + 1:]
    return rest[:j] + (order[i],) + rest[j:]


def tour_features(si: SeqInstance, order: tuple, rules: str) -> np.ndarray:
    """Per-node features of the current route (N, 4): position, lateness, slack, wait."""
    f = np.zeros((si.n + 1, 4), dtype=np.float32)
    c, prev = start_clock(si), 0
    for p, k in enumerate(order):
        arr = c.visit(si, prev, k, rules)
        lo, hi = si.tw[k]
        f[k, 0] = (p + 1) / si.n
        f[k, 1] = np.clip(max(0.0, arr - hi) / 24.0, 0, 3)
        f[k, 2] = np.clip((hi - arr) / 24.0, -3, 3)
        f[k, 3] = np.clip(max(0.0, lo - arr) / 24.0, 0, 3)
        prev = k
    return f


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
