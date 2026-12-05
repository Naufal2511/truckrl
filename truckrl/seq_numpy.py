"""The trained Phase B networks in numpy, so the demo and the benchmark run without PyTorch.

Same forward passes as truckrl/seq_models.py (attention encoder, POMO+PIP pointer decoder, CaR and NeuOpt-lite
move scorers) on the same features (truckrl/seq_features.py). The weights are models/phaseb_*_<rules>.npz,
exported from the trained checkpoints by scripts/export_phaseb_numpy.py, which also checks that numpy and
PyTorch build the same routes.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .sequencing import SeqInstance
from .seq_features import Build, apply_move, moves, static_features, tour_features
from .seq_tools import surrogate_cost

D = 128
HEADS = 8
MODELS = Path(__file__).resolve().parents[1] / "models"


def _lin(w: dict, name: str):
    return w[name + ".weight"], w.get(name + ".bias")


def _apply(x: np.ndarray, wb) -> np.ndarray:
    W, b = wb
    y = x @ W.T
    return y + b if b is not None else y


def _layer_norm(x: np.ndarray, wb, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * wb[0] + wb[1]


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


class Encoder:
    """nn.TransformerEncoder(norm_first=True, ReLU, no dropout) over a linear input embedding."""

    def __init__(self, w: dict, prefix: str = "enc."):
        self.inp = _lin(w, prefix + "inp")
        self.layers = []
        k = 0
        while f"{prefix}tf.layers.{k}.norm1.weight" in w:
            p = f"{prefix}tf.layers.{k}."
            self.layers.append(dict(
                qkv=(w[p + "self_attn.in_proj_weight"], w[p + "self_attn.in_proj_bias"]),
                out=_lin(w, p + "self_attn.out_proj"), ff1=_lin(w, p + "linear1"), ff2=_lin(w, p + "linear2"),
                n1=(w[p + "norm1.weight"], w[p + "norm1.bias"]), n2=(w[p + "norm2.weight"], w[p + "norm2.bias"])))
            k += 1

    def __call__(self, x: np.ndarray) -> np.ndarray:             # (B, N, 6) -> (B, N, D)
        h = _apply(x.astype(np.float32), self.inp)
        B, N, _ = h.shape
        dh = D // HEADS
        for L in self.layers:
            y = _layer_norm(h, L["n1"])
            q, k, v = np.split(_apply(y, L["qkv"]), 3, axis=-1)
            q, k, v = (z.reshape(B, N, HEADS, dh).transpose(0, 2, 1, 3) for z in (q, k, v))
            att = _softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh))
            o = (att @ v).transpose(0, 2, 1, 3).reshape(B, N, D)
            h = h + _apply(o, L["out"])
            y = _layer_norm(h, L["n2"])
            h = h + _apply(np.maximum(_apply(y, L["ff1"]), 0.0), L["ff2"])
        return h


class Constructor:
    """POMO + PIP pointer decoder."""

    def __init__(self, w: dict):
        self.enc = Encoder(w)
        self.dyn, self.q, self.k = _lin(w, "dyn"), _lin(w, "q"), _lin(w, "k")

    def logits(self, h, cur, dyn, glob, mask):
        ctx = np.concatenate([h.mean(1), h[np.arange(len(cur)), cur], glob], -1)
        keys = _apply(h + _apply(dyn, self.dyn), self.k)
        u = np.einsum("bd,bnd->bn", _apply(ctx, self.q), keys) / math.sqrt(D)
        u = 10.0 * np.tanh(u)
        return np.where(mask, u, -1e9)


class Improver:
    """Scores every 2-opt / relocate move from the embeddings of the nodes it touches (CaR, NeuOpt-lite)."""

    def __init__(self, w: dict, enc: Encoder):
        self.enc = enc
        self.tour, self.kind = _lin(w, "tour"), w["kind.weight"]
        self.s0, self.s2 = _lin(w, "score.0"), _lin(w, "score.2")

    def __call__(self, h, order_idx, mv, gap):
        B = h.shape[0]
        pos_h = np.take_along_axis(h, order_idx[..., None], 1)                          # (B, n, D)
        pad = np.concatenate([h[:, :1], pos_h, h[:, :1]], 1)                            # depot at both ends
        kind, i, j = mv[:, 0], mv[:, 1], mv[:, 2]
        a, b = pad[:, i + 1] + self.kind[kind], pad[:, j + 1]
        a_prev, b_next = pad[:, i], pad[:, j + 2]
        z = np.concatenate([a, b, a_prev, b_next, np.broadcast_to(gap[:, None, :], (B, len(mv), 1))], -1)
        return _apply(np.maximum(_apply(z, self.s0), 0.0), self.s2)[..., 0]           # (B, M)


def load(rules: str = "us", models: Path = MODELS) -> dict:
    """{'construct': Constructor, 'car': Improver sharing its encoder, 'neuopt': Improver}."""
    def npz(name):
        p = models / f"phaseb_{name}_{rules}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found (scripts/export_phaseb_numpy.py writes it)")
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    con = Constructor(npz("construct"))
    car = Improver(npz("car_refine"), con.enc)
    nw = npz("neuopt")
    return dict(construct=con, car=car, neuopt=Improver(nw, Encoder(nw)))


# ------------------------------------------------------------------ the two procedures
def construct(model: Constructor, si: SeqInstance, rules: str, aug: int = 8, pip: bool = True) -> list[tuple]:
    """Greedy POMO rollouts: one per first stop and per symmetry of the map (as seq_models.construct)."""
    builds, feats = [], []
    for a in range(aug):
        fs = static_features(si, a)
        for first in range(1, si.n + 1):
            b = Build(si, rules)
            b._first = first
            builds.append(b)
            feats.append(fs)
    h = model.enc(np.stack(feats))
    for t in range(si.n):
        if t == 0:
            act = [b._first for b in builds]
        else:
            dyn, glob, mask = (np.stack(z) for z in zip(*(b.dyn(pip) for b in builds)))
            cur = np.array([b.cur for b in builds])
            act = model.logits(h, cur, dyn, glob, mask).argmax(-1).tolist()
        for b, j in zip(builds, act):
            b.step(int(j))
    return [tuple(b.order) for b in builds]


def improve(model: Improver, si: SeqInstance, starts: list[tuple], rules: str, steps: int,
            greedy: bool = True, rng: np.random.Generator | None = None) -> tuple[tuple, float]:
    """`steps` learned moves from each start; returns the best route seen and its surrogate cost."""
    rng = rng or np.random.default_rng(0)
    mv = np.array(moves(si.n))
    h0 = model.enc(static_features(si)[None])
    cur = [tuple(s) for s in starts]
    cur_c = [surrogate_cost(si, o, rules) for o in cur]
    best, best_c = list(cur), list(cur_c)
    for _ in range(steps):
        tf = np.stack([tour_features(si, o, rules) for o in cur])
        h = h0 + _apply(tf, model.tour)
        idx = np.array([list(o) for o in cur])
        gap = np.array([[(c - b) / 1000.0] for c, b in zip(cur_c, best_c)], dtype=np.float32)
        lg = model(h, idx, mv, gap)
        if greedy:
            act = lg.argmax(-1)
        else:
            p = _softmax(lg.astype(np.float64))
            act = np.array([rng.choice(len(mv), p=row) for row in p])
        for b, a in enumerate(act.tolist()):
            cur[b] = apply_move(cur[b], tuple(mv[a].tolist()))
            cur_c[b] = surrogate_cost(si, cur[b], rules)
            if cur_c[b] < best_c[b]:
                best[b], best_c[b] = cur[b], cur_c[b]
    k = int(np.argmin(best_c))
    return best[k], best_c[k]
