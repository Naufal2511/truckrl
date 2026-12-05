"""Export the trained Phase B networks to numpy (models/phaseb_*_<rules>.npz) and check the port.

    python scripts/export_phaseb_numpy.py            # needs PyTorch and results/models/phaseb_*_us.pt

The demo and scripts/phaseb_bench.py --backend numpy then run the learned routing methods without PyTorch.
The check runs both versions on held-out instances: same encoder output and logits (to float precision)
and the same greedy routes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from truckrl.sequencing import by_window, make_seq_instance  # noqa: E402
from truckrl.seq_methods import NumpyNets, TorchNets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="us")
    ap.add_argument("--check", type=int, default=6, help="held-out instances per size to compare on")
    a = ap.parse_args()
    import torch

    for name in ("construct", "car_refine", "neuopt"):
        sd = torch.load(ROOT / "results" / "models" / f"phaseb_{name}_{a.rules}.pt")
        out = ROOT / "models" / f"phaseb_{name}_{a.rules}.npz"
        np.savez_compressed(out, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()})
        print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")

    tn, nn_ = TorchNets(a.rules), NumpyNets(a.rules)
    from truckrl.seq_features import static_features
    worst, same = 0.0, {"POMO+PIP": 0, "CaR": 0, "NeuOpt (greedy)": 0}
    total = 0
    for n in (7, 10, 15):
        for idx in range(a.check):
            si = make_seq_instance(np.random.default_rng([10_000, n, idx]), n=n, seed=10_000 + 1000 * n + idx)
            x = np.stack([static_features(si, k) for k in range(8)])
            with torch.no_grad():
                ht = tn.m["construct"].enc(torch.as_tensor(x)).numpy()
            worst = max(worst, float(np.abs(ht - nn_.m["construct"].enc(x)).max()))
            total += 1
            same["POMO+PIP"] += tn.pomo(si, a.rules)[0][1] == nn_.pomo(si, a.rules)[0][1]
            starts = [o for _, o in tn.pomo(si, a.rules)[:4]]
            same["CaR"] += tn.refine("car", si, starts, a.rules, 10, True) == nn_.refine("car", si, starts, a.rules, 10, True)
            st = [by_window(si)] * 2
            same["NeuOpt (greedy)"] += tn.refine("neuopt", si, st, a.rules, 2 * n, True) == nn_.refine("neuopt", si, st, a.rules, 2 * n, True)
    print(f"largest encoder difference, numpy vs PyTorch: {worst:.2e}")
    for k, v in same.items():
        print(f"  {k:16s} same route on {v}/{total} held-out instances")
    if worst > 1e-3 or any(v < total for v in same.values()):
        raise SystemExit("the numpy port differs from PyTorch")


if __name__ == "__main__":
    main()
