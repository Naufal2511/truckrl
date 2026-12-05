"""Every Phase B method of the benchmark (README Table 11), by name, for scripts/phaseb_bench.py and the demo.

`solve(name, si, rules, nets, idx)` returns the visiting order a method picks. `nets` holds the trained
networks, from numpy (truckrl/seq_numpy.py, no PyTorch needed) or from the PyTorch checkpoints that
scripts/phaseb_train.py writes. The names are the ones in results/phaseb_bench_<rules>.csv.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .sequencing import SeqInstance, by_window, nearest_neighbour
from .seq_tools import local_search, pyvrp_order, rollout_order, surrogate_cost

ROOT = Path(__file__).resolve().parents[1]

# name -> (group, short label, what it does)
METHODS = {
    "optimum": ("exact", "Optimum (all orders)",
                "Tries every possible order on the deterministic surrogate and keeps the cheapest. Exact, but n! orders: "
                "5,040 for 7 stops, 3.6 million for 10."),
    "nearest_neighbour": ("simple", "Nearest neighbour",
                          "Always drives to the closest stop not yet visited. Ignores the delivery windows."),
    "window_order": ("simple", "Earliest window first",
                     "Visits the stops in the order their delivery windows open: what a dispatcher would do."),
    "rollout(window_order)": ("search", "Rollout over earliest window",
                              "At each position tries every remaining stop next, completes by window order, keeps the best."),
    "window_order+LS": ("search", "Earliest window + local search",
                        "Starts from window order, then 2-opt and relocate moves scored by the simulator until no move helps."),
    "PyVRP (HGS, 1 s)": ("search", "PyVRP (HGS, 1 s)",
                         "State-of-the-art VRP solver (hybrid genetic search). Does not know the hours-of-service rules: "
                         "it sees each leg's driving time with the breaks and rests it forces."),
    "4 random starts + LS": ("search", "4 random starts + local search",
                             "The same local search from 4 random orders: the control for learned starts."),
    "POMO (no PIP)": ("learned", "POMO, no PIP mask",
                      "The learned constructor without the mask that hides stops that would make a window unreachable."),
    "1: POMO+PIP": ("learned", "POMO + PIP (learned)",
                    "Attention network that builds the order stop by stop (Kool et al.; POMO multi-start; PIP mask). "
                    "One greedy route per first stop and map symmetry; keeps the best."),
    "2: CaR": ("learned", "CaR (learned)",
               "Construct-and-refine: the 4 best POMO routes, each improved by 10 moves picked by a second network."),
    "3: NeuOpt-lite": ("learned", "NeuOpt-lite (learned)",
                       "Learned improvement: a network picks 2-opt / relocate moves from window order, 5n moves, 4 tries."),
    "CaR + LS": ("hybrid", "CaR + local search (ours)",
                 "The CaR route, then the simulator-scored local search."),
    "POMO+PIP top-4 + LS": ("hybrid", "Learned starts + local search (ours)",
                            "The 4 best POMO+PIP routes as starting points for the simulator-scored local search."),
}
GROUPS = {"exact": "Exact", "simple": "Simple rule", "search": "Search / solver", "learned": "Learned (neural)",
          "hybrid": "Learned + search (ours)"}


def have_pyvrp() -> bool:
    try:
        import pyvrp  # noqa: F401
    except ImportError:
        return False
    return True


def method_names(n: int, pyvrp: bool | None = None) -> list[str]:
    pyvrp = have_pyvrp() if pyvrp is None else pyvrp
    return [m for m in METHODS if (m != "optimum" or n <= 8) and (m != "PyVRP (HGS, 1 s)" or pyvrp)]


# ------------------------------------------------------------------ the networks
class NumpyNets:
    backend = "numpy"

    def __init__(self, rules: str):
        from .seq_numpy import load
        self.m = load(rules)

    def pomo(self, si, rules, pip=True, aug=8):
        from .seq_numpy import construct
        return sorted({(surrogate_cost(si, o, rules), o) for o in construct(self.m["construct"], si, rules, aug, pip)})

    def refine(self, which, si, starts, rules, steps, greedy):
        from .seq_numpy import improve
        return improve(self.m[which], si, starts, rules, steps, greedy, np.random.default_rng(0))[0]


class TorchNets:
    backend = "torch"

    def __init__(self, rules: str, models: Path = ROOT / "results" / "models"):
        import torch
        from .seq_models import Constructor, Encoder, Improver
        torch.set_num_threads(1)
        con = Constructor(); con.load_state_dict(torch.load(models / f"phaseb_construct_{rules}.pt")); con.eval()
        car = Improver(con.enc); car.load_state_dict(torch.load(models / f"phaseb_car_refine_{rules}.pt"), strict=False)
        neu = Improver(Encoder()); neu.load_state_dict(torch.load(models / f"phaseb_neuopt_{rules}.pt"))
        car.eval(); neu.eval()
        self.m = dict(construct=con, car=car, neuopt=neu)

    def pomo(self, si, rules, pip=True, aug=8):
        import torch
        from .seq_models import construct
        with torch.no_grad():
            orders, _, _ = construct(self.m["construct"], [si], rules, aug=aug, greedy=True, pip=pip)
        return sorted({(surrogate_cost(si, o, rules), o) for o in orders})

    def refine(self, which, si, starts, rules, steps, greedy):
        import torch
        from .seq_models import improve
        torch.manual_seed(0)
        with torch.no_grad():
            best, best_c, _, _ = improve(self.m[which], [si] * len(starts), starts, rules, steps, greedy=greedy)
        return best[int(np.argmin(best_c))]


def load_nets(rules: str = "us", backend: str = "auto"):
    """backend 'numpy' (models/*.npz), 'torch' (results/models/*.pt) or 'auto' (torch if its checkpoints
    and PyTorch are there, else numpy)."""
    if backend == "auto":
        try:
            import torch  # noqa: F401
            ok = (ROOT / "results" / "models" / f"phaseb_construct_{rules}.pt").exists()
        except ImportError:
            ok = False
        backend = "torch" if ok else "numpy"
    return TorchNets(rules) if backend == "torch" else NumpyNets(rules)


# ------------------------------------------------------------------ one method
def solve(name: str, si: SeqInstance, rules: str, nets, idx: int) -> tuple[int, ...]:
    n = si.n

    def multi_ls(starts):
        cache = {}
        return min((local_search(si, o, rules, cache=cache)[:2] for o in starts), key=lambda r: r[1])[0]

    def car_route():
        return nets.refine("car", si, [o for _, o in nets.pomo(si, rules)[:4]], rules, 10, greedy=True)

    if name == "optimum":
        return min(itertools.permutations(range(1, n + 1)), key=lambda o: surrogate_cost(si, o, rules))
    if name == "window_order":
        return by_window(si)
    if name == "nearest_neighbour":
        return nearest_neighbour(si)
    if name == "window_order+LS":
        return local_search(si, by_window(si), rules)[0]
    if name == "rollout(window_order)":
        return rollout_order(si, rules)[0]
    if name == "PyVRP (HGS, 1 s)":
        return pyvrp_order(si, rules, 1.0)
    if name == "POMO (no PIP)":
        return nets.pomo(si, rules, pip=False)[0][1]
    if name == "1: POMO+PIP":
        return nets.pomo(si, rules)[0][1]
    if name == "2: CaR":
        return car_route()
    if name == "3: NeuOpt-lite":
        return nets.refine("neuopt", si, [by_window(si)] * 4, rules, 5 * n, greedy=False)
    if name == "CaR + LS":
        return local_search(si, car_route(), rules)[0]
    if name == "POMO+PIP top-4 + LS":
        return multi_ls([o for _, o in nets.pomo(si, rules)[:4]])
    if name == "4 random starts + LS":
        rng = np.random.default_rng([idx, n, 7])
        return multi_ls([tuple(int(k) + 1 for k in rng.permutation(n)) for _ in range(4)])
    raise KeyError(name)
