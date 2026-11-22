"""One-step Monte Carlo rollout (Tesauro & Galperin 1997; Bertsekas et al. 1997)
with common random numbers across candidate actions (survey Change 6).

Gated deviation. Rollout's improvement guarantee assumes exact Q-factors. With a
handful of simulations and heavy-tailed costs (a late delivery is a rare $300+
jump) the argmin over noisy estimates picks actions that are only *apparently*
better, and these small, unnecessary deviations (an extra break, a short rest)
compound into missed time windows. With `z > 0` the policy keeps the base
policy's action unless another action is better by a paired (CRN) margin:
    mean(C_a - C_base) + z * se(C_a - C_base) < 0.
z = 0 recovers plain rollout.
"""
from __future__ import annotations

import math

import numpy as np

from .sim import DONE, Simulator, State, sample_noise


def base_cost_to_go(sim: Simulator, s: State, base, rng: np.random.Generator) -> float:
    total = 0.0
    while s.phase != DONE:
        s, c = sim.step(s, base(sim, s), sample_noise(rng))
        total += c
    return total


class RolloutPolicy:
    def __init__(self, base, n_sims: int = 16, seed: int = 0, z: float = 1.0):
        self.base = base
        self.n_sims = n_sims
        self.seed = seed
        self.z = z
        self.calls = 0
        self.last_q: dict[int, float] = {}
        self.deviations = 0

    def sample_q(self, sim: Simulator, s: State) -> dict[int, np.ndarray]:
        """Per-simulation returns of every legal action; sim k uses the same noise for all actions."""
        self.calls += 1
        out = {}
        for a in sim.legal_actions(s):
            vals = np.empty(self.n_sims)
            for k in range(self.n_sims):
                rng = np.random.default_rng([self.seed, self.calls, k])
                s1, c = sim.step(s, a, sample_noise(rng))
                vals[k] = c + base_cost_to_go(sim, s1, self.base, rng)
            out[a] = vals
        return out

    def q_values(self, sim: Simulator, s: State) -> dict[int, float]:
        return {a: float(v.mean()) for a, v in self.sample_q(sim, s).items()}

    def __call__(self, sim: Simulator, s: State) -> int:
        legal = sim.legal_actions(s)
        if len(legal) == 1:
            return legal[0]
        samples = self.sample_q(sim, s)
        self.last_q = {a: float(v.mean()) for a, v in samples.items()}
        b = self.base(sim, s)
        best, best_gain = b, 0.0
        for a, v in samples.items():
            if a == b:
                continue
            d = v - samples[b]
            se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
            if d.mean() + self.z * se < 0 and d.mean() < best_gain:
                best, best_gain = a, d.mean()
        if best != b:
            self.deviations += 1
        return best
