"""Train a masked PPO driver (one policy per rule set), warm-started by behaviour cloning.

    python scripts/train_ppo.py --rules none --steps 300000
    python scripts/train_ppo.py --rules us   --steps 300000

Why the warm start: with 7 rest lengths in the action set, a uniformly random
legal policy almost never reaches the customers (100% of random episodes time
out), so PPO from scratch learns "rest forever". We therefore
  1. collect demonstrations from a rule-based driver (fixed-8h rest in phase 1,
     the regulation driver under US/EU), executed with epsilon-random actions so
     that off-expert states are visited and labelled (DAgger-style);
  2. pre-train the actor by cross-entropy on masked logits and the critic on
     Monte-Carlo returns;
  3. fine-tune with MaskablePPO.
Both checkpoints (bc_*, ppo_*) are saved so the BC policy can be reported as a baseline.

Instances (--instances):
  synth  fresh synthetic trips with --deliveries deliveries (the original setup;
         training seeds are disjoint from the evaluation seeds >= 10_000)
  mixed  each episode draws a US training route, a synthetic trip with 2-8
         deliveries or a long Alcaraz-like trip, weighted by --mix. The US test
         routes and the Alcaraz routes are never drawn. Demonstrations for the
         warm start come from the same sampler. Models get a "_mixed" tag.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from truckrl.config import EnvConfig, accident_preset  # noqa: E402
from truckrl.gym_env import REWARD_SCALE, TruckEnv, encode  # noqa: E402
from truckrl.instance import DEFAULT_MIX, make_instance, mixed_instance_fn, parse_mix  # noqa: E402
from truckrl.policies import FixedRestDriver, RegulationDriver  # noqa: E402
from truckrl.sim import DONE, Simulator, sample_noise  # noqa: E402


def make_env(cfg: EnvConfig, seed: int, instance_fn):
    def _f():
        return Monitor(TruckEnv(cfg, instance_fn=instance_fn, seed=seed))
    return _f


def expert_for(rules: str):
    return FixedRestDriver(8.0) if rules == "none" else RegulationDriver()


def collect_demos(cfg: EnvConfig, n_episodes: int, instance_fn, seed: int, eps: float):
    rng = np.random.default_rng(seed)
    expert = expert_for(cfg.rules)
    O, A, M, R = [], [], [], []
    for _ in range(n_episodes):
        sim = Simulator(instance_fn(rng), cfg)
        s = sim.reset()
        traj = []
        while s.phase != DONE:
            a_exp = expert(sim, s)
            m = sim.legal_mask(s)
            a = a_exp if rng.random() > eps else int(rng.choice(np.flatnonzero(m)))
            o = encode(sim, s)
            s, c = sim.step(s, a, sample_noise(rng))
            traj.append((o, a_exp, m, c))
        g = 0.0
        for o, a_exp, m, c in reversed(traj):
            g += c
            O.append(o); A.append(a_exp); M.append(m); R.append(-g * REWARD_SCALE)
    return (torch.as_tensor(np.array(O)), torch.as_tensor(np.array(A)),
            torch.as_tensor(np.array(M)), torch.as_tensor(np.array(R), dtype=torch.float32))


def behaviour_clone(model: MaskablePPO, data, epochs: int, lr: float = 1e-3, batch: int = 512):
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    O, A, M, R = data
    n = len(A)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot_pi = tot_v = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            values, logp, _ = pol.evaluate_actions(O[idx], A[idx], action_masks=M[idx].numpy())
            loss_pi = -logp.mean()
            loss_v = ((values.flatten() - R[idx]) ** 2).mean()
            opt.zero_grad()
            (loss_pi + 0.5 * loss_v).backward()
            opt.step()
            tot_pi += loss_pi.item() * len(idx)
            tot_v += loss_v.item() * len(idx)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  bc epoch {ep:3d}  nll {tot_pi / n:.4f}  v_mse {tot_v / n:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rules", default="none", choices=["none", "us", "eu"])
    p.add_argument("--accident", default="combined")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--instances", default="synth", choices=["synth", "mixed"])
    p.add_argument("--deliveries", type=int, default=3, help="--instances synth only")
    p.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in DEFAULT_MIX.items()),
                   help="--instances mixed only: weights of us / synth / long trips")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bc-episodes", type=int, default=3000)
    p.add_argument("--bc-epochs", type=int, default=30)
    p.add_argument("--bc-eps", type=float, default=0.15)
    p.add_argument("--out", default="results/models")
    p.add_argument("--mask-dead-rest", action="store_true", help="EU: hide 9-10 h rests that can no longer qualify as daily rest")
    p.add_argument("--tag", default=None, help="model name suffix (default: _mixed for --instances mixed)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    cfg = EnvConfig(rules=a.rules, accident=accident_preset(a.accident), mask_dead_rest=a.mask_dead_rest)
    if a.instances == "mixed":
        mix = parse_mix(a.mix)
        instance_fn = mixed_instance_fn(mix)
        print("instance mix:", ", ".join(f"{k} {w:.0%}" for k, w in mix.items()))
    else:
        instance_fn = lambda rng: make_instance(rng, n_deliveries=a.deliveries)  # noqa: E731
    env = DummyVecEnv([make_env(cfg, a.seed * 100 + i, instance_fn) for i in range(a.n_envs)])
    model = MaskablePPO("MlpPolicy", env, seed=a.seed, gamma=1.0, gae_lambda=0.95, n_steps=512,
                        batch_size=256, learning_rate=1e-4, ent_coef=0.001, clip_range=0.1,
                        policy_kwargs=dict(net_arch=[128, 128]), verbose=1, device="cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = a.tag if a.tag is not None else ("_mixed" if a.instances == "mixed" else "")
    tag = f"{a.rules}_{a.accident}{suffix}_s{a.seed}"

    if a.bc_episodes > 0:
        print(f"collecting {a.bc_episodes} demonstration episodes ...")
        data = collect_demos(cfg, a.bc_episodes, instance_fn, seed=a.seed + 7, eps=a.bc_eps)
        print(f"  {len(data[1])} labelled states")
        behaviour_clone(model, data, a.bc_epochs)
        model.save(out / f"bc_{tag}")
        print("saved", out / f"bc_{tag}")

    if a.steps > 0:
        model.learn(total_timesteps=a.steps)
    model.save(out / f"ppo_{tag}")
    print("saved", out / f"ppo_{tag}")


if __name__ == "__main__":
    main()
