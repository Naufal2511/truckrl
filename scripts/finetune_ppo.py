"""PPO fine-tuning of the policy-iteration model, with the learning rate chosen on validation trips.

    python scripts/finetune_ppo.py --rules us            # 3 learning rates x 1M steps, ~15 min
    python scripts/finetune_ppo.py --rules us --quick

Starting point: the best accepted model of scripts/distill.py if there is one (its critic is fitted to
returns of nearly the same policy), otherwise the E2 PPO model widened to the look-ahead features
(new input weights at zero, so it starts out acting exactly as before; its critic is already trained). The settings differ
from scripts/train_ppo.py where that matters when starting from a good policy:

  * learning rate decayed linearly to 0, and swept over --lrs (train_ppo.py used one fixed 1e-4);
  * target_kl = 0.01: SB3 stops the epochs of an update once the policy has moved that far, which
    keeps PPO from undoing the distilled policy on a noisy batch;
  * longer rollouts (1024 steps x 8 envs) and batches of 512, 5 epochs: lower-variance gradients for
    a cost whose spread between episodes is mostly noise;
  * no entropy bonus: exploration is no longer needed, and the bonus pushes towards rest lengths that
    are never good;
  * training trips from their own seed range (90_000+), so the 8 environments do not share streams.

Every --eval-every steps the current policy is scored on the validation trips (seeds 30_000+, 16
trips x 20 runs, same noise for every candidate); the best checkpoint over all learning rates is kept
only if it beats the starting model there. Writes results/models/ft_<rules>_combined.zip and
results/finetune_<rules>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from distill import MODELS, validate, widen  # noqa: E402
from truckrl.config import EnvConfig  # noqa: E402
from truckrl.gym_env import OBS_DIM, FastPolicy, TruckEnv  # noqa: E402
from truckrl.instance import make_instance  # noqa: E402
from truckrl.stats import paired_pct  # noqa: E402

TRAIN_SEED0 = 90_000
KEY = ["instance_idx", "run"]


class Validate(BaseCallback):
    def __init__(self, every: int, score):
        super().__init__()
        self.every, self.score, self.last = every, score, 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            self.score(self.model, self.num_timesteps)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="us", choices=["none", "us", "eu"])
    ap.add_argument("--init", default=None,
                    help="default: last api_<rules>_combined_it*.zip, else the widened ppo_<rules>_combined_s0.zip")
    ap.add_argument("--lrs", default="3e-5,1e-4,3e-4")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--deliveries", type=int, default=3)
    ap.add_argument("--val-inst", type=int, default=16)
    ap.add_argument("--val-runs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.lrs, a.steps, a.eval_every, a.val_inst, a.val_runs = "3e-5", 16_384, 8_192, 3, 4
    cfg = EnvConfig(rules=a.rules)
    apis = sorted(MODELS.glob(f"api_{a.rules}_combined_it[0-9].zip"))
    init = Path(a.init) if a.init else (apis[-1] if apis else MODELS / f"ppo_{a.rules}_combined_s0.zip")
    start = MaskablePPO.load(init, device="cpu")
    if start.observation_space.shape[0] < OBS_DIM:
        start = widen(start, cfg)
    val = lambda pol, name: validate({name: pol}, a.rules, a.val_inst, a.val_runs, a.deliveries)  # noqa: E731
    base = val(FastPolicy(start), "start").set_index(KEY).cost
    print(f"start {init.name}: validation cost {base.mean():.1f}", flush=True)

    log, best = [], dict(mean=0.0, path=None)
    tmp = MODELS / f"_ft_{a.rules}_best"
    for lr in [float(x) for x in a.lrs.split(",")]:
        torch.manual_seed(0)
        trips = lambda rng: make_instance(rng, n_deliveries=a.deliveries)  # noqa: E731
        env = DummyVecEnv([lambda i=i: Monitor(TruckEnv(cfg, instance_fn=trips, seed=TRAIN_SEED0 + i, obs_dim=OBS_DIM))
                           for i in range(a.n_envs)])
        model = MaskablePPO("MlpPolicy", env, seed=TRAIN_SEED0, gamma=1.0, gae_lambda=0.95, n_steps=1024,
                            batch_size=512, n_epochs=5, learning_rate=lambda p, lr=lr: lr * p, ent_coef=0.0,
                            clip_range=0.1, target_kl=0.01, policy_kwargs=dict(net_arch=[128, 128]),
                            device="cpu", verbose=0)
        model.policy.load_state_dict(start.policy.state_dict())

        def score(m, steps, lr=lr):
            c = val(FastPolicy(m), "cand").set_index(KEY).cost
            r = paired_pct(c, base)
            row = dict(rules=a.rules, lr=lr, steps=steps, val_cost=c.mean(), vs_start=r["mean"], ci=r["ci"])
            log.append(row)
            print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if r["mean"] < best["mean"]:
                best.update(mean=r["mean"], ci=r["ci"], lr=lr, steps=steps, path=tmp)
                m.save(tmp)

        model.learn(total_timesteps=a.steps, callback=Validate(a.eval_every, score))
        score(model, model.num_timesteps)          # the callback fires before the last update
    pd.DataFrame(log).to_csv(Path("results") / f"finetune_{a.rules}{'_quick' if a.quick else ''}.csv", index=False)
    if best["path"] is None:
        print("no checkpoint beat the starting model on validation; keeping it")
        return
    out = MODELS / f"ft_{a.rules}_combined{'_quick' if a.quick else ''}.zip"
    Path(f"{tmp}.zip").rename(out)
    print(f"kept lr={best['lr']} after {best['steps']} steps: {best['mean']:+.2f}% ± {best['ci']:.2f} "
          f"vs the start on validation -> {out}")


if __name__ == "__main__":
    main()
