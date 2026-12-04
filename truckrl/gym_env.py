"""Gymnasium wrapper with invalid-action masking (sb3-contrib MaskablePPO)."""
from __future__ import annotations

import math
from typing import Callable

import gymnasium as gym
import numpy as np

from .config import EnvConfig
from .instance import Instance, make_instance
from .sim import ARRIVED, DONE, ENROUTE, READY, Simulator, State, sample_noise

OBS_DIM = 43
# Features 0-31 are the original encoding; 32-33 were added for trips of varying length;
# 34-42 look ahead to the next three stops (projected slack to each window, see _etas).
# Models trained on fewer features still work: PPOPolicy and FastPolicy feed a model only
# as many leading features as its observation space has.
LOOKAHEAD = 3
REWARD_SCALE = 1e-3


def _clip(x: float, lo: float = -5.0, hi: float = 5.0) -> float:
    return max(lo, min(hi, x))


def encode(sim: Simulator, s: State) -> np.ndarray:
    """Fixed-length, normalised observation of the (Markov) state."""
    inst, r = sim.inst, sim.rules
    o = np.zeros(OBS_DIM, dtype=np.float32)
    o[s.phase if s.phase < DONE else 0] = 1.0                       # 0-2 phase one-hot
    h = (s.t % 24.0) / 24.0 * 2 * math.pi
    o[3], o[4] = math.sin(h), math.cos(h)                           # time of day
    o[5] = float(sim.is_night(s.t))
    o[6] = (s.t - inst.departure) / 100.0
    o[7] = s.F
    o[8] = s.drive_since_rest / 11.0
    o[9] = s.window_since_rest / 14.0
    o[10] = s.drive_since_break / 8.0
    rem, _ = sim.drive_remaining(s)
    o[11] = _clip(rem / 11.0, 0.0, 2.0) if math.isfinite(rem) else 2.0
    o[12] = s.ext_left / 2.0
    o[13] = s.red_left / 3.0
    o[14] = {"none": 0.0, "us": 1.0, "eu": -1.0}[r.name]
    n_stops = len(inst.stops)
    nxt = s.stop if s.phase == ARRIVED else min(s.stop + 1, n_stops - 1)
    stop = inst.stops[nxt]
    o[15] = (n_stops - 1 - nxt) / n_stops
    o[16] = _clip((stop.tw_open - s.t) / 24.0)
    o[17] = _clip((stop.tw_close - s.t) / 24.0) if math.isfinite(stop.tw_close) else 5.0
    o[18] = stop.service / 2.0
    if s.phase == ENROUTE:
        road = inst.legs[s.stop][s.road]
        seg = road.segments[s.seg]
        o[19] = sim.remaining_km(s) / 1000.0
        o[20] = s.seg_km_left / seg.speed / 2.0
        o[21] = float(seg.lit)
        o[22] = seg.risk - 1.0
        nxt_seg = road.segments[s.seg + 1] if s.seg + 1 < len(road.segments) else None
        o[23] = float(nxt_seg.lit) if nxt_seg else 1.0
        rest_time = sim.remaining_km(s) / seg.speed
        o[24] = _clip((stop.tw_close - (s.t + rest_time)) / 24.0) if math.isfinite(stop.tw_close) else 5.0
    elif s.phase == READY:
        for k, road in enumerate(inst.legs[s.stop][:2]):
            o[25 + 3 * k] = road.mean_time / 10.0
            o[26 + 3 * k] = sum(x.km for x in road.segments if x.lit) / max(road.km, 1.0)
            o[27 + 3 * k] = road.segments[0].risk - 1.0
    # total remaining driving at mean speed on road 0 (beyond the current leg)
    first_leg = s.stop + (1 if s.phase in (READY, ENROUTE) else 0)
    o[31] = sum(inst.legs[i][0].mean_time for i in range(first_leg, len(inst.legs))) / 50.0
    # trip-length features: o[15] is a fraction of the trip, which means different things on
    # a 3-stop and a 10-stop trip, so also give the absolute count and the time left before
    # the episode is truncated (the failure mode of PPO on long real routes)
    o[32] = _clip((n_stops - 1 - nxt) / 5.0, 0.0, 3.0)
    o[33] = _clip((sim.horizon - (s.t - inst.departure)) / 100.0, -1.0, 3.0)
    # look-ahead: the original features only describe the next stop, so the state is not Markov for
    # the policy (a later window can make resting now costly). For the next LOOKAHEAD unserved stops:
    # hours of slack to the window close and to the window opening at the projected arrival time.
    if s.phase != DONE:
        for i, (j, eta) in enumerate(_etas(sim, s, LOOKAHEAD)):
            st = inst.stops[j]
            o[34 + 3 * i] = _clip((st.tw_close - eta) / 24.0) if math.isfinite(st.tw_close) else 5.0
            o[35 + 3 * i] = _clip((st.tw_open - eta) / 24.0)
            o[36 + 3 * i] = 1.0
    return o


def _etas(sim: Simulator, s: State, k: int) -> list[tuple[int, float]]:
    """Projected arrival time at each of the next k unserved stops, for a driver who continues now on
    road 0 at mean speed and takes only the breaks and minimum rests the active rules force (no EU
    extensions or reduced rests). Closed form, a few microseconds; used only as features."""
    inst, r = sim.inst, sim.rules
    max_drive = r.max_drive if r.max_drive is not None else math.inf
    win = r.window if r.window is not None else math.inf
    brk = r.break_after if r.break_after is not None else math.inf
    t, drive, window, since_break = s.t, s.drive_since_rest, s.window_since_rest, s.drive_since_break

    def drive_for(h: float) -> None:
        nonlocal t, drive, window, since_break
        while h > 1e-9:
            can = min(max_drive - drive, win - window, brk - since_break)
            if can <= 1e-9:
                if since_break >= brk - 1e-9 and drive < max_drive - 1e-9 and window < win - 1e-9:
                    t += r.break_len; window += r.break_len; since_break = 0.0
                else:
                    t += r.min_rest; drive = window = since_break = 0.0
                continue
            d = min(can, h)
            t += d; drive += d; window += d; since_break += d; h -= d

    n = len(inst.stops)
    if s.phase == ARRIVED:
        j = s.stop
    else:
        if s.phase == ENROUTE:
            road = inst.legs[s.stop][s.road]
            seg = road.segments[s.seg]
            drive_for(s.seg_km_left / seg.speed + sum(x.km / x.speed for x in road.segments[s.seg + 1:]))
        else:
            drive_for(inst.legs[s.stop][0].mean_time)
        j = s.stop + 1
    out = []
    while j < n and len(out) < k:
        st = inst.stops[j]
        out.append((j, t))
        busy = max(0.0, st.tw_open - t) + st.service
        t += busy
        window += busy
        if r.break_counts_work and busy >= r.break_len - 1e-9:
            since_break = 0.0
        if j + 1 < n:
            drive_for(inst.legs[j][0].mean_time)
        j += 1
    return out


class TruckEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig = EnvConfig(),
                 instance_fn: Callable[[np.random.Generator], Instance] | None = None,
                 seed: int | None = None, obs_dim: int = OBS_DIM):
        super().__init__()
        self.config = config
        self.instance_fn = instance_fn or (lambda rng: make_instance(rng))
        self.obs_dim = obs_dim
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (obs_dim,), np.float32)
        self.sim: Simulator | None = None
        self._np_rng = np.random.default_rng(seed)
        n_actions = 4 + len(config.rest_hours)
        self.action_space = gym.spaces.Discrete(n_actions)
        self.state: State | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_rng = np.random.default_rng(seed)
        inst = options["instance"] if options and "instance" in options else self.instance_fn(self._np_rng)
        self.sim = Simulator(inst, self.config)
        self.state = self.sim.reset()
        return encode(self.sim, self.state)[: self.obs_dim], {}

    def action_masks(self) -> np.ndarray:
        return self.sim.legal_mask(self.state)

    def step(self, action):
        a = int(action)
        if a not in self.sim.legal_actions(self.state):
            raise ValueError(f"illegal action {self.sim.action_name(a)} in phase {self.state.phase}")
        self.state, cost = self.sim.step(self.state, a, sample_noise(self._np_rng))
        done = self.state.phase == DONE
        info = {}
        if done:
            s = self.state
            info = dict(cost=s.cost, exp_accidents=s.exp_accidents, late_hours=s.late_hours,
                        duration=s.t - self.sim.inst.departure, truncated=s.truncated)
        return encode(self.sim, self.state)[: self.obs_dim], -cost * REWARD_SCALE, done, False, info


class PPOPolicy:
    """Wrap a trained MaskablePPO model as a `policy(sim, state)` callable."""

    def __init__(self, model, deterministic: bool = True):
        self.model, self.deterministic = model, deterministic

    def __call__(self, sim: Simulator, s: State) -> int:
        obs = encode(sim, s)[: self.model.observation_space.shape[0]]
        a, _ = self.model.predict(obs, action_masks=sim.legal_mask(s), deterministic=self.deterministic)
        return int(a)


class FastPolicy:
    """Greedy action of a MaskablePPO actor computed with numpy: the same action as PPOPolicy
    (deterministic), about an order of magnitude faster, and picklable, so it can serve as the base
    policy of rollout inside worker processes."""

    def __init__(self, model):
        import torch
        layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
        acts = [m for m in model.policy.mlp_extractor.policy_net if not isinstance(m, torch.nn.Linear)]
        assert all(isinstance(a, torch.nn.Tanh) for a in acts), "FastPolicy assumes tanh activations"
        self.layers = [(m.weight.detach().numpy().T.astype(np.float64), m.bias.detach().numpy().astype(np.float64))
                       for m in layers]
        a = model.policy.action_net
        self.out = (a.weight.detach().numpy().T.astype(np.float64), a.bias.detach().numpy().astype(np.float64))
        self.dim = model.observation_space.shape[0]

    def save(self, path) -> None:
        """Actor weights only (float32 .npz): enough to act, no PyTorch or SB3 needed to load."""
        arrays = {f"w{i}": w.astype(np.float32) for i, (w, _) in enumerate(self.layers)}
        arrays.update({f"b{i}": b.astype(np.float32) for i, (_, b) in enumerate(self.layers)})
        np.savez_compressed(path, dim=self.dim, n_layers=len(self.layers), out_w=self.out[0].astype(np.float32),
                            out_b=self.out[1].astype(np.float32), **arrays)

    @classmethod
    def load(cls, path) -> "FastPolicy":
        z = np.load(path)
        obj = cls.__new__(cls)
        obj.layers = [(z[f"w{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(int(z["n_layers"]))]
        obj.out = (z["out_w"].astype(np.float64), z["out_b"].astype(np.float64))
        obj.dim = int(z["dim"])
        return obj

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = obs[..., : self.dim].astype(np.float64)
        for w, b in self.layers:
            x = np.tanh(x @ w + b)
        return x @ self.out[0] + self.out[1]

    def __call__(self, sim: Simulator, s: State) -> int:
        z = self.logits(encode(sim, s))
        z[~sim.legal_mask(s)] = -np.inf
        return int(np.argmax(z))
