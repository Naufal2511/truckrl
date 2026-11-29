"""Gymnasium wrapper with invalid-action masking (sb3-contrib MaskablePPO)."""
from __future__ import annotations

import math
from typing import Callable

import gymnasium as gym
import numpy as np

from .config import EnvConfig
from .instance import Instance, make_instance
from .sim import ARRIVED, DONE, ENROUTE, READY, Simulator, State, sample_noise

OBS_DIM = 34
# Features 0-31 are the original encoding; 32-33 were added for trips of varying length.
# Models trained on the original 32 features still work: PPOPolicy feeds a model only
# as many features as its observation space has.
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
    return o


class TruckEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig = EnvConfig(),
                 instance_fn: Callable[[np.random.Generator], Instance] | None = None,
                 seed: int | None = None):
        super().__init__()
        self.config = config
        self.instance_fn = instance_fn or (lambda rng: make_instance(rng))
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (OBS_DIM,), np.float32)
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
        return encode(self.sim, self.state), {}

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
        return encode(self.sim, self.state), -cost * REWARD_SCALE, done, False, info


class PPOPolicy:
    """Wrap a trained MaskablePPO model as a `policy(sim, state)` callable."""

    def __init__(self, model, deterministic: bool = True):
        self.model, self.deterministic = model, deterministic

    def __call__(self, sim: Simulator, s: State) -> int:
        obs = encode(sim, s)[: self.model.observation_space.shape[0]]
        a, _ = self.model.predict(obs, action_masks=sim.legal_mask(s), deterministic=self.deterministic)
        return int(a)
