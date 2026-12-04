"""Event-based stochastic simulator (same decision structure as Alcaraz et al.).

Decisions happen only at events:
  ARRIVED  - at a stop, not yet served         -> SERVE (waits for the window), BREAK, REST_h
  READY    - stop served, about to depart      -> DRIVE_k (pick road k), BREAK, REST_h
  ENROUTE  - at a rest area, or stopped by a legal limit mid-segment
                                               -> DRIVE (continue), BREAK, REST_h

`step(state, action, noise)` is a pure function of its inputs (it copies the
state), so the same simulator serves the gym env, rollout (with common random
numbers) and dynamic programming (with quadrature noise).

The per-step cost is
    time + distance + lateness + accident (+ optional fatigue shaping)
where the accident cost is C_A * P(crash on this segment) in "expected" mode
(a Rao-Blackwellised, low-variance signal) or C_A * 1[crash] in "sampled" mode.
Crashes are always sampled for their delay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .config import EnvConfig
from .instance import Instance, Segment
from .rules import RULESETS

# actions
DRIVE0, DRIVE1, SERVE, BREAK = 0, 1, 2, 3
REST0 = 4
# phases
ARRIVED, READY, ENROUTE, DONE = 0, 1, 2, 3
PHASE_NAMES = ["ARRIVED", "READY", "ENROUTE", "DONE"]
# activity kinds
K_DRIVE, K_WORK, K_IDLE, K_BREAK, K_REST = range(5)

MIN_DRIVE = 0.05
EPS = 1e-9

# relative hourly traffic density (normalised to mean 1), shape of typical US
# rural-interstate counts: trough ~03:00, peaks in the morning and late afternoon.
_TRAFFIC = np.array([0.35, 0.28, 0.25, 0.25, 0.32, 0.55, 0.95, 1.30, 1.40, 1.25, 1.20, 1.25,
                     1.30, 1.32, 1.40, 1.55, 1.65, 1.60, 1.35, 1.05, 0.85, 0.70, 0.55, 0.43])
_TRAFFIC = _TRAFFIC / _TRAFFIC.mean()


@dataclass(slots=True)
class Noise:
    z_speed: float = 0.0
    z_service: float = 0.0
    u_acc: float = 1.0       # crash iff u_acc < p
    e_delay: float = 1.0     # Exp(1) draw for crash delay


def sample_noise(rng: np.random.Generator) -> Noise:
    z = rng.standard_normal(2)
    return Noise(float(z[0]), float(z[1]), float(rng.random()), float(rng.exponential()))


@dataclass(slots=True)
class State:
    t: float
    stop: int
    phase: int
    F: float
    road: int = 0
    seg: int = 0
    seg_km_left: float = 0.0
    # regulation clocks
    drive_since_rest: float = 0.0
    window_since_rest: float = 0.0
    drive_since_break: float = 0.0
    nondrive_streak: float = 0.0
    ext_left: int = 0
    red_left: int = 0
    ext_today: bool = False
    # accounting
    cost: float = 0.0
    cost_time: float = 0.0
    cost_km: float = 0.0
    cost_late: float = 0.0          # booked at service (or truncation)
    cost_late_pending: float = 0.0  # lateness already unavoidable at unserved stops (dense signal)
    cost_acc: float = 0.0
    cost_fatigue: float = 0.0
    late_hours: float = 0.0
    n_late: int = 0
    late_pallets: float = 0.0       # pallets whose service finished after the window (paper objective)
    accidents: int = 0
    exp_accidents: float = 0.0
    drive_hours: float = 0.0
    night_drive_hours: float = 0.0
    km: float = 0.0
    fatigue_drive_integral: float = 0.0
    max_F: float = 0.0
    truncated: bool = False
    illegal: bool = False          # set if a drive ever exceeded a legal limit (must stay False)

    def copy(self) -> "State":
        return replace(self)


class Simulator:
    def __init__(self, instance: Instance, config: EnvConfig = EnvConfig()):
        self.inst = instance
        self.cfg = config
        self.rules = RULESETS[config.rules]
        self.rest_hours = tuple(config.rest_hours)
        self.n_actions = REST0 + len(self.rest_hours)
        self.max_roads = 2
        self.recorder: list | None = None   # set to [] to log activity blocks (used by export_traces)
        # truncate a day after the last window closes, plus twice the mean driving time of any legs
        # after that stop (e.g. an open-window return to the depot); cfg.max_hours if all windows are open
        closes = [(st.tw_close, k) for k, st in enumerate(instance.stops) if math.isfinite(st.tw_close)]
        if closes:
            close, k = max(closes)
            tail = sum(leg[0].mean_time for leg in instance.legs[k:])
            self.horizon = min(config.max_hours, close - instance.departure + 24.0 + 2.0 * tail)
        else:
            self.horizon = config.max_hours

    # ----------------------------------------------------------- helpers
    def action_name(self, a: int) -> str:
        if a >= REST0:
            return f"REST_{self.rest_hours[a - REST0]:g}h"
        return ["DRIVE_0", "DRIVE_1", "SERVE", "BREAK"][a]

    def rest_action(self, hours: float) -> int:
        return REST0 + self.rest_hours.index(hours)

    def break_len(self) -> float:
        return self.rules.break_len

    def is_night(self, t: float) -> bool:
        h = t % 24.0
        return h >= self.cfg.night_start or h < self.cfg.night_end

    def hazard(self, F: float, t: float, night: bool, seg: Segment) -> float:
        ap = self.cfg.accident
        lam = ap.base_rate * seg.risk * math.exp(ap.kappa * F)
        if night:
            lam *= ap.night_lit if seg.lit else ap.night_unlit
        if ap.use_traffic:
            lam *= _TRAFFIC[int(t % 24.0)]
        return lam

    def drive_remaining(self, s: State) -> tuple[float, float]:
        """(hours of legal driving left, hours until the next decision checkpoint)."""
        r = self.rules
        rem = math.inf
        checkpoint = math.inf
        if r.max_drive is not None:
            lim = r.max_drive
            if r.extended_drive and (s.ext_today or s.ext_left > 0):
                lim = r.extended_drive
                if not s.ext_today and r.max_drive - s.drive_since_rest > MIN_DRIVE:
                    checkpoint = r.max_drive - s.drive_since_rest   # decide whether to extend
            rem = min(rem, lim - s.drive_since_rest)
        if r.window is not None:
            rem = min(rem, r.window - s.window_since_rest)
        if r.break_after is not None:
            rem = min(rem, r.break_after - s.drive_since_break)
        return rem, min(rem, checkpoint)

    def can_drive(self, s: State) -> bool:
        return self.drive_remaining(s)[0] > MIN_DRIVE

    def legal_actions(self, s: State) -> list[int]:
        if s.phase == DONE:
            return []
        acts = []
        if s.phase == ARRIVED:
            acts.append(SERVE)
        elif self.can_drive(s):
            if s.phase == READY:
                acts.extend(range(len(self.inst.legs[s.stop])))
            else:
                acts.append(DRIVE0)
        acts.append(BREAK)
        r = self.rules
        for a in range(REST0, self.n_actions):
            h = self.rest_hours[a - REST0]
            if (self.cfg.mask_dead_rest and r.reduced_rest is not None and s.red_left <= 0
                    and r.reduced_rest - 1e-6 <= h < r.min_rest - 1e-6):
                continue
            acts.append(a)
        return acts

    def legal_mask(self, s: State) -> np.ndarray:
        m = np.zeros(self.n_actions, dtype=bool)
        m[self.legal_actions(s)] = True
        return m

    def remaining_km(self, s: State) -> float:
        """km left on the current leg (0 unless en route)."""
        if s.phase != ENROUTE:
            return 0.0
        segs = self.inst.legs[s.stop][s.road].segments
        return s.seg_km_left + sum(x.km for x in segs[s.seg + 1:])

    # ----------------------------------------------------------- dynamics
    def reset(self) -> State:
        r = self.rules
        return State(t=self.inst.departure, stop=0, phase=ARRIVED, F=self.cfg.fatigue.F0,
                     ext_left=r.extended_drive_uses, red_left=r.reduced_rest_uses,
                     max_F=self.cfg.fatigue.F0)

    def _clocks(self, s: State, dt: float, kind: int) -> None:
        r = self.rules
        s.window_since_rest += dt
        if kind == K_DRIVE:
            s.drive_since_rest += dt
            s.drive_since_break += dt
            s.nondrive_streak = 0.0
            if r.extended_drive and not s.ext_today and s.drive_since_rest > r.max_drive + 1e-6:
                s.ext_today = True
                s.ext_left -= 1
        else:
            if kind in (K_BREAK, K_REST) or r.break_counts_work:
                s.nondrive_streak += dt
            else:
                s.nondrive_streak = 0.0
            if s.nondrive_streak >= r.break_len - 1e-6:
                s.drive_since_break = 0.0

    def _evolve(self, s: State, dt: float, kind: int, seg: Segment | None = None) -> float:
        """Advance time by dt doing `kind`. Returns the integrated crash hazard."""
        if dt <= 0.0:
            return 0.0
        fp = self.cfg.fatigue
        c = self.cfg.costs
        hz = 0.0
        t0, F0 = s.t, s.F
        pts = [] if self.recorder is not None else None
        if kind in (K_BREAK, K_REST):
            b = fp.b_break if kind == K_BREAK else fp.b_rest
            if pts is not None:
                pts.extend((t0 + dt * i / 8, F0 * math.exp(-b * dt * i / 8)) for i in range(1, 9))
            s.F *= math.exp(-b * dt)
            s.t += dt
        else:
            a = fp.a_drive if kind == K_DRIVE else fp.a_work if kind == K_WORK else fp.a_idle
            remaining = dt
            h = self.cfg.substep
            while remaining > EPS:
                d = h if remaining > h else remaining
                mid = s.t + 0.5 * d
                night = self.is_night(mid)
                if kind == K_DRIVE:
                    hz += self.hazard(s.F, mid, night, seg) * d
                    s.fatigue_drive_integral += s.F * d
                    if c.fatigue_weight:
                        s.cost_fatigue += c.fatigue_weight * s.F * d
                    if night:
                        s.night_drive_hours += d
                a_eff = a * fp.night_mult if night else a
                s.F = s.F + (1.0 - s.F) * (1.0 - math.exp(-a_eff * d))
                s.t += d
                remaining -= d
                if pts is not None:
                    pts.append((s.t, s.F))
            if s.F > s.max_F:
                s.max_F = s.F
        self._clocks(s, dt, kind)
        s.cost_time += c.time_per_hour * dt
        if pts is not None:
            self.recorder.append(dict(t0=t0, t1=s.t, kind=kind, F0=F0, F1=s.F, hz=hz, pts=pts,
                                      lit=None if seg is None else seg.lit,
                                      risk=None if seg is None else seg.risk))
        return hz

    def _qualify_rest(self, s: State) -> None:
        s.drive_since_rest = 0.0
        s.window_since_rest = 0.0
        s.drive_since_break = 0.0
        s.ext_today = False

    def _drive(self, s: State, a: int, noise: Noise) -> None:
        cfg, inst = self.cfg, self.inst
        if s.phase == READY:
            s.road, s.seg = a, 0
            s.seg_km_left = inst.legs[s.stop][a].segments[0].km
            s.phase = ENROUTE
        segs = inst.legs[s.stop][s.road].segments
        seg = segs[s.seg]
        n = cfg.noise
        v = seg.speed * min(max(1.0 + n.speed_sd * noise.z_speed, n.speed_lo), n.speed_hi)
        need = s.seg_km_left / v
        _, allowed = self.drive_remaining(s)
        dt = min(need, allowed)
        hz = self._evolve(s, dt, K_DRIVE, seg)
        if self.drive_remaining(s)[0] < -1e-6:
            s.illegal = True
        km = v * dt
        s.km += km
        s.drive_hours += dt
        s.cost_km += cfg.costs.per_km * km
        p = 1.0 - math.exp(-hz)
        s.exp_accidents += p
        crash = noise.u_acc < p
        if cfg.costs.accident_mode == "expected":
            s.cost_acc += cfg.costs.accident * p
        elif crash:
            s.cost_acc += cfg.costs.accident
        if crash:
            s.accidents += 1
            ap = cfg.accident
            self._evolve(s, ap.delay_min + noise.e_delay * (ap.delay_mean - ap.delay_min), K_WORK)
        if dt < need - 1e-9:
            s.seg_km_left -= km            # stopped by a legal limit / checkpoint
        else:
            s.seg += 1
            if s.seg >= len(segs):
                s.stop += 1
                s.phase = ARRIVED
                s.seg_km_left = 0.0
            else:
                s.seg_km_left = segs[s.seg].km

    def _serve(self, s: State, noise: Noise) -> None:
        stop = self.inst.stops[s.stop]
        c, n = self.cfg.costs, self.cfg.noise
        wait = stop.tw_open - s.t
        if wait > 0:
            self._evolve(s, wait, K_IDLE)
        late = s.t - stop.tw_close
        if late > 0:
            s.n_late += 1
            s.late_hours += late
            s.cost_late += c.late_fixed + c.late_per_hour * late
        svc = stop.service * min(max(1.0 + n.service_sd * noise.z_service, n.service_lo), n.service_hi)
        self._evolve(s, svc, K_WORK)
        if s.t > stop.tw_close:
            s.late_pallets += stop.pallets
        s.phase = DONE if s.stop == len(self.inst.stops) - 1 else READY

    def _truncate(self, s: State) -> None:
        c = self.cfg.costs
        first_unserved = s.stop if s.phase == ARRIVED else s.stop + 1
        for k in range(first_unserved, len(self.inst.stops)):
            s.late_pallets += self.inst.stops[k].pallets
            late = max(0.0, s.t - self.inst.stops[k].tw_close)
            s.n_late += 1
            s.late_hours += late
            s.cost_late += c.late_fixed + c.late_per_hour * late
        s.cost_late += c.truncation_penalty
        s.truncated = True
        s.phase = DONE

    def _pending_late(self, s: State) -> float:
        """Lateness cost that is already certain for stops not yet served: lateness only
        grows with time, so charging it as it accrues gives the same episode total but
        a dense signal (it telescopes into the booked cost when the stop is served)."""
        if s.phase == DONE:
            return 0.0
        c = self.cfg.costs
        first_unserved = s.stop if s.phase == ARRIVED else s.stop + 1
        tot = 0.0
        for k in range(first_unserved, len(self.inst.stops)):
            late = s.t - self.inst.stops[k].tw_close
            if late > 0:
                tot += c.late_fixed + c.late_per_hour * late
        return tot

    def step(self, s: State, a: int, noise: Noise) -> tuple[State, float]:
        """Apply action `a`; returns (next_state, cost incurred)."""
        s = s.copy()
        before = s.cost
        if a in (DRIVE0, DRIVE1):
            self._drive(s, a, noise)
        elif a == SERVE:
            self._serve(s, noise)
        elif a == BREAK:
            self._evolve(s, self.rules.break_len, K_BREAK)
        else:
            h = self.rest_hours[a - REST0]
            self._evolve(s, h, K_REST)
            r = self.rules
            if h >= r.min_rest - 1e-6:
                self._qualify_rest(s)
            elif r.reduced_rest is not None and h >= r.reduced_rest - 1e-6 and s.red_left > 0:
                s.red_left -= 1
                self._qualify_rest(s)
        if s.phase != DONE and s.t - self.inst.departure > self.horizon:
            self._truncate(s)
        self.refresh_cost(s)
        return s, s.cost - before

    def refresh_cost(self, s: State) -> None:
        """Recompute the running total `s.cost` from the accounting fields (in place). Any state built
        outside step() (e.g. a DP grid point) must go through this, or step() returns a level, not a
        per-step increment."""
        s.cost_late_pending = self._pending_late(s)
        s.cost = s.cost_time + s.cost_km + s.cost_late + s.cost_late_pending + s.cost_acc + s.cost_fatigue
        if self.cfg.objective == "paper":
            s.cost = self.paper_cost(s)

    def paper_cost(self, s: State) -> float:
        """Route cost of Alcaraz et al. (2022): late pallets + rest reductions + driving extensions."""
        r = self.rules
        return s.late_pallets + (r.reduced_rest_uses - s.red_left) + (r.extended_drive_uses - s.ext_left)


def run_episode(sim: Simulator, policy, rng: np.random.Generator, record: bool = False):
    """Roll one episode. `policy(sim, state) -> action`. Returns (final_state, events)."""
    s = sim.reset()
    events = []
    while s.phase != DONE:
        a = policy(sim, s)
        if record:
            events.append((s.t, s.phase, a, s.drive_since_rest, s.F, s.stop))
        s, _ = sim.step(s, a, sample_noise(rng))
    return s, events
