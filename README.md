# Risk-aware long-haul trucking: fatigue, accident risk and hours-of-service rules

Course project (Mohamed Naufal Abubacker, Sanjay Thasma). It extends Alcaraz et al. (2022),
*Online model-based RL for decision-making in long distance routes* (TR-E 164, 102790).
Their code is cloned into `external/mbrl-route` (MIT license), which is not committed. We reuse its
event-based decision structure, its noise model and its 19 real routes.

## Layout

```
truckrl/
  config.py      all parameters (fatigue, accident-model family, costs, noise)
  rules.py       US / EU / none rule sets, enforced as action masks
  instance.py    synthetic route generator + loader for the Alcaraz routes
  sim.py         event-based stochastic simulator (pure step function)
  policies.py    regulation-following driver, fixed "rest every H hours" driver, random
  rollout.py     one-step Monte Carlo rollout with common random numbers
  dp.py          exact DP on a discretised model (the optimum reference, phase 1)
  gym_env.py     gymnasium env with action masks + observation encoder
  evaluate.py    CRN evaluation harness and summary table
scripts/
  train_ppo.py        behaviour-cloning warm start + MaskablePPO, one model per rule set
  run_experiments.py  E1 (fixed rest rules sanity check), E2 (solver comparison)
tests/test_sim.py     legality, fatigue dynamics, cost accounting, DP sanity
```

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pandas matplotlib gymnasium torch stable-baselines3 sb3-contrib tabulate pytest
git clone --depth 1 https://github.com/jjalcaraz-upct/mbrl-route external/mbrl-route   # optional: real routes
.venv/bin/python -m pytest -q tests
for r in none us eu; do .venv/bin/python scripts/train_ppo.py --rules $r --steps 400000; done
.venv/bin/python scripts/run_experiments.py            # --quick for a smoke test
```

Everything runs on a laptop CPU. On Colab, the same commands work after `pip install`.

## The model

**Decision epochs** follow Alcaraz et al. Decisions are made at a stop (serve / break / rest), when a stop has
been served (choose road 0 or 1 / break / rest), and at rest areas along the road or when a legal limit
forces a stop (drive on / break / rest). There are 11 actions: `DRIVE_0, DRIVE_1, SERVE, BREAK, REST_{2,4,6,8,9,10,11}h`.

**Fatigue** builds while driving, working or waiting and decays with rest:
`F <- F + (1-F)(1-e^{-a dt})` with `a_drive=0.10, a_work=0.05, a_idle=0.03` per hour, ×1.3 at night;
`F <- F e^{-b r}` with `b=0.3`.

**Crash hazard** per driving hour:
`λ = base · road_risk · e^{κF} · night(lit) · traffic(hour)`, integrated in 15-minute substeps.
This is a *family* of models (survey Change 8): `combined` (default), `fatigue`, `night`, `traffic`, `flat`.
A crash adds a delay of 1 h + Exp(mean 2 h) and costs `C_A`.

**Cost** per step:
`$40/h time + $0.6/km + lateness ($300 per late stop + $100/h) + crash cost`.
In `expected` mode (the default) the crash cost is charged as `C_A · P(crash on this segment)`. This
Rao-Blackwellised signal has the same expectation as sampling crashes and far less variance, which matters
because crashes are rare. Crashes are still sampled for their delay. Lateness is charged as soon as it
becomes unavoidable, which gives the same total per episode with a denser signal.

**Rules** (`rules.py`) are masks, not penalties:
- **US:** 11 h driving, 14 h window, 10 h rest, 30-min break after 8 h of driving.
- **EU:** 9 h driving (10 h twice), 13 h window, 11 h rest (9 h up to three times), 45-min break after 4.5 h.
- **Not modelled:** sleeper-berth splits, the 15+30 EU split break, weekly limits.

**Default magnitudes.** These are rough and should be swept, not trusted.
- The large-truck crash rate is about 1.7 police-reported crashes per million miles, roughly
  `1e-4` per driving hour. So the base rate for a fresh driver in daylight is `4e-5`, and the
  multipliers bring the average back to about `1e-4`.
- `C_A = $200k` is the order of magnitude of FMCSA per-crash cost estimates.
- `κ = 3` makes a driver at `F ≈ 0.67` (11 h behind the wheel) about 7× riskier. This is stronger than
  Jovanis et al. (2011) suggest, and the `flat` / `traffic` variants exist to test the opposite (Hanowski et al. 2008).

## Data

No dataset is needed to *train*: the simulator generates all the experience (model-based RL). Data is
needed for two other things, **instances** and **calibration**:

| Need | Source | Status |
|---|---|---|
| Real stop sequences, time windows, service times | 19 routes from Alcaraz et al. (`external/mbrl-route/routes`) | loader in `instance.py` (alt roads and lighting are synthetic) |
| Small controlled networks (proposal §7) | `make_instance()` synthetic generator | in use |
| US road geometry, road class, **lighting (`lit=*` tag)**, speed limits | OpenStreetMap via `osmnx` | next step |
| Truck volumes on US freight corridors | FHWA Freight Analysis Framework (FAF5) network | next step |
| Night × lighting crash multipliers | NHTSA FARS (`LGT_COND`: daylight / dark-lighted / dark-not-lighted), large-truck subset | for calibration |
| Crash risk by hours driven | Jovanis et al. 2011; Hanowski et al. 2008 (relative risk only) | sets κ and the model family |
| Hourly traffic profile | FHWA TMAS / Traffic Volume Trends | shape hard-coded in `sim.py` |
| Later (fleet stage) | Solomon VRPTW benchmarks; Goel's truck-driver-scheduling instances | — |

## Results so far (basic setup)

`python scripts/run_experiments.py`, 8 held-out synthetic instances (3 deliveries, about 20–25 nodes).
40 noise seeds per policy; the rollout variants use 20. The same seeds are shared across policies, so
comparisons are paired. The run takes about 9 minutes on 8 CPU cores. Tables are in
`results/summary.md`; figures are `results/e1_fixed_rules.png` and `results/e2_delay_vs_risk.png`.

**E1: sanity check (phase 1, fixed "rest every H hours" rules).**
- When risk depends on fatigue (`combined`, `fatigue`), the best H is interior (8–11 h).
- When risk depends only on night or traffic, or is flat, "never rest" or 14 h is best, as it should be.
- So the parameters do not push the agent to an extreme, and the choice of accident model changes the
  answer. That is why conclusions must be reported across the model family.

**E2: solvers.** Mean cost in $, with the paired difference to the reference policy (95% CI, 160 paired episodes):

| rules | policy | cost | vs. reference |
|---|---|---|---|
| none | DP optimum (discretised) | 2711 | −6.9% ± 0.6 vs PPO |
| none | rollout over PPO (gated) | 2775 | +2.3% ± 0.5 vs DP |
| none | PPO (BC warm start) | 2912 | −5.7% ± 1.4 vs fixed-8h |
| none | fixed 8 h (BC teacher) | 3096 | — |
| none | never rest | 3579 | — |
| US | rollout over PPO | 2913 | −4.4% ± 0.7 vs PPO |
| US | PPO | 3048 | −2.1% ± 0.4 vs US driver |
| US | US driver (max legal driving) | 3112 | — |
| EU | rollout over PPO | 2950 | −2.8% ± 1.1 vs PPO |
| EU | PPO | 3045 | −1.3% ± 0.8 vs EU driver |
| EU | EU driver (max legal driving) | 3093 | — |

What these results show:
- **Solver ranking:** DP < rollout over PPO < PPO < rule-based drivers. This matches Bertsekas's
  "offline training + online lookahead" argument: rollout on top of PPO closes about two-thirds of the
  PPO–DP gap.
- **Where the learned policies save cost:** mostly risk, not time. Expected crashes per 1000 trips drop
  from about 4.0 (US driver) to about 2.6 (rollout), and from 6.7 (never rest) to 2.2 (DP).
  The figure shows the delay-vs-risk trade-off directly.
- **Plain vs gated rollout:** plain rollout (`z=0`) can do worse than its own base policy.
  - Late deliveries are rare, large costs, so with 16 simulations the argmin over action values is noisy.
  - Those noisy small deviations add up to missed time windows.
  - Gating (deviate from the base action only when the paired CRN difference is significant,
    `RolloutPolicy(z=1)`) fixed this in every rule set. Plain vs gated over the US driver:
    −3.5% vs −5.4%; over the EU driver: −1.5% (not significant) vs −3.7%.
- **PPO needs a warm start:** with 7 rest lengths available, a random legal policy times out in 100% of
  episodes, so PPO from scratch learns to rest forever. Behaviour cloning of the rule-based driver
  (demonstrations, as in García & Fernández's taxonomy) fixes this.
- **Caveats:**
  - The DP is exact only for the discretised model (0.5 h × 0.04 fatigue grid, 3-point quadrature)
    and is run for phase 1 only.
  - Instances are synthetic; the default magnitudes are not calibrated yet.
  - Only one PPO seed has been trained.
