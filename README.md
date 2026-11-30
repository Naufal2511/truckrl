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
  instance.py    synthetic route generator + loaders for the Alcaraz routes and the US routes
  sim.py         event-based stochastic simulator (pure step function)
  policies.py    regulation-following driver, fixed "rest every H hours" driver, random
  rollout.py     one-step Monte Carlo rollout with common random numbers
  dp.py          exact DP on a discretised model (the optimum reference, phase 1)
  gym_env.py     gymnasium env with action masks + observation encoder
  evaluate.py    CRN evaluation harness and summary table
scripts/
  train_ppo.py        behaviour-cloning warm start + MaskablePPO, one model per rule set
  run_experiments.py  E1 (fixed rest rules sanity check), E2 (solver comparison)
  build_us_routes.py  US route instances from FAF5 lanes, OSRM roads and NTAD rest areas
  eval_us_routes.py   baselines and PPO on the US test routes
data/us_routes.json   the built US routes (committed; raw downloads in data/raw/ are not)
tests/test_sim.py     legality, fatigue dynamics, cost accounting, DP sanity
```

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pandas matplotlib gymnasium torch stable-baselines3 sb3-contrib tabulate pytest pyvrp
git clone --depth 1 https://github.com/jjalcaraz-upct/mbrl-route external/mbrl-route   # optional: real routes
.venv/bin/python -m pytest -q tests
for r in none us eu; do .venv/bin/python scripts/train_ppo.py --rules $r --steps 400000; done
.venv/bin/python scripts/run_experiments.py            # --quick for a smoke test
.venv/bin/python scripts/eval_us_routes.py --source alcaraz --rollout   # the 19 real (Spain) routes
.venv/bin/python scripts/eval_us_routes.py --split all --rollout        # the 60 US routes
.venv/bin/python scripts/paired.py results/alcaraz_eval.csv             # paired % differences
```

Rebuilding the US routes (optional, `data/us_routes.json` is committed) needs the raw downloads in `data/raw/`
(FAF5.7.1 2018–2024 flows, `FAF5_metadata.xlsx` and `2017_CFS_Metro_Areas_with_FAF.zip` from
https://faf.ornl.gov/faf5/, and the NTAD Truck Stop Parking layer as GeoJSON), plus `pip install openpyxl pyshp`.
Then `python scripts/build_us_routes.py --n 60` (about 10 minutes: OSRM requests are cached and rate-limited).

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
| **US lanes** (which origin–destination pairs trucks run, how much) | FAF5.7.1 truck flows, 2024 tons ([ORNL mirror](https://faf.ornl.gov/faf5/)) | in `data/us_routes.json` |
| **US roads**: distances, travel times, interstate vs other, a real alternative road per leg | OSRM on OpenStreetMap (public demo server, cached) | in `data/us_routes.json` |
| **US decision points** (where a truck can stop) | NTAD Truck Stop Parking (FHWA 2019, 1,915 public rest areas) | in `data/us_routes.json`; gaps > 160 km get assumed private truck stops |
| Lighting (`lit=*` tag), speed limits | OpenStreetMap via `osmnx` / Overpass | next step (lighting on US routes is still synthetic) |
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

## Results on real routes (policies trained on synthetic instances only)

`scripts/eval_us_routes.py`, 20 paired noise seeds per route (rollout: 16 simulations per action, gated).
Differences are paired against the rule-based driver of the same rule set, with 95% CIs.

**The 19 Alcaraz routes (Spain):** 4–6k km, 5–10 stops, 50–77 h of driving per trip.
Before this run the simulator truncated these trips a day after the last time window, which cut off their
open-window return legs; the horizon now adds twice the driving time left after that stop.

| rules | policy | cost | vs. driver | late h | exp. crashes / 1000 trips |
|---|---|---|---|---|---|
| EU | rollout(EU driver) | 11204 | −11.1% ± 0.8 | 1.3 | 9.0 |
| EU | EU driver | 12598 | — | 5.0 | 14.7 |
| EU | PPO | 12809 | +1.7% ± 0.6 | 7.2 | 13.9 |
| US | rollout(US driver) | 11094 | −13.2% ± 0.8 | 2.2 | 10.0 |
| US | US driver | 12777 | — | 4.5 | 18.2 |
| US | PPO | 19172 | +50.0% ± 3.4 (all trips time out) | 22.6 | 10.6 |

**The 60 US routes** (`data/us_routes.json`): median 1,773 km and 24 h of driving, mostly 3 deliveries.

| rules | policy | cost | vs. driver | late h | exp. crashes / 1000 trips |
|---|---|---|---|---|---|
| EU | rollout(EU driver) | 5507 | −4.0% ± 0.7 | 3.7 | 4.5 |
| EU | EU driver | 5738 | — | 3.9 | 5.4 |
| EU | PPO | 7933 | +38.3% ± 3.0 (16% time out) | 12.3 | 6.0 |
| US | rollout(US driver) | 5005 | −2.6% ± 0.4 | 1.1 | 4.7 |
| US | US driver | 5140 | — | 0.9 | 5.9 |
| US | PPO | 7998 | +55.6% ± 3.4 (17% time out) | 13.4 | 6.1 |
| none | fixed 8 h | 5579 | — | 2.2 | 6.3 |
| none | PPO | 6208 | +11.3% ± 1.1 | 4.8 | 7.1 |

What these show:
- **Online rollout transfers; offline PPO does not.** Rollout needs only the simulator and a base policy, so it
  improves on the rule-based driver on every real route set, again mainly by cutting crash risk.
- **PPO trained on 3-delivery synthetic trips breaks on longer or different trips.** It is slightly worse than
  the EU driver on the Alcaraz routes and much worse elsewhere, often timing out (it learned to rest too
  much on states it never saw). Next step: train on the US training split (48 routes) and on longer trips.
- US time windows are built around a US-rules schedule, which is why the EU driver is late more often there.

### PPO trained on mixed instances (held-out routes only)

`train_ppo.py --instances mixed`: each episode is a US *training* route (40%), a synthetic trip with
2–8 deliveries (30%) or a long Alcaraz-like trip (30%). The observation adds deliveries left and hours
to truncation. Three seeds per rule set. Evaluated on the 12 US *test* routes and the 19 Alcaraz routes,
neither seen in training, 20 paired noise seeds per route. Cost difference vs. the rule-based driver
(fixed-8 h driver under no rules); seed range in brackets.

| rules | old PPO, US test | **mixed PPO, US test** | rollout, US test | old PPO, Alcaraz | **mixed PPO, Alcaraz** | rollout, Alcaraz |
|---|---|---|---|---|---|---|
| none | +12.9% | **−7.5%** [−8.6, −6.8] | — | +33.0% | **−8.7%** [−10.3, −7.0] | — |
| US | +67.6% | **±0.0%** [−0.3, +0.3] | −1.8% | +50.0% | **−7.5%** [−11.7, −2.5] | −13.2% |
| EU | +47.7% | **−3.3%** [−5.3, −0.4] | −4.5% | +1.7% | +16.7% [−7.8, +36.1] | −11.1% |

What these show:
- **The training distribution was the problem.** With the same algorithm, network and budget, PPO goes
  from 13–68% worse than the rule-based driver to matching or beating it on 5 of the 6 held-out
  settings. Time-outs on the US test routes drop from ~20% to 0–2%.
- **PPO now beats the hand-written policy where there are no rules** (−7.5% and −8.7%), mainly by
  cutting lateness. Under US rules on short trips it matches the driver, which leaves it little room.
- **Rollout is still the best method** under US and EU rules, and needs no training. The best PPO seed
  comes within 1.5 points of it (US rules, Alcaraz: −11.7% vs −13.2%).
- **EU rules on long trips are unstable across seeds.** Seed 1 gives −7.8%, but seeds 0 and 2 time out
  on 60% and 96% of Alcaraz trips. They take 9 h rests after the three reduced rests EU rules allow are used
  up. Such a rest is legal but no longer resets the driving clocks, so each one wastes 9 h. Multi-day trips
  with all reduced rests used up are rare in training. Fixes to try: oversample long EU trips, or mask
  `REST_9h` once it cannot qualify as a daily rest.

Files: `results/us_test_mixed_eval.csv`, `results/alcaraz_mixed_eval.csv`, `results/train_mixed_*.log`.
