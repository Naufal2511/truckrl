# Research plan

Last updated 2026-11-29. Lists the work already scoped (Phase A) and a proposed extension to
combinatorial freight routing (Phase B).

## Where the project stands

| | Rule-based driver | One-step rollout | PPO (synthetic 3-stop training) |
|---|---|---|---|
| 19 Alcaraz routes (Spain) | reference | −11 to −13% cost | +2% (EU), +50% (US, all time out) |
| 60 US routes | reference | −3 to −4% cost | +38 to +56%, 16–17% time out |

Rollout transfers to real routes; offline PPO does not. Phase A is about whether PPO can be
made to transfer. That changes the main claim of the project either way.

## Phase A: make the learned policy transfer (the scope we defined)

| # | Step | Status |
|---|---|---|
| 1 | Train on mixed instances: US training routes, 2–8 delivery synthetic trips, long Alcaraz-like trips (`train_ppo.py --instances mixed`) | done |
| 2 | Behaviour-cloning demonstrations drawn from the same mix | done (same commit) |
| 3 | Observation features for trip length: deliveries left (absolute), hours to truncation | done |
| 4 | Evaluate on held-out routes only: 12 US test routes and 19 Alcaraz routes, paired against the driver and rollout | done: PPO now matches or beats the driver in 5 of 6 settings (README) |
| 5 | 3 training seeds per rule set, reported as mean ± spread | done; EU on long trips unstable (2 of 3 seeds time out) |
| 6 | Fix EU long-trip instability (oversample long EU trips or mask non-qualifying 9 h rests), retrain EU | next |

Commands for step 4, after training:

```bash
.venv/bin/python scripts/eval_us_routes.py --split test --rollout --ppo-tag _mixed --seeds 0,1,2
.venv/bin/python scripts/eval_us_routes.py --source alcaraz --rollout --ppo-tag _mixed --seeds 0,1,2
.venv/bin/python scripts/paired.py results/us_test_mixed_eval.csv
.venv/bin/python scripts/paired.py results/alcaraz_mixed_eval.csv
```

**Done means:** a results table with old PPO and mixed PPO (3 seeds) against the driver and rollout on both
held-out sets, plus the time-out rate, all in the README.

**If PPO still loses**, in order of cost:
- Critic scale: long trips have returns around −12 in reward units against −5 on short ones, and the
  value loss after warm-start was about 7× higher. Try per-trip return normalisation or a scaled reward.
- More BC data and epochs on long trips. Timing out looks like a "rest too much" problem the expert
  never shows.
- Rollout over PPO (`--rollout-ppo`): even a weak learned base policy may give a good rollout policy.

**Contribution claims Phase A can support**

1. A fatigue- and lighting-aware crash-risk model inside an HOS-constrained, event-based truck
   simulator. The accident model is a family, so the conclusions can be checked for sensitivity.
2. Online rollout beats the regulation-following driver on two independent real route sets, mostly by
   cutting expected crashes.
3. Whether, and under which training distribution, offline RL transfers from synthetic to real routes.
   A negative result with a clear diagnosis (time-outs from an unseen trip length) still counts.

Open items that strengthen these claims (after steps 4–5):
- Lighting from OpenStreetMap `lit=*` on the US routes (currently synthetic).
- Night × lighting crash multipliers calibrated from NHTSA FARS large-truck crashes.
- Repeat result 2 under each accident model in the family.

## Phase B: RL as an approximation for NP-hard freight routing

### Does it make sense?

Yes, with one caveat on what to claim. The current problem has a **fixed stop order**, so it is a
sequential scheduling problem: an MDP that DP solves exactly on small cases. The NP-hard version
appears as soon as the planner also chooses **which order to serve the stops** (and, with several
trucks, which truck serves which stop):

- one truck: TSP with time windows + hours of service (TSPTW is NP-hard; even feasibility is hard);
- several trucks: the vehicle routing and truck driver scheduling problem (VRTDSP; Goel 2009, Goel &
  Vidal 2014), here with stochastic travel times and a crash-risk cost.

The caveat: on classical deterministic VRP, strong heuristics (HGS, LKH-3, ALNS, OR-Tools) still beat
learned constructive policies such as Kool et al. 2019 and POMO (Kwon et al. 2020). So the claim should
not be "RL beats OR solvers on VRP". It should be one where learning plausibly helps:

> When the cost of a route is only available from a stochastic, risk-aware simulator, i.e. with HOS rules,
> fatigue and night driving, a learned sequencing policy gives near-ALNS quality at a fraction of the
> computation time, and the gap is smallest where the simulator's cost differs most from distance.

### Problem

A truck (later K trucks) leaves a depot with n deliveries that have time windows and service times.
Choose the visiting order. Between consecutive stops the existing simulator handles driving, rests and
road choice, using the rule-based driver (fast) or rollout (best). Cost = the simulator's expected cost
(time, km, lateness, crash risk).

This is **two levels**: RL (or a heuristic) chooses the sequence, and Phase A's machinery schedules it.
Phase A's code is therefore reused unchanged.

### Methods to compare

Literature and the reasons for each choice: [related_work.md](related_work.md). Chosen learned method:
a **POMO-style constructor with a PIP-style preventative mask, refined by a short local search (as in
CaR)**, trained on a fast HOS-aware surrogate cost and scored with the full simulator. PyVRP (HGS) is
the strong classical baseline.

| Method | Role |
|---|---|
| Exhaustive enumeration (n ≤ 8, 40k orders) | exact optimum for small instances |
| Nearest neighbour, time-window-ordered insertion | simple baselines |
| PyVRP (HGS, Wouda et al. 2024) on HOS-inflated travel times, scored by the simulator | strong baseline at equal time budgets |
| POMO-style attention constructor + PIP-style preventative mask (Kwon 2020; Bi 2024) | main learned method |
| + short refinement (2-opt / relocate), as in CaR (Bi 2025/26) | the practical hybrid |

### Key engineering problem: evaluating a route is expensive

Scoring one order means simulating the whole trip with the driver. For training this needs a fast
surrogate: a deterministic schedule at mean speeds under the HOS rules (like `_reference_windows`) plus
expected crash risk per segment. Train on the surrogate, report results with the full stochastic
simulator, and measure how often the surrogate ranks routes the same way as the simulator.

### Data

- Instances with an unordered set of stops and a 2-road distance/time matrix. The FAF5 + OSRM +
  NTAD pipeline in `build_us_routes.py` already produces this per leg; extend it to sample 10–50
  deliveries in a freight region and query an OSRM table (cached).
- Synthetic Euclidean instances for training at scale and for the optimality-gap study.

### Experiments

- B1, small instances: optimality gap to enumeration (n = 5–8), per accident model.
- B2, scale: cost and wall-clock time against ALNS at matched time budgets, n = 10/20/50.
- B3, transfer: train on synthetic, test on US regional instances.
- B4, ablation: distance-only objective vs the risk-aware objective. Does the learned policy change
  route order to avoid night driving on unlit roads?

### Milestones

1. Sequencing instance format and a sequence-to-`Instance` builder; surrogate cost; enumeration on
   n ≤ 8. This is the go/no-go point: check how much the order matters under the risk-aware cost.
   If the best and median orders differ by only a few %, Phase B is not worth it.
2. Baselines: insertion and ALNS, scored by the simulator.
3. Attention-model training on the surrogate; B1 and B2.
4. US regional instances; B3 and B4.
5. Optional: several trucks (VRTDSP).

## Order of work

Phase A steps 4–5 first, then write up the Phase A results. Start Phase B milestone 1 only after that,
because its go/no-go check decides whether Phase B goes in the project or into future work.
