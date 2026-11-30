# Learning Long-Haul Truck Decisions Under Real-World Constraints: Fatigue, Crash Risk, Hours-of-Service Rules and Route Ordering

**Mohamed Naufal Abubacker · Sanjay Thasma**

*Course project in deep reinforcement learning. Builds on Alcaraz et al. (2022), "Online model-based reinforcement
learning for decision-making in long distance routes", Transportation Research Part E 164:102790.*

[Abstract](#abstract) · [What we add](#what-we-add-to-alcaraz-et-al-2022) · [Results at a glance](#results-at-a-glance) ·
[Method](#3-problem-formulation) · [Experiments](#6-results) · [Trip replay](#interactive-trip-replay) ·
[Reproduce](#8-reproducibility) · [Citation](#citation)

---

## Abstract

Alcaraz et al. (2022) showed that online model-based reinforcement learning helps a long-haul truck driver meet
delivery time windows under EU driving rules, on a fixed route with a single road. Real long-haul trucking adds
constraints their setting leaves out:
- a driver gets tired, and fatigue raises the chance of a crash, most of all at night and on unlit roads;
- the rules differ by region (US vs EU);
- there is often more than one road to take;
- the planner may also choose the order of the deliveries, which turns the problem into an NP-hard routing problem.

We add these constraints one layer at a time and ask what learning buys at each layer. We build an event-based
stochastic simulator with:
- fatigue that accumulates and recovers;
- a crash hazard that depends on fatigue, night, lighting and traffic, as a family of five models so conclusions
  can be checked for sensitivity;
- exact US and EU hours-of-service rules, enforced as action masks;
- a choice of roads at every leg.

We evaluate on the 19 Alcaraz routes and on 60 new US freight routes built from FAF5 lanes, OSRM roads and
federal truck-parking data.

**How we did.**
1. **Lookahead still works under the added constraints.** Gated rollout over a rule-following driver cuts cost by
   2–13% on every real route set. Most of the gain is lower crash risk: about 40% fewer expected crashes on the
   Alcaraz routes under EU rules, and 70% less lateness.
2. **One learned policy transfers across routes once it is trained on the right mix.** Alcaraz et al. trained one
   DQN per route (8–70 h each). Our single PPO model per rule set, trained in about 10 CPU-minutes on a mix of
   real and multi-length synthetic trips, matches or beats the rule-following driver in 5 of 6 held-out settings.
   Trained on short synthetic trips only, it was 13–68% worse.
3. **Choosing the stop order matters a great deal:** the best simple heuristic is 22–50% above the optimum. The
   crash-risk model rarely changes which order is best; risk is decided by *how* a route is driven.
4. **Learned routing works best combined with search.** We implement compact versions of the three strongest
   published neural routing methods (POMO+PIP, CaR, NeuOpt). The published ranking holds (CaR is best), and all
   three beat PyVRP on this problem. Learned routes used as starting points for a simulator-scored local search
   come within 0.1–1.6% of the best known route, in about half the time of random restarts.

---

## What we add to Alcaraz et al. (2022)

| | Alcaraz et al. (2022) | This work |
|---|---|---|
| **Driver state** | Working-time clocks | Working-time clocks **+ fatigue** (builds faster at night, recovers with rest) |
| **Safety** | Not modelled | **Crash hazard** from fatigue × night × lighting × traffic; expected crash cost; 5-model family |
| **Driving rules** | EU (incl. split breaks and split rests) | **US and EU** (and a no-rules setting); split breaks and rests not modelled |
| **Roads** | One fixed road per leg | **Two roads per leg**: interstate (lit more often, safer) or rural (shorter, riskier) |
| **Uncertainty** | Stochastic speed and service time; incidents | Stochastic speed and service time; **crash-induced delays** |
| **Objective** | Late pallets + rest reductions + driving extensions | Time + distance + lateness + **expected crash cost**, in USD |
| **Routes** | 19 Spain → Germany routes (6 evaluated) | The same 19 routes **+ 60 new US routes** (48 train / 12 test) |
| **Stop order** | Fixed | Fixed (Phase A) **and chosen** (Phase B: NP-hard routing) |
| **Methods** | Base policy; DQN trained per route; rollout with MCTS | Exact DP; gated rollout; **one PPO per rule set for all routes**; neural routing (POMO+PIP, CaR, NeuOpt) and PyVRP |

---

## Results at a glance

| Question | Answer | Evidence |
|---|---|---|
| Does lookahead still help once fatigue, crash risk and HOS rules are added? | **Yes**: −2 to −13% cost on all real routes, mostly through lower crash risk | §6.3, Table 3 |
| Does offline RL (PPO) transfer from synthetic to real routes? | **Only with the right training distribution**: from +13…+68% to −8…0% | §6.3, Table 4 |
| How close is learning to the optimum on small trips? | Rollout over PPO closes about two thirds of the PPO–DP gap | §6.2, Table 2 |
| Does the delivery order matter under HOS rules and crash risk? | **Yes, a lot**: best simple heuristic +22–50% above the optimum | §6.5, Table 6 |
| Does crash risk change the best order? | **Rarely**: same order in 60–100% of instances, ≤ 6% cost difference | §6.5, Table 6 |
| Which learned routing method works best? | **Learned starts + local search** (0.1–1.6% from the reference); the gain over one-start search is mostly from multiple starts, and learned starts halve the search time | §6.6, Table 7, Fig. 3 |

<p align="center">
  <img src="results/e2_delay_vs_risk.png" width="70%" alt="Delay versus crash risk of each policy"><br>
  <em>Figure 1. Delay vs. expected crash risk per policy (E2, synthetic trips). The learned and lookahead
  policies move down: much lower risk for almost no extra delay.</em>
</p>

### Interactive trip replay

[**`results/trip_replay.html`**](results/trip_replay.html) replays 9 drivers on the same routes and noise seeds,
on a shared timeline. For each driver it shows a duty-status log, the fatigue track, crash risk per block and the
averaged E2 results. It loads `results/traces.json`, so serve the folder rather than opening the file directly:

```bash
python3 -m http.server 8000 -d results      # then open http://localhost:8000/trip_replay.html
```

Regenerate the traces with `.venv/bin/python scripts/export_traces.py`.

---

## 1 Introduction

Driver fatigue is a factor in a large share of large-truck crashes, and HOS regulations are the main
policy lever against it. HOS rules are *duration* limits: 11 h of driving per shift in the US, 9 h in the EU.
Yet the risk of a crash depends on *how* those hours are spent: how fatigued the driver already is, whether
the road is lit, and whether it is night. A driver can be fully legal and still drive the riskiest hours of
the trip at 3 a.m. on an unlit rural road.

Alcaraz et al. (2022) showed that online model-based RL helps a truck driver meet time windows on real routes.
We keep their event-based decision structure and routes, add the constraints above (fatigue, crash risk, US and
EU rules, road choice, and the choice of stop order), and ask what learning buys at each level.

**Contributions.**

1. **A fatigue- and lighting-aware crash-risk model inside an exact HOS simulator.** Fatigue dynamics plus a
   *family* of five crash-hazard models, so every conclusion can be checked for sensitivity to the risk
   assumptions. US and EU rules are enforced as action masks, not penalties (§3).
2. **A solver ladder on the same simulator:** exact DP on a discretised model, gated rollout with common random
   numbers, and behaviour-cloned PPO. This shows how far each step is from the optimum (§4, §6.1–6.2).
3. **New real-world instances:** 60 US long-haul routes built from FAF5 freight lanes, OSRM road
   geometry (with a real alternative road per leg) and 1,915 federal truck-parking sites (§5.1).
4. **A transfer study** showing that PPO's failure on real routes is a training-distribution problem with a
   concrete diagnosis, and how to fix it (§6.3–6.4).
5. **An extension to the NP-hard routing level.** Choosing the delivery order under HOS rules and crash
   risk; a go/no-go analysis by exhaustive enumeration; and a benchmark of three state-of-the-art neural
   routing methods against the optimum and PyVRP (§6.5–6.6).

---

## 2 Related work

**Truck driver scheduling and routing.** Combining vehicle routing with drivers' working-hour rules goes back to
Goel (2009). Exact branch-and-price (Goel & Irnich 2017) and bidirectional labelling (Tilk & Goel 2020)
methods exist, and Goel & Vidal (2014) compare HOS regimes internationally. Fu & Ma (2022) add biomathematical
fatigue *constraints* to long-haul routing and solve it with tabu search. These methods assume deterministic
travel times. None of them prices *expected crash risk* as a cost, and none learns a policy.

**Learning-based decisions on routes.** Alcaraz et al. (2022) apply online model-based RL to a single truck on a
fixed route. We keep their event-based decision structure, noise model and routes. Our rollout follows
Bertsekas's rollout / approximate-DP view, and our warm start follows the demonstration-based RL literature.

**Neural combinatorial optimisation.** Attention-based constructive policies (Kool et al. 2019) trained with
POMO's multi-start baseline (Kwon et al. 2020) are the standard backbone. Hard time windows are their main
weakness. PIP (Bi et al. 2024) adds preventative masking. Construct-and-Refine, CaR (Bi et al. 2025/26), pairs
construction with a short learned refinement and reports the best feasibility and quality on hard-constrained
TSPTW. NeuOpt (Ma et al. 2023) learns improvement moves and explores infeasible regions. PyVRP (Wouda et al.
2024), a hybrid genetic search, is the leading classical VRPTW solver.

The full annotated bibliography, with links, is in [docs/related_work.md](docs/related_work.md).

---

## 3 Problem formulation

We model one trip as a finite-horizon MDP with event-based decision epochs, following Alcaraz et al.

**Instance.** An ordered list of stops $0,1,\dots,n$, each with a time window $[e_k, l_k]$ and a stochastic
service time. Between consecutive stops there are one or two roads: an interstate (longer, more often lit,
risk multiplier 1.0) and a rural highway (shorter, mostly unlit, multiplier 1.6). Each road is a sequence of
segments that end at rest areas, which are the decision points.

**State** $s = (t, F, \text{position}, \text{HOS clocks}, \text{reduced/extended uses left})$: wall-clock time,
fatigue $F\in[0,1]$, the current stop or road segment, and the drive/window/break clocks of the rule set.

**Actions** (11): `DRIVE_0`, `DRIVE_1` (pick a road), `SERVE`, `BREAK`, `REST_{2,4,6,8,9,10,11}h`. Illegal actions
are masked.

**Fatigue** builds while driving, working or idling, by a factor of 1.3 at night, and recovers with rest:

```math
\begin{aligned}
\text{work:}\quad & F \leftarrow F + (1-F)\left(1-e^{-a\,\Delta t}\right), && a_{\text{drive}}=0.10,\; a_{\text{work}}=0.05,\; a_{\text{idle}}=0.03\ \text{h}^{-1} \\
\text{rest:}\quad & F \leftarrow F\,e^{-b\,r}, && b=0.3\ \text{h}^{-1}
\end{aligned}
```

**Crash hazard** per driving hour, integrated in 15-minute substeps:

```math
\lambda(t) = \lambda_0 \cdot \rho_{\text{road}} \cdot e^{\kappa F(t)} \cdot m_{\text{night}}(t,\text{lit}) \cdot m_{\text{traffic}}(t)
```

The *combined* model is the default. The `fatigue`, `night`, `traffic` and `flat` variants switch individual
factors off, so conclusions can be reported across the whole model family. A crash costs $C_A$ and adds a delay
of 1 h + Exp(mean 2 h).

**Cost** (to be minimised):

```math
\begin{aligned}
c \;=\;& 40\,\tfrac{\text{USD}}{\text{h}} \cdot \text{time} \;+\; 0.6\,\tfrac{\text{USD}}{\text{km}} \cdot \text{distance} \\
&+\; \underbrace{300\,\text{USD} \cdot N_{\text{late}} \;+\; 100\,\tfrac{\text{USD}}{\text{h}} \cdot \text{lateness}}_{\text{soft time windows}} \\
&+\; C_A \cdot \Pr(\text{crash})
\end{aligned}
```

where $N_{\text{late}}$ is the number of stops reached after their window closes.

The crash term is charged in expectation per segment, a Rao-Blackwellised signal with the same mean and far
less variance than sampling rare crashes. Crashes are still sampled for their delay.

**Hours-of-service rules** (enforced as masks):

| | Max driving | Duty window | Daily rest | Break |
|---|---|---|---|---|
| **US** | 11 h | 14 h | 10 h | 30 min after 8 h of driving |
| **EU** | 9 h (10 h twice) | 13 h | 11 h (9 h up to 3×) | 45 min after 4.5 h |
| **none** | — | — | 8 h resets clocks | — |

Not modelled: sleeper-berth splits, the EU 15+30 split break, weekly limits.

**Default magnitudes** (rough, and swept rather than trusted). The large-truck crash rate is about 1.7
police-reported crashes per million miles, roughly $10^{-4}$ per driving hour, so $\lambda_0 = 4\cdot10^{-5}$ and
the multipliers bring the average back to about $10^{-4}$. $C_A$ = USD 200k is the order of FMCSA per-crash
cost estimates. With $\kappa = 3$, a driver 11 h behind the wheel ($F\approx0.67$) is about 7× riskier.

### 3.1 The routing extension (Phase B)

The planner also chooses the **visiting order** of $n$ deliveries, a permutation $\pi$. Given $\pi$, the
problem above schedules the trip. The combined problem generalises the TSP with time windows and is NP-hard. It
is a single-truck, stochastic and risk-priced version of the vehicle routing and truck driver scheduling problem.

---

## 4 Methods

### 4.1 Scheduling level (fixed stop order)

| Method | Type | Description |
|---|---|---|
| Rule-following driver | heuristic | Drives as long as legal, takes the mandatory break, rests the minimum |
| Fixed-*H* driver | heuristic | Rests every *H* hours (no-rules setting; *H* = 8 is the teacher) |
| **DP** | exact (discretised) | Backward induction on a 0.5 h × 0.04-fatigue grid, 3-point quadrature; the optimum reference |
| **Gated rollout** | online lookahead | One-step lookahead, 16 simulations per action, common random numbers; deviates from the base policy only when the paired difference is significant ($z=1$) |
| **PPO** | offline RL | MaskablePPO, warm-started by behaviour cloning of the rule driver with ε-random DAgger-style demonstrations; one model per rule set |

**Why gating.** Late deliveries are rare but large costs. With 16 simulations the argmin over action values is
noisy, and small noisy deviations add up to missed windows. Plain rollout can therefore do worse than its own
base policy, and gating removes this (§6.2).

**Why a warm start.** With 7 rest lengths, a uniformly random legal policy times out in 100% of episodes, so
PPO from scratch learns to rest forever.

**Mixed-instance training.** Each PPO episode draws a US training route (40%), a synthetic trip with 2–8
deliveries (30%), or a long Alcaraz-like trip (30%). The observation adds deliveries left and hours to
truncation (§6.3).

### 4.2 Routing level (choosing the order)

**Surrogate cost.** One run of the rule-following driver with all noise at its mean takes 0.6 ms. Its ranking
of orders has a Spearman correlation of 0.999 with the 8-seed stochastic cost, and its best order was the true
best on every instance checked. All routing methods search and train on it. Every reported number re-scores
the chosen route with the full stochastic simulator (16 paired seeds).

| Method | Source | Our implementation |
|---|---|---|
| Exact optimum | — | Enumerate all $n!$ orders on the surrogate ($n \le 8$) |
| Window order / nearest neighbour | classic | Sort by window opening / closest next stop |
| Window order + local search | classic | Best-improvement 2-opt + relocate to a local optimum |
| Rollout(window order) | Bertsekas | Choose each next stop by completing the route with window order |
| **PyVRP** | Wouda et al. 2024 | Hybrid genetic search, open single-truck VRPTW, HOS-inflated leg times, 1 s |
| **C1: POMO + PIP** | Kwon et al. 2020; Bi et al. 2024 | Attention encoder, pointer decoder, multi-start shared baseline, 8× symmetry augmentation, preventative mask from a closed-form HOS clock |
| **C2: CaR** | Bi et al. 2025/26 | C1's top-4 routes refined by 10 steps of a learned move policy sharing C1's encoder |
| **C3: NeuOpt-lite** | Ma et al. 2023 | Learned 2-opt/relocate policy with lateness/slack features; reward = reduction of best-so-far cost |

These are compact re-implementations, not the authors' code. The differences are listed in
[`truckrl/seq_models.py`](truckrl/seq_models.py): smaller networks, 2-opt/relocate moves instead of flexible
k-opt, and CaR's construction is not trained jointly for diversity.

---

## 5 Experimental setup

### 5.1 Instances and data

No dataset is needed to *train*: the simulator generates all experience. Data provides **instances** and
**calibration**.

| Set | Size | Source | Used for |
|---|---|---|---|
| Synthetic trips | unlimited | `make_instance()`: 2–10 deliveries, 250–850 km legs, interstate + rural road | training, E1/E2 |
| **Alcaraz routes (Spain)** | 19 routes, 4–6k km, 5–10 stops, 50–77 h driving | Alcaraz et al. 2022 (`external/mbrl-route`, MIT) | held-out test |
| **US routes** | 60 routes (48 train / 12 test), median 1,773 km, 24 h driving | built here: FAF5.7.1 2024 truck tonnage lanes, OSRM roads with a real alternative per leg, NTAD Truck Stop Parking (1,915 sites) | training (train split), held-out test |
| Sequencing instances | depot + *n* customers, independent 12–36 h windows | `make_seq_instance()` | Phase B |

Calibration sources, mostly still to apply: NHTSA FARS large-truck crashes by light condition (night ×
lighting multipliers), Jovanis et al. 2011 and Hanowski et al. 2008 (risk by hours driven, which sets κ), and
FHWA TMAS (hourly traffic profile). Lighting on the real routes is still synthetic; OpenStreetMap `lit=*` is
the planned source.

### 5.2 Evaluation protocol

- **Paired comparisons.** Every policy sees the same noise seeds (common random numbers). We report the mean
  paired cost difference with a 95% CI against the reference policy of the same rule set.
- **Held-out.** The US test routes and all Alcaraz routes are never used in training, and synthetic test seeds
  are disjoint from training seeds.
- **Seeds.** PPO results on real routes are averaged over 3 training seeds, with the range reported.
- **Compute.** Everything runs on a laptop CPU (10 cores). The full E1/E2 suite takes about 9 minutes, and
  one PPO model about 10 minutes.

---

## 6 Results

### 6.1 E1: sanity check of the risk model

With a fixed "rest every *H* hours" rule and no regulation, the best *H* lies in the interior (8–11 h)
whenever risk depends on fatigue (`combined`, `fatigue`). When risk depends only on night, traffic, or is flat,
"never rest" is optimal, as it should be. The parameters do not push the agent to an extreme, and the
accident model changes the answer, so we report results across the model family.

<p align="center"><img src="results/e1_fixed_rules.png" width="65%" alt="Cost of fixed rest rules by accident model"><br>
<em>Figure 2. Cost of fixed rest rules under each crash-hazard model.</em></p>

### 6.2 E2: solver ladder on synthetic trips

**Table 2.** Mean cost ($) on 8 held-out synthetic instances (3 deliveries), 160 paired episodes. Differences with 95% CI.

| Rules | Policy | Cost | Paired difference |
|---|---|---:|---|
| none | DP optimum (discretised) | **2711** | −6.9% ± 0.6 vs PPO |
| none | Rollout over PPO (gated) | 2775 | +2.3% ± 0.5 vs DP |
| none | PPO (BC warm start) | 2912 | −5.7% ± 1.4 vs fixed-8 h |
| none | Fixed 8 h (teacher) | 3096 | — |
| none | Never rest | 3579 | — |
| US | Rollout over PPO | **2913** | −4.4% ± 0.7 vs PPO |
| US | PPO | 3048 | −2.1% ± 0.4 vs US driver |
| US | US driver | 3112 | — |
| EU | Rollout over PPO | **2950** | −2.8% ± 1.1 vs PPO |
| EU | PPO | 3045 | −1.3% ± 0.8 vs EU driver |
| EU | EU driver | 3093 | — |

- **The ranking is DP < rollout over PPO < PPO < rule-based drivers.** Rollout closes about two thirds of the
  PPO–DP gap, matching the "offline training + online lookahead" argument.
- **The savings are mostly risk, not time.** Expected crashes per 1000 trips fall from 4.0 (US driver) to
  2.6 (rollout), and from 6.7 (never rest) to 2.2 (DP).
- **Gating matters.** Over the US driver, plain rollout gives −3.5% and gated rollout −5.4%. Over the EU
  driver, plain rollout gives −1.5% (not significant) and gated rollout −3.7%.

### 6.3 Transfer to real routes

**Table 3.** Rollout and PPO trained on synthetic 3-delivery trips only. Paired difference vs. the rule-based driver.

| Route set | Rules | Rollout(driver) | PPO (synthetic only) |
|---|---|---|---|
| Alcaraz (Spain), 19 routes | EU | **−11.1% ± 0.8** | +1.7% ± 0.6 |
| | US | **−13.2% ± 0.8** | +50.0% ± 3.4 (all trips time out) |
| US, 60 routes | EU | **−4.0% ± 0.7** | +38.3% ± 3.0 (16% time out) |
| | US | **−2.6% ± 0.4** | +55.6% ± 3.4 (17% time out) |
| | none | — | +11.3% ± 1.1 vs fixed-8 h |

Rollout needs only the simulator and a base policy, so it transfers. PPO does not: it learned to over-rest on
states it never saw.

**Table 4.** PPO trained on mixed instances (§4.1), on held-out routes only. Mean over 3 seeds [range].

| Rules | Old PPO, US test | **Mixed PPO, US test** | Rollout, US test | Old PPO, Alcaraz | **Mixed PPO, Alcaraz** | Rollout, Alcaraz |
|---|---|---|---|---|---|---|
| none | +12.9% | **−7.5%** [−8.6, −6.8] | — | +33.0% | **−8.7%** [−10.3, −7.0] | — |
| US | +67.6% | **±0.0%** [−0.3, +0.3] | −1.8% | +50.0% | **−7.5%** [−11.7, −2.5] | −13.2% |
| EU | +47.7% | **−3.3%** [−5.3, −0.4] | −4.5% | +1.7% | +16.7% [−7.8, +36.1] | −11.1% |

- **The training distribution was the problem.** With the same algorithm, network and budget, PPO moves from
  13–68% worse than the driver to matching or beating it in 5 of 6 settings. Time-outs on US test routes fall
  from about 20% to 0–2%.
- **PPO beats the hand-written policy where there are no rules** (−7.5%, −8.7%), mainly by cutting lateness.
- **Rollout is still best under regulation** and needs no training. The best PPO seed comes within 1.5 points
  of it (US rules, Alcaraz).

### 6.4 Diagnosing and fixing the EU long-trip failure

Under EU rules on multi-day trips, two of three seeds time out (60% and 96% of Alcaraz trips). EU rules allow
only three reduced 9 h rests. After those, a 9 h or 10 h rest is still legal but no longer resets the
driving clocks, and these seeds keep taking them (6–8 per trip against the driver's 3), wasting 9–10 h each
time. We test two fixes with 3 seeds each:
- **(a) oversample long trips** in training (50% instead of 30%);
- **(b) mask the rests that can no longer qualify** (`EnvConfig(mask_dead_rest=True)`, off by default so all
  earlier results reproduce).

**Table 5.** EU rules, PPO vs. the EU driver, mean over 3 seeds [range]; share of trips that time out, per seed.

| Variant | US test: cost | US test: time-outs | Alcaraz: cost | Alcaraz: time-outs |
|---|---|---|---|---|
| Mixed PPO (Table 4) | **−3.3%** [−5.3, −0.4] | 0 / 0 / 2% | +16.7% [−7.8, +36.1] | 60 / 0 / 96% |
| (a) oversample long trips | −2.0% [−2.2, −1.8] | 0 / 0 / 0% | +6.1% [−6.5, +28.8] | 100 / 1 / 2% |
| (b) mask dead rests | −1.5% [−5.6, +2.7] | 0 / 0 / 0% | **±0.0%** [−3.5, +6.4] | **0 / 0 / 22%** |
| Rollout (EU driver), for reference | −4.5% | 0% | −11.1% | 1% |

- **Masking is the better fix.** On the long Alcaraz trips it brings the worst seed from +36% to +6% and
  removes time-outs in two of three seeds. Oversampling long trips helps on average, but one seed still times
  out on every trip.
- **The mask costs nothing elsewhere.** The rule-following driver and rollout are unchanged under it
  (−11.1% either way), so it removes only actions no sensible policy needs.
- **Not fully solved.** One masked seed still times out on 22% of Alcaraz trips, and PPO under EU rules remains
  less reliable than rollout. The remaining failure has not been diagnosed yet.


### 6.5 Phase B go/no-go: does the delivery order matter?

Exhaustive enumeration of all orders (720 for *n* = 6, 5,040 for *n* = 7) on 20 random instances each,
8 paired seeds, under no, US and EU rules. Windows are drawn independently of any order. Windows built around one
hidden order would make "sort by window opening" trivially optimal, so we rejected that design.

**Table 6.** Medians over instances (ranges across the three rule sets).

| | *n* = 6 | *n* = 7 |
|---|---|---|
| Median order vs. best order | +190 … +250% | +215 … +285% |
| Shortest-distance order vs. best | +104 … +129% | +84 … +110% |
| Nearest neighbour vs. best | +120 … +150% | +93 … +121% |
| **Window order** (best simple heuristic) vs. best | **+22 … +40%** | **+22 … +50%** |
| Best order ignoring crash risk vs. best | 0% (max 6%) | 0% (max 6%) |
| … and it is the same order | 80–95% of instances | 60–100% of instances |

**Go for learned routing; no-go for "risk changes the route".** The order matters a great deal, and enumeration
becomes infeasible beyond about 9 stops, which leaves room for a learned solver. Crash cost is about 20% of
the best route's cost, but it moves one-for-one with driving time. Risk is decided by *how* a route is driven,
which the scheduling level already controls, not by *which order* the stops are visited in.

### 6.6 Phase B benchmark: learned routing vs. the optimum and PyVRP

30 held-out instances per size, US rules. Gap is measured to the exact optimum for *n* = 7 and to the best route any
method found for *n* = 10 and 15. Every route is re-scored by the full stochastic simulator (16 paired seeds).
Learned models were trained on *n* = 6–10 (about 8,000 instances, under 10 minutes each on a CPU). "Local search"
is best-improvement 2-opt + relocate scored by the surrogate.

<p align="center">
  <img src="results/phaseb_benchmark.png" width="100%" alt="Gap to the reference route per method and instance size, and gap versus compute time"><br>
  <em>Figure 3. (a) Mean gap with 95% CI; values beyond 60% are drawn as arrows with their value. (b) Gap vs.
  seconds per instance at n = 15, both on log scales.</em>
</p>

**Table 7.** Mean gap (%) [share of instances where the method found the optimum or the best route], and
seconds per instance at *n* = 15.

| Method | *n* = 7 | *n* = 10 | *n* = 15 | s (*n* = 15) |
|---|---|---|---|---:|
| **C1 top-4 routes + local search** (hybrid) | **0.1** [97%] | **0.3** [80%] | **1.6** [70%] | 6.4 |
| 4 random starts + local search (control) | **0.1** [97%] | 0.4 [77%] | 2.1 [77%] | 14.7 |
| CaR route + local search (hybrid) | 1.3 [87%] | 1.5 [67%] | 4.5 [47%] | 3.0 |
| Window order + local search | 0.3 [93%] | 0.8 [63%] | 5.4 [43%] | 2.1 |
| C2: CaR | 2.8 [53%] | 9.7 [20%] | 21.9 [3%] | 1.7 |
| C1: POMO + PIP | 5.9 [30%] | 12.2 [17%] | 24.1 [0%] | 1.6 |
| C3: NeuOpt-lite | 5.5 [53%] | 22.0 [13%] | 81.6 [0%] | 0.6 |
| POMO, no PIP (ablation) | 10.6 [20%] | 20.9 [10%] | 23.5 [3%] | 1.0 |
| PyVRP (HGS, 1 s) | 11.8 [40%] | 29.4 [10%] | 49.9 [3%] | 1.0 |
| Rollout (window order) | 12.0 [37%] | 18.2 [13%] | 40.9 [0%] | 0.2 |
| Window order | 42.8 [13%] | 58.8 [0%] | 115.8 [0%] | 0.0 |
| Nearest neighbour | 183.1 [0%] | 267.9 [0%] | 332.8 [0%] | 0.0 |

What these show:
- **Learned starting routes plus local search is the best method at every size:** 0.1%, 0.3% and 1.6% from the
  reference. At *n* = 15 it is 3.5× closer than local search from window order (5.4%).
- **Most of that gain comes from having several starts.** Four random starts reach almost the same quality (0.1, 0.4,
  2.1%). What the learned starts add is **speed**: local search converges from them in about half the time (1.5 vs
  2.7 s at *n* = 10, 6.4 vs 14.7 s at *n* = 15). Per instance at *n* = 15, the learned starts are better on 7% of
  instances and worse on 23%, so the small difference in mean quality is not robust; the time saving is.
- **One refined route is not enough.** Local search from CaR's single best route (1.3, 1.5, 4.5%) beats window
  order + local search only at *n* = 15. Diverse starts matter more than one good start, which is CaR's own premise.
- **Among the purely learned methods the literature ranking holds.** CaR is best at every size, and its refinement
  improves on its own constructor by 2–3 points. PIP masking roughly halves POMO's gap inside the training range
  (*n* = 7 and 10) but not at *n* = 15. NeuOpt-lite, an improvement-only method, collapses at *n* = 15.
- **Every learned method beats PyVRP here**, but this is not a fair test of HGS on its own problem. PyVRP sees only
  per-leg HOS times and treats windows as hard, while our windows are soft and rests carry over between legs.
- These instances are in a soft-window regime: even the optimal route is late by about 20 h in total at *n* = 7,
  because windows are drawn independently of any feasible order.

---

## 7 Discussion and limitations

- **What learning buys depends on the level.** At the scheduling level, online lookahead is the most reliable
  gain and offline RL helps only with a representative training distribution. At the routing level the
  headroom over simple heuristics is large, and the published ranking of neural methods (CaR > PIP > plain POMO)
  holds. With a fast, accurate surrogate, learning pays off as a source of diverse starting routes for search,
  where it halves the time, rather than as a solver on its own (§6.6).
- **Risk acts through the schedule, not the order.** Under our hazard model, safer routing means better-timed
  rests and road choice. This is a statement about the model family, to be re-checked with a fatigue-dominated
  hazard and a higher crash cost.
- **Not yet calibrated.** Crash multipliers and lighting are synthetic. FARS-based calibration and OSM lighting
  are the next data steps.
- **Simplified rules.** No sleeper-berth splits, split breaks or weekly limits. Trips are under a week.
- **Compact re-implementations.** The neural routing methods are faithful in structure, not in scale. Their
  absolute numbers should not be compared with the original papers.

---

## 8 Reproducibility

### 8.1 Setup

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pandas matplotlib gymnasium torch stable-baselines3 sb3-contrib tabulate pytest pyvrp
git clone --depth 1 https://github.com/jjalcaraz-upct/mbrl-route external/mbrl-route   # the 19 Alcaraz routes
.venv/bin/python -m pytest -q tests
```

### 8.2 Commands per result

| Result | Command |
|---|---|
| PPO models (Tables 2–3) | `for r in none us eu; do .venv/bin/python scripts/train_ppo.py --rules $r --steps 400000; done` |
| E1, E2 (Fig. 1–2, Table 2) | `.venv/bin/python scripts/run_experiments.py` (`--quick` for a smoke test); `scripts/plot_results.py` |
| Table 3 | `scripts/eval_us_routes.py --source alcaraz --rollout`; `scripts/eval_us_routes.py --split all --rollout` |
| Mixed PPO (Table 4) | `scripts/train_ppo.py --rules $r --instances mixed --seed $s`; `scripts/eval_us_routes.py --split test --rollout --ppo-tag _mixed --seeds 0,1,2` (and `--source alcaraz`) |
| EU fixes (Table 5) | `train_ppo.py --rules eu --instances mixed --mix us=0.3,synth=0.2,long=0.5 --tag _mixlong`; `train_ppo.py --rules eu --instances mixed --mask-dead-rest --tag _maskrest` |
| Go/no-go (Table 6) | `scripts/phaseb_gonogo.py --n 7 --instances 20 --runs 8 --tw-width 12,36` |
| Routing benchmark (Table 7, Fig. 3) | `scripts/phaseb_train.py --stage construct`, then `--stage improve-shared`, `--stage improve-own`; `scripts/phaseb_bench.py --sizes 7,10,15 --instances 30`; `scripts/plot_phaseb.py` |
| Paired differences | `scripts/paired.py <eval.csv>` |
| [Trip replay](#interactive-trip-replay) (interactive) | `scripts/export_traces.py`, then `python3 -m http.server 8000 -d results` and open [`trip_replay.html`](results/trip_replay.html) |

Rebuilding the US routes (optional; `data/us_routes.json` is committed) needs the raw downloads in `data/raw/`:
FAF5.7.1 2018–2024 flows, `FAF5_metadata.xlsx` and `2017_CFS_Metro_Areas_with_FAF.zip` from
https://faf.ornl.gov/faf5/, and the NTAD Truck Stop Parking layer as GeoJSON, plus `pip install openpyxl pyshp`.
Then run `python scripts/build_us_routes.py --n 60` (about 10 minutes; OSRM requests are cached and rate-limited).

### 8.3 Repository layout

```
truckrl/
  config.py        all parameters: fatigue, crash-hazard family, costs, noise
  rules.py         US / EU / none hours-of-service rules (action masks)
  sim.py           event-based stochastic simulator (pure step function)
  instance.py      synthetic generator, Alcaraz and US route loaders, mixed training sampler
  policies.py      rule-following driver, fixed-H driver, random legal
  dp.py            exact DP on a discretised model
  rollout.py       gated one-step rollout with common random numbers
  gym_env.py       Gymnasium env with action masks and observation encoder
  evaluate.py      paired evaluation harness
  sequencing.py    Phase B instances: any visiting order -> a fixed-order instance
  seq_tools.py     surrogate cost, HOS clock, routing baselines, PyVRP baseline
  seq_models.py    C1 POMO+PIP, C2 CaR, C3 NeuOpt-lite
scripts/           training, evaluation, experiments, data building (see 8.2)
data/us_routes.json  the 60 US routes
docs/              research plan and annotated related work
results/           CSVs, logs, figures, trip replay page
tests/             legality, fatigue dynamics, cost accounting, DP sanity, samplers, masks
```

---

## Citation

```bibtex
@misc{abubacker2026fatigue,
  title  = {Learning Long-Haul Truck Decisions Under Real-World Constraints:
            Fatigue, Crash Risk, Hours-of-Service Rules and Route Ordering},
  author = {Abubacker, Mohamed Naufal and Thasma, Sanjay},
  year   = {2026},
  note   = {Course project}
}
```

## References

- Alcaraz, J. J., et al. (2022). Online model-based reinforcement learning for decision-making in long
  distance routes. *Transportation Research Part E* 164:102790.
- Bertsekas, D. P. (2019). *Reinforcement Learning and Optimal Control*. Athena Scientific.
- Bi, J., et al. (2024). Learning to handle complex constraints for vehicle routing problems. *NeurIPS*.
- Bi, J., et al. (2025/26). Construct-and-Refine: learning to handle constraints in routing problems
  (NeurIPS 2025; ICLR 2026, "Towards efficient constraint handling in neural solvers for routing problems").
- Fu, F., Ma, W. (2022). Long-haul vehicle routing and scheduling with biomathematical fatigue constraints.
  *Transportation Science* 56(2):404–435.
- Goel, A. (2009). Vehicle scheduling and routing with drivers' working hours. *Transportation Science* 43(1).
- Goel, A., Irnich, S. (2017). An exact method for vehicle routing and truck driver scheduling problems.
  *Transportation Science* 51(2):737–754.
- Goel, A., Vidal, T. (2014). Hours of service regulations in road freight transport: an optimization-based
  international assessment. *Transportation Science* 48(3).
- Hanowski, R. J., et al. (2008); Jovanis, P. P., et al. (2011). Crash risk by hours of driving (relative-risk
  studies used to set κ).
- Kool, W., van Hoof, H., Welling, M. (2019). Attention, learn to solve routing problems! *ICLR*.
- Kwon, Y.-D., et al. (2020). POMO: policy optimization with multiple optima for reinforcement learning. *NeurIPS*.
- Ma, Y., Cao, Z., Chee, Y. M. (2023). Learning to search feasible and infeasible regions of routing problems
  with flexible neural k-opt. *NeurIPS*.
- Tilk, C., Goel, A. (2020). Bidirectional labeling for solving vehicle routing and truck driver scheduling
  problems. *European Journal of Operational Research*.
- Wouda, N., Lan, L., Kool, W. (2024). PyVRP: a high-performance VRP solver package. *INFORMS Journal on
  Computing* 36(4):943–955.

Further references, with links, are in [docs/related_work.md](docs/related_work.md).

## Acknowledgements

The decision structure, noise model and the 19 Spanish routes come from the open-source code of Alcaraz et al.
(MIT license). The US instances use public data from ORNL/FHWA (FAF5), OpenStreetMap via OSRM, and the US DOT
National Transportation Atlas Database.
