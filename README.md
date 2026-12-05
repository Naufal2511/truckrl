# Risk-Aware Sequential Decision-Making for Long-Haul Trucking: Fatigue, Crash Risk and Hours-of-Service Rules

**Mohamed Naufal Abubacker · Sanjay Thasma**

*CSCE-642: Reinforcement Learning, course project, December 2026. Builds on Alcaraz et al. (2022), "Online model-based reinforcement
learning for decision-making in long distance routes", Transportation Research Part E 164:102790.*

A truck driver must deliver on time, obey the hours-of-service (HOS) rules, and not crash. Fatigue raises crash
risk, especially at night and on unlit roads. We build a simulator of this problem and compare dynamic
programming, rollout (online lookahead) and PPO (offline RL) on synthetic trips and on real Spanish and US routes.
We then let the planner also choose the delivery order, an NP-hard routing problem, and benchmark learned routing
methods against the optimum.

---

## Quick start: run the demo

You need **Python 3.10 or newer** and a web browser. No GPU, no PyTorch, no training: the trained models are
included in `models/`.

**macOS / Linux**

```bash
git clone https://github.com/Naufal2511/truckrl.git
cd truckrl
python3 -m venv .venv
.venv/bin/pip install numpy scipy pandas gymnasium
.venv/bin/python demo.py
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/Naufal2511/truckrl.git
cd truckrl
python -m venv .venv
.venv\Scripts\pip install numpy scipy pandas gymnasium
.venv\Scripts\python demo.py
```

`demo.py` starts a small local web app and opens it in your browser at <http://127.0.0.1:8765> (if that port is
busy it picks another and prints the address). Stop it with **Ctrl+C** in the terminal. It has two pages, switched
with the tabs at the top:

| Page | What it shows | How to use it |
|---|---|---|
| **Phase A**: how to drive a given trip | The rule-following driver, our PPO policy and our rollout planner drive the same trip with the same random travel times, on a map of a real US freight route, with a timeline of driving, breaks and rests, fatigue, crash risk and cost | Pick a route, the rules (US, EU, none), the crash-risk model, the crash cost, the random seed and the number of repeats, then press **Run** (2–20 s) |
| **Phase B**: which order to deliver in | Every routing method of the report (simple rules, local search, PyVRP, the learned POMO+PIP, CaR and NeuOpt networks, learned starts + local search, the exact optimum) on one held-out instance, each order then driven by the US driver | Pick 7, 10 or 15 deliveries and one of 30 held-out instances, then press **Run** (3–20 s) |

Useful options (`.venv/bin/python demo.py --help` lists them all):

```bash
.venv/bin/python demo.py --phaseb                          # open directly on the Phase B page
.venv/bin/python demo.py --route us:14 --rules eu          # start Phase A on US route 14 under EU rules
.venv/bin/python demo.py --out demo.html                   # write one scenario as a self-contained page, no server
```

The map tiles need an internet connection; everything else runs offline. PyVRP is optional
(`.venv/bin/pip install pyvrp`); without it, the Phase B page simply leaves PyVRP out. To retrain models or rerun
the experiments, see [Reproducibility](#8-reproducibility).

---

**Contents:** [Abstract](#abstract) · [What we add](#what-we-add-to-alcaraz-et-al-2022) ·
[Results at a glance](#results-at-a-glance) · [Phase B in short](#phase-b-in-short-choosing-the-delivery-order) ·
[The demo in detail](#the-demo-in-detail) · [Trip replay](#interactive-trip-replay) ·
[Problem](#3-problem-formulation) · [Methods](#4-methods) · [Results](#6-results) ·
[Limitations](#7-discussion-and-limitations) · [Reproducibility](#8-reproducibility) · [Citation](#citation)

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
- the daily US and EU hours-of-service rules (§3), enforced as action masks;
- a choice of roads at every leg.

We evaluate on the 19 Alcaraz routes and on 60 new US freight routes built from FAF5 lanes, OSRM roads and
federal truck-parking data.

**How we did.**
1. **Lookahead still works under the added constraints.** Gated rollout over a rule-following driver cuts cost by
   1.8–13% on every held-out real route set. Most of the gain is lower crash risk: 37% fewer expected crashes on the
   Alcaraz routes under EU rules, and three quarters less lateness.
2. **Learning gets close to the optimum on synthetic trips.** Fine-tuning PPO with look-ahead features brings it
   within 2.2% of the no-rules DP reference (8.2% before), and rollout over it within 0.5%. Under US rules the
   fine-tuned network learns on its own to take a break every 2 hours. Imitating rollout's choices, by contrast,
   made the network 6–22% worse.
3. **One learned policy transfers across routes once it is trained on the right mix.** Alcaraz et al. trained one
   DQN per route (8–70 h each). Our single PPO model per rule set, trained in about 10 CPU-minutes on a mix of
   real and multi-length synthetic trips, matches or beats the rule-following driver in 5 of 6 held-out settings.
   Trained on short synthetic trips only, it was 13–68% worse in five of them.
4. **Choosing the stop order matters a great deal:** the best simple heuristic is 22–50% above the optimum. The
   crash-risk model rarely changes which order is best; risk is decided by *how* a route is driven.
5. **Learned routing works best combined with search.** We implement compact versions of the three strongest
   published neural routing methods (POMO+PIP, CaR, NeuOpt). CaR is the best network at every size, as published,
   and all three beat PyVRP, which does not model the HOS rules and treats windows as hard. Learned routes used as starting points for a simulator-scored local search
   come within 0.1–1.6% of the best known route, about twice as fast as random restarts at 10 and 15 stops.
6. **On Alcaraz et al.'s own route cost we reach their level.** Scored as late pallets + rest reductions + driving
   extensions on their six routes, one-step rollout over a driver that spends no reductions or extensions averages
   0.75, against 1.11 for their MCTS rollout. The simulators differ, so this is indicative (§6.7b, Table 9c).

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
| Does lookahead still help once fatigue, crash risk and HOS rules are added? | **Yes**: −1.8 to −13% cost on every held-out real route set, mostly through lower crash risk | §6.7, Table 9 |
| Does offline RL (PPO) transfer from synthetic to real routes? | **Only with the right training distribution** (and two trip-length inputs): from up to +68% to −9…0% in 5 of 6 settings | §6.7, Table 9 |
| How close is learning to the optimum on small trips? | **Close**: rollout over the fine-tuned PPO is 0.5% from the no-rules DP reference (fine-tuned PPO alone: 2.2%; before fine-tuning: 8.2%) | §6.2, Table 4 |
| Can the lookahead be moved into the network? | **Partly**: fine-tuning PPO with look-ahead features gains 2–6%; imitating rollout's choices made it 6–22% worse | §6.3, Table 5 |
| How far are the US and EU rule-following drivers from the best possible driving? | **11–15% above the no-rules DP reference** (US 11.1%, EU 15.0%; not significantly different, and the windows favour the US driver). Under the same rules, rollout over the fine-tuned PPO recovers about 60% (US) or half (EU) of that gap | §6.2, Table 4 |
| How far are the drivers from the best cost/risk trade-off? | **Mainly in risk**: at the same operating cost, about 40% fewer crashes are possible. Our rollout cuts the excess risk from 64–78% to 24–33% | §6.4, Fig. 2 |
| Do the conclusions hold for every crash-risk model? | Rollout is never worse than the drivers, but clearly better only when risk is fatigue-driven; the size of the gap and the "break every 2 h" rule depend on that too | §6.6, Table 8 |
| What does our policy do differently, in words? | **Stops sooner and more often**: rests after ~5 h of driving instead of ~9.5 h, plus short naps and extra breaks. Under US rules, "a 30-min break every 2 h of driving" alone gets −2.7%, two thirds of rollout's gain over the same driver; the fine-tuned PPO learned the same habit | §6.5, Tables 7–7b |
| Does the delivery order matter under HOS rules and crash risk? | **Yes, a lot**: best simple heuristic +22–50% above the optimum | §6.8a, Table 10 |
| Does crash risk change the best order? | **Rarely**: same order in 60–100% of instances, ≤ 6% cost difference | §6.8a, Table 10 |
| Which learned routing method works best? | **Learned starts + local search** (0.1–1.6% from the reference). Four random starts with the same search come almost as close (0.1–2.1%); the learned starts mainly halve the search time at 10 and 15 stops | §6.8b, Table 11, Fig. 4 |
| How do we compare with Alcaraz et al. on their own route cost? | **At their level**: one-step rollout 0.75 vs. their MCTS rollout 1.11 (simulators differ, so indicative) | §6.7b, Table 9c |

<p align="center">
  <img src="results/e2_delay_vs_risk.png" width="70%" alt="Delay versus crash risk of each policy"><br>
  <em>Figure 1. Trip duration vs. expected crash risk per policy (E2, 32 synthetic trips). The learned and
  lookahead policies move down: much lower risk for at most about an hour more on the road.</em>
</p>

### Phase B in short: choosing the delivery order

Phase A keeps the order of the deliveries fixed and asks how to drive it. In Phase B the planner also chooses
the **order**. With hours-of-service rules, fatigue, crash risk and soft delivery windows, this is a stochastic
travelling-salesman problem with time windows, and it is NP-hard: 5,040 possible orders for 7 stops,
3.6 million for 10 and 1.3 trillion for 15. We split it into two levels. A routing method picks the order;
Phase A's rule-following driver drives it; the trip is scored on the same USD cost as in Phase A
(time + distance + lateness + expected crash cost). What we did:

1. **Checked first that the order is worth learning (go/no-go, §6.8a).** We tried every order on 20 random
   instances with 6 and 7 stops, under no, US and EU rules. The order matters a great deal: the best simple
   heuristic, visiting the stops by window opening, is 22–50% more expensive than the best order. Crash risk,
   however, rarely changes which order is best: the same order in 60–100% of instances, at most 6% apart. Risk
   is decided by *how* a route is driven, not by the order. So we framed Phase B as learning to order deliveries
   under hours-of-service rules and uncertainty, not as risk-aware routing.
2. **Built compact versions of the three strongest published neural routing methods (§4.2).** These are
   POMO + PIP (an attention network that builds the route stop by stop, with a mask that hides stops that would
   make a window unreachable), CaR (construct, then refine with a second network) and NeuOpt-lite (a network that
   picks improving moves). Each was trained on random instances with 6–10 stops (about 8,000 instances, under
   10 minutes on a CPU). We also built a hybrid: the network's best routes as starting points for a local
   search scored by the simulator.
3. **Benchmarked them on 30 held-out instances per size (§6.8b, Table 11)** against the exact optimum (7 stops),
   simple rules, local search, rollout and PyVRP, a state-of-the-art vehicle-routing solver. Every route is
   re-scored by the full stochastic simulator.

| Mean gap to the optimum (7 stops) or the best known route | 7 stops | 10 stops | 15 stops | s (15 stops) |
|---|---|---|---|---:|
| Earliest window first (a dispatcher's rule) | +43% | +59% | +116% | 0.0 |
| PyVRP (1 s) | +12% | +29% | +50% | 1.0 |
| Best network on its own (CaR) | +2.8% | +9.7% | +21.9% | 1.7 |
| 4 random starts + local search | +0.1% | +0.4% | +2.1% | 14.7 |
| **Learned starts + local search (ours)** | **+0.1%** | **+0.3%** | **+1.6%** | **6.4** |

What it shows:
- **Learned starts + local search is the best method at every size**, far ahead of the dispatcher's rule and
  of PyVRP. PyVRP is at a disadvantage here, though: it does not model the hours-of-service rules and treats the
  windows as hard.
- **Most of that comes from the search, not the network.** The same search from four random orders is almost as
  good. What the learned starts add is **speed**: about twice as fast at 10 and 15 stops. Instance by instance,
  which of the two finds the cheaper route varies, so the difference in quality is not robust; the time saving is.
- **The networks alone are not enough.** CaR is the best of the three at every size, as in the literature. They
  beat PyVRP and the simple rules but fall behind search, more so at 15 stops, beyond the sizes they were
  trained on.

The demo's Phase B page runs all of these methods live on any of the held-out instances (below).

### The demo in detail

Install and start it as in the [Quick start](#quick-start-run-the-demo). Below is what each page does.

#### Phase A: how to drive a given trip

Three drivers do the same trip with the same random travel
and unloading times: the rule-following driver, our PPO policy and our rollout planner. On a US freight route
they drive on an OpenStreetMap map along the real roads, with the rest areas where they can stop. A timeline
shows what each one is doing, with its fatigue, crash risk and cost so far, plus charts and an hour-by-hour
activity log.

At the top you can pick:

- the route: 60 US freight routes, 12 of them held out from training, or 32 held-out synthetic trips;
- the hours-of-service rules: US, EU or none;
- the crash-risk model: the five models of §6.6;
- the cost of a crash;
- the travel-time luck (seed);
- how many times to repeat the trip.

Then press **Run**. After the replay, the page shows:

- the cost, crash risk, lateness and rests of each driver;
- the averages over the repeats, with 95% confidence intervals;
- the report's numbers for the same policies: the 12 held-out US routes, or the 32 held-out synthetic trips.

A run takes about 2–20 s. The policies are the trained networks in `models/` (numpy only, no PyTorch needed).
The map tiles need an internet connection; everything else runs offline. Other ways to start it:

```bash
.venv/bin/python demo.py --route us:14 --rules eu --hazard night   # start from another scenario
.venv/bin/python demo.py --route trip:3 --rules none               # a synthetic trip (no map)
.venv/bin/python demo.py --out demo.html                           # one scenario as a self-contained page, no server
.venv/bin/python demo.py --help                                    # all options
```

#### Phase B: which order to deliver in

Open the **Phase B** tab, or start on it:

```bash
.venv/bin/python demo.py --phaseb                                  # opens http://127.0.0.1:8765/phaseb
```

Pick the number of deliveries (7, 10 or 15) and one of the 30 held-out instances of Table 11, then press
**Run**. Every routing method of §6.8b runs live on that instance:
- the simple rules;
- local search and rollout;
- PyVRP, if it is installed;
- the three networks;
- the two learned-start hybrids;
- for 7 stops, the exact optimum found by trying every order.

The rule-following driver then drives each chosen order 16 times, with the same random travel times for every
order. The page shows:
- a short answer to "is learning better?";
- a small map of every method's route;
- each route's gap to the optimum, next to the report's average over the 30 instances;
- a timeline of each order, showing when each customer is served and which deliveries are late;
- all the numbers, with a column that checks each against the report's own run on the same instance;
- Table 11 for that size.

A run takes about 3 s for 7 stops and 10–20 s for 15. The networks run from numpy copies of the trained
models (`models/phaseb_*_us.npz`), so no PyTorch is needed; they build the same routes as the PyTorch models.
PyVRP is optional (`pip install pyvrp`). Every method without randomness reproduces the report's run exactly.
NeuOpt-lite samples its moves and PyVRP stops after 1 second, so their routes can differ between runs.

```bash
.venv/bin/python demo.py --phaseb --n 15 --instance 11                       # random starts get stuck here, learned starts do not
.venv/bin/python demo.py --phaseb --n 10 --instance 4 --out phaseb.html      # one instance as a self-contained page, no server
.venv/bin/python scripts/phaseb_bench.py --sizes 7 --instances 30 --backend numpy --out my_bench.csv   # rerun Table 11 for 7 stops, no PyTorch
```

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

Alcaraz et al. (2022) showed that online model-based RL helps a truck driver meet time windows under EU rules.
Their driver has no fatigue, there is one road per leg, and only EU rules are modelled; random incidents (slower
driving or service, at most one per route) are added only when testing. We keep their event-based decision
structure, noise model and routes, add fatigue, a crash hazard that depends on fatigue, night and lighting, US
and EU rules and a choice of road, and use the model to ask how far the regulations are from the best achievable
driving. The literature survey before this project fixed four research questions:

- **RQ1 (value of fatigue awareness).** At equal operating cost, how much crash risk can a fatigue-aware policy
  remove compared with rule-following drivers? (§6.4)
- **RQ2 (solver quality).** How close do masked deep RL, rollout over the rules and rollout over the learned
  policy get to the DP optimum? (§6.2)
- **RQ3 (regulation probe).** Which rule set, US or EU, is closer to the fatigue-optimal rest pattern, and can the
  learned behaviour be written as a simple rule? (§6.5)
- **RQ4 (robustness).** Do the answers hold across a family of crash-risk models? (§6.6)

**Contributions.**

1. **A simulator** with a fatigue- and lighting-aware crash risk, US and EU rules as action masks (not
   penalties), and a family of five hazard models to test every conclusion against (§3).
2. **A comparison of DP, gated rollout and masked PPO** against the rule-following driver on 32 held-out trips,
   with confidence intervals over trips (§4–§6.2), including a negative result on imitating rollout (§6.3).
3. **Answers to RQ1–RQ4:** a cost-versus-risk frontier, a law-like rule distilled from the learned policy, and a
   robustness check (§6.2, §6.4–6.6).
4. **Transfer to 19 real Spanish and 60 new US routes** (built from FAF5 freight lanes, OSRM road geometry with a
   real alternative road per leg and 1,915 federal truck-parking sites; §5.1), and **an extension to choosing the
   stop order**, an NP-hard routing problem: a go/no-go analysis by exhaustive enumeration and a benchmark of
   three neural routing methods against the optimum and PyVRP (§6.7–6.8).

---

## 2 Related work

**Online decisions on long-haul routes.** Alcaraz et al. (2022) model a truck's en-route decisions as an MDP
with decisions only at three kinds of events (stopped driving, arrived at a customer, finished a service) and
illegal actions removed rather than penalised. They compare a rule-based base policy, a DQN trained separately for
each route, and online rollout with Monte Carlo tree search. We adopt their event structure, masking and routes,
and differ in adding fatigue and a state-dependent crash risk, a road choice, US rules, and a single learned
policy for all routes instead of one per route.

**Scheduling under HOS rules.** Archetti & Savelsbergh (2009) and Goel & Kok (2012) schedule a fixed sequence of
stops under US rules in polynomial time. Goel (2009), Goel & Irnich (2017) and others combine routing with driver
scheduling, and Goel & Vidal (2014) compare the US, Canadian, EU and Australian rules on cost and on a fatigue
risk index computed after planning. All plan deterministic schedules in advance, where rest matters only for
legal feasibility. In our model rest also lowers risk, and the driver re-decides as random travel times unfold.

**Fatigue-aware scheduling and the evidence on crash risk.** Bowden & Ragsdale (2018) add an alertness constraint
from the Three-Process Model (Åkerstedt & Folkard 1997) to US-rules scheduling, and Fu & Ma (2022) add
biomathematical fatigue constraints to long-haul routing; both treat fatigue as a hard constraint on a
deterministic plan. Our fatigue update has the shape of the model's homeostatic process S, and we turn fatigue
into a crash probability traded off against lateness. The evidence on that mapping is mixed: Jovanis et al.
(2011) find crash odds rising with hours of driving and falling after breaks, while Hanowski et al. (2008) find
no difference between driving hours 2 and 11. This is why we use a family of hazard models.

**Rollout and approximate dynamic programming.** Our main online method is the one-step Monte Carlo rollout of
Tesauro & Galperin (1997), placed in dynamic programming by Bertsekas and co-authors: one step of policy iteration
applied online, no worse than its base policy with exact cost-to-go. Bertsekas (2022) argues that a policy trained
offline is best used as the base of an online lookahead; we test that directly with PPO as rollout's base policy.

**Deep RL techniques.** PPO (Schulman et al. 2017) with invalid-action masking (Huang & Ontañón 2022), warm-started
by behaviour cloning on demonstrations with noise injected into the executed actions, as in DART (Laskey et al.
2017).

**Neural routing.** Attention-based constructive policies (Kool et al. 2019) trained with POMO's multi-start
baseline (Kwon et al. 2020) are the standard backbone. Hard time windows are their main weakness, which PIP's
preventative masking (Bi et al. 2024), the construct-and-refine framework CaR (Bi et al. 2025/26) and the learned
k-opt improver NeuOpt (Ma et al. 2023) address. PyVRP (Wouda et al. 2024), a hybrid genetic search, is the leading
classical solver for routing with time windows.

The full annotated bibliography, with links, is in [docs/related_work.md](docs/related_work.md).

---

## 3 Problem formulation

### 3.1 Why the problem is sequential

The project proposal framed long-haul driving as a stochastic system $x_{k+1} = f(x_k, u_k, \omega_k)$: the state
is the truck's position, the time, the rule clocks and the driver's fatigue; the action is to drive (choosing a
road), take a break, rest or serve a customer; $\omega_k$ is the randomness in travel times, service times and
crashes. It is sequential, not a series of independent choices, for four reasons, each built into the model:
- **Fatigue carries over.** Driving now raises $F$, and $F$ multiplies the crash hazard on every later road.
- **Time carries over.** An extra hour of driving or rest shifts every later leg, possibly into the night, onto
  an unlit road or past a delivery window.
- **Rules carry over.** The HOS clocks are state: driving now uses up legal driving a later leg may need.
- **The future is uncertain.** Travel and service times are random, so the driver re-decides at every rest area
  and stop with the state as it actually is.

Ignoring the future is costly: without rules, a driver who never rests is 36.0% ± 6.9 above the DP reference,
while the methods that plan to the end of the trip come within 0.5–8% (Table 4).

### 3.2 The trip as a finite-horizon MDP

We model one trip as a finite-horizon MDP with event-based decision epochs, following Alcaraz et al.: decisions
are made when the truck is ready to leave a stop, reaches a rest area, or arrives at a stop. Every action
advances time, so an episode is finite and acyclic; runaway episodes are truncated at 216 h with a USD 5,000
penalty.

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

**Table 1. Hours-of-service rules** (enforced as masks):

| | Max driving | Duty window | Daily rest | Break |
|---|---|---|---|---|
| **US** | 11 h | 14 h | 10 h | 30 min after 8 h of driving |
| **EU** | 9 h (10 h twice) | 13 h | 11 h (9 h up to 3×) | 45 min after 4.5 h |
| **none** | — | — | 8 h resets clocks | — |

Not modelled: sleeper-berth splits, the EU 15+30 split break, weekly limits, and the EU's 15 h duty window after a
reduced rest (we use 13 h). Weekly limits would bind on the long Alcaraz trips (123–200 h, 43–73 h of driving),
so there every policy, the rule-following drivers included, follows rules looser than the law.

**Default magnitudes** (rough, and swept rather than trusted). The large-truck crash rate is about 1.7
police-reported crashes per million miles, roughly $10^{-4}$ per driving hour, so $\lambda_0 = 4\cdot10^{-5}$ and
the multipliers bring the average back to about $10^{-4}$. $C_A$ = USD 200k is the order of FMCSA per-crash
cost estimates. With $\kappa = 3$, a driver 11 h behind the wheel ($F\approx0.67$) is about 7× riskier.

### 3.3 The routing extension (Phase B)

The planner also chooses the **visiting order** of $n$ deliveries, a permutation $\pi$. Given $\pi$, the
problem above schedules the trip. The combined problem generalises the TSP with time windows and is NP-hard. It
is a single-truck, stochastic and risk-priced version of the vehicle routing and truck driver scheduling problem.

---

## 4 Methods

### 4.1 Scheduling level (fixed stop order)

| Method | Type | Description |
|---|---|---|
| Rule-following driver | heuristic | Drives as long as legal, takes the mandatory break, rests the minimum |
| Fixed-*H* driver | heuristic | Rests every *H* hours (no-rules setting; *H* = 8 is the no-rules reference driver) |
| **DP** | dynamic programming | Backward induction on a 0.5 h × 0.04-fatigue grid, 3-point quadrature, crash delay ignored. Optimal for the discretised model, evaluated in the full simulator: a near-optimal reference whose cost upper-bounds the true optimum |
| **Gated rollout** | online lookahead | One-step lookahead, 16 simulations per action, common random numbers; deviates from the base policy only when the paired difference is significant ($z=1$) |
| **PPO** | offline RL | MaskablePPO, warm-started by behaviour cloning of the rule driver on demonstrations with 15% random executed actions (noise injection as in DART, not DAgger); one model per rule set |
| **Fine-tuned PPO** | offline RL | PPO continued for 1M steps with 11 look-ahead inputs (the projected slack to the windows of the next three stops; 43 inputs in all), new weights starting at zero; best checkpoint on 16 validation trips |

**Why gating.** Late deliveries are rare but large costs. With 16 simulations the argmin over action values is
noisy, and small noisy deviations add up to missed windows. Plain rollout can therefore do worse than its own
base policy, and gating removes this (§6.2).

**Why a warm start.** With 7 rest lengths, a uniformly random legal policy times out in 100% of episodes, so
PPO from scratch learns to rest forever.

**Mixed-instance training.** Each PPO episode draws a US training route (40%), a synthetic trip with 2–8
deliveries (30%), or a long Alcaraz-like trip (30%). These models also get two extra inputs, the number of
deliveries left and the hours left before the episode is truncated (34 instead of 32), because the trip fraction
alone means different things on a 3-stop and a 10-stop trip (§6.7).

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
  paired cost difference with a 95% CI against the reference policy of the same rule set. The CI is a
  t-interval over instances (trips or routes), not over runs, since runs of one instance are correlated.
- **Held-out.** The US test routes and all Alcaraz routes are never used in training, and synthetic test seeds
  are disjoint from training seeds.
- **Seeds.** PPO results on real routes are averaged over 3 training seeds, with the range reported.
- **How the parameters were chosen.** Model parameters were set from published magnitudes before the
  experiments and not tuned to make any method look good. The ones that drive the conclusions (the hazard model
  and the crash cost) are swept instead of trusted (§6.4, §6.6). Everything else was the first value tried. The
  test-set size (32 trips of 3 deliveries, 10 runs each) keeps DP tractable and the evaluation near an hour.
- **Compute.** Everything runs on a laptop CPU (10 cores). E1 and the first E2 run take about 9 minutes, the
  32-trip E2 about 1 hour on 6 cores, and one PPO model about 10 minutes.

---

## 6 Results

### 6.1 E1: sanity check of the risk model

With a fixed "rest every *H* hours" rule and no regulation, the best *H* lies in the interior (8–11 h)
whenever risk depends on fatigue (`combined`, `fatigue`), and never resting costs 8–16% more. When it does not
(`night`, `traffic`, `flat`), the best *H* moves to 11–14 h, or to never resting under `flat`, and never resting
is always within 1% of the best, as it should be. The parameters do not push the agent to an extreme, and the accident model changes the answer, so we
report results across the model family.

**Table 3.** E1: mean cost (USD) of fixed rest rules without HOS rules, per hazard model (best per row in bold).

| Hazard model | *H* = 4 | 6 | 8 | 11 | 14 | never |
|---|---:|---:|---:|---:|---:|---:|
| combined | 4921 | 3556 | **3110** | 3222 | 3463 | 3596 |
| fatigue | 4798 | 3458 | 3080 | **3064** | 3191 | 3319 |
| night | 4983 | 3486 | 2831 | **2709** | 2752 | 2734 |
| traffic | 4770 | 3303 | 2909 | 2730 | **2697** | 2703 |
| flat | 4856 | 3380 | 2881 | 2717 | 2714 | **2712** |

<p align="center"><img src="results/e1_fixed_rules.png" width="65%" alt="Cost of fixed rest rules by accident model"><br>
<em>Figure 1b. Cost of fixed rest rules under each crash-hazard model.</em></p>

### 6.2 E2: solver ladder on synthetic trips

**Table 4.** 32 held-out synthetic trips (3 deliveries), 10 runs per trip, every policy on the same noise seeds.
Cost ($) and expected crashes are means; differences are paired, with 95% CIs over trips. "No-rules DP" is the DP
reference without rules (discretised, so it approximates the no-rules optimum from above). "Break rule" is the
rule of §6.5 added to the reference driver.

| Rules | Policy | Cost | Crashes / 1000 | vs. reference driver | vs. no-rules DP |
|---|---|---:|---:|---|---|
| none | DP reference (discretised) | **2729** | 2.14 | −11.6% ± 2.2 | — |
| none | **Rollout over fine-tuned PPO** | 2742 | 2.21 | −11.2% ± 2.0 | +0.5% ± 0.3 |
| none | **Fine-tuned PPO** | 2790 | 2.38 | −9.7% ± 2.1 | +2.2% ± 0.6 |
| none | Rollout over PPO | 2816 | 2.49 | −8.8% ± 1.9 | +3.2% ± 0.9 |
| none | Rollout over fixed-8 h | 2861 | 2.50 | −7.3% ± 1.1 | +4.9% ± 1.5 |
| none | PPO before fine-tuning | 2952 | 3.30 | −4.4% ± 1.6 | +8.2% ± 1.5 |
| none | Fixed 8 h + break rule | 3034 | 3.02 | −1.7% ± 1.4 | +11.2% ± 3.3 |
| none | Fixed 8 h (reference) | 3088 | 3.62 | — | +13.2% ± 2.4 |
| none | Never rest | 3712 | 7.19 | +20.2% ± 5.6 | +36.0% ± 6.9 |
| US | **Rollout over fine-tuned PPO** | **2845** | 2.37 | −6.2% ± 1.4 | +4.3% ± 1.8 |
| US | **Fine-tuned PPO** | 2895 | 2.70 | −4.5% ± 1.8 | +6.1% ± 2.1 |
| US | Rollout over PPO | 2911 | 2.63 | −4.0% ± 1.5 | +6.7% ± 2.1 |
| US | Rollout over US driver | 2913 | 2.61 | −4.0% ± 1.3 | +6.7% ± 1.9 |
| US | US driver + break rule | 2951 | 2.98 | −2.7% ± 1.4 | +8.1% ± 2.7 |
| US | US driver (reference) | 3032 | 3.66 | — | +11.1% ± 2.4 |
| US | PPO before fine-tuning | 3040 | 3.48 | +0.3% ± 2.1 | +11.4% ± 3.0 |
| EU | **Rollout over fine-tuned PPO** | **2932** | 2.47 | −6.6% ± 2.1 | +7.4% ± 2.9 |
| EU | Rollout over PPO | 2938 | 2.47 | −6.4% ± 2.0 | +7.6% ± 3.2 |
| EU | Rollout over EU driver | 2938 | 2.48 | −6.4% ± 1.8 | +7.7% ± 2.9 |
| EU | **Fine-tuned PPO** | 3024 | 2.95 | −3.7% ± 2.1 | +10.8% ± 3.6 |
| EU | PPO before fine-tuning | 3095 | 3.04 | −1.4% ± 1.0 | +13.4% ± 4.0 |
| EU | EU driver + break rule | 3118 | 3.02 | −0.7% ± 2.0 | +14.3% ± 4.3 |
| EU | EU driver (reference) | 3139 | 3.09 | — | +15.0% ± 3.7 |

This run came after fine-tuning (§6.3). A first run on the first 8 of these trips, before fine-tuning, is what
§6.4–6.6 build on; its numbers agree with Table 4 within their intervals (for example, rollout over PPO was
+3.6% ± 1.9 from the DP reference there and is +3.2% ± 0.9 here).

- **The ranking is DP < rollout < PPO < rule-based drivers, and fine-tuning moved PPO most of the way.** Without
  rules, rollout over the fine-tuned PPO is within 0.5% ± 0.3 of the DP reference, and the fine-tuned PPO alone
  within 2.2% ± 0.6, against 8.2% ± 1.5 before fine-tuning. The reference is not exact: on 6 of these trips DP
  on a grid twice as fine is 1.6% ± 0.9 cheaper (`scripts/dp_grid_check.py`), so gaps to the true optimum are
  about 1–2 points larger.
- **The better the base policy, the better the rollout.** Rollout gains 7.3% ± 1.1 over the fixed-8 h driver, 4.6% ± 0.8
  over PPO before fine-tuning and 1.7% ± 0.4 over the fine-tuned PPO, which is the "offline training + online
  lookahead" argument.
- **Under US rules, fine-tuning turns a PPO that was no better than the driver (+0.3% ± 2.1) into one that is
  4.5% ± 1.8 cheaper**, and rollout over it is the best legal policy we have (−6.2% ± 1.4). Under EU rules
  fine-tuning helps less (−2.3% ± 2.1 against PPO before fine-tuning), and the three rollouts are within 0.2% of
  each other.
- **The savings are mostly lower risk, not shorter trips.** Expected crashes per 1000 trips fall from 3.66 (US
  driver) to 2.37 (rollout over the fine-tuned PPO), and from 7.19 (never rest) to 2.14 (DP), while every policy's
  mean trip duration stays between 37.7 and 39.6 h (Figure 1).
- **Gating matters.** In the first run (8 trips), gated rollout was cheaper than plain rollout over the same
  driver by 2.0% ± 1.9 (US) and 2.2% ± 1.2 (EU); without rules the difference (0.8% ± 2.2) is not significant.

**How far are the regulations from optimal?** DP under US or EU rules is not tractable on our hardware at a
grid fine enough to be trusted (see below), so we measure every policy against the **no-rules DP reference** (last
column of Table 4). It approximates from above the no-rules optimum, which is a lower bound on any legal policy.

- **Drivers who follow the regulations to the letter end up 11.1% ± 2.4 (US) and 15.0% ± 3.7 (EU) above it.**
  The US driver is 3.4% ± 3.5 cheaper than the EU driver, which is not significant, and the time windows favour
  it (§7).
- **Within the same rules, rollout over the fine-tuned PPO closes about 60% (US) or half (EU) of that gap.** The
  remaining 4–7% bounds what the regulation itself costs under our risk model, up to the 1–2% by which the DP
  reference exceeds the true no-rules optimum.
- **DP under the rules.** The rule clocks multiply the DP state space. With clocks snapped to 1 h, US DP needs
  up to 20 M states and 47 min per instance. On the 8 trips of the first run its policy was 1.3 h late on average
  and not distinguishable from rollout (+3.5% ± 9.6), so it is an approximation, not an optimum. It is kept in
  `results/e2_solvers.csv` as `dp_approx`. EU DP (extension and reduced-rest counters) did not finish at a 1 h
  grid within the 17 GB of memory available.

### 6.3 Improving the learned policy: fine-tuning worked, imitating rollout did not

Rollout over PPO was much better than PPO alone, and rollout is one step of policy iteration on its base policy.
We tried two ways to move that improvement into the network. Both chose models on 16 validation trips (20 runs
each) whose seeds are disjoint from the training and test trips.

**Table 5.** Validation: paired change against the starting PPO on the validation trips (negative = better).
Regret: mean held-out regret per labelled state ($, weighted loss). Test: fine-tuned vs. PPO before fine-tuning on
the 32 trips of Table 4.

| Rules | Imitating rollout: validation (weighted / plain loss) | Imitating rollout: regret | Fine-tuning: validation | Fine-tuning: test |
|---|---|---|---|---|
| none | +9.2% ± 6.1 / +6.9% ± 4.7 | 84 → 46 | **−6.2% ± 1.6** | **−5.5% ± 1.2** |
| US | +22.0% ± 10.5 / +11.4% ± 8.9 | 81 → 77 | **−4.7% ± 1.6** | **−4.8% ± 1.6** |
| EU | +11.9% ± 5.1 / +5.7% ± 6.3 | 112 → 74 | **−1.1% ± 1.0** | −2.3% ± 2.1 |

- **Imitating rollout (a negative result).** We ran PPO with 10% random actions on 1,000 fresh training trips,
  labelled every state with more than one legal action with the gated rollout action and rollout's 16-sample
  Q-values, and trained the network on these labels, starting from PPO (approximate policy iteration by
  classification, or expert iteration). Besides plain cross-entropy we weighted each state by the margin of its
  label over the next-best action, and stopped at the epoch with the lowest held-out regret. Training did what it
  was asked: held-out regret fell by 5–49%, and agreement with rollout rose from 0.35–0.52 to 0.55–0.63. Yet every
  candidate was *worse* on the validation trips than the PPO it started from, by 6–22% (significantly in 5 of 6
  cases), so none was kept. A network that copies 60% of rollout's choices drives into states the labels never
  covered, and its errors compound there (`scripts/distill.py`).
- **Fine-tuning PPO worked.** We widened the E2 PPO model from 32 to 43 input features (for each of the next
  three stops, the projected slack to its window for a driver who continues now; the new weights start at zero, so
  it first acts exactly as before) and continued PPO for 1M steps: learning rate swept over {3e-5, 1e-4, 3e-4}
  with linear decay, target KL 0.01, larger rollouts and batches, no entropy bonus. The checkpoint that did best on
  the validation trips was kept (`scripts/finetune_ppo.py`); the largest learning rate won in every rule set. The
  test gains (5.5%, 4.8%, 2.3%) match the validation gains, so model selection did not overfit the validation
  trips. We did not separate the effect of the new features from that of the extra training.
- **The fine-tuned policies drive differently.** Without rules, the network now rests 4.7 times per trip, after
  5.5 h of driving on average, instead of 1.5 times after 8.0 h. Under US rules it keeps the driver's single long
  rest but takes 7.5 breaks per trip instead of almost none: the "break every 2 hours" rule of §6.5, found by
  the network on its own.

### 6.4 The cost vs. crash-risk frontier (RQ1)

The literature review planned to trace this frontier with constrained RL. On these instances the no-rules DP is
fast (about 11 s), so we trace it directly: solve DP for crash costs C_A from USD 0 to 3.2M and record
each DP policy's operating cost (time + distance + lateness) and expected crashes (`scripts/frontier.py`). Every
policy of the first E2 run (8 trips, PPO before fine-tuning) is then placed against it.

<p align="center"><img src="results/frontier.png" width="80%" alt="Operating cost versus expected crashes: the DP frontier and every policy"><br>
<em>Figure 2. The best possible trade-off without rules (green), and every policy at C_A = USD 200k.</em></p>

**Table 6.** Distance to the frontier, using only the DP points (conservative, no interpolation).

| Rules | Policy | Crashes / 1000 trips | Operating cost | Lowest crash rate at no higher cost | Excess risk | Excess cost at no higher risk |
|---|---|---:|---:|---:|---:|---:|
| US | US driver | 4.02 | $2,308 | 2.25 | **+78%** | +2.8% |
| US | PPO | 3.63 | $2,311 | 2.25 | +61% | +2.9% |
| US | **Rollout over PPO** | 2.62 | $2,402 | 1.97 | **+33%** | +7.0% |
| EU | EU driver | 3.22 | $2,449 | 1.97 | **+64%** | +9.1% |
| EU | PPO | 3.05 | $2,391 | 1.97 | +55% | +6.5% |
| EU | **Rollout over PPO** | 2.44 | $2,472 | 1.97 | **+24%** | +10.1% |
| none | Rest every 8 h | 3.54 | $2,388 | 1.97 | +80% | +6.4% |
| none | **Rollout over PPO** | 2.52 | $2,299 | 2.25 | +12% | +2.4% |

- **The rule-following drivers are inefficient mainly in risk, not in time.** For the same operating cost, a
  schedule with about 40% fewer expected crashes exists (US: 2.25 instead of 4.02 per 1000 trips; EU: 1.97
  instead of 3.22). For the same risk, they pay only 3–9% more in operating cost.
- **Our policy closes most of the risk gap.** Rollout over PPO cuts the excess risk from 78% to 33% (US) and
  from 64% to 24% (EU), paying for it with some operating cost; at C_A = USD 200k this is still the lowest total
  cost (Table 4).
- **The frontier is flat, then steep.** Going from 5.2 to 2.3 crashes per 1000 trips costs almost nothing
  (DP at C_A = 0 vs 25k); below about 2 crashes per 1000 trips, each further reduction costs a lot.

### 6.5 What our policy does differently, and the same idea written as a rule (RQ3)

The 8 trips of the first E2 run (PPO before fine-tuning). Every rest and break each policy takes is recorded
(`scripts/rest_patterns.py`).

<p align="center"><img src="results/rest_patterns.png" width="100%" alt="Hours driven before each rest and clock hour of each rest, per policy and rule set"><br>
<em>Figure 3. When each policy rests. One dot per rest (2 h or longer); bar = median; shaded = night.</em></p>

**Table 7.** Rest pattern per trip (means; "short rest" = 2–4 h; "rest" excludes breaks).

| Rules | Policy | Rests | of which short | Breaks | Median h driven before a rest | Rest hours | Fatigue when resting |
|---|---|---:|---:|---:|---:|---:|---:|
| none | Rest every 8 h | 1.2 | 0 | 0 | 8.5 | 12.3 | 0.66 |
| none | PPO | 1.2 | 0 | 0 | 8.6 | 11.6 | 0.67 |
| none | **Rollout over PPO** | 2.7 | 1.5 | 4.8 | **5.0** | 14.9 | 0.31 |
| none | DP reference | 1.2 | 1.2 | **28.8** | 7.1 | 2.6 | 0.29 |
| US | US driver | 1.0 | 0 | 0.1 | 9.4 | 10.4 | 0.70 |
| US | PPO | 1.1 | 0 | 1.4 | 9.3 | 11.3 | 0.66 |
| US | **Rollout over PPO** | 2.6 | 1.4 | 4.3 | **4.9** | 15.8 | 0.33 |
| EU | EU driver | 1.3 | 0 | 2.1 | 8.7 | 11.8 | 0.56 |
| EU | PPO | 1.6 | 0.5 | 1.9 | 8.6 | 12.4 | 0.48 |
| EU | **Rollout over PPO** | 2.4 | 1.1 | 3.9 | **6.2** | 14.5 | 0.35 |

- **Our policy stops sooner and more often.** Under US rules it rests after a median 4.9 h of driving instead
  of 9.4 h, takes 2–3 rests per trip (half of them 2–4 h naps) and about 4 breaks instead of 0.1, and spends
  about 5 more hours per trip off the road. It reaches each rest about half as tired (fatigue 0.33 vs 0.70).
- **The DP reference without rules stops often and briefly.** It takes almost no long rest and about 9.4 stops
  per trip, typically after about 1 h of driving, for a median of 1.5 h: its 28.8 breaks per trip are mostly
  taken back to back, three at a time. Decisions only happen at rest areas, about 1.1 h of driving apart, so this
  is close to "stop at every rest area". This follows from the model: the crash hazard is convex
  in fatigue, and a break recovers fatigue at the same rate as a rest (`b_break = b_rest`), so keeping fatigue
  low all the time is cheapest. Real breaks probably recover less, so this part is model-specific.
- **PPO before fine-tuning stays close to the driver it was warm-started from**; most of the behaviour change
  comes from rollout (§6.3 shows what fine-tuning changed).
- **EU rules sit closer to the fatigue-optimal pattern than US rules.** EU drivers take 2.1 breaks per trip
  (one every 4.5 h of driving) against 0.1 for US drivers, and EU rests are nearer DP's in Wasserstein distance
  (hours driven before a rest: 2.0 vs 2.6; rest length: 6.8 vs 7.8).

**Writing the strategy as a rule.** We searched a family of rules a regulation could state, using only hours
of driving (which tachographs and ELDs already record): *the existing rules, plus a break after every B hours of
driving and a daily rest after D hours of driving*, B ∈ {2, 3, 4, ∞}, D ∈ {4, …, 10, ∞}. The best (B, D) was
chosen on 8 separate training instances and then tested on the 8 trips of the first E2 run
(`scripts/rule_search.py`), and later on all 32 trips of Table 4.

**Table 7b.** Best simple rule per rule set, on the 8 held-out trips of the first E2 run (95% CI over trips).

| Rules | Best rule found | vs. reference driver | vs. PPO | vs. rollout over PPO | vs. no-rules DP |
|---|---|---|---|---|---|
| US | **US rules + a 30-min break every 2 h of driving** (daily rest after 10 h) | **−4.8% ± 2.3** | −2.4% ± 1.0 | +1.2% ± 2.4 | +9.3% ± 6.7 |
| EU | EU rules + a 45-min break every 4 h (daily rest after 9 h) | −0.9% ± 2.6 | +2.1% ± 1.4 | +3.5% ± 2.4 | +13.0% ± 8.6 |
| none | Break every 2 h, daily rest after 9 h | −1.2% ± 3.7 | +3.5% ± 9.1 | +9.4% ± 9.2 | +12.8% ± 9.6 |

- **Under US rules, one extra sentence of law captures about two thirds of what lookahead gains**: "take a
  30-minute break every 2 hours of driving" instead of once after 8 hours. On all 32 trips of Table 4 it gives
  −2.7% ± 1.4, against −4.0% ± 1.3 for rollout over the same driver, and is not significantly worse than that
  rollout (+1.3% ± 1.4), with no learning or lookahead at run time. The fine-tuned PPO converged to the same habit
  (§6.3).
- **Under EU rules the same idea adds little** (−0.9% ± 2.6 on 8 trips, −0.7% ± 2.0 on 32, neither significant),
  because the EU already requires a break every 4.5 h. What rollout adds there (naps, earlier daily rests) is not
  in this rule family.
- **Caveat.** This rule is the best *in our model*, and the model rewards breaks generously (above). It is a
  hypothesis to test against real crash data, not a recommendation to regulators.
- A first attempt to distil rollout into a depth-3 decision tree did not work: unweighted it always predicts
  "keep driving"; with balanced class weights it rests so often that most trips time out
  (`results/rest_patterns_tree_attempt.log`).

### 6.6 Robustness across the crash-hazard family (RQ4)

The same comparison under all five hazard models (`scripts/robustness.py`). PPO was trained only on the
combined model, so this check uses rollout over the rule-following drivers instead of rollout over PPO.

**Table 8.** Paired gaps (95% CI over the 8 trips of the first E2 run). "vs. DP ref." is the no-rules DP
reference under the same hazard model. Bold: the interval excludes zero.

| Hazard model | US driver vs. DP ref. | EU driver vs. DP ref. | Rollout vs. US driver | Rollout vs. EU driver | "US + break every 2 h" vs. US driver |
|---|---|---|---|---|---|
| combined (default) | **+14.8% ± 7.1** | **+14.1% ± 8.1** | **−5.4% ± 3.7** | **−3.7% ± 1.8** | **−4.8% ± 2.3** |
| fatigue only | **+15.1% ± 6.9** | **+15.3% ± 7.7** | **−3.8% ± 3.2** | **−3.7% ± 1.9** | **−4.3% ± 1.9** |
| traffic | **+11.4% ± 7.0** | **+16.1% ± 8.3** | −1.9% ± 2.8 | −3.8% ± 3.9 | +0.5% ± 0.7 |
| night | +4.0% ± 6.5 | **+9.9% ± 8.1** | −0.6% ± 0.8 | −2.1% ± 2.3 | **+0.8% ± 0.6** |
| flat | +2.9% ± 6.5 | **+8.0% ± 7.8** | −0.6% ± 1.5 | −1.9% ± 3.4 | +0.6% ± 0.6 |

With 8 trips the intervals are wide, so we separate what the data support from what they only suggest.
- **Rollout is never worse than the rule-following driver** (every point estimate is negative), but it is
  significantly better only when risk is fatigue-driven (`combined`, `fatigue`). Under the other three models
  its gain of 0.6–3.8% is within the noise.
- **The rule-following drivers are significantly above the no-rules reference** under the fatigue-driven and
  traffic models (11–16%), and the EU driver under every model; the US driver's 3–4% gap under `night` and
  `flat` is not significant.
- **"Break every 2 h" helps significantly only when crash risk depends on fatigue** (−4.8% and −4.3%). Under the
  night, traffic and flat models it costs 0.5–0.8%, significantly so under `night`. So it is a conclusion about
  fatigue-driven risk, not a general one.
- **US vs. EU:** when risk does not depend on fatigue, the point estimates put the US driver closer to the
  reference, as expected if the EU's extra breaks and longer rests cost time without lowering risk; but the two are
  never significantly different, and the time windows favour the US driver (§7).

### 6.7 Transfer to real routes

**Table 9a.** Rollout and PPO trained on synthetic 3-delivery trips only. Paired difference vs. the rule-based
driver, with 95% CIs over routes.

| Route set | Rules | Rollout(driver) | PPO (synthetic only) |
|---|---|---|---|
| Alcaraz (Spain), 19 routes | EU | **−11.1% ± 2.4** | +2.0% ± 2.3 |
| | US | **−13.2% ± 3.2** | +50.0% ± 14.5 (all trips time out) |
| US, 60 routes | EU | **−3.3% ± 0.9** | +40.3% ± 13.5 (16% time out) |
| | US | **−2.6% ± 0.7** | +55.6% ± 15.1 (17% time out) |
| | none | — | +11.3% ± 4.8 vs fixed-8 h |

Rollout needs only the simulator and a base policy, so it transfers. PPO does not: it learned to over-rest on
states it never saw. Under EU rules on the Alcaraz routes, rollout has 37% fewer expected crashes than the driver
and three quarters less lateness.

**Table 9.** PPO trained on mixed instances (§4.1), on held-out routes only. Mean over 3 seeds [range]; old PPO
and rollout with 95% CIs over routes.

| Rules | Old PPO, US test | **Mixed PPO, US test** | Rollout, US test | Old PPO, Alcaraz | **Mixed PPO, Alcaraz** | Rollout, Alcaraz |
|---|---|---|---|---|---|---|
| none | +12.9% ± 11.1 | **−7.5%** [−8.6, −6.8] | — | +33.0% ± 19.5 | **−8.7%** [−10.3, −7.0] | — |
| US | +67.6% ± 32.9 | **±0.0%** [−0.3, +0.3] | −1.8% ± 1.7 | +50.0% ± 14.5 | **−7.5%** [−11.7, −2.5] | −13.2% ± 3.2 |
| EU | +49.1% ± 32.6 | **−2.4%** [−4.4, +0.5] | −4.4% ± 3.0 | +2.0% ± 2.3 | +17.1% [−7.5, +36.5] | −11.1% ± 2.4 |

- **Changing the training distribution fixed most of the transfer failure.** With the same algorithm and budget,
  training on mixed instances, together with two added trip-length inputs (stops left and hours left before the
  time limit; 34 inputs instead of 32), moves PPO from 13–68% worse than the driver in five of six settings (all
  but EU rules on the Alcaraz routes, +2.0% ± 2.3) to matching or beating it in 5 of 6. Time-outs on US test
  routes fall from about 20% to 0–2%. We did not separate the effect of the two inputs from that of the
  training distribution.
- **PPO beats the hand-written policy where there are no rules** (−7.5%, −8.7%), mainly by cutting lateness.
- **Rollout is still best under regulation** and needs no training. The best PPO seed comes within 1.5 points
  of it (US rules, Alcaraz).

### 6.7a Diagnosing and fixing the EU long-trip failure

Under EU rules on multi-day trips, two of three seeds time out (60% and 96% of Alcaraz trips). EU rules allow
only three reduced 9 h rests per week. After those, a 9 h or 10 h rest is still legal but no longer resets the
driving clocks, and these seeds keep taking them, wasting 9–10 h each time. We test two fixes with 3 seeds each:
- **(a) oversample long trips** in training (50% instead of 30%);
- **(b) mask the rests that can no longer qualify** (`EnvConfig(mask_dead_rest=True)`, off by default so all
  earlier results reproduce).

**Table 9b.** EU rules, PPO vs. the EU driver, mean over 3 seeds [range]; share of trips that time out, per seed.

| Variant | US test: cost | US test: time-outs | Alcaraz: cost | Alcaraz: time-outs |
|---|---|---|---|---|
| Mixed PPO (Table 9) | −2.4% [−4.4, +0.5] | 0 / 0 / 2% | +17.1% [−7.5, +36.5] | 60 / 0 / 96% |
| (a) oversample long trips | −1.1% [−1.3, −0.9] | 0 / 0 / 0% | +6.5% [−6.2, +29.3] | 100 / 1 / 2% |
| (b) mask dead rests | −0.5% [−4.7, +3.7] | 0 / 0 / 0% | **+0.3%** [−3.2, +6.7] | **0 / 0 / 22%** |
| Rollout (EU driver), for reference | −4.4% ± 3.0 | 0% | −11.1% ± 2.4 | 1% |

- **Masking is the better fix.** On the long Alcaraz trips it brings the worst seed from +36.5% to +6.7% and
  removes time-outs in two of three seeds. Oversampling long trips helps on average, but one seed still times
  out on every trip.
- **The mask costs nothing elsewhere.** The rule-following driver and rollout are unchanged under it
  (−11.1% either way), so it removes only actions no sensible policy needs.
- **Not fully solved.** One masked seed still times out on 22% of Alcaraz trips, and PPO under EU rules remains
  less reliable than rollout. The remaining failure has not been diagnosed yet.

### 6.7b Head-to-head with Alcaraz et al. (2022) on their own route cost

Alcaraz et al. score a route by **pallets delivered late + rest reductions + driving extensions**. A delivery
counts as late if its service finishes after the window closes. We added this cost to our simulator
(`EnvConfig(objective="paper")`) and evaluated their six routes under EU rules, with 200 runs per route, next
to their Table 8. "Economical driver" never reduces a rest or extends driving, like their base policies 2 and 3.
Both rollouts use 16 simulations per decision.

**Table 9c.** Mean route cost per route (lower is better). The paper's numbers come from its own simulator. Our
middle block optimises the paper's cost; our last block optimises USD and is only scored on the paper's cost.

| Policy | 1 | 2 | 3 | 4 | 5 | 6 | Mean [95% CI] |
|---|---|---|---|---|---|---|---|
| *Alcaraz et al., Table 8* | | | | | | | |
| Base policy | 18.90 | 6.56 | 0.18 | 7.23 | 0.27 | 7.26 | 6.73 |
| DQN (trained per route) | 8.95 | 6.11 | 0.07 | 3.82 | 0.37 | 7.06 | 4.40 |
| Rollout (MCTS, *S* = 10, *l* = 2) | 2.38 | 1.35 | 0.01 | **0.85** | **0.02** | 2.04 | 1.11 |
| *Ours, optimising their cost* | | | | | | | |
| EU driver (uses every reduction and extension) | 18.64 | 5.13 | 5.46 | 23.57 | 7.70 | 11.74 | 12.04 [11.92, 12.16] |
| Economical driver | 2.19 | 0.55 | 0.16 | 13.05 | 1.46 | 7.14 | 4.09 [3.91, 4.27] |
| Rollout (EU driver) | 7.19 | 5.03 | 4.66 | 6.72 | 3.83 | 8.69 | 6.02 [5.83, 6.20] |
| **Rollout (economical driver)** | **0.66** | **0.14** | **0.00** | 1.54 | 1.26 | **0.91** | **0.75** [0.62, 0.88] |
| *Ours, optimising USD* | | | | | | | |
| PPO mixed (3 seeds) | 9.38 | 5.03 | 4.70 | 15.14 | 6.08 | 8.18 | 8.09 |
| PPO maskrest (3 seeds) | 22.88 | 5.36 | 9.16 | 24.59 | 6.17 | 16.07 | 14.04 |
| Rollout (EU driver) | 20.93 | 15.14 | 15.41 | 15.86 | 16.21 | 10.70 | 15.71 |

What this shows:
- **On their cost, our one-step rollout reaches their level**: 0.75 against their 1.11 on average, lower on
  routes 1, 2, 3 and 6 and higher on routes 4 and 5. It does this without a per-route trained model or a tree
  search. It cuts the economical driver's cost by 82% (their rollout cuts their base policy's by 84%).
- **The base policy matters more than the lookahead.** Rollout over a driver that spends every reduction and
  extension stays at 6.02, because each one costs a point; on their cost the right default is to spend none.
- **Our USD-trained policies do badly on their cost (8–16), and should.** In dollars, a reduced rest or extension
  that saves driving time is worth it, and the crash term pushes deliveries later. The two objectives disagree,
  so the dollar results in §6.7 and this table measure different things.
- **This is indicative, not a like-for-like benchmark.** The simulators differ: we add fatigue, crash risk and
  crash delays, and leave out split breaks, split rests and incidents. Our economical driver (4.09) already
  beats their base policy (6.73), so our version of the routes is easier and absolute numbers do not transfer.
  The comparison that holds is the relative gain of lookahead over each paper's own base policy.

### 6.8 Extension: choosing the order of the stops (Phase B)

If the planner also chooses the visiting order, the problem generalises the travelling salesman problem with time windows and is NP-hard. We first check whether the order is worth optimising (§6.8a), then benchmark learned routing methods against the optimum and PyVRP (§6.8b).

### 6.8a Phase B go/no-go: does the delivery order matter?

Exhaustive enumeration of all orders (720 for *n* = 6, 5,040 for *n* = 7) on 20 random instances each,
8 paired seeds, under no, US and EU rules. Windows are drawn independently of any order. Windows built around one
hidden order would make "sort by window opening" trivially optimal, so we rejected that design.

**Table 10.** Medians over instances (ranges across the three rule sets).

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

### 6.8b Phase B benchmark: learned routing vs. the optimum and PyVRP

30 held-out instances per size, US rules. Gap is measured to the exact optimum for *n* = 7 and to the best route any
method found for *n* = 10 and 15. Every route is re-scored by the full stochastic simulator (16 paired seeds).
Learned models were trained on *n* = 6–10 (about 8,000 instances, under 10 minutes each on a CPU). "Local search"
is best-improvement 2-opt + relocate scored by the surrogate.

<p align="center">
  <img src="results/phaseb_benchmark.png" width="100%" alt="Gap to the reference route per method and instance size, and gap versus compute time"><br>
  <em>Figure 4. (a) Mean gap with 95% CI; values beyond 60% are drawn as arrows with their value. (b) Gap vs.
  seconds per instance at n = 15, both on log scales.</em>
</p>

**Table 11.** Mean gap (%) [share of instances where the method found the optimum or the best route], and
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
  gain and offline RL helps only with a representative training distribution; fine-tuned, PPO comes within 2.2% of
  the no-rules DP reference on synthetic trips, and rollout over it within 0.5%. At the routing level the
  headroom over simple heuristics is large, and CaR is the best network at every size, as published; PIP
  helps POMO at 7 and 10 stops but not at 15. With a fast, accurate surrogate, learning pays off as a source of
  diverse starting routes for search, where it halves the time at 10 and 15 stops, rather than as a solver on its
  own (§6.8b).
- **Copying lookahead into the network did not work.** Imitating rollout's choices on the states PPO visits made
  every network worse (§6.3). Fine-tuning with PPO did work, but we did not separate the effect of the new
  look-ahead features from that of the extra training.
- **Risk acts through the schedule, not the order.** Under our hazard model, safer routing means better-timed
  rests and road choice. This is a statement about the model family, to be re-checked with a fatigue-dominated
  hazard and a higher crash cost.
- **Not yet calibrated.** Crash multipliers and lighting are synthetic. FARS-based calibration and OSM lighting
  are the next data steps.
- **Simplified rules.** No sleeper-berth splits, split breaks or weekly limits, although the multi-day Alcaraz
  trips would hit them; a fixed 13 h EU duty window. The objective is risk-neutral, which is weakest where
  outcomes are rare and severe.
- **The human driver is missing.** The policies see time, fatigue, position and rule clocks, but not a driver's
  usual sleep schedule, sleep debt or sleep quality, and treat all rest as equally restorative. Drivers may also
  prefer one long rest to several short stops. Any rule derived from the learned pattern needs testing with real
  drivers.
- **Time windows favour the US driver.** Windows are built around a schedule driven under US rules, so the EU
  driver is late by design (1.0 h per trip against 0.4 h), which biases every US-versus-EU comparison.
- **Limited statistical power.** E2 uses 32 small trips so that DP stays tractable, and the frontier,
  rest-pattern and robustness analyses only the first 8, with one fixed rollout seed. The three PPO training
  seeds share 7 of 8 environment streams, so the seed ranges understate the variability.
- **PPO is the weakest component.** It needs a warm start to learn at all, the fine-tuned models have not been
  evaluated on real routes, and it remains unreliable under EU rules on long trips.
- **Breaks recover fatigue as fast as rest.** The model uses the same recovery rate for a 30-min break and for
  sleep, which makes frequent breaks look very good (§6.5). The "break every 2 h" result depends on it.
- **No exact optimum under the rules.** Without rules DP is a discretised reference that approximates the optimum
  from above; under US and EU rules the clock state is too large for this hardware, so gaps under the rules are
  measured to the no-rules DP reference (§6.2).
- **Compact re-implementations.** The neural routing methods are faithful in structure, not in scale. Their
  absolute numbers should not be compared with the original papers.
- **Phase B is a first study.** Up to 15 stops, synthetic instances, US rules only, one training run per network,
  and a PyVRP baseline that does not see the rules the way our simulator does.

---

## 8 Reproducibility

### 8.1 Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
git clone --depth 1 https://github.com/jjalcaraz-upct/mbrl-route external/mbrl-route   # the 19 Alcaraz routes
.venv/bin/python -m pytest -q tests
```

### 8.2 Commands per result

| Result | Command |
|---|---|
| PPO models (Tables 4–9a) | `for r in none us eu; do .venv/bin/python scripts/train_ppo.py --rules $r --steps 400000; done` |
| Frontier (Fig. 2, Table 6) | `scripts/frontier.py` (about 2 min; `--replot` redraws from `results/frontier.csv`) |
| Robustness (Table 8) | `scripts/robustness.py` (about 5 min) |
| Rest patterns and the simple rule (Fig. 3, Tables 7–7b) | `scripts/rest_patterns.py` (about 15 min), then `scripts/rule_search.py` (under a minute); both need the PPO models and `results/e2_solvers.csv` |
| E1 and the first E2 run (Fig. 1b; the 8-trip run behind Tables 6–8) | `.venv/bin/python scripts/run_experiments.py` (`--quick` for a smoke test); `scripts/plot_results.py`. The committed results also ran approximate DP under US rules: `run_experiments.py --skip-e1 --dp-rules none,us --dp-clock 1.0 --dp-workers 3` (about 80 min on 8 cores, 17 GB) |
| Table 9a | `scripts/eval_us_routes.py --source alcaraz --rollout`; `scripts/eval_us_routes.py --split all --rollout` |
| Mixed PPO (Table 9) | `scripts/train_ppo.py --rules $r --instances mixed --seed $s`; `scripts/eval_us_routes.py --split test --rollout --ppo-tag _mixed --seeds 0,1,2` (and `--source alcaraz`) |
| EU fixes (Table 9b) | `train_ppo.py --rules eu --instances mixed --mix us=0.3,synth=0.2,long=0.5 --tag _mixlong`; `train_ppo.py --rules eu --instances mixed --mask-dead-rest --tag _maskrest` |
| Go/no-go (Table 10) | `scripts/phaseb_gonogo.py --n 7 --instances 20 --runs 8 --tw-width 12,36` |
| Routing benchmark (Table 11, Fig. 4) | `scripts/phaseb_train.py --stage construct`, then `--stage improve-shared`, `--stage improve-own`; `scripts/phaseb_bench.py --sizes 7,10,15 --instances 30`; `scripts/plot_phaseb.py`. Without training or PyTorch, `phaseb_bench.py --backend numpy` uses the committed networks in `models/phaseb_*_us.npz` |
| Head-to-head with Alcaraz et al. (Table 9c) | `scripts/compare_alcaraz.py --runs 200 --objective paper`; `--objective usd` for the USD-trained policies |
| Paired differences | `scripts/paired.py <eval.csv>` |
| Fine-tuned PPO (Table 5) | `scripts/finetune_ppo.py --rules $r` (learning-rate sweep, the best checkpoint on validation trips; about 10 min per rule set) |
| Imitation of rollout, negative result (Table 5) | `scripts/distill.py --rules $r` (`--loss ce` for the unweighted ablation) |
| E2 on 32 trips (Table 4, Fig. 1) | `scripts/eval_improved.py` (about 1 h on 6 cores); `scripts/tables.py` prints Tables 4 and 9–9b with CIs over trips or routes; `scripts/plot_results.py` redraws Fig. 1 |
| Demo models | the PPO actor weights in `models/ppo_*.npz` come from `FastPolicy(model).save(...)` (`truckrl/gym_env.py`); the Phase B networks in `models/phaseb_*_us.npz` from `scripts/export_phaseb_numpy.py`, which also checks that numpy and PyTorch build the same routes |
| Road shapes for the demo map | `scripts/build_route_geometry.py` (from the cached OSRM responses in `data/raw/osrm_cache/`) |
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
  dp.py            DP (backward induction) on a discretised model
  rollout.py       gated one-step rollout with common random numbers
  gym_env.py       Gymnasium env with action masks and observation encoder
  evaluate.py      paired evaluation harness
  sequencing.py    Phase B instances: any visiting order -> a fixed-order instance
  seq_tools.py     surrogate cost, HOS clock, routing baselines, PyVRP baseline
  seq_models.py    C1 POMO+PIP, C2 CaR, C3 NeuOpt-lite (PyTorch, for training)
  seq_numpy.py     the same networks in numpy (demo and benchmark without PyTorch)
  seq_features.py  their input features and route moves, shared by both
  seq_methods.py   every routing method of Table 11 by name (benchmark and demo)
scripts/           training, evaluation, experiments, data building (see 8.2)
demo.py            interactive demo (local app; pages truckrl/demo_page.html for Phase A, demo_phaseb.html for Phase B)
models/            trained weights used by the demo (numpy .npz): PPO policies and the Phase B routing networks
data/us_routes.json  the 60 US routes
data/us_routes_geometry.json  their road shapes (OpenStreetMap via OSRM), for the demo map
docs/              annotated related work
results/           CSVs, logs, figures, trip replay page
tests/             legality, fatigue dynamics, cost accounting, DP sanity, samplers, masks
```

---

## Citation

```bibtex
@misc{abubacker2026fatigue,
  title  = {Risk-Aware Sequential Decision-Making for Long-Haul Trucking:
            Fatigue, Crash Risk and Hours-of-Service Rules},
  author = {Abubacker, Mohamed Naufal and Thasma, Sanjay},
  year   = {2026},
  note   = {CSCE-642: Reinforcement Learning, course project},
  url    = {https://github.com/Naufal2511/truckrl}
}
```

## References

- Åkerstedt, T., Folkard, S. (1997). The three-process model of alertness and its extension to performance,
  sleep latency, and sleep length. *Chronobiology International* 14(2):115–123.
- Alcaraz, J. J., Losilla, F., Caballero-Arnaldos, L. (2022). Online model-based reinforcement learning for
  decision-making in long distance routes. *Transportation Research Part E* 164:102790.
- Archetti, C., Savelsbergh, M. W. P. (2009). The trip scheduling problem. *Transportation Science* 43(4):417–431.
- Bertsekas, D. P. (2019). *Reinforcement Learning and Optimal Control*. Athena Scientific.
- Bertsekas, D. P. (2022). *Lessons from AlphaZero for Optimal, Model Predictive, and Adaptive Control*. Athena
  Scientific.
- Bi, J., et al. (2024). Learning to handle complex constraints for vehicle routing problems. *NeurIPS*.
- Bi, J., et al. (2025/26). Learning to handle constraints in routing problems via a construct-and-refine
  framework. *NeurIPS 2025*; extended as "Towards efficient constraint handling in neural solvers for routing
  problems", *ICLR 2026*.
- Bowden, Z. E., Ragsdale, C. T. (2018). The truck driver scheduling problem with fatigue monitoring. *Decision
  Support Systems* 110:20–31.
- Fu, J., Ma, L. (2022). Long-haul vehicle routing and scheduling with biomathematical fatigue constraints.
  *Transportation Science* 56(2):404–435.
- Goel, A. (2009). Vehicle scheduling and routing with drivers' working hours. *Transportation Science* 43(1):17–26.
- Goel, A., Irnich, S. (2017). An exact method for vehicle routing and truck driver scheduling problems.
  *Transportation Science* 51(2):737–754.
- Goel, A., Kok, L. (2012). Truck driver scheduling in the United States. *Transportation Science* 46(3):317–326.
- Goel, A., Vidal, T. (2014). Hours of service regulations in road freight transport: an optimization-based
  international assessment. *Transportation Science* 48(3):391–412.
- Hanowski, R. J., et al. (2008). Analysis of risk as a function of driving-hour: assessment of driving hours 1
  through 11. Federal Motor Carrier Safety Administration.
- Huang, S., Ontañón, S. (2022). A closer look at invalid action masking in policy gradient algorithms. *FLAIRS*.
- Jovanis, P. P., Wu, K.-F., Chen, C. (2011). Hours of service and driver fatigue: driver characteristics
  research. FMCSA-RRR-11-018, Federal Motor Carrier Safety Administration.
- Kool, W., van Hoof, H., Welling, M. (2019). Attention, learn to solve routing problems! *ICLR*.
- Kwon, Y.-D., et al. (2020). POMO: policy optimization with multiple optima for reinforcement learning. *NeurIPS*.
- Laskey, M., et al. (2017). DART: noise injection for robust imitation learning. *CoRL*.
- Ma, Y., Cao, Z., Chee, Y. M. (2023). Learning to search feasible and infeasible regions of routing problems
  with flexible neural k-opt. *NeurIPS*.
- Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- Tesauro, G., Galperin, G. R. (1997). On-line policy improvement using Monte-Carlo search. *NeurIPS 9*.
- Wouda, N., Lan, L., Kool, W. (2024). PyVRP: a high-performance VRP solver package. *INFORMS Journal on
  Computing* 36(4):943–955.

Further references, with links, are in [docs/related_work.md](docs/related_work.md).

## Acknowledgements

The decision structure, noise model and the 19 Spanish routes come from the open-source code of Alcaraz et al.
(MIT license). The US instances use public data from ORNL/FHWA (FAF5), OpenStreetMap via OSRM, and the US DOT
National Transportation Atlas Database.
