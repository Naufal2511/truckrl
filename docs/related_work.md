# Related work for Phase B (learned routing under hours-of-service and crash risk)

Collected 2026-11-29. Entries marked *(abstract only)* were checked from the abstract or proceedings
page, not the full text. Read those before citing a specific number.

## 1. Is the Phase B problem NP-hard and already studied? Yes, with exact and heuristic methods.

Choosing the stop order together with the driver's rests under HOS rules is the **vehicle routing and
truck driver scheduling problem (VRTDSP)**. It generalises VRP with time windows, so it is NP-hard.
Scheduling a single fixed route under US HOS rules is already NP-hard once stops have several time windows.

- Goel, A. (2009). Vehicle scheduling and routing with drivers' working hours. *Transportation Science*
  43(1). The first combined routing + EU driver-rule model; shows HOS rules strongly affect transit
  times. https://trid.trb.org/View/885780
- Goel, A., Vidal, T. (2014). Hours of service regulations in road freight transport: an
  optimization-based international assessment. *Transportation Science* 48(3). Compares US, Canada,
  EU and Australia rules with a hybrid genetic search for VRTDSP.
- Goel, A., Irnich, S. (2017). An exact method for vehicle routing and truck driver scheduling
  problems. *Transportation Science* 51(2):737–754. Branch and price.
  https://ideas.repec.org/a/inm/ortrsc/v51y2017i2p737-754.html
- Tilk, C., Goel, A. (2020). Bidirectional labeling for solving vehicle routing and truck driver
  scheduling problems. *European Journal of Operational Research*. *(abstract only)*

**Fatigue and crash risk in routing.** This is the closest prior work to our objective:

- Fu, F., Ma, W. (2022). Long-haul vehicle routing and scheduling with biomathematical fatigue
  constraints. *Transportation Science* 56(2):404–435. Fatigue as *constraints* from biomathematical
  models, solved with tabu search. Argues HOS rules miss key fatigue factors.
  https://pubsonline.informs.org/doi/10.1287/trsc.2021.1089 *(abstract only)*
- Bowden, Z., Ragsdale, C. Fatigue-aware truck driver scheduling (Virginia Tech dissertation /
  VTTI). Described as the first fatigue-aware vehicle scheduling model.
  https://vtechworks.lib.vt.edu/server/api/core/bitstreams/c4dc1fb9-92ec-4f98-9624-a73844fc9d43/content
  *(abstract only)*

**Gap:** these use exact or metaheuristic methods with deterministic travel times, and model fatigue as a
hard constraint. None of them *learns* a routing policy, and none prices **expected crash risk**
(fatigue × night × lighting) under stochastic travel times as a cost. That is the gap Phase B targets.

## 2. Learned constructive routing (neural combinatorial optimisation)

- Bello, I. et al. (2017). Neural combinatorial optimization with reinforcement learning. ICLR workshop.
- Nazari, M. et al. (2018). Reinforcement learning for solving the vehicle routing problem. NeurIPS.
- Kool, W., van Hoof, H., Welling, M. (2019). Attention, learn to solve routing problems! ICLR.
  The attention model (AM) trained with REINFORCE and a greedy-rollout baseline.
- Kwon, Y.-D. et al. (2020). POMO: policy optimization with multiple optima. NeurIPS.
  Multi-start rollouts with a shared baseline plus instance augmentation; the default backbone since.
- Hottung, A., Kwon, Y.-D., Tierney, K. (2022). Efficient active search for combinatorial optimization
  problems (EAS). ICLR. Test-time fine-tuning per instance.
- Luo, F. et al. (2023). Neural combinatorial optimization with heavy decoder (LEHD). NeurIPS.
- Drakulic, D. et al. (2023). BQ-NCO: bisimulation quotienting for efficient neural combinatorial
  optimization. NeurIPS.
- Kool, W. et al. (2022). Deep policy dynamic programming for vehicle routing problems (DPDP).
  CPAIOR. A learned heatmap restricts a DP. Relevant because we already have a DP.
- Berto, F. et al. RL4CO: an extensive reinforcement learning for combinatorial optimization benchmark
  (KDD 2025). A PyTorch library with AM, POMO, Sym-NCO, EAS and others, plus TSPTW/VRPTW environments.
- Berto, F. et al. (2025). RouteFinder: towards foundation models for vehicle routing problems. TMLR.
  One model for 48 VRP variants, including time windows; code and checkpoints from ai4co.
  https://arxiv.org/abs/2406.15007

**How these compare.** Results depend on instance set, decoding mode and HGS time budget, so the
gaps reported across papers are not directly comparable. Two consistent findings:
- POMO stays a strong in-distribution baseline, while BQ and LEHD generalise better to larger instances
  ([ELG, IJCAI 2024](https://arxiv.org/pdf/2308.14104); [survey on neural routing solvers, 2026](https://arxiv.org/pdf/2602.21761)).
- Learned constructors still trail HGS on classic CVRP at equal or larger time budgets
  ([constraint tightness study, 2025](https://arxiv.org/pdf/2505.24627)).

## 3. Hard constraints such as time windows: the main difficulty for Phase B

- Bi, J. et al. (2024). Learning to handle complex constraints for vehicle routing problems (PIP:
  proactive infeasibility prevention). NeurIPS. Lagrangian multipliers in the RL objective plus a
  *preventative* mask that also removes moves that cannot be completed feasibly. On hard TSPTW-100,
  POMO and AM give 100% infeasible instances; PIP-D brings this to 6.28%.
  https://arxiv.org/abs/2410.21066
- Bi, J. et al. (2025/26). Construct-and-Refine (CaR). "Learning to handle constraints in routing
  problems via a construct-and-refine framework" (NeurIPS 2025) / "Towards efficient constraint handling
  in neural solvers for routing problems" (ICLR 2026). The construction policy is trained to produce
  diverse solutions that a short learned refinement (about 10 steps) makes feasible. The encoder is shared
  by construction and improvement. On TSPTW-50, infeasibility is 0.00% against 1.87% for PIP; it beats
  classical and neural solvers on TSPTW and CVRPBLTW. Code: github.com/jieyibi/CaR-constraint.
  https://arxiv.org/abs/2602.16012 *(abstract only)*
- Ma, Y., Cao, Z., Chee, Y. M. (2023). Learning to search feasible and infeasible regions of routing
  problems with flexible neural k-opt (NeuOpt). NeurIPS. Learning-to-improve with guided exploration
  of infeasible regions. https://arxiv.org/abs/2310.18264
- Learning to search for vehicle routing with multiple time windows (2025).
  https://arxiv.org/abs/2505.23098 *(abstract only)*
- PPO-guided ALNS for VRPTW (2025). *Journal of Combinatorial Optimization*.
  https://link.springer.com/article/10.1007/s10878-025-01364-6 *(abstract only)*

## 4. Stochastic and robust neural routing (closest to our simulator objective)

- Iklassov, Z. et al. (2024). Reinforcement learning for solving stochastic vehicle routing problem
  with time windows. https://arxiv.org/abs/2402.09765 *(abstract only)*
- Neural combinatorial optimization for robust routing problem with uncertain travel times (NeurIPS
  2024). Min-max regret over travel-time intervals. https://neurips.cc/virtual/2024/poster/96075
  *(abstract only)*
- End-to-end deep RL for stochastic multi-objective optimization in C-VRPTW (2025).
  https://arxiv.org/abs/2512.01518 *(abstract only)*
- Hildebrandt, F., Thomas, B., Ulmer, M. (2023). Opportunities for reinforcement learning in stochastic
  dynamic vehicle routing. *Computers & Operations Research*.

## 5. Strong non-learned baselines

- Vidal, T. (2022). Hybrid genetic search for the CVRP: open-source implementation and SWAP*
  neighborhood. *Computers & Operations Research*.
- Wouda, N., Lan, L., Kool, W. (2024). PyVRP: a high-performance VRP solver package. *INFORMS Journal
  on Computing* 36(4):943–955. HGS with time windows; won the DIMACS 2021 VRPTW challenge and the
  EURO-NeurIPS 2022 static track. `pip install pyvrp`. https://arxiv.org/abs/2403.13795

## 6. LLM-designed heuristics (a newer alternative, not chosen)

- Liu, F. et al. (2024). Evolution of heuristics (EoH). ICML. Ye, H. et al. (2024). ReEvo. NeurIPS.
- EoH-S (AAAI 2026), VRPAgent (2025, https://arxiv.org/abs/2510.07073), PyVRP⁺ (2026,
  https://arxiv.org/abs/2604.07872). Search is expensive (one EoH run is reported at about two days) and
  the result is a hand-readable heuristic, not a learned policy. Worth mentioning, out of scope here.

## What we take from this (the chosen approach)

| Decision | Choice | Why |
|---|---|---|
| Backbone | POMO-style attention constructor (via RL4CO, or a small own implementation) | strongest simple in-distribution baseline at n ≤ 50; trains on a laptop |
| Constraint handling | PIP-style preventative mask: hide a stop when visiting it next makes a later window unreachable, using a fast HOS-aware feasibility check | PIP and CaR show plain masking fails on hard TSPTW; our time windows are soft (lateness is a cost), which makes this easier |
| Refinement | short local search (2-opt / relocate) scored by the surrogate, in the spirit of CaR | CaR's main finding: construct for diversity, refine briefly |
| Training signal | deterministic HOS-aware *surrogate* cost (mean speeds, rule-based rests, expected crash risk per segment), evaluated with the full stochastic simulator | simulating every candidate route during training is too slow |
| Baselines | enumeration (n ≤ 8), nearest-neighbour, time-window ordering, PyVRP/HGS on HOS-inflated travel times, all scored by the same simulator | PyVRP is the state of the art for VRPTW; HOS is not native, so inflate travel times by the required rests |
| Novelty claim | first learned routing policy whose cost includes HOS rules and expected fatigue/night/lighting crash risk under stochastic travel times | no prior work in sections 1–4 combines these |
