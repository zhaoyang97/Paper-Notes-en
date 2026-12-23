---
title: >-
  [Paper Note] AltGDA Achieves Global O(1/T) Ergodic Convergence in Matrix Games
description: >-
  [ICLR 2027][Optimization & Theory][AltGDA] Proves the first global O(1/T) ergodic duality-gap convergence rate for projected AltGDA in every finite zero-sum matrix game, machine-checked in Lean 4, alongside counterexamples showing non-vanishing last-iterate gaps.
tags:
  - ICLR 2027
  - Optimization & Theory
  - AltGDA
  - Matrix Games
  - Performance Estimation Programming
date: 2026-12-19
content_hash: 5681907896dd72c3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/) for clean math rendering, diagrams, and cross-venue search.

# AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games

**Conference**: ICLR 2027  
**arXiv**: [2609.32995](https://arxiv.org/abs/2609.32995)  
**OpenReview**: [https://openreview.net/forum?id=GCJ61TFZDZ](https://openreview.net/forum?id=GCJ61TFZDZ)  
**Code**: [https://github.com/Shuvomoy/AltGDA-code](https://github.com/Shuvomoy/AltGDA-code)  
**Area**: Optimization & Theory  
**Keywords**: Alternating Gradient Descent-Ascent, Matrix Games, Ergodic Convergence, Performance Estimation Programming, Lean 4 Formalization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/](https://en.papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/)  

## TL;DR
This paper proves the first global $O(1/T)$ ergodic duality-gap convergence guarantee for unmodified projected AltGDA in every finite two-player zero-sum matrix game from any initialization and for any horizon $T$ (formally verified in Lean 4), while giving explicit counterexamples showing that its last-iterate duality gap never vanishes.

## Background & Motivation
In finite two-player zero-sum matrix games, simultaneous projected gradient descent-ascent (SimGDA) achieves only an $O(1/\sqrt{T})$ ergodic convergence rate in the duality gap. Alternating gradient descent-ascent (AltGDA)—where players update sequentially and the second player immediately observes the first player's updated iterate—dramatically outperforms SimGDA in practice and underlies alternation tricks in large-scale solvers such as CFR+. Historically, reaching an $O(1/T)$ ergodic rate relied on algorithmic modifications like extragradient or optimistic corrections (OGDA, Mirror-Prox). Theoretical analyses of pure alternation either stayed in unconstrained bilinear games or relied on alternating mirror descent with Legendre regularizers (yielding $O(T^{-2/3})$ and $O(T^{-4/5})$ rates), which by design prevent trajectories from ever touching the simplex boundary.

The central theoretical obstacle for projected AltGDA is repeated collision with the boundary of the probability simplex under Euclidean projection. In unconstrained or strictly interior dynamics, standard Lyapunov energies telescope cleanly; once Euclidean projections clip positive coordinates to zero, they inject nonnegative boundary-collision residual terms that standard one-step energy arguments fail to absorb. Prior work by Nan et al. (ICLR 2026) established an $O(1/T)$ ergodic rate for projected AltGDA only by bypassing boundary collisions—either assuming the game admits a strictly interior Nash equilibrium or requiring initialization in a tiny neighborhood of a maximum-support equilibrium. Yet most matrix games have equilibria supported on proper faces of the simplices, leaving the global $O(1/T)$ rate an open conjecture supported only by finite-horizon numerical PEP runs.

To resolve this without adding optimism or structural assumptions, the authors first build a performance estimation programming (PEP) framework that searches for quadratic Lyapunov certificates via linear matrix inequalities (LMIs) over general compact convex sets, and then translate the observed structure into an elementary analytical proof for matrix games. **Core idea: anchor the analysis at a Goldman-Tucker strictly complementary saddle point—guaranteed to exist for every matrix game—to establish an exact energy-dissipation-residual balance identity, and use the resulting support separation constant to bound each step's boundary-collision residual by half the dissipation plus a bounded telescoping term, yielding a finite cumulative residual budget and a global $O(1/T)$ ergodic rate.**

## Method

### Overall Architecture
The paper studies fixed-stepsize projected AltGDA on finite two-player zero-sum matrix games $\min_{x \in \Delta_n} \max_{y \in \Delta_m} y^\top A x$, generating $x_{t+1} = \Pi_{\Delta_n}(x_t - \eta A^\top y_t)$ and $y_{t+1} = \Pi_{\Delta_m}(y_t + \eta A x_{t+1})$, and measuring convergence via the duality gap $\operatorname{Gap}(\bar{x}_T, \bar{y}_T)$ of the uniform averages. The methodology consists of three tightly coupled pillars: an unconditional analytical proof of global $O(1/T)$ ergodic convergence for all finite matrix games (machine-checked in Lean 4.32.0); a computer-assisted PEP-LMI framework for discovering multi-step quadratic Lyapunov certificates over general compact convex bilinear saddle-point problems; and a tight finite-horizon PEP formulation for worst-case last-iterate gaps that directly motivates explicit non-convergence counterexamples.

### Key Designs

**1. Goldman-Tucker Strictly Complementary Saddle Point and Separation Constant: Removing Interiority Assumptions**

Previous analyses required an interior Nash equilibrium because zero-probability equilibrium coordinates couple awkwardly with boundary projection multipliers. Casting the matrix game as a primal-dual linear program, the authors invoke the Goldman-Tucker theorem to select a strictly complementary saddle point $(x^\star, y^\star)$ that exists for every finite matrix game. At this fixed witness, every coordinate either carries strictly positive equilibrium probability (on-support sets $I, J$) or strictly positive payoff slack $s_x = A^\top y^\star - \nu \mathbf{1}$ or $s_y = \nu \mathbf{1} - A x^\star$ (off-support sets $I^c, J^c$), and never both.

Given any spectral norm upper bound $\|A\|_2 \le L$, the authors extract a single Goldman-Tucker separation constant $\delta \in (0, 1]$ capturing the smallest on-support equilibrium probability and the smallest normalized off-support payoff slack:

$$
\delta := \min\left\{ \underline{x}, \underline{y}, \frac{\sigma_x}{L}\ (\text{if } I^c \neq \emptyset), \frac{\sigma_y}{L}\ (\text{if } J^c \neq \emptyset) \right\}
$$

This scalar measures how decisively the witness separates active from inactive actions and yields a universal stepsize threshold $\eta \le \frac{\delta}{2\sqrt{2}L}$ that holds globally without any full-support or local-initialization restriction.

**2. Exact Energy Balance and Boundary-Collision Residual: Quantifying Projection Impact**

Rather than avoiding projections, the proof rewrites each projected step via KKT conditions with simplex sum multipliers and nonnegative boundary multipliers $(\mu_t, \rho_t)$, isolating the projection mismatch into a nonnegative residual $r_t = \eta(\mu_t^\top x_t + \rho_t^\top y_t)$. By complementarity ($\mu_t \odot x_{t+1} = 0$), $r_t$ is strictly positive if and only if at least one previously positive coordinate is forced to the simplex boundary with a strictly positive multiplier—precisely capturing genuine boundary collisions.

To accommodate the asymmetry of alternating updates, the authors augment the squared Euclidean distance to $(x^\star, y^\star)$ with a bilinear cross term, defining the energy $V_t = \|x_t - x^\star\|_2^2 + \|y_t - y^\star\|_2^2 - \eta (y_t - y^\star)^\top A (x_t - x^\star)$, alongside a nonnegative dissipation term $D_t = \eta(s_x^\top(x_t + x_{t+1}) + s_y^\top(y_t + y_{t+1})) + 2\eta(\mu_t^\top x^\star + \rho_t^\top y^\star)$ that penalizes off-support iterate mass and on-support boundary collisions. These three quantities satisfy an exact per-step identity:

$$
V_{t+1} - V_t + D_t = r_t
$$

Both parts of $D_t$ vanish exactly when the iterates match the equilibrium supports, reducing the entire convergence proof to showing that the cumulative collision residual $\sum_{t=0}^{T-1} r_t$ remains bounded by a horizon-independent constant.

**3. On-Support and Off-Support Decomposition: Controlling Cumulative Residuals by Dissipation**

Bounding $r_t$ directly fails because off-support multipliers interact with relative payoff differences. The authors split each player's residual into off-support and on-support blocks. On the off-support block, eliminating the simplex sum multiplier introduces the payoff contrast vector $d_t$ (comparing off-support payoffs against the on-support average), rewriting the block into a nonpositive PSD quadratic term, a telescoping storage difference $B_{x,t} - B_{x,t+1}$, and a term proportional to total off-support probability mass, which strict complementarity bounds via $s_x^\top x_t / \sigma_x$. On the on-support block, the per-step movement bound $\|\Delta x_t\|_2 \le \eta L$ and minimum equilibrium mass $\underline{x}$ bound the residual by a multiple of $\mu_t^\top x^\star$.

Crucially, an intermediate cross term cancels identically when the on-support and off-support pieces are recombined. Summing both players' bounds under the stepsize rule $\eta \le \frac{\delta}{2\sqrt{2}L}$ drives all dissipation coefficients below $1/2$:

$$
r_t \le B_t - B_{t+1} + \frac{1}{2} D_t
$$

where the combined storage $B_t = B_{x,t} + B_{y,t}$ is uniformly bounded by $|B_t| \le 2\sqrt{2}\eta L$. Summing this bound together with the exact energy identity eliminates total dissipation and pins the cumulative residual budget to $R_T \le 4 + (2 + 8\sqrt{2})\eta L$, even as iterates repeatedly leave and reenter simplex faces. Feeding this constant budget into the alternating two-step comparator descent inequality $\eta(g_t + g_{t+1}) \le \Phi_t - \Phi_{t+1} + r_t$ immediately yields $\operatorname{Gap}(\bar{x}_T, \bar{y}_T) \le \frac{15}{2\eta T}$ for all $T \ge 1$.

**4. Operator-Interpolation PEP-LMI Search and Last-Iterate Counterexamples**

The analytical proof was guided by a computer-assisted PEP framework for bilinear saddle-point problems over general compact convex sets of bounded radius. Combining linear-operator interpolation (Bousselmi et al., 2024) with normal-cone interpolation for compact convex sets, the authors cast the search for multi-step quadratic Lyapunov matrices $(Q_x, Q_y)$ over a history window of length $h$ as an LMI feasibility problem encoding three conditions: one-step descent (C1), potential nonnegativity (C2), and gap domination (C3). Theorem 2 proves that exact feasibility of this LMI for any $(h, \eta)$ certifies an $O(1/T)$ ergodic rate over arbitrary compact convex sets.

Using the same span-form projection and Gram-lifting machinery, the authors formulate an exact finite-horizon SDP for the worst-case last-iterate duality gap $P_T(\eta)$ that eliminates the ambient dimensions $m, n$ without relaxation loss. Numerical solves reveal a flat worst-case gap of $2$ across all tested horizons and stepsizes, leading directly to two elementary counterexamples—the 2D Euclidean unit ball with $A = I_2$ and a $2 \times 2$ matrix game with $A = \begin{pmatrix}1 & -1\\ -1 & 1\end{pmatrix}$—proving that last-iterate duality gaps remain bounded away from zero for every fixed $\eta > 0$ and justifying why iterate averaging is essential.

### Loss & Training
As a theoretical optimization and computer-assisted proof paper, there is no neural network training. Numerical PEP-LMI and finite-horizon SDP experiments were modeled in Julia via JuMP and solved with MOSEK (11.2 and 11.0.29) on an Apple M5 Max laptop with 128 GB RAM; the full proof of Theorem 1 and Appendix A was formalized and machine-checked in Lean 4.32.0 with mathlib 4.32.0 and independently audited using Comparator.

## Key Experimental Results

### Main Results
The table below summarizes the paper's main theoretical convergence guarantees and last-iterate counterexamples in context with prior literature:

| Setting & Method | Metric | Key Assumptions | Rate / Bound |
|---|---|---|---|
| SimGDA (finite matrix games) | Ergodic duality gap | Any initialization | $O(1/\sqrt{T})$ |
| Alternating Mirror Descent (Wibisono et al. / Katona et al.) | Ergodic duality gap | Legendre regularizers (boundary avoided) | $O(T^{-2/3})$ / $O(T^{-4/5})$ |
| Projected AltGDA (Nan et al., ICLR 2026) | Ergodic duality gap | Interior NE or local initialization | $O(1/T)$ (restricted global / local) |
| **Ours, Theorem 1 (Projected AltGDA, matrix games)** | **Ergodic duality gap** | **No structural/local assumptions; $0 < \eta \le \frac{\delta}{2\sqrt{2}L}$** | **$\operatorname{Gap}(\bar{x}_T, \bar{y}_T) \le \frac{15}{2\eta T}$, $\forall T \ge 1$** |
| **Ours, Example 1 (Unit balls, $A=I_2$)** | **Last-iterate gap** | **$\|A\|_2 \le 1$, radii $R_x=R_y=1$** | **$P_T(\eta) = 2$, $\inf_{\eta > 0} P_T(\eta) = 2$** |
| **Ours, Example 2 ($2\times 2$ matrix game)** | **Last-iterate vs. Ergodic gap** | **$x_0=(3/4,1/4), y_0=(1/2,1/2)$** | **Last $\ge \min\{1/2, \sqrt{1-\eta^2}\} > 0$ ($\eta<1$); Ergodic $\le \frac{5}{4\eta T}$ ($\eta \le 1/2$)** |

### Ablation Study
The table below reports the numerical PEP ablation over history window lengths $h$, finite-horizon last-iterate verification, and formal verification checks:

| Experiment Module | Config / History Window | Acceptance Criteria / Solver Setup | Observed Outcome |
|---|---|---|---|
| Lyapunov LMI Search ($h = 0, 1$) | 1-step or 2-step window | Equality residual $\le 10^{-6}$, min PSD eigenvalue $\ge -10^{-7}$, min dual multiplier $\ge -10^{-8}$ | **No approximately feasible solution**, indicating 1–2 step quadratic potentials are insufficient |
| Lyapunov LMI Search ($h \in \{2,3,4,5\}$) | Multi-step history window | MOSEK default tolerances + composite diagnostic score $s$ | **Approximately feasible solutions found across broad $\eta$ ranges ($\sim 10^{-3}$ to $0.5$)** for all $h \ge 2$ |
| Finite-Horizon Last-Iterate PEP (Fig. 2) | $T \in [5, 30]$, 25 log-spaced $\eta \in [1/64, 2]$ | MOSEK 11.0.29, primal/dual tol $10^{-4}$, 100% `OPTIMAL` acceptance | Worst-case last-iterate gap stays tightly locked at $2$ across every $(T, \eta)$, confirming Example 1 |
| Lean 4 Formal Verification | Theorem 1 & all Appendix A lemmas | Lean 4.32.0 + mathlib 4.32.0 + Comparator audit | Zero forbidden axioms; every proof step explicitly kernel-checked |

### Key Findings
- **History length $h \ge 2$ is the threshold for quadratic Lyapunov certificates**: In the compact-convex LMI search, MOSEK fails to find feasible certificates at $h = 0$ or $h = 1$, but consistently succeeds starting at $h = 2$, reflecting the need for multi-step coupling or bounded storage terms to tame projection residuals.
- **Persistent last-iterate oscillation coexists with fast ergodic convergence on the same trajectory**: In the $2\times 2$ matrix-game counterexample for $0 < \eta \le 1/2$, iterates stay strictly inside the simplex while conserving $E_t = 1/16$, keeping the last-iterate gap at least $1/2$ forever even as the uniform average converges at rate $\frac{5}{4\eta T}$.
- **Exact Gram-lifted PEP scales cleanly through $T=30$**: With Gram blocks of size $2T+11$ ($71 \times 71$ at $T=30$), MOSEK solves every grid point to optimality with zero rejected instances, directly exposing the sharp worst-case constant $2$.

## Highlights & Insights
- **Taming simplex boundary collisions via Goldman-Tucker strict complementarity**: Instead of assuming trajectories avoid the boundary, partitioning coordinates by a strictly complementary witness puts both off-support probability mass and on-support collision multipliers inside the dissipation $D_t$, capping total boundary-collision cost across arbitrary horizons.
- **End-to-end computer-assisted theory pipeline**: Pairing automated PEP-LMI discovery with an elementary analytical proof and Lean 4 + Comparator formal verification demonstrates a rigorous, reproducible workflow for first-order optimization theory.
- **Generalizable PEP-LMI template**: Because the operator- and normal-cone-interpolation LMI in Appendix B is formulated for arbitrary compact convex sets rather than simplices alone, it can be adapted directly to study alternating proximal methods, momentum variants, or multi-block primal-dual splitting.

## Limitations & Future Work
- **Stepsize dependence on an unknown game-dependent constant $\delta$**: Theorem 1 requires $\eta \le \frac{\delta}{2\sqrt{2}L}$, where the Goldman-Tucker separation constant $\delta$ depends on equilibrium probabilities and payoff slacks that are unknown a priori and may be very small in near-degenerate games.
- **Unconditional analytical proof for general compact convex sets remains open**: While the PEP-LMI finds numerically feasible certificates for $h \ge 2$ over general compact convex sets, floating-point SDP tolerances leave Theorem 2 conditional on exact LMI feasibility; extending Theorem 1 analytically beyond probability simplices to general polytopes or convex sets is left open.
- **Future directions**: Developing parameter-free or adaptive stepsize schedules with global $O(1/T)$ ergodic guarantees, tightening the dependence on $\delta$, and converting $h \ge 2$ numerical LMI solutions into exact rational certificates for general compact convex sets.

## Related Work & Insights
- **vs Nan et al. (ICLR 2026)**: Prior work proved $O(1/T)$ ergodic convergence for projected AltGDA only globally under an interior Nash equilibrium or locally near a maximum-support equilibrium, conjecturing global convergence from finite-horizon PEP runs; this paper removes both restrictions for every finite matrix game and every $T \ge 1$, adds Lean 4 verification, and settles last-iterate non-convergence.
- **vs Wibisono et al. (NeurIPS 2022) / Katona et al. (JMLR 2026)**: Those works established $O(T^{-2/3})$ and $O(T^{-4/5})$ ergodic rates for alternating mirror descent using Legendre regularizers that keep iterates strictly interior; this paper handles Euclidean projection onto simplices with active boundary collisions and attains the sharper $O(1/T)$ rate.
- **vs Extragradient / OGDA (Korpelevich 1976 / Wei et al. 2020)**: Optimistic and extragradient methods achieve $O(1/T)$ ergodic rates and even linear last-iterate convergence by adding extra gradient evaluations or extrapolation terms; this paper clarifies the exact boundary of pure alternation—it matches optimistic methods' $O(1/T)$ ergodic rate with no extra correction, but cannot achieve last-iterate convergence without averaging.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a major open problem in game-theoretic optimization with an original Goldman-Tucker energy-dissipation analysis for projected AltGDA.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough PEP-LMI diagnostics, finite-horizon worst-case verification, and dual Lean 4 kernel checks, though empirical sweeps on large random matrix games are omitted.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear progression from motivation and proof sketch to self-contained appendices, with explicit local notation disclaimers.
- Value: ⭐⭐⭐⭐⭐ Establishes definitively that alternation alone suffices for global $O(1/T)$ ergodic convergence in matrix games and provides a reusable PEP-LMI + Lean 4 methodology.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] On the Stability and Convergence of Flow Map Training](on_the_stability_and_convergence_of_flow_map_training.md)
- [\[ICLR 2026\] Convergence of Regret Matching in Potential Games and Constrained Optimization](../../ICLR2026/optimization/convergence_of_regret_matching_in_potential_games_and_constrained_optimization.md)
- [\[AAAI 2027\] Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness](../../AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi.md)

</div>

<!-- RELATED:END -->
