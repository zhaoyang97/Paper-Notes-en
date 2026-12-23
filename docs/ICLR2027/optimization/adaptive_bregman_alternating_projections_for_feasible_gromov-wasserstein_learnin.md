---
title: >-
  [Paper Note] Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning
description: >-
  [ICLR 2027][Optimization & Theory][Gromov-Wasserstein] Proposes Adaptive KL-BAPG with a fixed-penalty burn-in and a projective-diameter guarded increasing-penalty tail, eliminating the O(1/rho) feasibility floor and establishing O(1/log N) residual decay and stationarity for the original GW problem.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Gromov-Wasserstein
  - Bregman Alternating Projections
  - Sinkhorn Scaling
  - Nonconvex Optimization
date: 2026-12-19
content_hash: 731fe064eb99c024
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/) for clean math rendering, diagrams, and cross-venue search.

# Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.04264](https://arxiv.org/abs/2610.04264)  
**OpenReview**: [https://openreview.net/forum?id=mYWME88DoS](https://openreview.net/forum?id=mYWME88DoS)  
**Area**: Optimization  
**Keywords**: Gromov-Wasserstein, Bregman alternating projections, Sinkhorn scaling, nonconvex optimization, graph alignment  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/](https://en.papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/)  

## TL;DR
To eliminate the persistent $O(1/\rho)$ marginal feasibility gap and relaxed-only stationarity of fixed-penalty KL-BAPG for Gromov-Wasserstein (GW) optimization, this paper introduces Adaptive KL-BAPG (A-KL-BAPG), pairing a finite fixed-penalty burn-in with a logarithmically expanding projective-diameter guard and backtracking; it guarantees vanishing infeasibility, an $O(1/\log N)$ best-iterate corrected residual bound, and stationary accumulation points for the original GW problem without inner projection subproblems, while sharply cutting feasibility and stationarity errors on graph alignment and heterogeneous domain adaptation.

## Background & Motivation
The Gromov-Wasserstein (GW) problem aligns structured distributions purely from their internal geometry without requiring a shared feature space or known correspondences, making it widely useful in graph alignment, representation learning, and heterogeneous domain adaptation. However, squared-loss GW is a nonconvex quadratic program over the transport polytope. Classical and recent solvers—including conditional gradient (CG), entropic Bregman projected gradient (EPGD), Bregman proximal-point (PPA), and inexact projected gradient (iPG)—rely on solving linear transport subproblems or iterative Bregman/Euclidean projections inside every outer iteration, which dominates runtime at scale.

Bregman alternating projected gradient (BAPG) avoids inner loops by splitting the row and column marginal constraints across two variables $(\pi, w)$ and penalizing disagreement via $\rho D_h(\pi, w)$. Under KL geometry, each half-step reduces to a GPU-friendly multiplicative GW-gradient update followed by row or column normalization. Yet fixed-penalty BAPG pays a clear price: the split variables retain a persistent $O(1/\rho)$ marginal infeasibility gap, its stationarity guarantees apply only to the relaxed split formulation rather than the original GW problem, and its convergence proof requires an unverifiable bounded accumulated asymmetric Bregman error (AAE) assumption. Naively increasing $\rho_k$ (decreasing $\alpha_k = 1/\rho_k$) is delicate: shrinking steps too aggressively stalls optimization with finite cumulative progress, whereas keeping steps too large or enforcing tight geometric controls too early makes the positive scaling maps projectively ill-conditioned.

This paper views KL-BAPG as Sinkhorn alternating scaling perturbed by state-dependent multiplicative GW gradients, using Hilbert's projective metric and Birkhoff contraction to explicitly regulate the evolving coupling geometry inside a single-loop scheme. **Core idea: Adaptive KL-BAPG (A-KL-BAPG) runs a finite fixed-penalty burn-in for early objective progress and then transitions to a guarded increasing-penalty tail with delayed-power step proposals and finite-step projective-diameter backtracking, achieving vanishing marginal infeasibility, automatic absolute summability of KL asymmetry without an AAE assumption, and exact subsequence stationarity for the original constrained GW problem.**

## Method

### Overall Architecture
Given symmetric within-domain structure matrices $D_X \in \mathbb{R}^{n\times n}, D_Y \in \mathbb{R}^{m\times m}$ and strictly positive marginals $(\mu, \nu)$, squared-loss GW minimizes $F(\pi) = -\operatorname{Tr}(D_X \pi D_Y \pi^\top)$ over the transport polytope $\mathcal{C} = \mathcal{C}_1 \cap \mathcal{C}_2$ (and fused GW simply adds a linear cross-domain cost term without altering the alternating updates). A-KL-BAPG begins with $k_0$ iterations of fixed-penalty KL-BAPG at penalty $\rho_0$ to perform coarse optimization, then records the post-burn projective diameter $\Delta_0 = \Delta(w^{k_0})$ and enters a guarded increasing-penalty tail. At each tail iteration $t$, the algorithm forms a delayed-power proposal safeguarded by a lower floor, applies the same closed-form multiplicative gradient and row/column KL normalization as KL-BAPG, and backtracks by a factor $\tau$ until the candidate coupling satisfies a logarithmically growing projective-diameter threshold; convergence to a stationary accumulation point of the original GW problem is then certified through a weighted corrected residual and a mild inactive-support regularity condition.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: structure matrices (DX, DY)<br/>positive marginals (mu, nu), w0 > 0"] --> B["Two-Phase Burn-In & Delayed-Power Steps<br/>k0 fixed-penalty KL-BAPG iterations"]
    B --> C["Record initial diameter Delta0<br/>switch to increasing-penalty tail t = 0,1,..."]
    C --> D["Compute delayed-power proposal & floor<br/>set monotone trial step alpha"]
    D --> E["Closed-form KL-BAPG alternating updates<br/>produce candidate (pi_tilde, w_tilde)"]
    E --> F{"Projective-Diameter Guard Backtracking<br/>Delta(w_tilde) <= Delta0 + a*log(t+2)?"}
    F -->|No: shrink alpha <- tau * alpha| E
    F -->|Yes: accept iterates & advance t| D
    F -->|Converged| G["Output asymptotically feasible coupling<br/>and original-GW stationary limit"]
```

### Key Designs

**1. Two-Phase Burn-In and Delayed-Power Proposals: Balancing Early Progress with Asymptotic Feasibility**

Activating diminishing steps and geometric safeguards right from initialization stalls nonconvex exploration: far from the stationary set, objective-driven multiplicative updates cause large transient swings in projective diameter, triggering heavy backtracking that collapses the step size toward a conservative floor and leaves the iterates nearly feasible but stuck at poor objectives and alignment accuracy (as observed for $1/k$ and pure-power schedules). A-KL-BAPG therefore executes a finite prefix of $k_0 < \infty$ iterations with fixed penalty $\rho_0$ ($\alpha = 1/\rho_0$), alternating closed-form row and column updates using $G(X) = D_X X D_Y$. Because the prefix is finite, it preserves all asymptotic guarantees while moving the iterates into a low-objective basin.

After resetting the tail index to $t = 0, 1, \dots$, the algorithm proposes a shifted delayed-power step $\bar{\alpha}_t = \alpha_0 \left(\frac{k_0+1}{t+k_0+1}\right)^\beta$ with $\beta \in (\frac{2}{3} + \frac{a}{2}, 1)$. Including $k_0 + 1$ prevents an abrupt step-size drop at the switch, while capping the trial step by $\min(\bar{\alpha}_t, \alpha_{t-1})$ enforces monotonicity of accepted tail steps and avoids repeatedly testing steps larger than the previously accepted scale.

**2. Projective-Diameter Guard Backtracking: Enforcing Sinkhorn Contraction Without Inner Solvers**

The row and column KL normalizations in KL-BAPG constitute an exact Sinkhorn scaling cycle whose contraction on row-ratio errors is governed by Hilbert's projective diameter $\Delta(X) = \max_{i,i',j,j'} \log \frac{X_{ij} X_{i'j'}}{X_{ij'} X_{i'j}}$ with Birkhoff contraction factor $\tanh^2(\Delta(X)/4)$. If multiplicative gradient perturbations allow $\Delta(w^t)$ to grow unchecked, projective contraction degenerates and marginal errors fail to decay polynomially. A-KL-BAPG imposes a logarithmically expanding bound $\Gamma_t = \Delta_0 + a \log(t+1)$ with guard slope $a \in (0, 2/3)$, ensuring $1 - \tanh^2(\Delta(w^t)/4) \ge c_\Delta (t+1)^{-a/2}$ so polynomial contraction persists throughout the tail.

$$
h_t := \frac{\Gamma_{t+1} - \Gamma_t}{B_\Delta} = \frac{a}{B_\Delta} \log\frac{t+2}{t+1}, \qquad \ell_t := \tau \min\{\bar{\alpha}_t, h_t\}, \qquad B_\Delta := 8 M_G
$$

Because positive diagonal row/column scalings preserve matrix cross-ratios, one full alternating cycle with two exponential perturbations increases $\Delta(w)$ by at most $B_\Delta \alpha = 8 M_G \alpha$ (where $M_G = |D_X|_{\max}|D_Y|_{\max}$ bounds $\|G(X)\|_\infty$). Consequently, any candidate step $\alpha \le h_t$ is guaranteed to pass the guard $\Delta(\tilde{w}) \le \Gamma_{t+1}$. Starting from $\max\{\ell_t, \min(\bar{\alpha}_t, \alpha_{t-1})\}$ and shrinking by $\tau \in (0,1)$ whenever the guard fails guarantees finite termination at every iteration with no auxiliary projection subproblem, while sandwiching the accepted step in $\frac{c_-}{t+2} \le \alpha_t \le c_+ (t+1)^{-\beta}$. The harmonic lower bound diverges ($\sum \alpha_t = \infty$) to sustain progress, while the power upper bound pairs with projective contraction to drive marginal infeasibility down at rate $\eta_t = (t+1)^{-(\beta - a/2)}$.

**3. AAE-Free Corrected Residual and Original-GW Stationarity Certification**

Fixed-penalty KL-BAPG must assume bounded accumulated asymmetric Bregman errors (AAE) and only certifies convergence to the relaxed split fixed-point set. Under A-KL-BAPG's guard, exact row/column projection identities and Taylor expansions show that cross KL divergences decay quadratically as $O(\eta_t^2)$, whereas the forward-minus-reverse KL asymmetry $A_t$ cancels through second order and decays cubically as $|A_t| = O(\eta_t^3)$. Whenever $\beta > \frac{2}{3} + \frac{a}{2}$, $\sum_t \rho_t |A_t| < \infty$ holds automatically, eliminating the AAE assumption.

To certify first-order KKT stationarity of the original constrained GW problem, the paper introduces the weighted corrected residual:

$$
R_t := \rho_t \bigl(\nabla h(w^t) - \nabla h(w^{t+1})\bigr) + G(\pi^{t+1}) - G(w^t)
$$

weighted by $m_{ij}^t = \min\{w_{ij}^t, w_{ij}^{t+1}\}$. Combining Lyapunov summability of $\Lambda_t = f(\pi^t, w^t) + \rho_t D_h(\pi^t, w^t)$ with Pinsker's inequality and polyhedral linear regularity, Theorem 1 establishes $\lim_{t\to\infty}(\|x^{t+1} - \pi^{t+1}\|_F + \|\pi^{t+1} - w^{t+1}\|_F) = 0$ (where $x^t = \mathcal{P}_{\mathcal{C}}(\pi^t)$ is the feasible shadow coupling) and a best-iterate rate $\min_{0 \le i \le N-1} \|R_i\|_{M_i}^2 = O(1/\log N)$. Under a mild inactive-support nonnegative-residual condition (Assumption 1, ruling out inward feasible descent directions at vanishing boundary entries and weaker than strict complementarity), Theorem 2 propagates boundedness of normalized dual potentials across connected components of the active-support bipartite graph to prove existence of a stationary accumulation point for the original GW problem. Moreover, Proposition 2 constructs a $2\times 2$ counterexample showing that the logarithmic guard alone cannot guarantee a universal power lower bound $\alpha_t \ge c(t+1)^{-\beta}$, explaining the tightness of the asymmetric step bounds and the $O(1/\log N)$ rate.

### Loss & Training
The algorithm directly optimizes the squared-loss GW objective $F(\pi) = -\operatorname{Tr}(D_X \pi D_Y \pi^\top)$—or the fused objective $F_{\mathrm{FGW}}(X) = -2\lambda \langle D_X X D_Y, X \rangle + (1-\lambda)\langle M, X \rangle$ in domain adaptation—with no neural network training parameters. In synthetic and real graph alignment, A-KL-BAPG runs for $K = 4000$ total iterations with $k_0 = 1000$, $\rho_0 = 0.1$, and tail parameters $\alpha_0 = 1, \beta = 0.75, a = 0.1, \tau = 0.5$. In synthetic and real domain adaptation ($\lambda = 0.01$), it uses $K = 4000, k_0 = 500$ (fixed KL-BAPG baseline uses $\rho_k = 0.5$) with the same tail parameters. Stationarity is evaluated by scaling the returned coupling onto $\mathcal{C}$ to form a feasible shadow $\widehat{W}_t$ and computing the projected-gradient residual $r_{\mathrm{stat}}(\widehat{W}_t) = \frac{1}{\eta}\|\widehat{W}_t - \mathcal{P}_{\mathcal{C}}(\widehat{W}_t - \eta \nabla F(\widehat{W}_t))\|_F$ with Lipschitz step $\eta = (2\|D_X\|_2\|D_Y\|_2)^{-1}$.

## Key Experimental Results

### Main Results
A-KL-BAPG is evaluated on synthetic graph alignment (250-node Gaussian random partition graphs corrupted with 30% extra edges and 75 noisy target nodes, averaged over 30 seeds), real graph alignment (ENZYMES and PROTEINS from TUDataset with 10% edge/node noise and Hungarian one-to-one decoding), and heterogeneous domain adaptation (four synthetic binary tasks plus HAR70+ across 18 subjects and 540 splits).

| Task / Method | Accuracy (↑) | GW Objective (↓) | Feasibility $r_{\mathrm{feas}}$ (↓) | Stationarity $r_{\mathrm{stat}}$ (↓) | Runtime (s) |
|---|---|---|---|---|---|
| **Synthetic Graph Alignment (n=250 → 325)** | | | | | |
| KL-BAPG | 0.966 | -0.034 | 0.098 | 0.470 | 278.981 |
| KL-BAPG + Sinkhorn | 0.966 | -0.034 | 0.005 | 0.140 | 279.987 |
| **A-KL-BAPG (Ours)** | **0.966** | **-0.034** | **$5.524 \times 10^{-6}$** | **0.011** | **225.242** |
| POT CG | 0.015 | -0.017 | $2.390 \times 10^{-17}$ | $7.730 \times 10^{-4}$ | 5.390 |
| POT PPA | 0.966 | -0.034 | $1.450 \times 10^{-5}$ | 0.002 | 2112.932 |
| iPG | 1.000 | -0.034 | $3.100 \times 10^{-10}$ | $3.090 \times 10^{-4}$ | 1927.503 |
| **ENZYMES Real Graph Alignment** | | | | | |
| KL-BAPG | 0.748 | -0.094 | 0.113 | 0.178 | 1.483 |
| KL-BAPG + Sinkhorn | 0.752 | -0.093 | 0.092 | 0.417 | 1.689 |
| **A-KL-BAPG (Ours)** | **0.747** | **-0.091** | **0.043** | **0.130** | **2.445** |
| POT PPA | 0.731 | -0.092 | $2.21 \times 10^{-4}$ | 0.006 | 52.194 |
| iPG | 0.694 | -0.091 | $2.02 \times 10^{-5}$ | 0.002 | 2.681 |
| **PROTEINS Real Graph Alignment** | | | | | |
| KL-BAPG | 0.716 | -0.125 | 0.108 | 0.184 | 3.551 |
| KL-BAPG + Sinkhorn | 0.719 | -0.123 | 0.079 | 0.414 | 3.845 |
| **A-KL-BAPG (Ours)** | **0.718** | **-0.120** | **0.041** | **0.132** | **4.056** |
| POT PPA | 0.693 | -0.121 | $2.20 \times 10^{-4}$ | 0.007 | 69.666 |
| iPG | 0.673 | -0.122 | $1.95 \times 10^{-5}$ | 0.002 | 4.060 |

On real heterogeneous domain adaptation (HAR70+, Table 4), A-KL-BAPG achieves $0.880 \pm 0.074$ target classification accuracy, matching KL-BAPG ($0.880 \pm 0.074$) and outperforming LAGB-FGW ($0.879$), POT GB-FGW ($0.854$), POT FGW ($0.827$), and JDOT ($0.805$), trailing only the task-specific DAEVS ($0.895$) that trains an RBF-SVM with iterative pseudo-labeling; relative to KL-BAPG, A-KL-BAPG reduces the marginal feasibility gap by 99% and the projected stationarity residual by 85%.

### Ablation Study
Comparing alternative step-size schedules and post-hoc rounding isolates the roles of the fixed-penalty burn-in and the guarded increasing-penalty tail across synthetic graph alignment, ENZYMES, and HAR70+:

| Config (Schedule / Variant) | Synth. Graph Acc. | Synth. $r_{\mathrm{feas}}$ / $r_{\mathrm{stat}}$ | ENZYMES Acc. | HAR70+ Acc. | Note |
|---|---|---|---|---|---|
| **A-KL-BAPG (full model)** | **0.966** | **$5.52\times 10^{-6}$ / 0.011** | **0.747** | **0.880 ± 0.074** | burn-in + guarded delayed-power tail; strong accuracy, feasibility, and stationarity |
| KL-BAPG (fixed penalty only) | 0.966 | 0.098 / 0.470 | 0.748 | 0.880 ± 0.074 | high accuracy but large feasibility gap and stationarity residual |
| KL-BAPG + Sinkhorn (post-hoc) | 0.966 | 0.005 / 0.140 | 0.752 | 0.880 ± 0.074 | marginal correction alone degrades real-graph stationarity to 0.417 |
| Pure power (no burn-in, $k_0=0$) | 0.022 | $1.11\times 10^{-6}$ / 0.205 | 0.358 | 0.741 ± 0.068 | early backtracking stalls objective progress and collapses accuracy |
| $1/k$ harmonic schedule | 0.022 | $1.43\times 10^{-7}$ / 0.204 | 0.326 | 0.662 ± 0.068 | steps decay too fast; nearly feasible but poor alignment and classification |

### Key Findings
- **The fixed-penalty burn-in is essential for nonconvex exploration**: Removing burn-in (Pure power) or using a deterministic $1/k$ schedule drives marginal errors down to $10^{-6}$–$10^{-7}$, but synthetic graph alignment accuracy plunges from 0.966 to 0.022, ENZYMES drops from 0.747 to 0.326–0.358, and HAR70+ falls from 0.880 to 0.662–0.741, confirming that larger early steps are required before tightening the guard.
- **Post-hoc Sinkhorn rounding cannot substitute for in-loop feasibility control**: On ENZYMES and PROTEINS, applying post-hoc Sinkhorn scaling to fixed-penalty KL-BAPG trims the marginal gap slightly but worsens the projected stationarity residual from 0.178/0.184 to 0.417/0.414, whereas A-KL-BAPG improves both metrics simultaneously during optimization.
- **Task-dependent runtime–accuracy tradeoffs**: On synthetic graph alignment, A-KL-BAPG runs roughly 8–9× faster than POT PPA and iPG (225s vs. 2113s / 1928s) at matching accuracy. On HAR70+ where $\lambda = 0.01$ makes the linear feature cost dominant, A-KL-BAPG (67.67s) is slower than linearized POT FGW solvers (0.03–0.06s) and fixed KL-BAPG (11.74s), though those linearized methods lag severely on pure-structure graph alignment.

## Highlights & Insights
- **Bridging BAPG and Sinkhorn via Birkhoff projective contraction**: Casting KL-BAPG as gradient-perturbed Sinkhorn scaling turns increasing-penalty stability into an explicit logarithmic bound on Hilbert's projective diameter, maintaining polynomial contraction without any inner projection loop.
- **Eliminating the AAE assumption via cubic asymmetry cancellation**: Exact row/column projection identities and Taylor expansions reveal that forward and reverse KL divergences cancel up to second order, leaving an $O(\eta_t^3)$ asymmetry that is automatically summable under $\beta > 2/3 + a/2$.
- **Sharp characterization of the logarithmic guard's limits**: Proposition 2's $2\times 2$ counterexample proves that the projective-diameter guard alone cannot guarantee a universal power-law step floor $\alpha_t \ge c(t+1)^{-\beta}$, directly explaining why the accepted-step bounds are asymmetric and why the residual rate is $O(1/\log N)$.
- **Transferable safeguarded-splitting blueprint**: Combining a finite fixed-penalty prefix with a logarithmically guarded geometric backtracking tail can extend naturally to other entropic/KL splitting solvers for nonconvex multi-marginal GW or dynamic optimal transport problems.

## Limitations & Future Work
- **Subsequence convergence and boundary regularity**: Stationarity is currently established only along a subsequence and relies on Assumption 1 to rule out inward feasible descent at inactive boundary entries; upgrading to full-sequence convergence (e.g., via Kurdyka-Łojasiewicz arguments) and weakening the support condition remain open.
- **Computational overhead of diameter checks and backtracking**: Evaluating $\Delta(\tilde{w})$ and recomputing alternating steps during backtracking raises HAR70+ runtime to roughly 5.8× that of fixed KL-BAPG (67.7s vs. 11.7s); cheaper upper-bound proxies for $\Delta(\cdot)$ or less frequent guard checks could improve scalability.
- **Limited hyperparameter sensitivity analysis**: Experiments fix a single tuple $(k_0, \rho_0, a, \beta, \tau)$ per task family rather than ablating sensitivity to the switch point $k_0$ or guard slope $a$.

## Related Work & Insights
- **vs Fixed-Penalty KL-BAPG (Li et al., 2023)**: Fixed-penalty BAPG is fast per step but leaves an $O(1/\rho)$ feasibility floor, assumes bounded AAE, and certifies stationarity only for the relaxed split problem; A-KL-BAPG removes both the feasibility floor and AAE assumption to certify original-GW stationarity at the cost of finite backtracking in the tail.
- **vs Inner-Projection Solvers (POT PPA / iPG)**: PPA (Xu et al., 2019b) and iPG (Liang & Yang, 2026) maintain tight feasibility and very small stationarity residuals via inner solvers at every iteration, but incur nearly an order-of-magnitude higher runtime on large synthetic graphs; A-KL-BAPG retains single-loop explicit scaling and even edges them out in real-graph matching accuracy.
- **vs Linearized Conditional-Gradient & Task-Specific Baselines (POT CG / LAGB-FGW / DAEVS)**: Linearized FGW solvers are very fast when linear feature costs dominate ($\lambda = 0.01$) but perform poorly on purely structural graph alignment, while DAEVS achieves the top HAR70+ accuracy by training an RBF-SVM with pseudo-labeling; A-KL-BAPG delivers consistent accuracy and improved optimization diagnostics across both domains without task-specific classifiers.

## Rating
- Novelty: ⭐⭐⭐⭐ Introducing a Birkhoff projective-diameter guard into KL-BAPG and eliminating the AAE assumption via cubic cancellation cleanly bridges theory and algorithm design.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers synthetic/real graph alignment and heterogeneous domain adaptation against diverse solver families, though sensitivity ablations for $k_0, a, \beta$ are missing.
- Writing Quality: ⭐⭐⭐⭐ Clear motivation, self-contained algorithm, well-structured proof roadmap, and an insightful impossibility counterexample.
- Value: ⭐⭐⭐⭐ Provides a principled single-loop GW/FGW solver with original-problem feasibility and stationarity guarantees, directly useful for large-scale optimal transport.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Vertical Sliced Wasserstein Distances for Meta-Measures](vertical_sliced_wasserstein_distances_for_meta-measures.md)
- [\[NeurIPS 2025\] Wasserstein Transfer Learning](../../NeurIPS2025/optimization/wasserstein_transfer_learning.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICLR 2027\] Efficient Long-Horizon Learning for Learned Optimization](efficient_long-horizon_learning_for_learned_optimization.md)
- [\[ICLR 2027\] Equivariance Breaks the Learning Rate](equivariance_breaks_the_learning_rate.md)

</div>

<!-- RELATED:END -->
