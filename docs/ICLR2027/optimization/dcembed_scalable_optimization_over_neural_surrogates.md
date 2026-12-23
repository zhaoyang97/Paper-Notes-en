---
title: >-
  [Paper Note] DCEmbed: Scalable Optimization over Neural Surrogates
description: >-
  [ICLR 2027][Optimization & Theory][Neural Surrogates] DCEmbed formulates ReLU neural network DC components with a shared continuous epigraph and solves embedded optimization via penalty CCP without activation binaries, cutting water-treatment NPI by over 4x and reaching the Neur2SP surrogate optimum ~5x faster than Gurobi ML.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Neural Surrogates
  - Difference-of-Convex Programming
  - Mixed-Integer Optimization
date: 2026-12-19
content_hash: 092f7a55f3f0c9ab
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/) for clean math rendering, diagrams, and cross-venue search.

# DCEmbed: Scalable Optimization over Neural Surrogates

**Conference**: ICLR 2027  
**arXiv**: [2609.33879](https://arxiv.org/abs/2609.33879)  
**OpenReview**: [https://openreview.net/forum?id=UYTo08D2eN](https://openreview.net/forum?id=UYTo08D2eN)  
**Area**: Optimization  
**Keywords**: Neural Surrogates, Difference-of-Convex Programming, Convex-Concave Procedure, Mixed-Integer Optimization, Surrogate-Embedded Optimization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/](https://en.papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/)  

## TL;DR
DCEmbed derives an exact, shared continuous epigraph formulation for the difference-of-convex (DC) components of a ReLU neural surrogate using only one continuous variable and two linear inequalities per hidden neuron, and embeds it in a penalty convex-concave procedure without activation binaries—achieving over 4× lower normalized primal integral on water-treatment resource allocation and reaching the Neur2SP surrogate global optimum ~5× faster than Gurobi ML.

## Background & Motivation
Trained neural networks are widely used as surrogates for expensive or analytically intractable components inside large-scale optimization models, ranging from recourse costs in two-stage stochastic programming to nonlinear physics in power system unit commitment and data-driven constraints. When a surrogate's inputs depend on decision variables, the neural network must be optimized jointly with the explicitly modeled residual host problem. Exact mixed-integer encodings such as big-M formulations (implemented in OMLT, Gurobi ML, and PySCIPOpt-ML) preserve the host structure and discrete decisions, but introduce binary activation variables for every ReLU neuron. As networks grow wider or deeper—or are embedded repeatedly across scenarios or samples—the number of activation binaries explodes into tens or hundreds of thousands, making exact search computationally prohibitive. First-order continuous alternatives such as projected gradient descent (PGD) avoid activation binaries, yet they cannot natively handle discrete host decisions and suffer from expensive projections and poor conditioning on structured residual constraints.

The core tension is how to leverage mature convex or mixed-integer optimization solvers to exploit the host model's structure and preserve original discrete variables without incurring the combinatorial burden of neural activation binaries. While prior work shows that any ReLU network admits a layerwise difference-of-convex (DC) decomposition, the two convex components depend recursively on each other across layers. Directly encoding both paths inflates subproblem size, and vanilla convex-concave procedure (CCP) imposes conservative inner approximations on neural constraints that can exclude high-quality feasible solutions and stall progress.

This paper resolves the bottleneck by uncovering shared structure inside the ReLU DC decomposition so that both convex components read out linearly from a single set of hidden variables, which in turn admits a compact, binary-free epigraph representation compatible with off-the-shelf solvers. **Core idea: represent both DC components of a trained ReLU surrogate exactly via a shared set of continuous auxiliary variables and just two linear inequalities per hidden neuron, and jointly optimize neural objectives, inequalities, and equalities with the host model and its original discrete decisions through penalty CCP.**

## Method

### Overall Architecture
DCEmbed targets general surrogate-embedded optimization problems where a host model contains continuous decisions, original binary decisions, and explicit residual objectives and constraints, while a fixed $L$-layer ReLU surrogate enters the objective, inequality constraints, and equality constraints through affine measurements of its outputs. The method first expresses both convex components of every affine neural measurement as nonnegative linear combinations of the same hidden activations via backward-propagated weight coefficients. It then replaces those hidden activations with a single shared set of continuous auxiliary variables governed by two linear inequalities per neuron to obtain an exact epigraph representation, and finally solves a sequence of convex or mixed-integer convex penalty CCP subproblems—linearizing only the concave portion of each neural term at the current iterate while keeping the residual model and original binary variables exact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Host Optimization Model +<br/>Trained ReLU Surrogate"] --> B["Shared-Activation DC Component Representation<br/>Backward weights express G_r and H_r"]
    B --> C["Exact Reduced-Size Epigraph Formulation<br/>1 continuous variable + 2 linear inequalities per neuron"]
    C --> D["Penalty CCP Joint Optimization<br/>Linearize concave part + retain host binaries & slacks"]
    D -->|"Violation > ε_feas: scale τ_k<br/>update linearization point x^k"| D
    D -->|"Two feasible iterates converge"| E["High-Quality Feasible Solution w*"]
```

### Key Designs

**1. Shared-Activation DC Component Representation: eliminating redundant dual-path recursion**

In the layerwise DC decomposition of Awasthi et al. (2024), each ReLU hidden activation is written as the difference of two componentwise convex functions $G^\ell$ and $H^\ell$, whose recursive definitions cross-couple across layers. A direct optimization encoding therefore has to maintain two separate forward pathways. By reparameterizing $\eta^\ell = H^\ell$ and $G^\ell = z^\ell + \eta^\ell$, the authors show that the offset $\eta^\ell$ evolves linearly using only the negative parts and absolute values of the weight matrices. Consequently, for any affine neural measurement $f_r(x) = \nu_r^\top z^L(x) + \beta_r$, one can precompute nonnegative backward coefficients $\rho_r^\ell$ and $c_{r,\ell}$ and express both convex components of $f_r = G_r - H_r$ directly over the same hidden activations $z^\ell(x)$:

$$G_r(x) = \beta_r + (\nu_r^+)^\top z^L(x) + \sum_{\ell=1}^{L-1} c_{r,\ell}^\top z^\ell(x), \quad H_r(x) = (\nu_r^-)^\top z^L(x) + \sum_{\ell=1}^{L-1} c_{r,\ell}^\top z^\ell(x)$$

where $\rho_r^L = |\nu_r|$, $\rho_r^{\ell-1} = |W^\ell|^\top \rho_r^\ell$, and $c_{r,\ell-1} = (W^{\ell,-})^\top \rho_r^\ell$. This exact reformulation collapses the coupled two-path recursion into linear readouts over a single forward activation vector, making variable sharing across all surrogate terms possible.

**2. Exact Reduced-Size Epigraph Formulation: zero activation binaries and full sharing across terms**

Because $z^\ell(x) = \operatorname{ReLU}(W^\ell z^{\ell-1}(x) + b^\ell)$ is nonconvex, it cannot be inserted directly into a convex subproblem. Theorem 4.2 proves that introducing one continuous auxiliary variable $u^\ell$ per hidden neuron subject to two componentwise linear inequalities defines the polyhedral set

$$\mathcal{U}(x) = \left\{ u = (u^1, \ldots, u^L) \;\middle|\; u^\ell \ge W^\ell u^{\ell-1} + b^\ell,\; u^\ell \ge 0,\; \ell = 1, \ldots, L \right\}$$

with $u^0 = x$. Substituting $u^\ell$ for $z^\ell(x)$ in $G_r$ and $H_r$ yields affine functions $\overline{G}_r(u)$ and $\overline{H}_r(u)$ whose minima over $\mathcal{U}(x)$ recover $G_r(x)$ and $H_r(x)$ exactly. Crucially, because all readout weights are nonnegative and the true forward pass $u^\ell = z^\ell(x)$ simultaneously attains the minimum of both $\overline{G}_r$ and $\overline{H}_r$ for every measurement $r$, a single copy of $u$ and $\mathcal{U}(x)$ can be shared across the objective, inequalities, and equalities without introducing any approximation error beyond CCP's linearization. Compared to a direct two-path encoding, this halves the continuous variable count from $2N_{\mathrm{hidden}} - n_1$ to $N_{\mathrm{hidden}}$ and reduces layerwise constraints from $3N_{\mathrm{hidden}} - n_1$ to $2N_{\mathrm{hidden}}$, while eliminating activation binaries and bound-tightening preprocessing altogether.

**3. Penalty CCP Joint Optimization: preserving host structure while relaxing conservative restrictions**

At each iteration $k$, DCEmbed constructs affine lower bounds $\widehat{H}_r^k(x)$ or $\widehat{G}_r^k(x)$ for the subtracted convex component of each neural term at the current iterate $x^k$, while keeping the retained component exact through $\overline{G}_r(u)$ or $\overline{H}_r(u)$. Neural equalities are split into two opposing convexified inequalities. Because vanilla CCP's inner restrictions can cut off feasible high-quality points, DCEmbed adopts penalty CCP: it relaxes every neural inequality with a nonnegative slack $s_i \ge 0$ and every split neural equality pair with a shared slack $t_j \ge 0$, penalizing their sum by $\tau_k (\sum_i s_i + \sum_j t_j)$ in the objective.

Since only continuous variables and linear inequalities are added for the surrogate, any convex residual model remains convex and any mixed-integer convex residual model remains mixed-integer convex. Standard solvers can therefore optimize the surrogate jointly with the host constraints, indicator constraints, and original binary decisions $\delta$. After each subproblem solve, DCEmbed evaluates true neural feasibility with a forward pass and increases $\tau_k$ whenever violations exceed tolerance, guiding iterates back toward the true feasible region while steadily improving the objective.

### Loss & Training
DCEmbed optimizes over fixed trained surrogates by iteratively solving the penalty CCP subproblem: minimizing $\phi_0(y, \delta) + \overline{G}_{\mathrm{obj}}(u) - \widehat{H}_{\mathrm{obj}}^k(x) + \tau_k(\sum_i s_i + \sum_j t_j)$ over $u \in \mathcal{U}(x)$, $s, t \ge 0$, $y \in \mathcal{Y}$, and $\delta \in \{0, 1\}^{n_\delta}$. After each step, true objective $F(w)$ and maximum constraint violation $V(w)$ are evaluated using the exact network; a candidate is feasible if $V(w) \le \epsilon_{\mathrm{feas}}$. The penalty updates via $\tau_{k+1} = \min\{\mu \tau_k, \tau_{\max}\}$ when $V(w^{k+1}) > \epsilon_{\mathrm{feas}}$ and stays unchanged otherwise. Termination occurs when two consecutive feasible iterates satisfy $|F(w^{k+1}) - F(w^k)| \le \epsilon_{\mathrm{obj}} \max\{1, |F(w^k)|\}$. Experiments fix $\mu = 10$, $\tau_{\max} = 10^6 \tau_0$, $\epsilon_{\mathrm{obj}} = 10^{-6}$, and $\epsilon_{\mathrm{feas}} = 10^{-5}$, with $\tau_0 = 100$ for QPs and $\tau_0 = 10$ for water treatment.

## Key Experimental Results

### Main Results
All methods are evaluated under a 180 s single-threaded Gurobi budget (exact baselines use `MIPFocus=1` to prioritize primal incumbents, and OBBT preprocessing time is excluded from the 180 s budget). Performance is measured by Normalized Primal Integral (NPI, lower is better; 100% means no progress beyond initialization) and best feasible objective within the budget.

| Benchmark & Scale | Metric | Ours (DCEmbed) | Gurobi ML | big-M + OBBT | PGD |
|---|---|---|---|---|---|
| Synthetic Convex QP ($w=64, d=3$, 30 neural ineqs.) | Mean NPI (↓) | **0.72%** | 100% | 100% | 7.97% |
| Synthetic Convex QP ($w=64, d=3$) | Best Obj. (↓) | -0.06526 | 0.00000 | 0.00000 | -0.06036 |
| Synthetic Convex QP ($w=256, d=3$) | Best Obj. (↓) | **-0.06487** | 0.00000 | 0.00000 | -0.06059 |
| Water Treatment Allocation ($N=800$, MIP + neural eqs.) | Mean NPI (↓) | **22.6%** | 100% | 97.4% | N/A |
| Water Treatment Allocation ($N=800$) | Potable Samples (↑) | **31.33** | 0.00 | 4.33 | N/A |
| Neur2SP Stochastic Programming ($S=4{,}913$ scenarios) | Mean NPI (↓) | **0.423%** | ~2.03% (4.8× higher) | ~3.72% (8.8× higher) | N/A |
| Neur2SP Stochastic Programming ($S=4{,}913$ scenarios) | Best Obj. (↑) | **169.4088** (opt.) | **169.4088** (opt.) | 161.2606 (-4.81%) | N/A |
| Neur2SP Stochastic Programming ($S=4{,}913$ scenarios) | Median Time to Opt. (↓) | **18.82 s** | 95.54 s | Timeout | N/A |

### Ablation Study
Comparison between DCEmbed's shared hidden-variable epigraph formulation, a direct two-path DC formulation, and exact big-M activation binary counts:

| Config / Comparison | Scale / Setting | Key Result | Note |
|---|---|---|---|
| Theoretical Formulation Size | $L$-layer net ($N_{\mathrm{hidden}}$ units) | $N_{\mathrm{hidden}}$ vars / $2N_{\mathrm{hidden}}$ ineqs. | Halves variables vs. two-path ($2N_{\mathrm{hidden}}-n_1$ vars, $3N_{\mathrm{hidden}}-n_1$ ineqs.) |
| QP Width Sweep ($w \in \{128, 256\}, d=3$) | Shared vs. two-path | **2.5–3.2×** lower NPI | At $w=256$, best objective improves from `-0.03864` to `-0.06487` |
| QP Depth Sweep ($d \in \{4, 5, 6\}, w=64$) | Shared vs. two-path | **3.5–4.5×** lower NPI | Deeper networks amplify the subproblem-size advantage of sharing |
| Water Treatment ($N=25\text{--}800$) | Shared vs. two-path | **~2×** lower mean NPI | Outperforms two-path on all but smallest $N$; avoids 89,160 OBBT binaries at $N=800$ |
| Neur2SP ($S=4{,}913$, single hidden layer $L=1$) | Shared vs. two-path | Mathematically equivalent | Eliminates 170,714 OBBT activation binaries, leaving only 16 original binaries |

### Key Findings
- **Shared epigraph encoding drives scaling on wider and deeper networks**: Collapsing both DC components onto one set of continuous hidden variables roughly halves subproblem size, yielding 3.5–4.5× lower NPI on deep QPs ($d=4\text{--}6$). On single-hidden-layer models like Neur2SP's NN-P, DCEmbed reduces to two-path and its gains come purely from eliminating all activation binaries.
- **Exact mixed-integer embeddings stall under repeated surrogate calls**: Even with OBBT preprocessing excluded from the time budget (on water treatment at $N=800$, OBBT's 153,600 auxiliary solves take up to 256 minutes, over 85× the 180 s evaluation horizon), big-M + OBBT fails to improve the initial incumbent on wide/deep QPs (100% NPI) and remains 4.81% suboptimal on Neur2SP at $S=4{,}913$.
- **Nuanced tradeoff against PGD on large continuous QPs**: PGD makes rapid early progress before stalling at weaker final objectives than DCEmbed (`-0.06059` vs. `-0.06487` at $w=256$). However, at the largest tested width ($w=256$) and depth ($d=6$), heavier per-iteration subproblems narrow DCEmbed's NPI edge, allowing PGD to post the best or slightly better NPI.

## Highlights & Insights
- **Folding coupled dual-path DC recursion into a single shared linear readout**: Rather than maintaining two separate convex pathways for a ReLU network, reparameterizing by $\eta^\ell = H^\ell$ reveals that both DC components differ only in their final readout weights and share one exact polyhedral epigraph $\mathcal{U}(x)$. This cleanly resolves both exactness and multi-term variable sharing in one stroke.
- **Local convexification of the surrogate while keeping the host model exact**: Instead of replacing the entire optimization problem with gradient descent or verification trees, DCEmbed isolates the approximation strictly to the concave part of the neural terms. This design transfers naturally to operations research and engineering domains—such as power grid scheduling, supply chain design, and process control—where mature MILP/convex models are augmented with learned components.
- **Symmetric slack relaxation for neural equalities**: Splitting each neural equality into two opposing convexified inequalities that share a single penalized slack variable prevents immediate infeasibility under CCP while steadily driving true neural violation below tolerance.

## Limitations & Future Work
- **Computational bottleneck shifts to iterative subproblem solves**: Removing activation binaries trades combinatorial branching for a sequence of larger continuous or mixed-integer convex subproblems whose size still grows linearly with $N_{\mathrm{hidden}}$ and the number of surrogate copies; on very wide continuous QPs ($w=256$), per-iteration solve cost already lets PGD edge ahead in NPI.
- **No convergence or global optimality guarantees**: DCEmbed is a local heuristic based on penalty CCP, so solution quality can depend on initialization and penalty schedules ($\tau_0, \mu$), and establishing theoretical convergence or optimality guarantees remains open.
- **Restricted to standard feedforward ReLU networks**: The current derivation assumes standard feedforward ReLU layers and does not yet cover skip connections, normalization layers, smooth activations (e.g., GELU/SiLU), or graph neural surrogates. Designing iterative-procedure-aware DC decompositions that trade off per-iteration progress against subproblem size is another promising direction noted by the authors.

## Related Work & Insights
- **vs Exact big-M / OBBT encodings (Gurobi ML, OMLT, PySCIPOpt-ML)**: Exact MIP encodings introduce activation binaries and rely on expensive bound tightening to pursue global optimality certificates, which breaks down at scale. DCEmbed gives up global certificates in exchange for zero activation binaries and orders-of-magnitude faster primal progress on large embedded problems.
- **vs Prior DC methods for neural networks (Awasthi et al., 2024; Liu & Dvorkin, 2025)**: Awasthi et al. introduced the layerwise ReLU DC decomposition for minimizing a scalar neural objective over simple convex domains without a compact shared epigraph for general constraints; Liu & Dvorkin formulate DC penalties from per-ReLU complementarity conditions. DCEmbed derives a shared exact epigraph directly from the network-level DC decomposition, unifying neural objectives, inequalities, and equalities within mixed-integer host models.
- **vs Projected Gradient Descent (PGD)**: PGD avoids heavy subproblem solves and moves quickly early on pure continuous problems with very wide networks, but cannot directly handle discrete host decisions and struggles with costly projections or poor conditioning. DCEmbed natively preserves host binaries and reaches better final objectives on continuous QPs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Uncovers shared structure in the ReLU DC decomposition to derive an exact, halved-size continuous epigraph that cleanly eliminates activation binaries in surrogate-embedded optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates continuous QPs, mixed-integer water-treatment allocation, and large-scale two-stage stochastic programming against strong exact, two-path, and PGD baselines, though all surrogates are standard ReLU MLPs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, crisp theorem derivations, restrained notation, and thorough appendices with exact numbers and trajectories.
- Value: ⭐⭐⭐⭐☆ High practical impact for operations research and engineering applications combining structured mathematical programs with neural surrogates in standard solvers like Gurobi.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICML 2026\] Learning-Augmented Scalable Linear Assignment Problem Optimization via Neural Dual Warm-Starts](../../ICML2026/optimization/learning-augmented_scalable_linear_assignment_problem_optimization_via_neural_du.md)
- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICLR 2027\] Efficient Long-Horizon Learning for Learned Optimization](efficient_long-horizon_learning_for_learned_optimization.md)

</div>

<!-- RELATED:END -->
