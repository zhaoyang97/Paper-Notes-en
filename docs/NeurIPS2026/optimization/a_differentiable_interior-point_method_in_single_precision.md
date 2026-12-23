---
title: >-
  [Paper Note] A Differentiable Interior-Point Method in Single Precision
description: >-
  [NeurIPS 2026][Optimization & Theory][Differentiable Convex Optimization] A differentiable primal-dual interior-point method using implicit complementarity and a spectrally bounded KKT system to achieve robust QP solving and accurate differentiation in single precision.
tags:
  - Optimization
  - Optimization & Theory
  - Differentiable Convex Optimization
  - Quadratic Programming
  - Interior-Point Method
date: 2026-10-28
content_hash: 44b8d3fbb8654e86
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/a_differentiable_interior-point_method_in_single_precision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/a_differentiable_interior-point_method_in_single_precision/) for clean math rendering, diagrams, and cross-venue search.

# A Differentiable Interior-Point Method in Single Precision

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17913](https://arxiv.org/abs/2605.17913)  
**Paper**: [https://arxiv.org/abs/2605.17913](https://arxiv.org/abs/2605.17913)  
**Code**: [https://github.com/qpax-solver/qpax](https://github.com/qpax-solver/qpax)  
**Area**: Optimization  
**Keywords**: Differentiable Convex Optimization, Quadratic Programming, Interior-Point Method, Single Precision, Implicit Complementarity  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/a_differentiable_interior-point_method_in_single_precision/](https://en.papernotes.org/NeurIPS2026/optimization/a_differentiable_interior-point_method_in_single_precision/)  

## TL;DR
Addressing the severe ill-conditioning and arithmetic breakdowns of standard interior-point methods in low precision, this paper introduces a softplus-based implicit complementarity formulation that produces a spectrally bounded symmetric KKT linear system, enabling robust QP solving and high-fidelity differentiation natively in single precision (float32).

## Background & Motivation
Constrained convex programs, particularly quadratic programs (QPs), serve as mathematical bedrocks across modern control, physical simulation, operations research, and machine learning. With the widespread adoption of end-to-end learning architectures, embedding constrained optimization problems directly as differentiable layers within neural networks has emerged as a powerful paradigm for combining domain-specific physical principles with expressive data-driven parameter tuning. Among existing numerical optimizers, primal-dual interior-point methods (IPMs) represent the gold standard for high-accuracy optimization, favored over first-order methods for their fast superlinear convergence and robust mathematical foundations.

However, standard primal-dual interior-point formulations historically necessitate double-precision (float64) arithmetic. This operational requirement fundamentally clashes with modern machine learning hardware architectures—such as GPUs and TPUs—and deep learning frameworks that are overwhelmingly optimized for single-precision (float32) or mixed-precision workloads to maximize computational throughput and memory efficiency. The numerical vulnerability stems directly from the standard treatment of the Karush-Kuhn-Tucker (KKT) complementarity condition $z \odot s = \kappa \to 0$. In standard condensed Newton systems, this condition introduces a diagonal scaling matrix $D(s \oslash z)$. As iterates approach the solution, active constraints drive $s_i \to 0$ while inactive constraints drive $z_i \to 0$, causing the diagonal ratios $s_i / z_i$ to diverge wildly between $0$ and $\infty$. While this ill-conditioning can be handled via direct factorizations in double precision, it catastrophically destabilizes linear solves in single precision, triggering arithmetic underflow/overflow, broken search directions, and ruined gradient signals (frequent NaNs).

This work resolves this foundational dilemma by asking how primal-dual interior-point methods can be made reliable and differentiable natively in single precision. The authors observe that by reformulating complementarity implicitly—enforcing it exactly across the entire domain via a dedicated retraction map rather than approximating it explicitly—one can completely remodel the spectral characteristics of the underlying KKT linear systems. The core idea is to **enforce primal-dual complementarity implicitly through a softplus retraction map, yielding a predominantly static, symmetric KKT system whose varying components are spectrally bounded in $[0, 1]$, and integrate this with a reverse-continuation relaxation pipeline to achieve the first robust, high-accuracy differentiable interior-point QP solver in single precision**.

## Method

### Overall Architecture
The proposed differentiable interior-point architecture consists of three modular, decoupled stages: forward high-accuracy QP solving (Algorithm 1), reverse central-path relaxation (Algorithm 2), and implicit differentiation via the implicit function theorem (Algorithm 3). In the forward solve, an auxiliary variable $v$ maps the inequality slack $s$ and dual multiplier $z$ onto the complementarity manifold, and Newton steps are taken on a spectrally bounded, partially condensed symmetric KKT system until residual convergence. Next, rather than differentiating at the boundary where non-smooth geometry degrades subgradients, the solver warm-starts directly from the optimal solution and traces the central path in reverse toward a smoothing parameter $\kappa_{\mathrm{relax}}$. Finally, the backward pass evaluates exact vector-Jacobian products (VJPs) by solving a single adjoint linear system using the cached matrix factorizations from the relaxation phase.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input QP Data<br/>Q, q, A, b, G, h"] --> B["Forward Accurate Solve: Implicit Complementarity Manifold<br/>Coupling auxiliary variable v and central path κ via softplus"]
    B --> C["Linear KKT Solve: Spectrally Bounded Partially Condensed System<br/>LDLᵀ factorization with static blocks and bounded diagonal"]
    C --> D["Reverse Smoothing Relaxation: Central Path Continuation<br/>Warm-started reverse tracking from optimal solution to κ_relax"]
    D --> E["Implicit Differentiation: High-Fidelity Derivative Extraction<br/>Reusing cached factors to construct exact parameter gradients"]
```

### Key Designs

**1. Implicit Complementarity Manifold: Banishing Ill-Conditioning via Softplus Mapping**

Standard IPMs explicitly perturb complementarity as $z \odot s = \kappa \to 0$, leading to severe scale disparity across the diagonal entries $s_i / z_i$ as the solver converges. To bypass this eigenvalue divergence, the method satisfies complementarity by construction through an auxiliary manifold coordinate $v \in \mathbb{R}^p$ and a smooth retraction map $b_\kappa: \mathbb{R} \to \mathbb{R}_+$. Choosing the parameterized softplus function:
$$b_\kappa(v) = \frac{v + \sqrt{v^2 + 4\kappa}}{2}$$
the variables are defined via the zero-residual relationships $z = b_\kappa(v)$ and $s = b_\kappa(-v)$. Because $b_\kappa(v) \cdot b_\kappa(-v) \equiv \kappa$ holds identically for all $v \in \mathbb{R}$, complementarity is strictly preserved throughout the optimization trajectory. Crucially, the derivative of this retraction map satisfies two algebraic properties:
$$\partial_v b_\kappa(v) + \partial_v b_\kappa(-v) = 1, \qquad 0 < \partial_v b_\kappa(v) \leq 1$$
To guarantee arithmetic stability in float32, the numerical implementation splits evaluation to prevent catastrophic cancellation when $v < 0$ and $v^2 \gg \kappa$: it evaluates $b_\kappa(v)$ directly for $v \ge 0$, and branches to $\frac{2\kappa}{\sqrt{v^2 + 4\kappa} - v}$ for $v < 0$. This ensures that variables remain strictly within the interior of the dual cone without encountering floating-point division-by-zero or subnormal underflow.

**2. Spectrally Bounded Partially Condensed System: Ensuring Numerical Stability for f32 LDLᵀ**

Solving the full uncondensed Newton system in single precision is problematic because the auxiliary increment $\Delta v$ couples to $\Delta z$ through $B_\kappa(v) = \mathrm{Diag}(\partial_v b_\kappa(v))$, whose entries vanish for inactive constraints, causing gradient signals to vanish. To eliminate this issue while maintaining computational efficiency, the authors derive a specific partially condensed KKT formulation:
$$\begin{bmatrix} Q - G^\top G & G^\top & A^\top \\ G & -B_\kappa(-v) & 0 \\ A & 0 & 0 \end{bmatrix} \begin{bmatrix} \Delta x \\ \Delta v \\ \Delta y \end{bmatrix} = -\begin{bmatrix} r_t - G^\top (r_i + r_z - r_s) \\ r_i - r_s - c r_\kappa \\ r_e \end{bmatrix}$$
where $c = \partial_\kappa b_\kappa(v)$. In sharp contrast to the standard condensed system in (7), the only component in this system matrix that varies across iterations is the diagonal block $B_\kappa(-v)$. Because $0 < \partial_v b_\kappa(-v) \leq 1$, this block is strictly spectrally bounded between $0$ and $1$. All other blocks ($Q - G^\top G$, $G$, $A$) remain entirely static across iterations. As a consequence, the condition number of this saddle-point matrix does not diverge as the iterates approach optimality, allowing standard symmetric indefinite $LDL^\top$ factorizations to execute with complete numerical stability in float32 arithmetic.

**3. Reverse Central-Path Continuation and Implicit Differentiation**

Evaluating gradients directly at the strict optimum ($\kappa^* \approx 0$) via the implicit function theorem yields uninformative or erratic subgradients due to the sharp geometry of active constraint boundaries. The framework resolves this through a reverse-continuation strategy (Algorithm 2): starting from the converged optimum $(x^*, y^*, z^*, s^*)$, the algorithm increases the barrier parameter toward a user-specified relaxation target $\kappa_{\mathrm{relax}}$. Because this step retraces the central path on a well-behaved convex manifold, convergence requires very few iterations and heavily reuses the matrix factorizations $\tilde{K}$ precomputed during the forward pass. At the relaxed point, Algorithm 3 evaluates vector-Jacobian products by setting the adjoint residual $r = (-\nabla_x \ell, 0, 0, 0, 0)$, solving a single linear system with the cached $\tilde{K}$ for differentials $(dx, dy, dz, ds)$, and recovering parameter gradients analytically:
$$\nabla_Q \ell = \frac{(dx)x^\top + x(dx)^\top}{2}, \quad \nabla_q \ell = dx, \quad \nabla_A \ell = (dy)x^\top + y(dx)^\top, \quad \nabla_b \ell = -dy$$
This avoids explicit construction of large Jacobian matrices and naturally absorbs multiplier scaling without heuristic corrections.

## Key Experimental Results

### Main Results
The method is comprehensively validated across three domains: synthetic Euclidean projection onto a polytope against an exact active-set reference ($J_{\mathrm{hard}} = I_n - G_A^\top (G_A G_A^\top)^{-1} G_A$), bilevel trajectory optimization for autonomous navigation, and end-to-end learning of a centralized multi-agent control barrier function (CBF) safety filter.

| Experiment & Configuration | Evaluation Metric | Ours (Implicit f32) | Baseline (Explicit f32) | Improvement / Empirical Observation |
|---|---|---|---|---|
| Polytope Projection ($n=20, p=25, m=15, \kappa=10^{-6}$) | Gradient Absolute Error | $\mathbf{\approx 10^{-6}}$ | $\approx 10^{-1}$ (plateau) | 5 orders of magnitude higher accuracy; tracks theoretical limit |
| Polytope Projection ($n > 5$, scaling active ratio $m_r$) | Solver / Grad Failure Rate | $\mathbf{0\%}$ (completely robust) | $\approx 50\% - 100\%$ (NaNs) | Eliminates active-set instability and numerical overflows |
| Bilevel Trajectory (Forest Scene, $\kappa_{\mathrm{relax}}=10^{-4}$) | Outer L-BFGS Convergence | $\mathbf{100\%}$ stable (matches f64) | Failed / Unusable (NaNs) | First successful tight-relaxation bilevel trajectory opt in f32 |
| Multi-Agent CBF Filter (7 agents, 70 constraints) | Unseen Collision Rate (Obs/Pair) | $\mathbf{0\%}$ violations | Training crashed (NaNs) | Enables end-to-end learning of multi-agent safety filters in f32 |
| Multi-Agent CBF Filter (2–9 agents, GPU training) | Max Trainable Batch Size | $\mathbf{2\times}$ vs f64 | Failed completely for $n \ge 2$ | Halves memory consumption, strictly doubling batch throughput |

### Ablation Study
The ablation study performs a fine-grained, operation-level NaN trace on the explicit f32 solver to isolate where non-finite values first emerge during single-precision computation. Under $n=20, p=25$ polytope projections across 63 test instances per configuration, first-hit failures were monitored across different active constraint counts $m \in \{10, 12, 15\}$ and relaxation parameters $\kappa_{\mathrm{relax}} \in [10^{-2}, 10^{-9}]$.

| Active Constraints $m$ | Relaxation $\kappa_{\mathrm{relax}}$ | Total Instances | Predictor Step (Pred.) NaNs | Relaxation Step (Rel.) NaNs | Ours (Implicit f32) Total Failures | Notes |
|---|---|---|---|---|---|---|
| $m=10$ | $10^{-2}$ | 63 | 26 | 0 | **0** | Explicit fails early in affine predictor step |
| $m=10$ | $10^{-4}$ | 63 | 26 | 7 | **0** | Explicit relaxation step starts failing at tighter $\kappa$ |
| $m=10$ | $10^{-6}$ | 63 | 26 | 16 | **0** | Explicit cumulative failure rate exceeds 66% |
| $m=10$ | $10^{-9}$ | 63 | 26 | 33 | **0** | Explicit fails in 59 out of 63 runs; ours maintains 0 |
| $m=15$ | $10^{-3}$ | 63 | 25 | 1 | **0** | Higher constraint counts accelerate explicit breakdown |
| $m=15$ | $10^{-6}$ | 63 | 25 | 14 | **0** | Explicit fails in 39/63 instances |
| $m=15$ | $10^{-9}$ | 63 | 25 | 36 | **0** | Explicit suffers near-total failure (61/63); ours 100% robust |

### Key Findings
- **Explicit IPM Failures Follow a Deterministic Pattern**: Operation-level tracing reveals that explicit f32 failures are not random; they are exclusively concentrated in the affine predictor step of the forward solve and the subsequent relaxation step, driven by ill-conditioning in $z / s$.
- **Spectral Boundedness Directly Guarantees Gradient Fidelity**: By eliminating reliance on unbounded scaling terms, the implicit formulation maintains a 0% failure rate across all tested dimensions, tracking the theoretical relaxation-limited gradient error floor down to $10^{-6}$ before hitting single-precision machine epsilon limits.
- **Hardware Benefits Materialize Directly in Learning Pipelines**: In the multi-agent CBF-QP safety filter experiment, implicit f32 training matches the loss curves of double-precision baselines while allowing exactly double the GPU batch size, overcoming the memory bottlenecks of float64 layers.

## Highlights & Insights
- **Algebraically Elegant Elimination of Ill-Conditioning**: Using the softplus identity $b_\kappa(v) \cdot b_\kappa(-v) \equiv \kappa$, the method guarantees complementarity while transforming the unbounded diagonal blocks of standard KKT systems into a bounded diagonal block in $(0, 1]$, fundamentally stabilizing the linear algebra.
- **Maximal Factorization Reuse Across Passes**: The forward solve, reverse relaxation, and backward vector-Jacobian products share the exact same structural KKT matrix, allowing heavy caching and reuse of $LDL^\top$ matrix factorizations.
- **Unlocking Accelerated Hardware for Differentiable Solvers**: Machine learning practitioners no longer need to fall back to first-order approximations (such as unrolled gradient descent or ADMM) or pay the severe latency and memory penalties of float64 to integrate robust QP layers into neural networks.

## Limitations & Future Work
- **Hessian Densification via $Q - G^\top G$**: The partially condensed formulation introduces a $G^\top G$ correction into the upper-left block. While maintaining positive definiteness and symmetry, this operation can densify an originally sparse Hessian when $G$ has dense constraint couplings, potentially increasing matrix factorization costs for large-scale sparse problems.
- **Scope Currently Focused on Quadratic Programs**: Although the underlying concept of implicit complementarity maps naturally to symmetric cones, the current implementation and rigorous numerical derivations are specialized for quadratic programming.
- **Future Directions**: Extending the implicit complementarity representation to second-order cone programs (SOCP) and semidefinite programs (SDP), developing matrix-free iterative Krylov solvers for extreme-scale problems, and integrating the solver into real-time robotics hardware control loops.

## Related Work & Insights
- **vs OptNet (Amos & Kolter, 2017) / CvxpyLayers (Agrawal et al., 2019)**: OptNet popularized differentiable QPs using explicit primal-dual IPMs, but required double precision to avoid numerical crashes. This work fundamentally stabilizes the KKT system, making single precision robust and accurate.
- **vs Central Path Relaxation (Tracy & Manchester, 2024)**: While Tracy & Manchester demonstrated the utility of smoothing along the central path, their reliance on standard explicit IPMs left the method vulnerable to float32 predictor breakdown. The present work provides the necessary spectral boundedness to make central-path relaxation dependable in low precision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ An elegant mathematical reformulation using softplus properties to construct spectrally bounded KKT systems, solving a decades-old precision bottleneck in interior-point methods.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation encompassing analytical projection benchmarks, fine-grained NaN tracing, bilevel trajectory optimization, and multi-agent end-to-end learning.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, rigorous derivations, and insightful failure analysis of low-precision arithmetic.
- Value: ⭐⭐⭐⭐⭐ High practical impact for robotics, physical simulation, and deep learning by enabling scalable, high-throughput differentiable optimization layers on modern ML hardware.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Interior-Point Vanishing Problem in Semidefinite Relaxations for Neural Network Verification](../../ICML2025/optimization/interior-point_vanishing_problem_in_semidefinite_relaxations_for_neural_network_.md)
- [\[NeurIPS 2026\] Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes](grokking_or_glitching_how_low_precision_drives_slingshot_loss_spikes.md)
- [\[NeurIPS 2026\] Differentiable Knapsack and Top-k Operators via Dynamic Programming](https://en.papernotes.org/NeurIPS2026/optimization/differentiable_knapsack_and_top_k_operators_via_dynamic_programming/)
- [\[NeurIPS 2026\] Differentiable Systematic Resampling for Variational Sequential Monte Carlo](https://en.papernotes.org/NeurIPS2026/optimization/differentiable_systematic_resampling_for_variational_sequential_monte_carlo/)
- [\[NeurIPS 2026\] Learning Pareto Stationary Fronts via Single-Pass Backpropagation](https://en.papernotes.org/NeurIPS2026/optimization/learning_pareto_stationary_fronts_via_single_pass_backpropagation/)

</div>

<!-- RELATED:END -->
