---
title: >-
  [Paper Note] Position: Adopt Constraints Over Fixed Penalties in Deep Learning
description: >-
  [NeurIPS 2026][optimization][constrained optimization] A critical examination showing why fixed weighted penalties fail in non-convex deep learning and why primal-dual Lagrangian formulations should be the default.
tags:
  - NeurIPS 2026
  - optimization
  - constrained optimization
  - Lagrangian multipliers
  - hyperparameter tuning
date: 2026-10-26
content_hash: 4f41251c98b9b9c0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/position_adopt_constraints_over_fixed_penalties_in_deep_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/position_adopt_constraints_over_fixed_penalties_in_deep_learning/) for clean math rendering, diagrams, and cross-venue search.

# Position: Adopt Constraints Over Fixed Penalties in Deep Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2505.20628](https://arxiv.org/abs/2505.20628)  
**Code**: [https://github.com/merajhashemi/constraints-vs-penalties](https://github.com/merajhashemi/constraints-vs-penalties)  
**Area**: Optimization  
**Keywords**: constrained optimization, fixed weighted-sum penalization, Lagrange multipliers, non-convex deep learning, hyperparameter tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/position_adopt_constraints_over_fixed_penalties_in_deep_learning/](https://en.papernotes.org/NeurIPS2026/optimization/position_adopt_constraints_over_fixed_penalties_in_deep_learning/)  

## TL;DR
Challenging the standard deep learning practice of replacing non-negotiable requirements with fixed weighted penalties, this paper demonstrates that scalarization fails geometrically on non-convex objectives, alters problem definitions, and induces severe tuning burdens, advocating for native primal-dual Lagrangian constraint formulations.

## Background & Motivation
As deep learning models are deployed into safety-critical and high-stakes domains—such as autonomous driving systems, automated clinical diagnostics, and credit risk evaluation—trustworthiness requirements encompassing fairness, algorithmic safety, and inference constraints (e.g., sparsity or latency budgets) have evolved into strict, non-negotiable thresholds. In real-world engineering, these operational specifications possess clear, problem-dependent physical bounds, such as a maximum allowable violation rate, an exact compute budget, or a minimum sparsity ratio of 50%. However, deep learning practice routinely addresses these requirements through fixed weighted-sum penalization: practitioners discard the explicit constraints, multiply each violation metric by a hand-tuned scalar coefficient, and minimize the resulting unconstrained objective using standard optimizers.

While fixed penalization is computationally convenient because it integrates seamlessly with automatic differentiation frameworks and standard training pipelines without extra variables, its theoretical justification collapses in non-convex settings. In convex optimization, strong duality guarantees that an optimal Lagrange multiplier exists such that the penalized objective shares the constrained minimizer; in contrast, for non-convex landscapes typical of neural networks, linear scalarizations fundamentally cannot recover non-convex regions of the Pareto frontier. No constant choice of penalty coefficients can reach the constrained optimum, often leaving the model either severely violating the constraint or collapsing into an overly conservative, sub-optimal state. Crucially, a penalty coefficient is not an ordinary optimization hyperparameter like learning rate—it alters the underlying problem definition itself, turning tuning into an expensive trial-and-error cycle of complete model retrainings.

This mismatch arises because fixed penalization fundamentally softens non-negotiable specifications into negotiable trade-offs, stripping feasibility from the core optimization loop and turning compliance into an ex-post verification gamble. **Core idea: When a deep learning problem incorporates genuine non-negotiable requirements, it must be formulated natively as a constrained optimization problem, using adaptive primal-dual Lagrangian dynamics to learn trade-off multipliers online and achieve certifiable feasibility in a single training run with minimal computational overhead.**

## Method

### Overall Architecture
The core thesis bridges the algebraic and geometric gap between fixed penalization and native constrained optimization. Given an objective $f(\bm{x})$ subject to inequality constraints $\bm{g}(\bm{x})\preceq \bm{\epsilon}_{\bm{g}}$ and equality constraints $\bm{h}(\bm{x})=\bm{\epsilon}_{\bm{h}}$, fixed penalization optimizes an unconstrained surrogate $\mathcal{P}(\bm{x}) = f(\bm{x}) + \bm{c}_{\bm{g}}^\top \bm{g}(\bm{x}) + \bm{c}_{\bm{h}}^\top \bm{h}(\bm{x})$ where fixed coefficients $\bm{c}_{\bm{g}}\succeq \bm{0}$ cannot react to the actual threshold $\bm{\epsilon}$. Native constrained optimization, by contrast, establishes the saddle-point min-max problem $\min_{\bm{x}\in\mathcal{X}}\max_{\bm{\lambda}\succeq \bm{0}, \bm{\mu}} \mathcal{L}(\bm{x},\bm{\lambda},\bm{\mu}) = f(\bm{x}) + \bm{\lambda}^\top [\bm{g}(\bm{x})-\bm{\epsilon}_{\bm{g}}] + \bm{\mu}^\top [\bm{h}(\bm{x})-\bm{\epsilon}_{\bm{h}}]$.

The flowchart below contrasts the brittle trial-and-error cycle of fixed weighted-sum penalization with the direct, adaptive convergence of native primal-dual constrained optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Task Inputs & Hard Requirements<br/>f(x) and g(x) <= eps, h(x) == eps"] --> Dec{"Optimization Formulation Choice"}
    
    Dec -->|"Fixed Weighted Penalties (Conventional)"| P1["Scalarized Surrogate Objective<br/>P(x) = f(x) + c_g^T g(x)"]
    P1 --> P2["Unconstrained Gradient Descent Training"]
    P2 --> P3{"Post-hoc Feasibility Check<br/>g(x) <= eps ?"}
    P3 -->|"Violated or Overly Conservative"| P4["Expensive Retraining Trials<br/>Bisection / Grid Search over c_g"]
    P4 --> P2
    
    Dec -->|"Native Constraints (This Paper)"| C1["Native Constrained Modeling & Adaptive Multipliers<br/>Lagrangian Saddle-Point min_x max_lambda L(x, lambda)"]
    C1 --> C2["Augmented Lagrangian & Dual PI Control for Non-Convexity<br/>Quadratic penalties local-convexify curvature to damp oscillations"]
    C2 --> C3["Graded Decision Hierarchy for Deep Learning Solvers<br/>Select Primal-Dual / Projections / SQP based on scale & structure"]
    C3 --> Out["Single-Run Convergence to Feasible Optimum<br/>Multipliers dynamically balance performance and compliance"]
```

### Key Designs

**1. Native Constrained Modeling & Adaptive Multipliers: Transforming surrogate hyperparameters into learned dual variables**

In fixed penalization, the coefficient vector $\bm{c}$ conflates two distinct roles: pushing parameters toward the feasible region and dictating the trade-off ratio between task loss and constraint violation. This formulation decouples optimization from the physical threshold $\bm{\epsilon}$. The native Lagrangian formulation resolves this by formulating a saddle-point problem:
$$
\min_{\bm{x}\in\mathcal{X}} \max_{\bm{\lambda}\succeq\bm{0},\bm{\mu}} \mathcal{L}(\bm{x},\bm{\lambda},\bm{\mu}) \triangleq f(\bm{x}) + \bm{\lambda}^\top \big[\bm{g}(\bm{x})-\bm{\epsilon}_{\bm{g}}\big] + \bm{\mu}^\top \big[\bm{h}(\bm{x})-\bm{\epsilon}_{\bm{h}}\big]
$$
By alternating primal gradient descent with dual gradient ascent, the fixed weights are replaced by dynamic multipliers $\bm{\lambda}_t, \bm{\mu}_t$. When an inequality constraint is violated ($\bm{g}(\bm{x}_t) > \bm{\epsilon}_{\bm{g}}$), the dual ascent step automatically scales up multiplier $\bm{\lambda}_{t+1}$, exerting greater backpropagated penalty gradients on the primal weights; conversely, when the constraint is satisfied with slack, the multiplier decays toward zero, allowing the primal optimizer to focus purely on the primary objective $f(\bm{x})$. This shift changes hyperparameter selection from deciding which wrong problem to solve into simply choosing an optimization rate parameter, enabling convergence to feasible boundary solutions in a single training run.

**2. Augmented Lagrangian & Dual PI Control for Non-Convexity: Resolving non-convex saddle oscillations and instability**

Under non-convex objectives, standard first-order Gradient Descent-Ascent (GDA) on the Lagrangian often exhibits persistent, undamped periodic oscillations around saddle points due to local concavity in the primal variables. To overcome this instability without sacrificing scalability, the method incorporates the Hestenes-Powell-Rockafellar Augmented Lagrangian (ALM) formulation:
$$
\mathcal{L}_c(\bm{x},\bm{\lambda},\bm{\mu}) \triangleq f(\bm{x}) + \frac{1}{2c}\left[\|\bm{\mu}+c\bm{h}(\bm{x})\|_2^2 - \|\bm{\mu}\|_2^2 + \|[\bm{\lambda}+c\bm{g}(\bm{x})]_+\|_2^2 - \|\bm{\lambda}\|_2^2\right]
$$
By introducing a quadratic penalty on constraint violations, the augmented objective strictly convexifies the local curvature in $\bm{x}$ around the local optimum for sufficiently large $c$, effectively eliminating the phase lag between primal minimization and dual ascent. Moreover, using Proportional-Integral (PI) controllers (such as the $\nu\text{PI}$ dual optimizer in the Cooper library) is mathematically equivalent to ALM, damping dual oscillations and stabilizing primal-dual training trajectories without adding noticeable memory or computational overhead.

**3. Graded Decision Hierarchy for Deep Learning Solvers: Practical guidelines from specialized structures to primal-dual baselines**

Addressing concerns about the engineering barrier of constrained optimization at scale, the paper introduces a systematic decision protocol for machine learning practitioners. The first rule is conceptual: classify the target quantity as either a soft preference (best suited for standard regularization or multi-objective methods) or a hard requirement (demanding native constraint formulations). The second rule exploits domain geometry: when the feasible set admits inexpensive closed-form projections (such as norm balls), reparameterizations, or constraint-preserving architectures (such as HardNet), practitioners should enforce feasibility structurally. The third rule navigates problem scale: for small-to-moderate problems with deterministic constraints, Sequential Quadratic Programming (SQP) provides rapid convergence; for large-scale non-convex deep learning lacking special structure, first-order primal-dual Lagrangian methods serve as the natural, scalable default baseline that matches standard deep learning recipes with negligible wall-clock overhead.

### A Worked Example
Consider the non-convex 1D counterexample $\min_{x\in [0,\pi/2]} \cos(x)$ subject to $\sin(x)\le \epsilon$ with $\epsilon\in (0,1)$:
1. **True Constrained Solution**: Since the objective $\cos(x)$ is strictly decreasing on $[0,\pi/2]$, the optimal solution is the boundary point $x^* = \arcsin(\epsilon)$, yielding objective value $f(x^*) = \sqrt{1-\epsilon^2}$ with optimal Lagrange multiplier $\lambda^* = \frac{\epsilon}{\sqrt{1-\epsilon^2}}$.
2. **Failure of Fixed Penalties**: The penalized loss is $\mathcal{P}_c(x) = \cos(x) + c\sin(x)$. Its second derivative is strictly negative, $\mathcal{P}_c''(x) = -\cos(x)-c\sin(x) \le 0$, meaning $\mathcal{P}_c$ is strictly concave across $[0,\pi/2]$ for any $c \ge 0$. Consequently, its minimum must lie at one of the boundaries. For $c < 1$, the minimizer is $x^* = \pi/2$ (violating the constraint since $\sin(\pi/2)=1 > \epsilon$); for $c > 1$, the minimizer collapses to $x^* = 0$ (yielding a sub-optimal objective $f(0)=1$). Even setting $c = \lambda^*$ fails to find the interior optimum.
3. **Recovery via Constrained Optimization**: Applying the Augmented Lagrangian method or PI-controlled dual ascent introduces local curvature compensation, allowing gradient descent-ascent to converge precisely to $x_t = \arcsin(\epsilon)$.

### Loss & Training
The primal and dual parameters are updated via decoupled optimization routines:
1. **Primal Parameter Update**: Optimized using standard SGD or Adam with learning rate $\eta_{\text{primal}}$ on $\mathcal{L}(\bm{x}_t, \bm{\lambda}_{t+1}, \bm{\mu}_{t+1})$. When constraints are non-differentiable (such as step indicators in rate constraints), a differentiable surrogate loss provides primal gradients while keeping true indicators for dual evaluation.
2. **Dual Multiplier Update**: Updated via projected gradient ascent or $\nu\text{PI}$ controllers: $\bm{\lambda}_{t+1} = \big[\bm{\lambda}_t + \eta_{\text{dual}} (\bm{g}(\bm{x}_t) - \bm{\epsilon}_{\bm{g}})\big]_+$.
3. **Computational Footprint**: The extra per-step cost consists of evaluating constraint statistics and applying vector additions for multipliers, requiring no Hessian computations and adding less than 5% wall-clock latency per step.

## Key Experimental Results

### Main Results
To evaluate the failure modes of fixed penalization and the robustness of native constrained methods, experiments were conducted on the non-convex analytic problem, rate-constrained classification, and neural network sparsity pruning.

On the non-convex 1D benchmark (Example 1), the Augmented Lagrangian method consistently recovers the exact theoretical optimum, whereas fixed penalization fails across all thresholds:

| Constraint Threshold $\epsilon$ | Analytical Optimum $x^* = \arcsin(\epsilon)$ | Augmented Lagrangian $x_t$ | Relative Error | Fixed Penalization Result |
| :---: | :---: | :---: | :---: | :---: |
| 0.1 | $1.00 \times 10^{-1}$ | $1.00 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.2 | $2.01 \times 10^{-1}$ | $2.01 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.3 | $3.05 \times 10^{-1}$ | $3.05 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.4 | $4.12 \times 10^{-1}$ | $4.12 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.5 | $5.24 \times 10^{-1}$ | $5.24 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.6 | $6.44 \times 10^{-1}$ | $6.44 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.7 | $7.75 \times 10^{-1}$ | $7.75 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |
| 0.8 | $9.27 \times 10^{-1}$ | $9.27 \times 10^{-1}$ | 0.00% | Collapsed (Converges to 0 or $\pi/2$) |

In rate-constrained linear binary classification (mandating that at least 70% of predictions belong to class 0), fixed penalization exhibits extreme hyperparameter brittleness, while the primal-dual Lagrangian approach satisfies the requirement across orders of magnitude of dual step-sizes:

| Penalty Coef. $c$ (Penalized) | Class 0 Pct. (%) | Accuracy (%) | Dual Step-size $\eta_{\text{dual}}$ (Constrained) | Class 0 Pct. (%) | Accuracy (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 49.75 | 99.75 | 0.00 | 49.75 | 99.75 |
| $1.00 \times 10^{-3}$ | 49.75 | 99.75 | $1.00 \times 10^{-3}$ | 60.00 | 90.00 |
| $4.60 \times 10^{-1}$ | 49.75 | 99.75 | $4.60 \times 10^{-3}$ | 70.00 | 80.00 |
| $1.00 \times 10^{0}$ | 50.50 | 99.50 | $1.00 \times 10^{-2}$ | 70.00 | 80.00 |
| $2.15 \times 10^{0}$ | 76.00 | 74.00 | $1.00 \times 10^{-1}$ | 70.00 | 80.00 |
| $4.60 \times 10^{0}$ | 99.75 | 50.25 | $1.00 \times 10^{0}$ | 70.00 | 80.00 |
| $1.00 \times 10^{1}$ | 100.00 | 50.00 | $1.00 \times 10^{1}$ | 70.00 | 80.00 |
| $1.00 \times 10^{2}$ | 100.00 | 50.00 | $1.00 \times 10^{2}$ | 69.75 | 80.25 |

### Ablation Study
On neural network pruning with Hard Concrete stochastic gates (MNIST MLP 300-100) targeting approximately 50% parameter density, the fixed penalization approach requires a 5-step bisection search (7 full training runs), whereas the constrained formulation finds the boundary in a single execution:

| Search Step | Penalty Coef. $c$ | Model Density (%) | Training Accuracy (%) | Assessment & Action |
| :---: | :---: | :---: | :---: | :---: |
| Step 0 (Lower) | $1.00 \times 10^{-3}$ | 84.5 | 99.97 | Insufficient sparsity; violates budget |
| Step 0 (Upper) | $1.00$ | 25.3 | 99.97 | Over-sparse; severely damages model capacity |
| Step 1 | $3.16 \times 10^{-2}$ | 68.1 | 99.96 | Still under-penalized; increase coefficient |
| Step 2 | $1.78 \times 10^{-1}$ | 54.2 | 100.00 | Approaching threshold; narrow interval |
| Step 3 | $4.22 \times 10^{-1}$ | 39.0 | 100.00 | Overshot target; density drops to 39.0% |
| Step 4 | $2.74 \times 10^{-1}$ | 46.9 | 99.99 | Slightly over-sparse; adjust search bound |
| Step 5 | $2.21 \times 10^{-1}$ | 50.5 | 99.99 | Reaches 50% density (requires 7 full retrainings) |

Measured wall-clock overhead:
- **Rate-constrained classification**: Penalized baseline takes 5.40s (std 0.27s); constrained method takes 5.68s (std 0.31s), reflecting an overhead of only **+5.2%**.
- **Sparsity-constrained training**: Penalized baseline takes 8.17 min (std 0.19 min); constrained method takes 8.30 min (std 0.07 min), reflecting an overhead of only **+1.6%**.

### Key Findings
- **Geometric Inadmissibility of Scalarization**: In non-convex optimization, fixed weighted penalties miss interior non-dominated Pareto regions entirely; no fixed scalar coefficient can reach the constrained optimum.
- **Extreme Robustness to Dual Step-Sizes**: While fixed penalty weights operate within knife-edge feasibility windows, dual learning rates in primal-dual algorithms remain robust across multiple orders of magnitude.
- **Dramatic Compute Savings**: Constrained formulations eliminate the need for multi-round grid or bisection retraining, saving substantial cumulative GPU hours despite a negligible 2–5% per-step overhead.

## Highlights & Insights
- **Conceptual Disentanglement of Penalties vs. Hyperparameters**: The paper clearly elucidates that a penalty weight is a problem-defining parameter rather than an algorithmic tuning knob, clarifying the fundamental source of hyperparameter tuning friction.
- **De-mystifying the Convexity Assumption**: Highlights the pervasive misconception that Lagrangian duality guarantees from convex theory carry over to modern deep learning, demonstrating concretely why scalarization fails on non-convex surfaces.
- **Actionable Adoption Path**: Shows that using lightweight libraries like Cooper allows practitioners to incorporate primal-dual optimization with just a few lines of code, retaining standard PyTorch backward passes.

## Limitations & Future Work
- **Generalization Gap of Data-Dependent Constraints**: Satisfying empirical constraints on training minibatches does not inherently guarantee compliance on unseen test distributions, requiring dedicated constrained generalization bounds.
- **Surrogate Smoothing for Non-Differentiable Constraints**: Binary or step-function constraints still rely on differentiable relaxations for primal gradient backpropagation.
- **High-Dimensional Multi-Constraint Couplings**: Systems with thousands of simultaneous localized constraints may encounter ill-conditioned dual landscapes requiring adaptive preconditioning techniques.

## Related Work & Insights
- **vs Gallego-Posada et al. (NeurIPS 2022) [22]**: While Gallego-Posada et al. focused specifically on model sparsity, this paper elevates the critique to a comprehensive position across all trustworthy deep learning formulations.
- **vs Cotter et al. (JMLR 2019) [9]**: Cotter et al. established proxy-Lagrangian frameworks for fairness metrics; this paper contextualizes their findings within a broad geometric decision tree comparing scalarization and dual methods.
- **vs Platt & Barr (NeurIPS 1987) [38]**: Builds upon classical constrained differential optimization by pairing Augmented Lagrangian dynamics with modern automatic differentiation ecosystems and PI control.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Excellent formulation-level critique providing unified clarity on non-convex optimization mismatches in deep learning.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Solid empirical validation spanning analytic counterexamples, rate constraints, and sparsity pruning alongside runtime overhead audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid, rigorous prose that seamlessly integrates formal mathematical proofs with intuitive geometric explanations.
- Value: ⭐⭐⭐⭐⭐ Essential reading for AI safety, model alignment, fairness auditing, and constrained architecture design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Neural Slack Variables for Shape Constraints](https://en.papernotes.org/NeurIPS2026/optimization/neural_slack_variables_for_shape_constraints/)
- [\[NeurIPS 2026\] Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization](understanding_gradient_orthogonalization_for_deep_learning_via_non-euclidean_tru.md)
- [\[NeurIPS 2026\] Predicting Plasticity in Deep Continual Learning: A Theoretical Perspective](https://en.papernotes.org/NeurIPS2026/optimization/predicting_plasticity_in_deep_continual_learning_a_theoretical_perspective/)
- [\[NeurIPS 2026\] Sharpness of Minima in Deep Matrix Factorization](https://en.papernotes.org/NeurIPS2026/optimization/sharpness_of_minima_in_deep_matrix_factorization/)
- [\[NeurIPS 2026\] Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks](https://en.papernotes.org/NeurIPS2026/optimization/retrieval-centric_deep_learning_in_growing_nonparametric_neural_networks/)

</div>

<!-- RELATED:END -->
