---
title: >-
  [Paper Note] Select-then-differentiate: Solving Bilevel Optimization with Manifold Lower-level Solution Sets
description: >-
  [NeurIPS 2026][optimization][bilevel optimization] Proves that uniqueness of optimistic selection suffices for hyper-objective differentiability over manifold solution sets, deriving a pseudoinverse hyper-gradient and the HG-MS algorithm.
tags:
  - NeurIPS 2026
  - optimization
  - bilevel optimization
  - hyper-gradient
  - manifold optimization
date: 2026-10-30
content_hash: 76f185c70a84210d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/select-then-differentiate_solving_bilevel_optimization_with_manifold_lower-level/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/select-then-differentiate_solving_bilevel_optimization_with_manifold_lower-level/) for clean math rendering, diagrams, and cross-venue search.

# Select-then-differentiate: Solving Bilevel Optimization with Manifold Lower-level Solution Sets

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09209](https://arxiv.org/abs/2605.09209)  
**OpenReview**: [https://openreview.net/forum?id=NLXLf4kGZu](https://openreview.net/forum?id=NLXLf4kGZu)  
**Area**: Optimization & Theory  
**Keywords**: bilevel optimization, manifold solution sets, optimistic selection, hyper-gradient, data reweighting  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/select-then-differentiate_solving_bilevel_optimization_with_manifold_lower-level/](https://en.papernotes.org/NeurIPS2026/optimization/select-then-differentiate_solving_bilevel_optimization_with_manifold_lower-level/)  

## TL;DR
Addressing the challenge where overparameterized and nonconvex neural lower-level problems yield non-isolated solution manifolds rather than singletons, this paper introduces the "select-then-differentiate" framework, proving that uniqueness of the optimistic selection is sufficient for hyper-objective differentiability, deriving an explicit pseudoinverse-based hyper-gradient formula, and developing the HG-MS algorithm whose oracle complexity depends on the intrinsic dimension of the solution manifold.

## Background & Motivation
Many modern machine learning pipelines—ranging from hyperparameter optimization, meta-learning, and differentiable neural architecture search to data source reweighting, safe fine-tuning, and preference alignment in large language models (LLMs)—are naturally formulated as bilevel optimization problems. Classical bilevel optimization theory and algorithms heavily rely on the singleton assumption, postulating that the lower-level problem has a unique minimizer, which allows the hyper-gradient to be computed straightforwardly via the implicit function theorem. However, in the overparameterized and nonconvex landscapes governing modern deep neural networks, this singleton assumption is consistently violated: loss landscapes exhibit connected manifolds of non-isolated global minimizers. When the lower-level solution set is set-valued and manifold-structured, different minimizers attaining identical training losses can lead to drastically different upper-level validation performances, making optimistic bilevel optimization a necessary formulation.

In optimistic bilevel optimization, the system seeks to select, among all lower-level minimizers, the one that minimizes the upper-level criterion. Yet, this inner minimization over a moving solution set introduces severe mathematical challenges: as the outer parameters undergo smooth perturbations, the selected lower-level minimizer can jump discontinuously, causing the upper-level hyper-objective to suffer from non-differentiable kinks or nonsmooth singularities. Existing literature attempting to relax the singleton assumption almost universally requires global convexity of the lower-level objective or falls back to Clarke subdifferential analysis, failing to provide explicit hyper-gradient formulas or local smoothness guarantees for practical optimization on nonconvex manifolds.

This paper makes the pivotal observation that nonsmoothness does not stem from the lower-level solution set having multiple minimizers, but rather from ambiguity in the optimistic selection itself. Under a local Polyak–Łojasiewicz manifold condition (PŁ°), as long as the upper-level objective admits a unique minimizer over the lower-level solution manifold, the optimistic hyper-objective remains continuously differentiable. **The core idea is to establish the "select-then-differentiate" principle, showing that uniqueness and intrinsic non-degeneracy of the optimistic selection guarantee local smoothness of the hyper-objective, deriving an explicit Moore–Penrose pseudoinverse hyper-gradient on the normal space, and designing the HG-MS algorithm with oracle complexity governed solely by the intrinsic dimension of the solution manifold.**

## Method

### Overall Architecture
The paper investigates optimistic bilevel optimization problems where the lower-level solution set $\mathcal{S}(\theta) := \arg\min_{x \in \mathbb{R}^d} g(\theta, x)$ forms an embedded submanifold: $\min_{\theta \in \Theta} F(\theta) := \min_{x \in \mathcal{S}(\theta)} f(\theta, x)$. The overall HG-MS method operates in a strict two-stage select-then-differentiate loop: in each outer iteration, it first performs candidate sampling and upper-level evaluation to determine the optimistic minimizer (Minima Selection), and subsequently computes a stabilized pseudoinverse hyper-gradient through a ridge-regularized conjugate gradient solve to update the outer parameter $\theta$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Outer parameter θ_t & model state"] --> S1["Gibbs measure approximation & parallel sampling<br/>Generate N candidates along the manifold tube via ULA"]
    S1 --> S2["Optimistic selection (BoN Selection)<br/>Select candidate x_hat minimizing upper objective f(θ_t, ·)"]
    S2 --> S3["Regularized pseudoinverse hyper-gradient solve<br/>Solve normal sensitivity via ridge-regularized CG"]
    S3 --> S4["Projected hyper-gradient update<br/>Update outer parameter θ along -h_t and project onto Θ"]
    S4 --> Out["Output optimized outer mixture θ & fine-tuned model"]
```

### Key Designs

**1. Uniqueness of optimistic selection and manifold pseudoinverse hyper-gradient: overcoming the singleton barrier**

Standard implicit differentiation demands an invertible lower-level Hessian $\nabla_{xx}^2 g(\theta, x)$. In the manifold regime, however, the tangent space $\mathcal{T}_x^\theta$ spans the null space of the Hessian ($\ker \nabla_{xx}^2 g = \mathcal{T}_x^\theta$), rendering it strictly singular over $\mathbb{R}^d$. The authors prove that under the local PŁ° condition (which guarantees a compact embedded $C^2$ manifold with uniform normal spectral gap), if the optimistic selection $\mathcal{O}(\theta) := \arg\min_{x \in \mathcal{S}(\theta)} f(\theta, x)$ is a singleton $\{x^\star(\theta)\}$, the hyper-objective $F(\theta)$ is strictly $C^1$ continuously differentiable. Using local normal coordinate charts and a Danskin-type envelope lemma, the tangential components vanish, yielding an explicit pseudoinverse hyper-gradient formula:
$$
\nabla F(\theta) = \nabla_\theta f(\theta, x^\star(\theta)) - \nabla_{\theta x}^2 g(\theta, x^\star(\theta)) \big[\nabla_{xx}^2 g(\theta, x^\star(\theta))\big]^\dagger \nabla_x f(\theta, x^\star(\theta))
$$
where $[\nabla_{xx}^2 g]^\dagger = \mathbf{N}_\theta (\mathbf{N}_\theta^\top \nabla_{xx}^2 g \mathbf{N}_\theta)^{-1} \mathbf{N}_\theta^\top$ coincides with the Moore–Penrose pseudoinverse on the normal space $\mathcal{N}_x^\theta$. Furthermore, if the optimistic minimizer is intrinsically non-degenerate (having a positive-definite Riemannian Hessian along the manifold), $\nabla F$ is locally Lipschitz smooth; without intrinsic non-degeneracy, $\nabla F$ can fail to possess any positive Hölder regularity.

**2. Gibbs measure and Best-of-N selection: dimension-decoupled intrinsic search**

Minimizing $f(\theta, \cdot)$ over the implicit, nonconvex manifold $\mathcal{S}(\theta)$ is computationally intractable. HG-MS approximates the manifold using a low-temperature Gibbs measure $\mu_\theta^\lambda(\mathrm{d}x) \propto \exp(-g(\theta, x)/\lambda) \mathrm{d}x$. As $\lambda \to 0$, this measure concentrates within a thin tubular neighborhood around $\mathcal{S}(\theta)$. By drawing $N$ parallel samples $\{X_1, \dots, X_N\}$ via unadjusted Langevin algorithms (ULA) and performing Best-of-N (BoN) selection $\hat{x}_N^\lambda(\theta) = \arg\min_{X_i} f(\theta, X_i)$, the expected squared selection error satisfies:
$$
\mathbb{E}\big[\|x^\star(\theta) - \hat{x}_N^\lambda(\theta)\|^2\big] = \mathcal{O}\big(N^{-1/\texttt{k}} + \lambda^{1/2}\big)
$$
Crucially, the convergence rate exponent depends exclusively on the intrinsic dimension $\texttt{k} = \dim(\mathcal{S}(\theta))$ of the solution manifold, completely decoupled from the massive ambient parameter dimension $d$.

**3. Ridge-regularized conjugate gradient implicit step: numerical stabilization off the manifold**

Because sampled candidates $\hat{x}_N^\lambda(\theta)$ inevitably lie slightly off the exact manifold, tangent zero eigenvalues can perturb into near-zero small eigenvalues, causing standard linear solvers to diverge. HG-MS introduces a ridge-stabilized linear system $(\nabla_{xx}^2 g + \gamma I) \tilde{v} = \nabla_x f$, which is solved iteratively via conjugate gradient (CG) using only Hessian–vector products (HVPs) until reaching residual tolerance $\eta_t$. A second-moment error analysis decomposes the hyper-gradient error into candidate selection error, CG residual, ridge bias, and off-tube escape probability, establishing an overall oracle complexity of $\widetilde{\mathcal{O}}(\epsilon^{-42-8\texttt{k}})$ to reach an $\epsilon$-stationary point.

### Loss & Training
The outer parameters are updated via projected gradient descent:
$$
\theta_{t+1} = \mathrm{Proj}_\Theta\big(\theta_t - \alpha_t \widehat{h}_t\big)
$$
where $\widehat{h}_t = \nabla_\theta f(\theta_t, \hat{x}_t) - \nabla_{\theta x}^2 g(\theta_t, \hat{x}_t) v_t$, and $v_t$ is the clipped solution from conjugate gradient. For large-scale LLM data reweighting, the method translates into a scalable multi-branch architecture: instead of running expensive Langevin chains, it maintains several parallel optimizer branches (e.g., short-step SGD or AdamW) to explore candidate models, picks the branch yielding the lowest validation loss, and backpropagates the implicit hyper-gradient into the data mixture weights $\omega = \mathrm{softmax}(\theta)$.

## Key Experimental Results

### Main Results
The primary real-world benchmark evaluates multi-source LoRA fine-tuning on a ten-source mathematical reasoning portfolio using Llama-3-8B, Qwen-2-7B, Gemma-2-9B, and Qwen2.5-32B under strictly matched outer reweighting wall-clock budgets on a single NVIDIA H100 GPU (approx. 9h for Qwen-2-7B, 12h for Llama-3-8B, 15h for Gemma-2-9B, and 15h for Qwen2.5-32B). Downstream checkpoints are evaluated on GSM8K (grade-school word problems) and MATH (competition math).

| Backbone | Optimization Method | Outer Budget | GSM8K Acc (%) | MATH Acc (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Llama-3-8B** | Uniform Weighting | 0h (uniform) | 60.06 | 30.24 |
| | RHO-LOSS | offline scoring | 65.43 | 25.89 |
| | LESS | offline scoring | 74.45 | 29.93 |
| | ScaleBiO | ~12h | 66.19 | 30.58 |
| | HG-baseline (single-branch) | ~12h | 73.77 | 30.49 |
| | **HG-MS (Ours)** | ~12h | **74.85** | **30.86** |
| **Qwen-2-7B** | Uniform Weighting | 0h (uniform) | 60.03 | 30.26 |
| | RHO-LOSS | offline scoring | 63.15 | 33.40 |
| | LESS | offline scoring | 65.28 | 29.24 |
| | ScaleBiO | ~9h | 75.74 | 36.93 |
| | HG-baseline (single-branch) | ~9h | 68.46 | 34.27 |
| | **HG-MS (Ours)** | ~9h | **82.03** | **38.98** |
| **Gemma-2-9B** | Uniform Weighting | 0h (uniform) | 78.08 | 37.29 |
| | RHO-LOSS | offline scoring | 78.47 | 37.35 |
| | LESS | offline scoring | 79.28 | 38.00 |
| | ScaleBiO | ~15h | 79.62 | 37.98 |
| | HG-baseline (single-branch) | ~15h | 80.14 | 38.23 |
| | **HG-MS (Ours)** | ~15h | **80.86** | **38.48** |
| **Qwen2.5-32B** | Uniform Weighting | 0h (uniform) | 78.19 | 43.30 |
| | ScaleBiO | 15h | 88.40 | 51.29 |
| | HG-baseline (single-branch) | 15h | 86.81 | 46.82 |
| | **HG-MS (Ours)** | 15h | **92.58** | **53.32** |

*(Note: On the 32B model, RHO-LOSS and LESS encountered out-of-memory (OOM) failures under the matched GPU memory budget. HG-MS outperforms ScaleBiO by 4.18 points on GSM8K and 2.03 points on MATH.)*

### Ablation Study
In a controlled two-source full-parameter GPT-2 (124M) reweighting setting adapted from ScaleBiO, the authors investigate data denoising (clean vs. noisy Alpaca, target $\omega^\star = (1, 0)$) and multilingual composition (Alpaca ZH vs. EN, target $\omega^\star = (0.6, 0.4)$).

| Task Scenario | Optimization Method | Learned $\omega$ | Distance $\|\omega - \omega^\star\|_1$ | Val Loss | Test Loss |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Denoising** | Uniform | (0.500, 0.500) | 1.000 | 2.571 | 2.610 |
| ($\omega^\star = (1, 0)$) | ScaleBiO | (0.922, 0.078) | 0.156 | 2.336 | 2.443 |
| | HG-baseline | (0.930, 0.070) | 0.140 | 2.427 | 2.454 |
| | **HG-MS (Ours)** | **(0.962, 0.038)** | **0.077** | **2.403** | **2.437** |
| **Multilingual** | Uniform | (0.500, 0.500) | 0.200 | 2.430 | 2.407 |
| ($\omega^\star = (0.6, 0.4)$) | ScaleBiO | (0.623, 0.377) | 0.047 | 2.339 | 2.371 |
| | HG-baseline | (0.540, 0.460) | 0.119 | 2.327 | 2.307 |
| | **HG-MS (Ours)** | **(0.514, 0.486)** | 0.172 | **2.323** | **2.298** |

### Key Findings
- **Generalization vs. Nominal Proportions**: In the multilingual benchmark, while ScaleBiO recovered source weights closer to the nominal ratio $\omega^\star$, HG-MS achieved superior validation and test cross-entropy losses. This confirms that optimistic bilevel optimization inherently targets held-out validation performance rather than matching arbitrary target ratios.
- **The Decisive Power of Minima Selection**: On all mathematical reasoning backbones, HG-MS consistently outclassed the single-branch HG-baseline (e.g., on Qwen-2-7B, boosting GSM8K accuracy from 68.46% to 82.03%, an increase of 13.57 points). This demonstrates that picking an arbitrary lower-level minimizer introduces detrimental hyper-gradient bias.
- **Scalability to Large Models**: At the 32B scale, influence-based baselines suffered from OOM errors, whereas HG-MS executed stably with low memory footprint and achieved the best performance (92.58% on GSM8K).

## Highlights & Insights
- **Sharp Regularity Characterization**: The paper establishes that uniqueness of optimistic selection is sufficient for $C^1$ differentiability, while intrinsic Riemannian non-degeneracy ensures Lipschitz continuity. Counterexamples (Examples 3.1 & 3.5) prove that non-uniqueness causes infinitely accumulating kinks and degenerate curvature eliminates all positive Hölder regularity.
- **Intrinsic-Dimension Complexity**: By leveraging Gibbs measure concentration along manifold tubes, the error bound depends on the intrinsic manifold dimension $\texttt{k}$ rather than the ambient dimension $d$, establishing the first dimension-decoupled rate for bilevel optimization on manifolds.
- **A General Select-then-Differentiate Recipe**: The paradigm of "parallel branch exploration + upper-level selection + implicit CG hyper-gradient" provides an actionable blueprint for meta-learning, data composition, and alignment tasks without storing full unrolled computation graphs.

## Limitations & Future Work
- **Gap between ULA Theory and Finite Branches**: The formal convergence analysis relies on continuous ULA Langevin chains, whereas large-scale experiments necessarily substitute ULA with a few short-step SGD/AdamW optimizer branches. Developing a non-asymptotic theory centered on finite-budget optimizer branch distributions remains an open question.
- **Conservative Oracle Exponents**: The worst-case oracle complexity $\widetilde{\mathcal{O}}(\epsilon^{-42-8\texttt{k}})$ carries large dimension-independent exponents resulting from bounding multiple worst-case relaxation steps in tandem, leaving room for tighter coupling analysis.
- **Ties and Non-Unique Optimistic Minimizers**: When the upper-level criterion possesses intrinsic symmetries yielding non-unique optimistic minimizers, the uniqueness condition breaks down, necessitating future exploration into Clarke generalized gradients or proximal smoothing.

## Related Work & Insights
- **vs. Singleton Implicit Differentiation (Pedregosa, 2016; Lorraine et al., 2020)**: Conventional methods require strictly unique lower-level minimizers and full-rank Hessians; this work generalizes the framework to manifold solution sets via Moore–Penrose pseudoinverse projections.
- **vs. Convex Set-Valued Bilevel Optimization (Xiao et al., 2023; Shen et al., 2025a)**: Prior multi-solution studies assumed global convexity in the lower-level variable; this paper operates on realistic nonconvex manifold landscapes (PŁ° condition).
- **vs. ScaleBiO (Pan et al., 2025)**: ScaleBiO relies on heuristic scaled loss differences for LLM data reweighting; this work provides rigorous calculus foundations and achieves substantially higher accuracy under matched compute budgets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous differentiability theory for manifold solution sets and delivers the first intrinsic-dimension-governed hyper-gradient algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across controlled benchmarks, MNIST hyper-cleaning, and LLM fine-tuning from 7B to 32B.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition, crisp geometric intuition, and seamless bridging between theory and practice.
- Value: ⭐⭐⭐⭐⭐ Provides foundational mathematical support and practical algorithms for overparameterized bilevel machine learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Penalty-Based First-Order Methods for Bilevel Optimization with Minimax and Constrained Lower-Level Problems](https://en.papernotes.org/NeurIPS2026/optimization/penalty-based_first-order_methods_for_bilevel_optimization_with_minimax_and_cons/)
- [\[ICLR 2026\] Bilevel Optimization with Lower-Level Uniform Convexity: Theory and Algorithm](../../ICLR2026/optimization/bilevel_optimization_with_lower-level_uniform_convexity_theory_and_algorithm.md)
- [\[ICML 2026\] Lower Complexity Bounds for Nonconvex-Strongly-Convex Bilevel Optimization with First-Order Oracles](../../ICML2026/optimization/lower_complexity_bounds_for_nonconvex-strongly-convex_bilevel_optimization_with_.md)
- [\[NeurIPS 2026\] Guaranteed Noisy CP Tensor Recovery via Riemannian Optimization on the Segre Manifold](https://en.papernotes.org/NeurIPS2026/optimization/guaranteed_noisy_cp_tensor_recovery_via_riemannian_optimization_on_the_segre_man/)
- [\[NeurIPS 2026\] BROS: Bias-Corrected Randomized Subspaces for Memory-Efficient Single-Loop Bilevel Optimization](https://en.papernotes.org/NeurIPS2026/optimization/bros_bias_corrected_randomized_subspaces_for_memory_efficient_single_loop_bileve/)

</div>

<!-- RELATED:END -->
