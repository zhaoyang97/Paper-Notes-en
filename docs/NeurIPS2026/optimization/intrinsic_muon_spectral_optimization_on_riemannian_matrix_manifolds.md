---
title: >-
  [Paper Note] Intrinsic Muon: Spectral Optimization on Riemannian Matrix Manifolds
description: >-
  [NeurIPS 2026][Optimization & Theory][Riemannian Optimization] Intrinsic Muon (iMuon) canonically lifts unitarily invariant norms via the Riemannian metric, resolving symmetry breaking and constraint coupling to achieve closed-form updates and factor-independent convergence on matrix manifolds.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Riemannian Optimization
  - Muon
  - Matrix Manifolds
date: 2026-10-30
content_hash: 4c82952cd50a8c4e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds/) for clean math rendering, diagrams, and cross-venue search.

# Intrinsic Muon: Spectral Optimization on Riemannian Matrix Manifolds

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09238](https://arxiv.org/abs/2605.09238)  
**Code**: [https://github.com/1bang118/manifold-intrinsic-muon](https://github.com/1bang118/manifold-intrinsic-muon)  
**Area**: Optimization  
**Keywords**: Riemannian optimization, spectral optimization, Muon, Low-Rank Adaptation (LoRA), linear maximization oracle (LMO)  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds/](https://en.papernotes.org/NeurIPS2026/optimization/intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds/)  

## TL;DR
Addressing the fundamental difficulties of extending spectral-norm optimizers to manifold settings, this paper introduces Intrinsic Muon (iMuon), which canonically lifts unitarily invariant norms to tangent spaces via the Riemannian metric, simultaneously resolving quotient symmetry breaking and constraint coupling to yield exact closed-form updates with dimension-only convergence rates across multiple matrix manifolds.

## Background & Motivation
Norm-constrained matrix optimizers, exemplified by Muon, have emerged as pivotal engines for training foundation models. By framing each parameter update as a linear maximization oracle (LMO) over a spectral-norm ball in unconstrained Euclidean space, they enforce balanced spectral energy across matrix weights, substantially outperforming standard gradient descent in LLM pretraining and LoRA fine-tuning. However, many modern deep representation learning regimes are intrinsically non-Euclidean: low-rank parameterizations live on the fixed-rank quotient manifold, orthogonality constraints govern the Stiefel and Grassmann manifolds, and covariance learning operates on the symmetric positive definite (SPD) manifold. The theoretical underpinnings of norm-constrained matrix optimizers have nonetheless remained strictly confined to Euclidean domains.

Directly porting Euclidean spectral descent to Riemannian matrix manifolds by restricting the LMO to the tangent space encounters two fundamental obstacles. First is quotient symmetry breaking (O1): the Euclidean spectral norm fails to respect the group action of quotient geometries. For instance, in LoRA factorizations $X=BA$, any arbitrary gauge transformation $(BN^{-1}, NA)$ preserves the product but induces divergent factor-wise Euclidean Muon updates. Second is the geometric coupling of tangent-space membership and ambient norm bounds (O2): jointly enforcing both constraints destroys the polar factor structure, completely preventing closed-form analytic solutions on almost all manifolds of interest. Existing fixes—such as runtime heuristic factor rescaling in Spectron, rank-truncated tangent approximations in Riemannion, or ambient unconstrained updates followed by manifold projections in MCSD—fail to resolve both challenges in a geometrically principled manner.

This paper tackles these challenges with an elegant structural insight: the Riemannian metric itself canonically lifts any unitarily invariant Euclidean norm to an intrinsic norm on the tangent space. **Core Idea: canonically lift unitarily invariant norms to the tangent space via the Riemannian metric operator, exploiting the metric's left-right product structure and singular value invariance of the scaled tangent space to eliminate constraint coupling, deriving exact quotient-symmetry-preserving closed-form iMuon updates across matrix manifolds.**

## Method

### Overall Architecture
iMuon establishes a unified framework for unitarily invariant norm-constrained optimization on Riemannian matrix manifolds. For a Riemannian manifold $\mathcal{M}$ endowed with metric $g_x(\xi, \zeta) = \langle G_x \xi, \zeta \rangle$ driven by a positive self-adjoint operator $G_x \succ 0$, any unitarily invariant norm $\varphi$ defines an intrinsic tangent norm $\|\xi\|_{\varphi, x} := \varphi(G_x^{1/2} \xi)$. At each iteration, iMuon solves an intrinsic LMO on the tangent space $T_x\mathcal{M}$ and updates the iterate via a Riemannian retraction $R_x$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: current manifold parameter & Euclidean gradient"] --> B["Intrinsic Norm Construction: Metric operator lifting"]
    B --> C["Intrinsic LMO Decoupling: Scaled SVD & closed-form polar factor"]
    C --> D["Riemannian Retraction: Update mapped onto manifold"]
    D --> E["Output: next manifold parameter"]
```

### Key Designs

**1. Intrinsic Norm Construction & Quotient Symmetry Preservation: Eliminating Gauge Representation Artifacts**

To eliminate symmetry-breaking artifacts on quotient geometries where equivalent factorizations represent identical points, iMuon introduces the metric-induced intrinsic norm $\|\xi\|_{\varphi, x} = \varphi(G_x^{1/2}\xi)$. For quotient manifolds $\mathcal{M} = \overline{\mathcal{M}}/\mathcal{G}$ possessing a left-right factored metric $g_x(\xi, \zeta) = \text{tr}(\xi^\top P_x \zeta Q_x)$ with $P_x, Q_x \succ 0$, the metric operator factors cleanly as $G_x^{1/2}\xi = P_x^{1/2}\xi Q_x^{1/2}$. The authors prove that the group action $h \in \mathcal{G}$ preserves singular values under this metric scaling:

$$\varphi(G_{\tilde{x}}^{1/2}\tilde{\xi}) = \varphi(G_x^{1/2}\xi)$$

Consequently, both the feasible norm-ball and the resulting update direction $\xi^*$ are strictly gauge-invariant across equivalent representatives, eliminating any requirement for empirical runtime factor rescaling.

**2. Singular Value Invariance & Constraint Decoupling: Exact Closed-Form Solutions from Coupled Constraints**

To resolve the non-convex coupling between tangent space membership and norm boundaries, iMuon maps tangent vectors into the scaled tangent space $\mathcal{Z}_x := \{G_x^{1/2}\eta : \eta \in T_x\mathcal{M}\}$. When $\mathcal{Z}_x$ satisfies singular value (SV) invariance—meaning that replacing singular values of any matrix in $\mathcal{Z}_x$ leaves it within the subspace—von Neumann's trace inequality guarantees that the tangent constraint becomes redundant at optimality. The intrinsic LMO reduces to an unconstrained polar factor optimization over scaled gradient $H := G_x^{1/2}(\text{grad} f)$:

$$\xi^* = G_x^{-1/2} Z^*, \quad Z^* = \tau \text{Ortho}(H)$$

where $\text{Ortho}(H) = UV^\top$ is computed via compact SVD or iterative polar methods. On manifolds with decomposed product tangent spaces, an $\ell_\infty$-product norm separates the global LMO into independent closed-form subproblems.

**3. Manifold-Specific Instantiations: Fixed-Rank, SPD, Stiefel, and Grassmann Geometries**

iMuon derives clean, explicit update formulas using only standard Euclidean gradients:
- **Fixed-Rank Manifold $\mathcal{M}_r$ (LoRA)**: Under the $GL(r)$-invariant metric on $X=BA$, the update decouples into independent factor updates $\dot{B}^* = \tau \text{Ortho}(\nabla_B f (AA^\top)^{-1/2}) (AA^\top)^{-1/2}$ and $\dot{A}^* = \tau (B^\top B)^{-1/2} \text{Ortho}((B^\top B)^{-1/2} \nabla_A f)$.
- **SPD Manifold $S_{++}^n$ (Covariance Learning)**: Under the affine-invariant metric, the exact update is $\xi^* = \tau X^{1/2} \text{sign}(X^{1/2}(\nabla_X f)X^{1/2}) X^{1/2}$.
- **Stiefel $\text{St}(m, r)$ and Grassmann $\text{Gr}(m, r)$ Manifolds**: Exploiting latent block decomposition into tangential skew-symmetric and normal orthogonal complement components, iMuon guarantees exact tangent space containment without heuristic ambient projections.

### Loss & Training
The algorithm employs a step size $\eta = \sqrt{2\Delta_0 / (L C_\varphi)} / (\tau \sqrt{T})$ or a horizon-free decaying schedule $\eta_t = \mathcal{O}(1/\sqrt{t})$. Convergence rates scale with the Riemannian radius constant $C_\varphi := \sup_{x \in \mathcal{M}} \max\{\|\xi\|_x^2 : \varphi(G_x^{1/2}\xi) \leq 1\}$. Under the spectral norm, $C_\varphi = 2r$ for $\mathcal{M}_r$, $n$ for $S_{++}^n$, and $\min(m-r, r)$ for Grassmann manifolds. Notably, on the fixed-rank manifold, $C_\varphi$ depends solely on the rank $r$ and is entirely independent of iterate conditioning or factor norms.

## Key Experimental Results

### Main Results
iMuon was evaluated across two core representation learning paradigms: LoRA fine-tuning on the fixed-rank manifold (GPT-2 Medium on E2E NLG text generation, and 4-bit NF4 quantized Mistral-7B across all 9 GLUE benchmark tasks, isolating the update direction by evaluating without optimizer momentum), and SPD prototype classification on CIFAR-100.

| Task / Dataset | Metric | iMuon (Ours) | Factor-wise Muon | Riemannion | Scaled GD | SGD / Baseline |
|---|---|---|---|---|---|---|
| E2E NLG (GPT-2, $r=4$) | BLEU | **70.74** | 70.02 | 70.02 | 69.20 | 66.60 |
| E2E NLG (GPT-2, $r=4$) | NIST | **8.88** | 8.81 | 8.78 | 8.71 | 8.54 |
| E2E NLG (GPT-2, $r=4$) | ROUGE-L | **72.14** | 71.68 | 71.99 | 70.90 | 68.20 |
| E2E NLG (GPT-2, $r=4$) | CIDEr | **2.54** | 2.53 | 2.52 | 2.48 | 2.32 |
| GLUE Avg. (Mistral-7B) | Average | **86.25** | 81.68 | 82.65 | 80.36 | 71.21 |
| GLUE MRPC (Mistral-7B) | F1 / Acc | **85.54** | 82.35 | 82.60 | 81.62 | 70.10 |
| GLUE WNLI (Mistral-7B) | Accuracy | **74.65** | 45.07 | 60.56 | 56.34 | 49.30 |
| GLUE RTE (Mistral-7B) | Accuracy | **88.09** | 84.12 | 82.67 | 54.15 | 50.90 |

### Ablation Study
On CIFAR-100 SPD prototype covariance classification, the intrinsic geometric formulation was benchmarked against corresponding Euclidean LMO variants across three distinct unitarily invariant norms:

| Norm Constraint | Euclidean Variant | Intrinsic iMuon Variant (Ours) | Accuracy (Test Acc ± Std) | Relative Gain |
|---|---|---|---|---|
| Frobenius Norm | EGD (0.523 ± 0.026) | RGD (Riemannian Natural Gradient) | **0.548 ± 0.002** | +2.5% |
| Spectral Norm | Muon (0.407 ± 0.016) | iMuon-Spectral | **0.475 ± 0.009** | +6.8% |
| Nuclear Norm | NuMuon (0.422 ± 0.032) | iMuon-Nuclear | **0.546 ± 0.000** | +12.4% |

### Key Findings
- In LoRA fine-tuning, iMuon outperforms factor-wise Euclidean Muon by 4.57 points in average GLUE score, with dramatic gains on low-resource and challenging tasks (e.g., +29.58 points on WNLI, +3.97 points on RTE), demonstrating that quotient invariance prevents degenerate optimization trajectories caused by unbalanced factor scales.
- In SPD manifold experiments, the performance margin of intrinsic over Euclidean LMOs widens progressively as the norm becomes more aggressive: from +2.5% for Frobenius to +6.8% for spectral and +12.4% for nuclear norm constraints. This confirms that low-rank and directional updates interact heavily with manifold curvature, making metric-aware scaling essential.

## Highlights & Insights
- Unified Geometric Perspective: Demonstrating that lifting arbitrary unitarily invariant norms via the metric operator $G_x^{1/2}\xi$ seamlessly bridges classical Riemannian optimization (the Frobenius instance) and modern matrix spectral optimization within a coherent framework.
- Analytical Rigor with Practical Simplicity: Bypassing nonlinear constraint intersections via scaled tangent space singular value invariance enables exact closed-form updates from standard backpropagated Euclidean gradients, requiring no explicit Riemannian connection or curvature tensor evaluations.

## Limitations & Future Work
- Computational Overhead of SVD: Each step requires computing polar factors of scaled gradients; for very high adapter ranks $r$, computing SVDs or high-order Newton-Schulz iterations adds latency compared to scalar optimizers.
- Advanced Stochastic Enhancements: While convergence is proven for deterministic and stochastic iMuon, incorporating momentum parallel transport and variance reduction techniques on Riemannian manifolds remains an open avenue.

## Related Work & Insights
- **vs Factor-wise Muon (Spectron)**: Spectron applies Euclidean Muon to factors $A$ and $B$ independently, breaking quotient symmetry and requiring heuristic runtime norm rescaling; iMuon is algebraically $GL(r)$-invariant with a rank-only bound.
- **vs Riemannion**: Riemannion treats the fixed-rank space as an embedded submanifold and approximates the tangent-constrained LMO using truncated polar factors and reprojection; iMuon adopts the quotient geometry, providing exact closed-form tangent updates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves two longstanding theoretical roadblocks (symmetry breaking and coupled constraint unsolvability) for manifold spectral optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous evaluations across LoRA LLM fine-tuning and multiple matrix manifolds; scaling to full LLM pretraining would further enrich empirical validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, transparent geometric intuition, and complete closed-form proofs across diverse matrix manifolds.
- Value: ⭐⭐⭐⭐⭐ Provides foundational mathematical theory and practical algorithms for non-Euclidean parameter optimization in modern deep learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Muon Dynamics as a Spectral Wasserstein Flow](muon_dynamics_as_a_spectral_wasserstein_flow.md)
- [\[NeurIPS 2026\] From SGD to Muon: Adaptive Optimization via Schatten-p Norms](https://en.papernotes.org/NeurIPS2026/optimization/from_sgd_to_muon_adaptive_optimization_via_schatten_p_norms/)
- [\[ICLR 2026\] Riemannian Optimization on Relaxed Indicator Matrix Manifold](../../ICLR2026/optimization/riemannian_optimization_on_relaxed_indicator_matrix_manifold.md)
- [\[NeurIPS 2026\] Phases of Muon: When Muon Eclipses SignSGD](phases_of_muon_when_muon_eclipses_signsgd.md)
- [\[NeurIPS 2026\] Constrained Stochastic Spectral Preconditioning Converges for Nonconvex Objectives](https://en.papernotes.org/NeurIPS2026/optimization/constrained_stochastic_spectral_preconditioning_converges_for_nonconvex_objectiv/)

</div>

<!-- RELATED:END -->
