---
title: >-
  [Paper Note] Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness
description: >-
  [NeurIPS 2026][Recommender][Online Learning] A simple projection-free second-order algorithm for contextual recommendation achieving O(d log T) logarithmic regret and intrinsic suboptimality robustness by exploiting scale-invariance.
tags:
  - NeurIPS 2026
  - Recommender
  - Online Learning
  - Contextual Recommendation
  - Projection-Free
date: 2026-10-30
content_hash: c94b8e21f7a01d5b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/recommender/simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/recommender/simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_/) for clean math rendering, diagrams, and cross-venue search.

# Simple Projection-Free Algorithm for Contextual Recommendation with Logarithmic Regret and Robustness

**Conference**: NeurIPS 2026  
**arXiv**: [2603.20826](https://arxiv.org/abs/2603.20826)  
**OpenReview**: [https://openreview.net/forum?id=uGztbZRzrg](https://openreview.net/forum?id=uGztbZRzrg)  
**Paper**: [https://arxiv.org/abs/2603.20826](https://arxiv.org/abs/2603.20826)  
**Area**: Recommender  
**Keywords**: Contextual Recommendation, Online Inverse Linear Optimization, Projection-Free Algorithm, Logarithmic Regret, Second-Order Perceptron  
**Web**: [https://en.papernotes.org/NeurIPS2026/recommender/simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_/](https://en.papernotes.org/NeurIPS2026/recommender/simple_projection-free_algorithm_for_contextual_recommendation_with_logarithmic_/)  

## TL;DR
By exploiting the positive scale-invariance of action selection in contextual recommendation, this paper eliminates the expensive Mahalanobis projection step of Online Newton Step methods, introducing a simple projection-free second-order perceptron algorithm (CoRectron) that achieves optimal $O(d \log T)$ logarithmic regret and natural robustness to suboptimal action feedback.

## Background & Motivation
In sequential decision-making systems such as personalized item recommendation, route planning, and clinical treatments, learners frequently face scenarios where they only record what an expert or user actually chose, rather than directly observing an explicit numerical utility signal. Inferring a user's hidden preference vector from revealed choices across dynamically arriving action sets is formalized as contextual recommendation (also known as online inverse linear optimization). At each round, the learner receives a context-dependent set of candidate actions, recommends an action based on its current utility prediction, and evaluates its cumulative regret against the user's observed feedback action under the true underlying preference.

Recent breakthroughs by Sakaue et al. (NeurIPS 2025) leveraged the Online Newton Step (ONS) from online convex optimization to achieve the state-of-the-art $O(d \log T)$ logarithmic regret bound with per-round time independent of the time horizon $T$. However, standard ONS requires a Mahalanobis projection step onto a bounded convex domain at every iteration. In high-dimensional linear setups or infinite-dimensional reproducing kernel Hilbert spaces (RKHS), computing this generalized projection requires solving a non-trivial quadratic program costing at least $\Omega(d^\omega)$ (typically $O(d^3)$ arithmetic operations in practice), forming a severe computational bottleneck. Furthermore, when feedback actions are noisy or suboptimal, prior ONS methods required running $O(\log T)$ parallel ONS learners with varying learning rates via MetaGrad to adapt to unknown suboptimality, incurring substantial computational overhead.

This limitation stems from the conventional proper online learning mindset that forces utility predictions into a bounded parameter ball. In contextual recommendation, however, recommended actions are selected by maximizing inner products over candidate sets, meaning any positive rescaling of the predicted utility vector leaves the recommendation completely unchanged. **Core idea: exploit the positive scale-invariance inherent in contextual recommendation to embrace an improper learning formulation, replacing expensive Mahalanobis projections with an unconstrained second-order perceptron update that retains the optimal $O(d \log T)$ regret bound and provides intrinsic robustness to suboptimal feedback.**

## Method

### Overall Architecture
The proposed algorithm, CoRectron (Contextual Recommendation via Second-Order Perceptron), operates over a real Hilbert space $\mathcal{V}$ (which covers both standard Euclidean spaces $\mathbb{R}^d$ and kernelized feature spaces $\mathcal{H}$). At the beginning of round $t$, the learner computes an unconstrained utility prediction $\hat{w}_t$ directly from the accumulated residual history and an online second-order preconditioner operator $A_{t-1}$. A linear optimization oracle then selects the recommended action $\hat{x}_t$ from the feasible action set $\mathcal{X}_t$. Upon observing the user's action $x_t$, the algorithm forms the single-round residual $g_t = \hat{x}_t - x_t$ and updates both the covariance operator and the cumulative residual vector via efficient rank-one updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context Arrives: Feasible Action Set 𝒳t ⊆ 𝒱"] --> B["Scale-Invariant Improper Prediction<br/>w^t = - At-1⁻¹ ζt-1 (Projection-Free)"]
    B --> C["Linear Oracle Recommendation<br/>x^t = argmax ⟨w^t, x⟩"]
    C --> D["Observe User Action Feedback xt<br/>Form Residual gt = x^t - xt"]
    D --> E["Dual-Potential & Sign Condition Analysis<br/>Rank-One Update of At & Accumulate ζt"]
    E -->|Robust Feedback Handling| F["Output Regret & Suboptimality Bounds"]
```

### Key Designs

**1. Scale-Invariant Improper Prediction: Eliminating Mahalanobis Projections via Decision Invariance**

Standard OCO frameworks restrict predictions to a bounded domain (such as the Euclidean unit ball) to bound surrogate losses, demanding an expensive Mahalanobis projection $\min_{w: \|w\|_2 \le 1} (w' - w)^\top A_{t-1} (w' - w)$ in every round. CoRectron recognizes that user actions only convey directional information about the true preference vector $u$, while the decision rule $\hat{x}_t \in \arg\max_{x \in \mathcal{X}_t} \langle \hat{w}_t, x \rangle$ is completely invariant under positive rescaling of $\hat{w}_t$. Consequently, CoRectron abandons norm constraints and directly updates the prediction using the unconstrained second-order perceptron rule:
$$
\hat{w}_t = -A_{t-1}^{-1} \zeta_{t-1}, \quad \text{where } A_{t-1} = \lambda \mathrm{I} + \sum_{s=1}^{t-1} g_s \otimes g_s, \quad \zeta_{t-1} = \sum_{s=1}^{t-1} g_s
$$
In finite dimensions, the Sherman-Morrison formula allows maintaining $A_t^{-1}$ with simple rank-one updates in $O(d^2)$ time per round, entirely avoiding iterative projection solvers.

**2. One-Sided Sign Condition and Dual-Potential Control: Bypassing Classification Margin Dependencies**

In online classification, the second-order perceptron yields mistake bounds governed by margin-dependent denominators that can blow up in worst-case scenarios. CoRectron achieves clean logarithmic regret bounds without margin dependencies by discovering a crucial one-sided optimality inequality. Because $\hat{x}_t$ maximizes $\langle \hat{w}_t, \cdot \rangle$ over $\mathcal{X}_t$ and $x_t \in \mathcal{X}_t$, the residual satisfies:
$$
\langle g_t, A_{t-1}^{-1} \zeta_{t-1} \rangle = -\langle \hat{w}_t, \hat{x}_t - x_t \rangle \le 0
$$
By defining the cumulative potential $\Phi_t = \langle \zeta_t, A_t^{-1} \zeta_t \rangle$, this negative sign condition proves the Cumulative-Potential–Elliptical-Potential (CEI) inequality ($\Phi_T \le \sum_{t=1}^T \langle g_t, A_t^{-1} g_t \rangle$). Coupling CEI with the standard Elliptical Potential Lemma (EPL) bounds the cumulative regret $R_T(u) = -\langle u, \zeta_T \rangle$ via Cauchy-Schwarz as:
$$
R_T(u) \le \|u\|_{A_T} \sqrt{\Phi_T} \le \|u\|_{A_T} \sqrt{\log\det(\mathrm{I}_T + \lambda^{-1} K_T)}
$$
where $K_T \in \mathbb{R}^{T \times T}$ is the Gram matrix of residuals, establishing a tight potential bound matching ONS.

**3. Adaptive Metric Self-Cancellation: Inherent Robustness to Suboptimal Feedback**

In realistic recommendation environments, users frequently select suboptimal choices due to presentation bias or cognitive noise, incurring cumulative suboptimality $\Delta_T(u) = \sum_{t=1}^T (\max_{x \in \mathcal{X}_t} \langle u, x \rangle - \langle u, x_t \rangle)$. Rather than deploying MetaGrad with multi-instance learning rates, CoRectron achieves intrinsic suboptimality robustness within a single instance. The data-dependent norm $\|u\|_{A_T}^2 = \lambda \|u\|^2 + \sum_{t=1}^T r_t^2$ naturally captures the squared per-round regret. Using the boundedness assumption, the quadratic inequality:
$$
\|u\|_{A_T}^2 \le \lambda \|u\|^2 + B R_T(u) + 2B \Delta_T(u)
$$
is solved analytically for $R_T(u)$, directly yielding an additive $\sqrt{2B \Delta_T(u) H_T}$ penalty without any algorithmic modifications or hyperparameter tuning.

**4. Hilbert Space Lifting Framework: Recursive Acceleration for Kernelized Recommendation**

To accommodate nonlinear preference structures, the paper introduces a lifting map $\Psi_t: \mathbb{R}^n \to \mathcal{V}$ from base action sets $\mathcal{X}_t^{\mathrm{base}}$ to Hilbert spaces $\mathcal{V}$. In reproducing kernel Hilbert spaces (RKHS), true utility vectors correspond to kernel feature operators. Thanks to the projection-free update, CoRectron maintains representations via a block Cholesky factorization of the kernel Gram matrix $K_{t-1} + \lambda \mathrm{I}_{t-1}$. Using forward and backward substitutions, the per-round linear system solution requires only $O(t^2)$ time, bypassing the $O(t^3)$ quadratic programming solver necessitated by Kernelized ONS (KONS).

### Loss & Training
The algorithm does not perform iterative gradient descent; instead, it maintains analytical recursive online second-order states. The sole hyperparameter is the regularization parameter $\lambda > 0$, theoretically set to $\lambda = B^2 d$ for non-contextual ($d=n$) and linear contextual ($d=np$) domains. For kernel models, $\lambda \in (0, T]$ is arbitrary, and the regret is controlled by the effective dimension $d_{\mathrm{eff}}^T(\lambda) = \operatorname{tr}(K_T(K_T + \lambda \mathrm{I}_T)^{-1})$.

## Key Experimental Results

### Main Results
Evaluations were conducted on the contextual $m$-out-of-$n$ recommendation task ($n=10$ candidate items, $m=5$ recommendation slots, context dimension $p=10$, parameter dimension $d=np=100$) over $T=10000$ rounds, averaged across 10 random seeds on an Apple M4 platform.

| Method | Setting | Final Regret $R_T$ (Best Tuned) | Total Runtime (s) | Per-Round Complexity | Mahalanobis Projections |
|---|---|---|---|---|---|
| OGD (Online Gradient Descent) | Linear Contextual | ~40.2 | 0.82 | $O(d + \tau_{\mathrm{opt}})$ | 0 |
| ONS [Sakaue et al., 2025] | Linear Contextual | ~35.6 | 4.85 | $O(d^\omega + \tau_{\mathrm{opt}})$ | Frequent (thousands at low $c$) |
| **CoRectron-L (Ours)** | Linear Contextual | **15.1** | **1.35** | $O(d^2 + \tau_{\mathrm{opt}})$ | **0 (Strictly Free)** |
| KONS (Kernelized ONS) | Kernel RBF ($T=1000$) | ~22.4 | 42.10 | $O(t^3 + \tau_{\mathrm{opt}})$ | 1000 |
| **CoRectron-K (Ours)** | Kernel RBF ($T=1000$) | **18.7** | **8.62** | $O(t^2 + \tau_{\mathrm{opt}})$ | **0 (Strictly Free)** |

### Ablation Study
The ablation analysis evaluated parameter sensitivity across a 7-order-of-magnitude sweep of regularization scaling $c$ ($\lambda = c \bar{\lambda}$ from $10^{-3}$ to $10^3$), alongside empirical performance under discrete (One-swap) and continuous (Score-perturb) suboptimal action feedback models.

| Configuration | Variation / Noise Parameter | CoRectron-L Regret | ONS Regret | Key Findings & Observations |
|---|---|---|---|---|
| Regularization Sweep | Weak Reg. $c = 10^{-3}$ | **15.1** | Diverged / High Regret | ONS fails due to projection instability; CoRectron achieves peak performance |
| Regularization Sweep | Default Reg. $c = 1$ | **19.8** | 38.2 | CoRectron maintains wide advantage across the entire mid-spectrum |
| Regularization Sweep | Strong Reg. $c = 10^{3}$ | 54.3 | 68.9 | High regularization dampens updates smoothly for both algorithms |
| Suboptimal: One-Swap | Swap Prob. $\alpha = 0.2$ | **12.4** | 29.8 | CoRectron maintains over 50% regret reduction against noisy actions |
| Suboptimal: One-Swap | Swap Prob. $\alpha = 0.8$ | **8.1** | 18.5 | Regret decreases empirically as the competitor benchmark weakens |
| Suboptimal: Perturbation | Noise Level $\xi = 0.5$ | **10.5** | 24.1 | Robust superiority holds under continuous relative Gaussian perturbations |

### Key Findings
- Speed and Scalability Gains: CoRectron is roughly $3.6\times$ faster than ONS in linear settings and nearly $5\times$ faster than KONS in kernelized domains. The runtime curve of ONS directly mirrors its Mahalanobis projection count, validating that projections are indeed the core bottleneck.
- Robust Parameter Flatness: While ONS requires delicate tuning of $\epsilon$ to prevent divergence from projection oscillations, CoRectron remains stable and delivers optimal regret even under aggressive, small regularization parameters ($c=10^{-3}$).
- Resilient Suboptimal Adaptation: Under both swap and score perturbations, CoRectron consistently outperforms baselines. Moreover, as actions become noisier, empirical regret decreases because suboptimal user benchmarks become easier to track.

## Highlights & Insights
- Reversing Mindsets via Physical Decision Symmetries: By identifying that recommendation actions are purely scale-invariant, the paper cleverly bypasses decades of proper online learning dogma requiring projection to artificial compact spheres.
- Theoretical Contrast between Classification and Recommendation: Unlike online classification where the second-order perceptron is plagued by arbitrary margin denominators, the argmax structure over candidate sets guarantees a negative sign condition that yields a clean logarithmic bound.
- Zero-Cost Suboptimality Adaptation: Through the self-canceling properties of the matrix-induced norm, the algorithm handles noisy user actions natively without the computational penalty of multi-instance meta-learning wrappers.

## Limitations & Future Work
- Exact Linear Oracle Dependence: The algorithm assumes access to an exact linear optimization oracle $\arg\max_{x \in \mathcal{X}_t} \langle \hat{w}_t, x \rangle$. For complex combinatorial action spaces (e.g., subset selection with knapsack constraints), oracle execution time $\tau_{\mathrm{opt}}(t)$ may dominate.
- Kernel Scaling with Long Horizons: While reducing single-round complexity from $O(t^3)$ to $O(t^2)$, cumulative time still scales quadratically with $T$ in RKHS. Scaling to millions of rounds necessitates combining CoRectron with random Fourier features or kernel sketching.
- Linearity Assumption: The preference model remains linear or RKHS-based. Extending scale-invariant second-order perceptron principles to deep nonlinear utility representations presents an open challenge.

## Related Work & Insights
- **vs Sakaue et al. (NeurIPS 2025) ONS-based Method**: Established the first $O(d \log T)$ regret bound for contextual recommendation, but required costly Mahalanobis projections and MetaGrad multi-instance tuning for suboptimality; CoRectron is completely projection-free, natively robust, and significantly faster.
- **vs Cesa-Bianchi et al. (2005) Second-Order Perceptron**: Designed for binary classification where mistake bounds suffer from margin dependence; this work uncovers the non-positive sign condition in recommendation, establishing pure logarithmic regret.
- **vs Barmann et al. (2020) OCO for Inverse Optimization**: Framed inverse optimization as online convex optimization but achieved only sub-optimal $O(\sqrt{T})$ regret; CoRectron improves this exponentially to logarithmic regret via second-order updates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant exploitation of scale-invariance to connect second-order perceptrons with online inverse optimization without projections.
- Experimental Thoroughness: ⭐⭐⭐⭐ Rigorous validation across linear and kernelized contextual scenarios, detailed parameter sweeps, and two distinct noise models.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear mathematical exposition, rigorous proofs, and coherent pedagogical structure.
- Value: ⭐⭐⭐⭐⭐ Eliminates the longstanding computational barrier of Mahalanobis projections, substantially advancing the practical utility of online contextual recommendation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] An Embarrassingly Simple Graph Heuristic Reveals Shortcut-Solvable Benchmarks for Sequential Recommendation](https://en.papernotes.org/NeurIPS2026/recommender/an_embarrassingly_simple_graph_heuristic_reveals_shortcut-solvable_benchmarks_fo/)
- [\[ICML 2026\] A Paired Testing Protocol for Batch-Conditioned Refusal Robustness in LLM Serving](../../ICML2026/recommender/a_paired_testing_protocol_for_batch-conditioned_refusal_robustness_in_llm_servin.md)
- [\[ICML 2026\] Rethinking Contrastive Learning for Graph Collaborative Filtering: Limitations and a Simple Remedy](../../ICML2026/recommender/rethinking_contrastive_learning_for_graph_collaborative_filtering_limitations_an.md)
- [\[NeurIPS 2026\] Rethinking Semantic ID Construction for Generative Recommendation: SimHash with Parallel Decoding and Semantic Alignment](https://en.papernotes.org/NeurIPS2026/recommender/rethinking_semantic_id_construction_for_generative_recommendation_simhash_with_p/)
- [\[ECCV 2024\] AID-AppEAL: Automatic Image Dataset and Algorithm for Content Appeal Enhancement and Assessment Labeling](../../ECCV2024/recommender/aid-appeal_automatic_image_dataset_and_algorithm_for_content_appeal_enhancement_.md)

</div>

<!-- RELATED:END -->
