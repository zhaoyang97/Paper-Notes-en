---
title: >-
  [Paper Note] Learning Polyhedral Conformal Sets for Robust Optimization
description: >-
  [NeurIPS 2026][Others][Robust Optimization] A decision-aware conformal framework parameterizing polyhedral uncertainty sets via data-driven hyperplanes and independent recalibration to align geometry with downstream worst-case loss while ensuring finite-sample validity.
tags:
  - NeurIPS 2026
  - Others
  - Robust Optimization
  - Conformal Prediction
  - Uncertainty Quantification
date: 2026-10-30
content_hash: d56e860a3c27015c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/learning_polyhedral_conformal_sets_for_robust_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/learning_polyhedral_conformal_sets_for_robust_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Learning Polyhedral Conformal Sets for Robust Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08506](https://arxiv.org/abs/2605.08506)  
**OpenReview**: [https://openreview.net/forum?id=eeozf66KYf](https://openreview.net/forum?id=eeozf66KYf)  
**Area**: Optimization  
**Keywords**: robust optimization, conformal prediction, uncertainty sets, decision-focused learning, polyhedral calibration  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/learning_polyhedral_conformal_sets_for_robust_optimization/](https://en.papernotes.org/NeurIPS2026/optimization/learning_polyhedral_conformal_sets_for_robust_optimization/)  

## TL;DR
Addressing the severe over-conservativeness caused by task-agnostic uncertainty sets in robust optimization, this paper proposes a decision-aware conformal framework that learns polyhedral set geometry directly tailored to downstream worst-case loss, restoring finite-sample coverage validity through independent post-selection recalibration.

## Background & Motivation
In high-stakes decision-making domains such as power grid capacity expansion, supply chain inventory allocation, and individualized medical treatment planning, robust optimization (RO) serves as a cornerstone methodology to hedge against worst-case parameter realizations and model misspecification. The operational success of this framework fundamentally hinges on the specification of the uncertainty set. Traditionally, practitioners face an acute dilemma: overly large, conservative uncertainty sets trigger prohibitive costs (such as redundant grid infrastructure or severe overstocking), whereas overly tight sets risk excluding the true outcome, precipitating catastrophic system failures.

Recent advances have leveraged conformal prediction (CP) to construct data-driven uncertainty sets that enjoy distribution-free, finite-sample statistical validity guarantees. However, canonical conformal methods remain predominantly task-agnostic: they define nonconformity scores using symmetric norms (such as $\ell_2$ balls or $\ell_\infty$ bounding boxes) or seek high-density regions without considering the downstream decision problem. Consequently, these uncertainty sets are frequently ill-shaped or unnecessarily large along high-loss dimensions, producing suboptimal robust decisions despite achieving the target empirical coverage.

To bridge this fundamental gap between statistical validity and decision optimality, uncertainty sets must adapt their geometry to the downstream decision loss landscape while rigorously maintaining statistical guarantees. **Core idea: parameterize a flexible polyhedral uncertainty set via data-driven hyperplanes, directly minimize the downstream worst-case robust decision loss to orient the set away from costly directions, and restore finite-sample coverage validity via an independent post-selection recalibration step.**

## Method

### Overall Architecture
The proposed framework operates via a principled two-stage pipeline comprising point prediction, decision-guided geometry learning, independent recalibration, and contextual robust decision-making. In the learning phase, the framework parameterizes the nonconformity score as a max-affine gauge over augmented residuals, formulating a bilevel optimization problem that aligns hyperplane orientations with the downstream objective. In the recalibration phase, the learned geometric parameters are evaluated on a fresh, independent calibration split to compute the final conformal radius, provably eliminating data-dependent post-selection bias and restoring nominal coverage guarantees.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Contextual Covariates & Outcomes<br/>Fit predictor and extract residuals"] --> B["Stage 1: Parameterize Polyhedral Nonconformity Score<br/>Max-affine halfspace intersection"]
    B --> C["Stage 2: Decision-Aware Set Learning<br/>Minimize induced worst-case loss + pinball penalty"]
    C --> D["Stage 3: Independent Post-Selection Recalibration<br/>Restore finite-sample coverage validity"]
    D --> E["Output: Contextual Robust Optimal Decision<br/>Directionally aligned with decision objectives"]
```

### Key Designs

**1. Parameterized Polyhedral Nonconformity Score: Capturing Anisotropic Residual Geometry**  
Conventional conformal prediction relies on isotropic geometries (such as Euclidean balls or coordinate boxes) that fail to capture directional uncertainty. To overcome this limitation, the authors parameterize the nonconformity score as a max-affine polyhedral convex gauge on the residual space. Given a trained base predictor $\hat{f}(x)$, let $\epsilon(x,y) = y - \hat{f}(x)$ denote the residual and $\tilde{\epsilon}(x,y) = [\epsilon(x,y)^\top, 1]^\top \in \mathbb{R}^{d+1}$ denote its augmented form. The score is parameterized by a collection of hyperplanes $\theta = \{\theta_k \coloneqq [w_k^\top, b_k]^\top\}_{k=1}^K$:
$$s(x,y;\theta) \coloneqq \max_{k \in [K]} \left\{ w_k^\top (y-\hat{f}(x)) + b_k \right\}$$
The sublevel set of this score defines a bounded polyhedron $\mathcal{C}(x;\mathcal{D}_n,\theta) = \{u \in \mathcal{Y}: W(u-\hat{f}(x)) + b \le R(\mathcal{D}_n;\theta) \mathbf{1}_K\}$, where $W = [w_1,\dots,w_K]^\top \in \mathbb{R}^{K \times d}$ and $b = [b_1,\dots,b_K]^\top \in \mathbb{R}^K$. Requiring the normal vectors $\{w_k\}$ to positively span $\mathbb{R}^d$ ensures that the resulting uncertainty set is compact, bounded, and computationally tractable for downstream linear or convex programming solvers.

**2. Decision-Aware Set Learning: End-to-End Bilevel Optimization and Continuous Pinball Relaxation**  
Existing efficiency-oriented conformal prediction methods minimize set volume, which does not necessarily translate into superior downstream decisions. Instead, this framework directly optimizes the empirical downstream robust loss over the learning dataset $\mathcal{D}_n$:
$$\min_{\theta \in \Theta} \frac{1}{n} \sum_{i=1}^n \min_{z \in \mathcal{Z}} \max_{u \in \mathcal{C}(X_i;\mathcal{D}_n,\theta)} g(z,u)$$
Because this bilevel formulation entails a nonsmooth empirical quantile condition, the authors present two computational strategies. For linear loss functions $g(z,y) = g_0(z) + z^\top Q y$, strong duality and Big-M constraints reformulate the problem into an exact mixed-integer quadratically constrained program (MIQCP). To scale up to larger datasets where binary variables become computationally prohibitive, the empirical quantile condition is replaced by a continuous pinball-loss penalty:
$$\min_{\theta \in \Theta, r \in \mathbb{R}, z \in \mathcal{Z}} \left\{ \max_{y \in \mathcal{C}_\theta(x,r)} g(z,y) + \gamma \cdot \frac{1}{n} \sum_{i=1}^n \rho_{\tau_n}(s(X_i,Y_i;\theta) - r) \right\}$$
where $\tau_n = \lceil (n+1)(1-\alpha) \rceil / n$. Stochastic subgradients computed over minibatches optimize the hyperplane orientations and conformal radius simultaneously, steering the polyhedron away from directions that induce severe decision losses.

**3. Independent Post-Selection Recalibration: Mitigating Selection Bias and Restoring Valid Coverage**  
Optimizing the geometric parameters $\theta$ on the learning dataset $\mathcal{D}_n$ introduces data-dependent selection bias, which breaks the exchangeability condition between calibration residuals and unseen test points. The paper formalizes this undercoverage mechanism via a total variation distance bound on the swapped sequence. To restore rigorous statistical validity, the framework incorporates an independent recalibration step: fixing the learned geometry $\hat{\theta}(\mathcal{D}_n)$, a fresh scalar conformal radius $R(\mathcal{D}_m; \hat{\theta})$ is calibrated on an independent dataset $\mathcal{D}_m = \{(X_j, Y_j)\}_{j=1}^m$. Because the score function is fixed with respect to $\mathcal{D}_m$, exchangeability holds exactly, guaranteeing finite-sample coverage probability of at least $1-\alpha$ without sacrificing the learned directional alignment.

### Loss & Training
Under the continuous relaxation setting, the model is trained via stochastic subgradient descent over $(\theta, r, z)$. In each iteration, a minibatch $\mathcal{B}_\ell$ of calibration residuals is drawn to evaluate the adversarial response $y^\ell = \arg\max_{y \in \mathcal{C}_{\theta^\ell}(x,r^\ell)} g(z^\ell,y)$ and compute the quantile subgradient multiplier $\xi_i \in \partial \rho_{\tau_n}(S_i(\theta)-r)$. The resulting joint subgradient updates hyperplanes and radius simultaneously. After convergence, $\hat{\theta}$ is frozen and forwarded to the recalibration split to determine the final threshold.

## Key Experimental Results

### Main Results
The method was extensively evaluated on three synthetic decision problems (linear, quadratic-regularized, and asymmetric newsvendor loss) and a real-world building energy efficiency task (UCI Energy Efficiency) targeting a nominal coverage level of $1-\alpha = 0.90$ with $K=4$ hyperplanes. Across all tasks, the proposed method achieves the lowest or near-lowest worst-case decision cost while rigorously satisfying the nominal 90% coverage rate.

| Task / Dataset | Method | Coverage | Volume | WC Cost ($\times 10^{-1}$) | Regret ($\times 10^{-1}$) | Time (s) |
|---|---|---|---|---|---|---|
| **Linear Objective** ($n=m=300$) | Bonferroni Box | $0.913 \pm 0.021$ | $0.84 \pm 0.15$ | $1.35 \pm 0.26$ | $0.26 \pm 0.16$ | $<0.01$ |
| | Conformal Ball ($\ell_2$) | $0.896 \pm 0.025$ | $1.03 \pm 0.12$ | $1.97 \pm 0.21$ | $0.30 \pm 0.06$ | $<0.01$ |
| | PCP (Generative) | $0.915 \pm 0.021$ | $0.68 \pm 0.07$ | $1.83 \pm 0.40$ | $0.33 \pm 0.22$ | $<0.01$ |
| | F-CROMS (20 candidates) | $0.899 \pm 0.024$ | $0.85 \pm 0.08$ | $1.31 \pm 0.24$ | $0.30 \pm 0.16$ | $0.25$ |
| | Yeh et al. (PICNN) | $0.899 \pm 0.023$ | $1.10 \pm 0.08$ | $2.04 \pm 0.45$ | $0.24 \pm 0.06$ | $4.6$ |
| | **Ours** | $0.902 \pm 0.021$ | $0.78 \pm 0.04$ | $\mathbf{1.19 \pm 0.44}$ | $0.29 \pm 0.24$ | $1.6$ |
| **Quadratic-Regularized** ($n=m=300$) | Bonferroni Box | $0.913 \pm 0.021$ | $0.84 \pm 0.15$ | $2.10 \pm 0.27$ | $0.24 \pm 0.14$ | $<0.01$ |
| | Conformal Ball ($\ell_2$) | $0.896 \pm 0.025$ | $1.03 \pm 0.12$ | $2.55 \pm 0.21$ | $0.29 \pm 0.04$ | $<0.01$ |
| | PCP (Generative) | $0.915 \pm 0.021$ | $0.68 \pm 0.07$ | $2.51 \pm 0.42$ | $0.31 \pm 0.21$ | $<0.01$ |
| | F-CROMS (20 candidates) | $0.899 \pm 0.024$ | $0.85 \pm 0.08$ | $2.01 \pm 0.24$ | $0.28 \pm 0.15$ | $0.97$ |
| | **Ours** | $0.901 \pm 0.019$ | $0.78 \pm 0.04$ | $\mathbf{1.80 \pm 0.32}$ | $0.20 \pm 0.08$ | $5.9$ |
| **Energy Efficiency (Real)** ($n=160, m=144$) | Bonferroni Box | $0.914 \pm 0.017$ | $0.72 \pm 0.08$ | $2.29 \pm 0.97$ | $0.43 \pm 0.12$ | $<0.01$ |
| | Conformal Ball ($\ell_2$) | $0.908 \pm 0.033$ | $0.84 \pm 0.12$ | $2.94 \pm 1.02$ | $0.74 \pm 0.05$ | $<0.01$ |
| | PCP (Generative) | $0.906 \pm 0.027$ | $0.65 \pm 0.09$ | $3.41 \pm 0.84$ | $0.41 \pm 0.10$ | $<0.01$ |
| | F-CROMS (20 candidates) | $0.893 \pm 0.034$ | $0.85 \pm 0.24$ | $1.93 \pm 0.93$ | $0.54 \pm 0.17$ | $0.25$ |
| | **Ours** | $0.896 \pm 0.024$ | $1.16 \pm 0.17$ | $\mathbf{1.76 \pm 0.88}$ | $0.48 \pm 0.15$ | $1.6$ |

### Ablation Study
The paper evaluates the critical necessity of post-selection recalibration and examines the impact of different geometric optimization objectives on the synthetic linear benchmark:

| Config | Coverage | Volume | WC Cost ($\times 10^{-1}$) | Note |
|---|---|---|---|---|
| **Ours (Full Two-Stage)** | $0.902 \pm 0.021$ | $0.78 \pm 0.04$ | $1.19 \pm 0.44$ | full model with independent recalibration |
| **Ours w/o recal** | $0.901 \pm 0.019$ | $0.78 \pm 0.15$ | $1.15 \pm 0.34$ | -0.04 cost but risks undercoverage due to selection bias |
| **Polyhedron (Task-Agnostic)** | $0.906 \pm 0.022$ | $0.69 \pm 0.13$ | $2.23 \pm 0.88$ | fixed geometry without decision alignment (+87% cost) |
| **Polyhedron (Min Size)** | $0.909 \pm 0.027$ | $0.61 \pm 0.09$ | $2.44 \pm 0.73$ | minimizing volume discards critical safety margins (+105% cost) |

In computational scalability experiments comparing the exact MIQCP against the stochastic pinball surrogate: at $n=600$, the MIQCP formulation requires an average runtime of 49.90s (with only 2 out of 5 runs certifying global optimality), while the pinball approximation executes in 2.16s (a $23.10\times$ speedup) with a worst-case objective gap under 4.6%.

### Key Findings
- **Compactness Does Not Imply Low Decision Loss**: Methods such as PCP and minimum-volume polyhedra achieve the smallest set volumes ($0.61-0.68$), yet suffer significantly higher worst-case costs ($1.83-2.44$ vs. $1.19$). Unconstrained shrinkage trims protective margins in directions critical to hedging against high decision penalties.
- **Recalibration Safeguards Validity at Negligible Cost**: Comparing "Ours w/o recal" to the full method demonstrates that independent recalibration adjusts only the scalar threshold, leaving the directional orientation intact and incurring virtually no performance degradation while restoring finite-sample coverage validity.
- **Asymmetric Error Rates Guide Data Allocation**: Theoretical suboptimality decomposition indicates that calibration error decays at rate $\mathcal{O}(m^{-1/2})$, whereas learning error scales as $\mathcal{O}(\sqrt{\log n / n})$. Practitioners should allocate a larger share of calibration data to the learning phase ($n > m$) to optimize downstream performance.

## Highlights & Insights
- **Principled Unification of Coverage and Decision Optimality**: By formulating max-affine nonconformity scores within a bilevel robust optimization structure, the framework unlocks directional adaptation while preserving the tractability of polyhedral duality.
- **Rigorous Finite-Sample Suboptimality Decomposition**: Theorem 2 bounds the suboptimality gap against an oracle decision, cleanly partitioning the total error into calibration discrepancy, VC-dimension learning error, and solver optimization tolerance.
- **Scalable Pinball Surrogate**: Replacing combinatorial quantile indicator variables with a piecewise-linear pinball loss allows stochastic first-order methods to train high-dimensional polyhedral sets efficiently.

## Limitations & Future Work
- **Polyhedral Geometric Expressiveness**: The framework relies on intersections of linear hyperplanes, which may struggle to tightly wrap around highly nonlinear, multi-modal, or disjoint residual geometries.
- **Manual Hyperplane Budgeting**: The number of halfspaces $K$ must be predefined. Setting $K$ too low induces underfitting, while overly large $K$ increases vertex enumeration and dual complexity; dynamic hyperplane pruning remains an open direction.

## Related Work & Insights
- **vs Standard Conformal Prediction (Vovk et al. / Johnstone & Cox)**: Standard CP constructs isotropic or axis-aligned sets agnostic to downstream losses; this work introduces direct decision loss minimization to steer set orientation.
- **vs Model Selection (F-CROMS, Bao et al. 2025)**: F-CROMS selects among a discrete set of heuristic halfspace candidates; this method optimizes hyperplane normals and intercepts continuously across the full geometric parameter space.
- **vs Neural Convex Sets (Yeh et al. 2024, PICNN)**: Partially input-convex neural networks represent general convex sets via implicit differentiation and KKT conditions, incurring substantial computational overhead; this work retains polyhedral structure for fast dual reformulations and convex subgradient scaling.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegantly unifies learnable polyhedral conformal gauges with post-selection recalibration for decision-focused robust optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning three synthetic benchmarks, real-world UCI energy data, rigorous ablations, and scalability audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs, well-articulated motivation, and transparent mathematical expositions.
- Value: ⭐⭐⭐⭐☆ Highly impactful for bridging the gap between conformal uncertainty quantification and operational research practice.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Scaling Full Conformal Image Classifiers](https://en.papernotes.org/NeurIPS2026/optimization/scaling_full_conformal_image_classifiers/)
- [\[NeurIPS 2026\] Learning Scenario Reduction for Two-Stage Robust Optimization with Discrete Uncertainty](https://en.papernotes.org/NeurIPS2026/optimization/learning_scenario_reduction_for_two_stage_robust_optimization_with_discrete/)
- [\[NeurIPS 2026\] Hierarchical Conformal Classification](https://en.papernotes.org/NeurIPS2026/optimization/%E5%88%86%E5%B1%82%E4%BF%9D%E5%BD%A2%E5%88%86%E7%B1%BB%E5%88%A9%E7%94%A8%E7%B1%BB%E5%88%AB%E5%B1%82%E6%AC%A1%E7%BB%93%E6%9E%84%E6%9E%84%E5%BB%BA%E7%B4%A7%E8%87%B4%E4%B8%94%E5%85%B7%E8%A6%86%E7%9B%96%E4%BF%9D%E8%AF%81%E7%9A%84%E9%A2%84%E6%B5%8B%E9%9B%86_hierarchical_conformal_classification/)
- [\[NeurIPS 2026\] Conformal Prediction with Paraphrase-Aware Scoring for LLM Uncertainty Quantification](https://en.papernotes.org/NeurIPS2026/optimization/conformal_prediction_with_paraphrase_aware_scoring_for_llm_uncertainty_quantific/)
- [\[NeurIPS 2026\] Co-Optimization for Adaptive Conformal Prediction](https://en.papernotes.org/NeurIPS2026/optimization/co_optimization_for_adaptive_conformal_prediction/)

</div>

<!-- RELATED:END -->
