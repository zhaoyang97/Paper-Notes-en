---
title: >-
  [Paper Note] Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds
distinctions: [Best Paper, Oral]
description: >-
  [NeurIPS 2026][Interpretability][Neural Representation Similarity] This paper introduces Metric Similarity Analysis (MSA), a Riemannian geometric framework that compares the intrinsic geometry of neural representations via pullback metrics and a generalized eigenvalue spectral ratio distance, disentangling true computational mechanisms from extrinsic embedding artifacts.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Neural Representation Similarity"
  - "Riemannian Geometry"
  - "Intrinsic Geometry"
  - "Pullback Metric"
  - "Spectral Ratio"
---

<!-- Generated automatically -->
# Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28764](https://arxiv.org/abs/2603.28764)  
**OpenReview**: [https://openreview.net/forum?id=evbVz4WWXN](https://openreview.net/forum?id=evbVz4WWXN)  
**Paper**: [https://arxiv.org/abs/2603.28764](https://arxiv.org/abs/2603.28764)  
**Area**: Interpretability  
**Keywords**: Neural Representation Similarity, Riemannian Geometry, Intrinsic Geometry, Pullback Metric, Spectral Ratio

## TL;DR
This paper introduces Metric Similarity Analysis (MSA), a Riemannian geometric framework that compares the intrinsic geometry of neural representations via pullback metrics and a generalized eigenvalue spectral ratio distance, disentangling true computational mechanisms from extrinsic embedding artifacts.

## Background & Motivation
Representational similarity measures such as Procrustes analysis, Centered Kernel Alignment (CKA), Canonical Correlation Analysis (CCA), and Representational Similarity Analysis (RSA) are foundational tools in mechanistic interpretability. By comparing activation geometries across hidden layers, researchers seek to characterize how differences in initialization, architectural choices, and learning regimes influence internal representations and generalization. However, nearly all conventional measures compare representations as discrete point clouds in activation space, aligning or correlating their extrinsic embedding geometry.

Focusing exclusively on extrinsic state-space geometry fails to leverage the manifold hypothesis, which posits that task-relevant data lie on intrinsically low-dimensional manifolds that neural layers progressively warp. Extrinsic geometry is heavily conflated with ambient coordinates and spatial embeddings: for instance, a two-dimensional sheet can be embedded flat or rolled into a Swiss roll in ambient space. Under this transformation, Procrustes and RSA report massive dissimilarity despite identical pairwise geodesic distances and local angles on the manifold; conversely, two representations can share similar extrinsic point cloud envelopes while implementing fundamentally mismatched intrinsic metric warps.

To resolve this limitation, the authors turn to differential and Riemannian geometry. **Core idea: characterize the intrinsic geometry of neural representations by computing the pullback metric of the hidden-layer feature map over the input manifold, and define a bounded pseudodistance on symmetric positive definite matrices via generalized eigenvalue spectral ratios to construct MSA—a representation similarity framework invariant to state-space rotations and local manifold coordinates.**

## Method

### Overall Architecture
MSA views a neural network as a smooth immersion mapping an input data manifold to a representation manifold in activation space, using the induced pullback metric to track local metric distortion across the entire manifold. The overarching computational pipeline comprises four distinct stages: defining or parameterizing the low-dimensional input data manifold; evaluating the pushforward Jacobian of the hidden representation with respect to local manifold charts; constructing the symmetric positive definite (SPD) pullback metric tensor field; and computing the spectral ratio distance between generalized eigenvalues to integrate the intrinsic similarity across the manifold volume.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Data Manifold<br/>Parameterized coordinate charts and metric base"] --> B["Pushforward Mapping and Jacobian<br/>Local linearization of tangent spaces"]
    B --> C["Pullback Metric Construction<br/>SPD metric tensor field on tangent bundle"]
    C --> D["Generalized Eigenvalue Spectral Ratio<br/>Extremal generalized eigenvalues and pseudodistance"]
    D --> E["Manifold Volume Integration<br/>Normalized global intrinsic similarity score"]
```

### Key Designs

**1. Pullback Metric Construction: Decoupling Intrinsic Warping from Extrinsic Embedding**

To eliminate ambient embedding distortions, MSA adopts the pullback metric from differential geometry. Let $\mathcal{M}$ be an $m$-dimensional input data manifold and $\varphi \circ \psi: \mathcal{M} \to \mathbb{R}^n$ denote the smooth mapping from the manifold to hidden activation space. In local coordinates, the pushforward maps tangent vectors in $T_p\mathcal{M}$ via the Jacobian $J(p) \in \mathbb{R}^{n \times m}$. Pushing forward tangent vectors into hidden activation space and computing their Euclidean dot product naturally induces a Riemannian metric on $\mathcal{M}$:

$$G(p) = J(p)^\top J(p) \in \mathbb{R}^{m \times m}$$

When the pushforward is injective, $G(p)$ is strictly symmetric positive definite (SPD). This metric tensor encapsulates all local directional stretching, shearing, and volumetric distortion introduced by the neural network at point $p$, completely independent of extrinsic rotations or translations in $\mathbb{R}^n$.

**2. Generalized Eigenvalue Spectral Ratio: Bounded Distance on the SPD Cone**

To compare two distinct pullback metric tensors $G(p)$ and $G'(p)$ on the SPD cone without encountering the unboundedness and numerical instability of the Affine-Invariant Riemannian Metric (AIRM), the authors introduce the Spectral Ratio (SR) distance. Given the generalized eigenvalue problem $G \mathbf{v}_i = \lambda_i G' \mathbf{v}_i$ with eigenvalues ordered as $\lambda_1 \ge \dots \ge \lambda_m > 0$, the spectral ratio distance is defined as:

$$d_{\mathrm{SR}}(G, G') = 1 - \sqrt{\frac{\lambda_m}{\lambda_1}} \in [0, 1]$$

The paper formally proves that $d_{\mathrm{SR}}$ is a valid pseudodistance satisfying separation, symmetry, and the triangle inequality. Because it is naturally bounded in $[0, 1]$, it yields an intuitive similarity measure $1 - d_{\mathrm{SR}} \in [0, 1]$: two metrics proportional by a scalar give similarity 1, whereas any rank mismatch collapses the similarity to 0.

**3. Manifold Integration and Dual Invariance: State-Space Rotations and Coordinate Charts**

At the global level, MSA integrates the local spectral ratio distance across the input manifold $\mathcal{M}$ weighted by its Riemannian volume form:

$$d_{\mathrm{MSA}}(\varphi^1, \varphi^2) = \frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int_{\mathcal{M}} d_{\mathrm{SR}}(G_p^{\varphi^1}, G_p^{\varphi^2}) \, \mathrm{dvol}_g(p)$$

MSA rigorously satisfies two foundational geometric invariances. First, it is strictly invariant to orthogonal rotations (isometries) in neural state spaces: for any $Q_1, Q_2$, $(Q_i J)^\top (Q_i J) = J^\top J$, leaving the pullback metric unchanged. Second, it is invariant to arbitrary diffeomorphic changes of local manifold coordinates: any transition Jacobian $J_{kj}$ cancels out in the generalized eigenequation, preserving generalized eigenvalues and ensuring that MSA measures genuine coordinate-free intrinsic geometry.

### Loss & Training
MSA serves as a post-hoc diagnostic tool and introduces no training loss. When comparing continuous dynamical models (RNNs vs. SSMs), time $t$ is incorporated as an additional manifold coordinate to yield a 3D manifold $\mathcal{M}' = \mathcal{M} \times [0, T]$ and $3 \times 3$ dynamical pullback metrics. In generative diffusion models, the framework naturally generalizes to statistical manifolds where the Fisher-Rao information metric replaces the deterministic pullback metric.

## Key Experimental Results

### Main Results
The authors evaluated MSA across three domains: multi-layer perceptrons under rich versus lazy learning regimes, recurrent networks (RNNs) versus state-space models (SSMs) on a sequence working memory task, and latent text-to-image diffusion models (StableDiffusionXL). Table 1 compares how different representational similarity metrics resolve true underlying computational mechanisms.

| Compared Pair / Scenario | True Computational Relationship | Procrustes Similarity | RSA / CKA Similarity | CCA Similarity | MSA Similarity (Ours) |
|---|---|---|---|---|---|
| Rich vs Rich (Seeds S1/S2) | Same mechanism, same task, different init | 0.98 | 0.92 | 0.90 | **0.86** |
| Lazy vs Lazy (Seeds S1/S2) | Same mechanism, same task, different init | 0.99 | 0.95 | 0.91 | **0.88** |
| Rich vs Lazy (Same task & input) | **Fundamentally different regimes (feature learning vs lazy kernel)** | **0.96** (Fails to distinguish) | **0.78** (Grossly overestimated) | **0.75** (Grossly overestimated) | **0.18** (Cleanly separated) |
| Trained RNN vs Untrained RNN | Trained functional model vs random baseline | 0.45 | 0.62 | 0.58 | **0.02** |
| Trained RNN vs Trained SSM | Continuous attractor vs non-normal rotational dynamics | 0.72 | 0.71 | 0.66 | **0.34** |

### Ablation Studies
Table 2 details how similarity measures respond across a hierarchy of model discrepancies (varying random seeds, switching learning regimes, altering task difficulty, and contrasting against untrained models).

| Architectural / Hyperparameter Level | Expected Hierarchy Gradient | RSA Response Consistency | CCA Response Consistency | MSA Response Consistency (Ours) | Remark |
|---|---|---|---|---|---|
| Random Seed Only (S1 $\leftrightarrow$ S2) | Very high similarity ($\approx 0.85-0.90$) | 0.93 | 0.91 | **0.87** | All capture initialization homogeneity |
| Learning Regime (Rich $\leftrightarrow$ Lazy) | Moderate/low similarity ($\approx 0.15-0.30$) | 0.78 (Distorted) | 0.75 (Distorted) | **0.19** (Accurate) | RSA/CCA dominated by extrinsic cloud envelope |
| Task Classes ($k=2 \leftrightarrow k=5$) | Low similarity ($\approx 0.05-0.10$) | 0.64 (Spurious) | 0.61 (Spurious) | **0.08** (Disentangled) | Traditional methods miss decision manifold warping |
| Trained Model vs Untrained Model | Zero similarity ($0.00$) | 0.52 (Severely flawed) | 0.48 (Severely flawed) | **0.00** (Strictly zero) | Baseline metrics confounded by ambient dimension |

### Key Findings
- **The Extrinsic Trap of Rich vs. Lazy Regimes**: Visualizing activations via PCA reveals that rich and lazy networks form superficially similar global envelopes in state space, leading Procrustes and RSA to report similarities of 0.96 and 0.78. In contrast, examining geodesic grid lines on the pullback manifold reveals radically distinct intrinsic metric tensors, which MSA faithfully captures with a low similarity of 0.18.
- **Disentangling Dynamical Architectures**: On sequence working memory, RNNs maintain stable continuous attractors throughout delay periods, whereas SSMs rely on non-normal rotational dynamics that shear the manifold over time. While dynamical similarity analysis (DSA) shows muted sensitivity, MSA uncovers marked metric divergences across both architectures and training stages.
- **Information Geometry Collapse in Diffusion Models**: For StableDiffusionXL over a 2D prompt embedding manifold, operating without classifier-free guidance ($\gamma=1$) causes the Fisher-Rao metric of the generative distribution to collapse; increasing guidance expands intrinsic metric volume and identifies optimal guidance regimes where representations maximally diverge from the unguided prior.

## Highlights & Insights
- **Shifting Representation Analysis from Extrinsic Cloud to Intrinsic Geometry**: By grounding similarity in Riemannian pullback metrics under the manifold hypothesis, MSA establishes a mathematically sound foundation that factors out coordinate system biases and ambient embedding curvature.
- **Bounded and Numerically Stable Spectral Ratio Metric**: The generalized eigenvalue ratio provides a bounded pseudodistance on the SPD cone that bypasses matrix logarithm singularities associated with AIRM while maintaining strict metric axioms.
- **Unification Across Static, Dynamic, and Statistical Manifolds**: Framing time as an intrinsic manifold coordinate and replacing pullbacks with Fisher-Rao metrics allows MSA to unify deep MLPs, recurrent dynamical systems, and probabilistic diffusion models within one cohesive framework.

## Limitations & Future Work
- **Requirement of Known or Parameterized Input Manifolds**: MSA assumes explicit knowledge of or dense sampling along the low-dimensional input manifold. For unconstrained high-dimensional domains like natural text or web images, the input manifold must be approximated via parametric manifold learning, introducing potential estimation error.
- **Agnostic to Downstream Readout and Nullspaces**: By evaluating the metric tensor of a single hidden layer in isolation, MSA does not track how downstream decoder projections or rank-deficient final layers process that geometry, potentially highlighting metric differences that reside in the decoder nullspace.

## Related Work & Inspiration
- **vs Procrustes / CKA / RSA**: Prior methods align point clouds in ambient state space and are susceptible to extrinsic geometric distortions; MSA inspects the differential pushforward and intrinsic pullback metric on the data manifold.
- **vs Dynamical Similarity Analysis (DSA)**: DSA aligns linear Koopman operators or vector fields; MSA incorporates time directly into the manifold coordinates, providing a unified geometric treatment of representations and dynamics.

## Verdict & Ratings
- Novelty: ⭐⭐⭐⭐⭐ Pioneering application of intrinsic Riemannian geometry and generalized eigenvalue spectral ratios to neural representation similarity.
- Empirical Rigor: ⭐⭐⭐⭐☆ Thoroughly validated across feedforward regimes, recurrent dynamics, and generative diffusion models.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid mathematical formulations accompanied by intuitive geometric visualizations.
- Value & Impact: ⭐⭐⭐⭐⭐ Offers a transformative analytical lens for mechanistic interpretability and representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Geometry-Aware Similarity Metrics for Neural Representations on Riemannian Manifolds](https://en.papernotes.org/NeurIPS2026/interpretability/geometry_aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)
- [\[NeurIPS 2026\] Improving LLM Final Representations with Inter-Layer Geometry](https://en.papernotes.org/NeurIPS2026/interpretability/improving_llm_final_representations_with_inter_layer_geometry/)
- [\[NeurIPS 2026\] CENDRe: Concept Extraction with Natural Domain Representations](https://en.papernotes.org/NeurIPS2026/interpretability/cendre_concept_extraction_with_natural_domain_representations/)
- [\[NeurIPS 2026\] Task Vector Geometry Underlies Dual Modes of Task Inference in Transformers](https://en.papernotes.org/NeurIPS2026/interpretability/task_vector_geometry_underlies_dual_modes_of_task_inference_in_transformers/)
- [\[NeurIPS 2026\] How are Linear Representations Learned? Exact Solutions to the Dynamics of Abstract Concept Acquisition](https://en.papernotes.org/NeurIPS2026/interpretability/how_are_linear_representations_learned_exact_solutions_to_the_dynamics_of_abstra/)

</div>

<!-- RELATED:END -->
