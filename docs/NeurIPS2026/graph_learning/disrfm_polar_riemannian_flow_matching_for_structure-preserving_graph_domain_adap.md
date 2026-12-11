---
title: >-
  [Paper Note] DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation
description: >-
  [NeurIPS 2026][Image Generation][Graph Domain Adaptation] Resolves structural degeneration and minimax instability in graph domain adaptation via geodesic polar coordinates and topology-conditioned Riemannian flow matching.
tags:
  - Graph Learning
  - Image Generation
  - Graph Domain Adaptation
  - Riemannian Manifold
  - Flow Matching
date: 2026-10-28
content_hash: 2f588d5bfab5cd86
---

# DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00656](https://arxiv.org/abs/2602.00656)  
**OpenReview**: [https://openreview.net/forum?id=mhAWnLhyoC](https://openreview.net/forum?id=mhAWnLhyoC)  
**Code**: [https://github.com/YingxuWang/DisRFM](https://github.com/YingxuWang/DisRFM)  
**Area**: Graph Learning  
**Keywords**: Graph Domain Adaptation, Riemannian Manifolds, Polar Flow Matching, Structure Preserving, Distribution Shift

## TL;DR
Addressing structural degeneration and minimax training instability in Euclidean adversarial graph domain adaptation, DisRFM disentangles radial topological scales from angular class semantics on constant-curvature manifolds and achieves structure-preserving transport via topology-conditioned Riemannian flow matching.

## Background & Motivation
Graph Domain Adaptation (GDA) aims to transfer classifiers trained on a labeled source graph domain to an unlabeled target domain under distribution shifts. Unlike standard computer vision or tabular domain shifts, graph discrepancies are inherently multifaceted: variations span both task semantic features and topological structures, including graph sizes, degree profiles, motifs, graph density, and community partitions. A dependable GDA model must reliably align cross-domain task semantics without erasing label-relevant topological cues that are essential for accurate target prediction.

However, prevailing GDA methods predominantly rely on Euclidean latent space adversarial alignment, driving source and target embeddings to become domain-indistinguishable through a minimax game. This paradigm faces two fundamental limitations under substantial structural shifts: First, **Structural Degeneration**, where Euclidean isotropic metrics conflate radial scales and angular directions. When graph topology correlates with domain variables, enforcing unconditional domain confusion indiscriminately strips away topology-sensitive variations alongside domain discrepancies, causing post-alignment structural probe accuracy to collapse. Second, **Optimization Instability**, as adversarial minimax games over complex non-Euclidean graph spaces yield oscillatory gradients and ill-conditioned dynamics, impeding stable training convergence.

Constant-curvature Riemannian manifolds provide natural inductive biases for non-Euclidean, relational, and hierarchical graph structures. By constructing geodesic polar coordinates at the manifold origin, the geodesic radius serves as a compact scalar proxy for topological scales, while normalized tangent directions capture scale-free semantic orientations. The core idea of this paper is to **replace unconstrained Euclidean adversarial confusion with geometry-aware manifold transport: calibrating radial scales via univariate Wasserstein alignment and matching angular semantics with confidence-filtered pseudo-labels, while learning a metric-corrected polar Riemannian flow matching field along class-compatible geodesics.**

## Method

### Overall Architecture
DisRFM operates on a constant-curvature manifold $\mathcal{M}_c$ (where curvature $c \in \mathbb{R}$ spans hyperbolic space $c < 0$, spherical space $c > 0$, and Euclidean space $c = 0$). Graph representations obtained via manifold GNNs are mapped to the origin tangent space via logarithmic mapping and decomposed into geodesic polar coordinates. The pipeline comprises two coordinated components: (1) **Polar Endpoint Regularization**, which matches target radial distributions to source distributions via 1D Wasserstein sorting while aligning angular class directions using confidence-screened and radius-weighted pseudo-labeling; and (2) **Topology-Conditioned Polar Flow Matching**, which pairs source and target samples using an entropic optimal transport plan over normalized polar costs and trains a continuous velocity regression network along constant-speed geodesic interpolants.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Graphs G_S and G_T"] --> B["Manifold GNN Encoder<br/>Projection onto Manifold M_c"]
    B --> C["Origin Geodesic Polar Decomposition<br/>Radius r (Topology Scale) + Angle u (Class Direction)"]
    C --> D["Radial Structural Calibration<br/>1D Wasserstein Order Alignment"]
    C --> E["Angular Semantic Alignment<br/>Confidence & Radius-Weighted Cross-Entropy"]
    D --> F["Stopped Polar Optimal Transport Coupling<br/>Multi-objective Cost: Metric / Radial / Angular / Confidence"]
    E --> F
    F --> G["Metric-Corrected Polar Flow Regression<br/>Geodesic Velocity Field Matching"]
    G --> H["Target Domain Graph Classification"]
```

### Key Designs

**1. Polar Endpoint Regularization: Disentangling Topological Scales and Semantic Directions**
To prevent isotropic Euclidean alignment from stripping graph topology, DisRFM projects graph manifold embeddings $\mathbf{z} \in \mathcal{M}_c$ into the origin tangent space $T_0\mathcal{M}_c$ as $\mathbf{v} = \text{Log}_0^c(\mathbf{z})$, decomposing it into geodesic radius $r = \|\mathbf{v}\|_{g_o}$ and normalized direction $\mathbf{u} = \mathbf{v} / \|\mathbf{v}\|_2$. Under the constant-curvature polar metric $ds^2 = dr^2 + S_c(r)^2 d\Omega^2$, pure radial and angular endpoint losses are first-order orthogonal ($\langle \nabla_g \mathcal{L}_{rad}, \nabla_g \mathcal{L}_{ang} \rangle_g = 0$), preventing cross-objective gradient conflict. Radial calibration aligns target order statistics with the source via univariate Wasserstein distance:
$$
\mathcal{L}_{rad} = \frac{1}{B}\sum_{k=1}^B \left|\mathcal{R}_S[k] - \mathcal{R}_T[k]\right|
$$
This regularizer maintains topology-sensitive scale diversity without forcing all structural nuances into the scalar radius. Meanwhile, angular alignment evaluates cosine similarity against source classifier prototypes and incorporates a prediction confidence mask $M_i = \mathbb{I}(\max_k p(k|\mathbf{v}_T^{(i)}) > \zeta)$ alongside a radial reliability weight $\alpha_i = \exp(-\tau r_T^{(i)})$ to suppress noisy pseudo-labels and off-manifold edge samples:
$$
\mathcal{L}_{ang} = \frac{\sum_{i=1}^B M_i \cdot \alpha_i \cdot \ell_{ce}(\gamma \cdot \mathbf{s}_i, \hat{y}_i)}{\sum_{i=1}^B M_i \cdot \alpha_i + \epsilon}
$$

**2. Stopped Polar Optimal Transport Coupling: Class- and Topology-Compatible Pairing**
To bypass adversarial instability, DisRFM couples source and target graphs into structurally and semantically compatible pairs rather than enforcing global domain confusion. For pairs belonging to the same pseudo-label category $y$, an entropic transport cost matrix is defined:
$$
C_{ij}^{(y)} = \widetilde{d}_{\mathcal{M}_c}(z_i^S, z_j^T)^2 + \left|\widetilde{r}_i^S - \widetilde{r}_j^T\right|^2 + \widetilde{d}_{\mathbb{S}}(u_i^S, u_j^T)^2 - \log(\rho_j + \epsilon)
$$
where each component is z-score normalized within the class minibatch to penalize geodesic separation, structural scale mismatch, and angular disagreement, while prioritizing confident target samples. The resulting optimal coupling $\pi_y^\star$ is normalized across classes to obtain $\pi_B$, and passed through a stop-gradient operator $\operatorname{sg}(\pi_B)$. This decouples optimal transport matching from backward gradient computation, avoiding ill-conditioned Sinkhorn derivatives while providing principled geodesic endpoints.

**3. Metric-Corrected Polar Flow Regression: Curvature-Aware Continuous Transport**
Given coupled pairs $(\mathbf{z}_i^S, \mathbf{z}_j^T) \sim \operatorname{sg}(\pi_B)$, DisRFM builds constant-speed geodesic interpolants $\mathbf{z}_t = \text{Exp}_{\mathbf{z}_i^S}^c(t \cdot \text{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$ for $t \sim \mathcal{U}[0,1]$. Using parallel transport, the analytic tangent velocity $\xi_t = P_{\mathbf{z}_i^S \to \mathbf{z}_t}^c(\text{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$ is projected into scalar radial speed $\dot{r}_t$ and spherical angular velocity $\dot{u}_t \in T_{u_t}\mathbb{S}^{d-1}$. A neural vector field $\mathbf{v}_\psi = a_\psi \partial_r + b_\psi$ is trained under a unified Riemannian velocity matching objective incorporating the metric warping factor $S_c(r_t)^2$:
$$
\mathcal{L}_{FM} = \mathbb{E}_{t, (\mathbf{z}_i^S, \mathbf{z}_j^T)}\left[|a_\psi(\mathbf{z}_t, t) - \dot{r}_t|^2 + S_c(r_t)^2 \|b_\psi(\mathbf{z}_t, t) - \dot{u}_t\|_{\mathbb{S}}^2\right]
$$
This loss penalizes velocity discrepancy directly through the intrinsic curvature geometry, transforming domain adaptation into a stable, non-adversarial regression problem along Riemannian geodesics.

### Loss & Training
The overall learning objective unifies source supervised classification with geometric transport regularizations:
$$
\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_1 \mathcal{L}_{rad} + \lambda_2 \mathcal{L}_{ang} + \lambda_3 \mathcal{L}_{FM}
$$
where $\mathcal{L}_{task}$ is the supervised cross-entropy on labeled source graphs computed in the tangent space. Hyperparameter sensitivity analysis confirms default settings of curvature $c = -1.0$ (hyperbolic manifold) and balance weights $\lambda_1 = 0.1, \lambda_2 = 0.1, \lambda_3 = 0.1$. The entire framework is optimized with standard mini-batch SGD without costly bi-level minimax loops or continuous ODE integration during training.

## Key Experimental Results

### Main Results
DisRFM is evaluated across two domain shift regimes: structural shifts (node density and edge density partitions on Mutagenicity) and feature distribution shifts across 6 biochemistry benchmarks (DD, PROTEINS, BZR, BZR_MD, COX2, COX2_MD). Baselines include graph kernels (WL subtree, PathNN), spatial GNNs (GCN, GIN, CIN, GMT), manifold GNNs (dDGM, RieGrace, ProGDM, D-GCN), and specialized GDA models (DEAL, SGDA, GAA, TDSS, GeoAdapt, MASH).

| Transfer Task | Shift Category | DisRFM-$\mathbb{H}^n$ (Ours Hyperbolic) | Prev. SOTA (GAA / GeoAdapt) | Gain |
|---|---|---|---|---|
| Mutagenicity ($M_0 \to M_1$) | Node Density Shift | **79.8 ± 0.8%** | 79.3 ± 1.2% (GAA) | +0.5% |
| Mutagenicity ($M_0 \to M_2$) | Node Density Shift | **71.7 ± 0.7%** | 71.2 ± 0.7% (GAA) | +0.5% |
| Mutagenicity ($M_0 \to M_3$) | Node Density Shift | **66.7 ± 0.8%** | 65.6 ± 1.3% (GAA) | +1.1% |
| Mutagenicity ($M_0 \to M_1$) | Edge Density Shift | **78.3 ± 0.7%** | 77.5 ± 1.2% (GAA) | +0.8% |
| Mutagenicity ($M_0 \to M_2$) | Edge Density Shift | **71.3 ± 0.4%** | 70.0 ± 1.2% (GAA) | +1.3% |
| Mutagenicity ($M_0 \to M_3$) | Edge Density Shift | **67.7 ± 0.9%** | 66.5 ± 1.3% (GAA) | +1.2% |
| PROTEINS $\to$ DD ($P \to D$) | Feature Shift | 63.3 ± 1.3% | **63.1 ± 1.2% (GeoAdapt)** / 63.8% (Spherical) | +0.7% |
| DD $\to$ PROTEINS ($D \to P$) | Feature Shift | **64.4 ± 1.6%** | 64.2 ± 2.4% (MASH) | +0.2% |
| COX2 $\to$ COX2_MD ($C \to CM$) | Feature Shift | 58.3 ± 2.2% | 59.4 ± 1.8% (GAA) / **59.7% (Spherical)** | +0.3% |
| COX2_MD $\to$ COX2 ($CM \to C$) | Feature Shift | **79.0 ± 2.5%** | 78.4 ± 1.2% (GAA) | +0.6% |
| BZR $\to$ BZR_MD ($B \to BM$) | Feature Shift | **58.0 ± 1.9%** | 57.5 ± 2.7% (GeoAdapt) | +0.5% |
| BZR_MD $\to$ BZR ($BM \to B$) | Feature Shift | **79.4 ± 1.7%** | 78.9 ± 2.6% (GOTDA) | +0.5% |

### Ablation Study
Ablations on Mutagenicity evaluate the contributions of the individual modules: full DisRFM, without flow matching (w/o FM), without radial alignment (w/o RA), without angular alignment (w/o AA), and without polar disentanglement entirely (w/o PE).

| Config | $M_0 \to M_1$ | $M_1 \to M_0$ | $M_0 \to M_2$ | $M_2 \to M_0$ | $M_0 \to M_3$ | Note |
|---|---|---|---|---|---|---|
| **DisRFM (Full model)** | **78.3** | **76.3** | **71.3** | **76.1** | **67.7** | Full polar geometry & Riemannian flow |
| w/o FM (no flow matching) | 76.2 | 73.6 | 69.6 | 74.0 | 65.3 | Loss of continuous geodesic velocity guidance (-2.1~2.4%) |
| w/o RA (no radial alignment) | 76.9 | 74.4 | 70.7 | 73.9 | 66.1 | Loss of topological scale matching (-0.6~2.2%) |
| w/o AA (no angular alignment) | 76.4 | 74.0 | 70.2 | 73.5 | 65.7 | Loss of prototype direction alignment (-1.1~2.6%) |
| w/o PE (no polar disentangle) | 75.9 | 72.9 | 69.0 | 72.5 | 64.6 | Entangled representations cause sharpest drop (-2.4~3.6%) |

### Key Findings
- **Polar disentanglement is essential against structural degeneration**: Disabling polar disentanglement (w/o PE) causes the most severe performance collapse across all transfer tasks, proving that isolating radial topological scales from angular semantic directions is critical to preventing negative transfer.
- **Continuous flow matching outperforms static matching**: Omitting the Riemannian flow matching loss (w/o FM) leads to substantial degradation, verifying that smooth vector field transport provides more reliable trajectory guidance than static pointwise penalties.
- **Hyperbolic geometry shines under severe structural shifts**: The hyperbolic variant DisRFM-$\mathbb{H}^n$ achieves the highest accuracy in 8 out of 12 benchmarks, particularly when large node and edge density shifts induce hierarchical divergence.

## Highlights & Insights
- **Theoretical lower bound on domain confusion risk**: Through total variation analysis, the paper proves that whenever topology correlates with domain indicators, enforcing domain indistinguishability forces label conditional divergence toward zero, formalizing the exact failure mode of adversarial GDA.
- **First-order metric orthogonality**: Demonstrating that pure radial and pure angular objectives have orthogonal Riemannian gradients provides theoretical backing for independent coordinate-wise regularization without conflicting gradients.
- **Stopped-gradient optimal transport pairing**: Bypassing backpropagation through Sinkhorn iterations eliminates numerical gradient oscillations while providing optimal class-conditional pairing for flow matching.

## Limitations & Future Work
- **Static global curvature constraint**: The framework assumes a fixed global manifold curvature ($c = -1.0$), which may struggle with complex real-world graphs exhibiting heterogeneous local geometries (e.g., coexisting hyperbolic hierarchies and spherical cycles).
- **Sensitivity to pseudo-label confidence thresholds**: Optimal transport filtering depends on manual confidence thresholds ($\zeta$) and radial decay factors ($\tau$), which may require delicate tuning on heavily noisy target domains.
- **Future directions**: Exploring data-adaptive learned curvature manifolds and extending polar flow matching to heterophilic graphs and generative graph editing tasks.

## Related Work & Insights
- **vs DEAL / SGDA / GAA (Euclidean GDA)**: Prior Euclidean GDA relies on adversarial minimax games that indiscriminately suppress topology alongside domain variance; DisRFM uses polar decomposition to retain topological diversity while transporting samples via stable velocity regression.
- **vs GeoAdapt / MASH (Manifold GDA)**: Existing manifold adaptation models align moments or subspaces without polar scale-direction decomposition or continuous dynamic transport; DisRFM establishes continuous geodesic trajectories via metric-corrected flow matching.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to introduce geodesic polar decomposition and Riemannian flow matching to graph domain adaptation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across node density, edge density, and feature shifts with 16 baselines, rigorous ablations, and geometric visualizations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation and elegant theoretical grounding from total variation bounds to Gronwall stability.
- Value: ⭐⭐⭐⭐⭐ Delivers a robust methodology for geometry-aware domain adaptation and structure-preserving graph representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Flowette: Flow Matching with Graphette Priors for Graph Generation](https://en.papernotes.org/NeurIPS2026/graph_learning/flowette_flow_matching_with_graphette_priors_for_graph_generation/)
- [\[ICLR 2026\] Topological Flow Matching](../../ICLR2026/graph_learning/topological_flow_matching.md)
- [\[ICLR 2026\] Bures-Wasserstein Flow Matching for Graph Generation](../../ICLR2026/graph_learning/bures-wasserstein_flow_matching_for_graph_generation.md)
- [\[ICLR 2026\] Multi-Domain Riemannian Graph Gluing for Building Graph Foundation Models](../../ICLR2026/graph_learning/multi-domain_riemannian_graph_gluing_for_building_graph_foundation_models.md)
- [\[ICLR 2026\] SAGA: Structural Aggregation Guided Alignment with Dynamic View and Neighborhood Order Selection for Multiview Graph Domain Adaptation](../../ICLR2026/graph_learning/saga_structural_aggregation_guided_alignment_with_dynamic_view_and_neighborhood_.md)

</div>

<!-- RELATED:END -->
