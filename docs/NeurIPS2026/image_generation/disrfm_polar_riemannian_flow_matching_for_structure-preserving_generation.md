---
title: >-
  [Paper Note] DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Generation
description: >-
  [NeurIPS 2026][Image Generation][Riemannian Flow Matching] DisRFM addresses structural degeneration and minimax instability in graph domain adaptation by combining Riemannian polar coordinate decomposition with metric-corrected flow matching.
tags:
  - NeurIPS 2026
  - Image Generation
  - Riemannian Flow Matching
  - Polar Coordinates
  - Graph Domain Adaptation
date: 2026-12-01
content_hash: 2602006560000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/) for clean math rendering, diagrams, and cross-venue search.

# DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00656](https://arxiv.org/abs/2602.00656)  
**Area**: Image Generation  
**Keywords**: Graph Domain Adaptation, Riemannian Flow Matching, Geodesic Polar Coordinates, Structure Preservation, Polar Disentanglement  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/](https://en.papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/)  

## TL;DR
DisRFM addresses structural degeneration and minimax optimization instability in graph domain adaptation by decomposing constant-curvature Riemannian embeddings into geodesic polar coordinates, regularizing radial scale and angular semantics, and replacing adversarial domain confusion with topology-conditioned polar flow matching along geodesic paths.

## Background & Motivation
Graph Domain Adaptation (GDA) aims to transfer a graph classifier trained on a labeled source domain to an unlabeled target domain under distribution shifts. Unlike standard covariate shift in Euclidean feature spaces, domain shifts in graphs frequently manifest simultaneously in semantic node attributes and non-Euclidean topological structures. Graphs across domains can exhibit substantial divergence in graph size, degree distributions, local motif patterns, density, and community organization. A dependable GDA model must align task-relevant semantic categories without erasing topology-sensitive variations that are critical for discriminative target prediction.

Prevailing GDA methodologies primarily map graphs into Euclidean latent spaces and employ domain-adversarial minimax training between an encoder and a domain discriminator to achieve domain-indistinguishable feature distributions. However, this conventional paradigm induces two fundamental failure modes under significant topological shift. First, Euclidean alignment causes "Structural Degeneration": because Euclidean coordinates conflate radial distance and angular direction within the same isotropic coordinates, enforcing domain confusion inadvertently suppresses label-predictive topological variations alongside domain discrepancy. Second, minimax adversarial games suffer from "Optimization Instability", frequently generating oscillatory or ill-conditioned gradients when encountering large structural shifts between source and target graphs.

These compounding bottlenecks highlight the core tension in graph domain adaptation: unconditional domain confusion forces cross-domain invariance at the expense of graph topological fidelity, whereas Euclidean spaces lack the inductive capacity to represent hierarchical or relational graph topologies without substantial distortion. To address this, domain adaptation must depart from global adversarial confusion and instead pursue continuous, geometry-respecting sample transport across semantically and topologically compatible subregions. **Core idea: project graph representations onto a constant-curvature Riemannian manifold parameterized by geodesic polar coordinates to separate radial topological scale from angular class semantics, regularizing endpoints via univariate Wasserstein and confidence-filtered angular alignment, while supervising continuous cross-domain transport via metric-corrected polar Riemannian flow matching.**

## Method

### Overall Architecture
The DisRFM architecture comprises three synergistic stages: manifold representation encoding, polar endpoint regularization, and topology-conditioned polar flow matching. Input graphs from source and target domains are first encoded via a constant-curvature Riemannian graph convolutional network (HGCN) onto a manifold $\mathcal{M}_c$ and mapped to the origin tangent space $T_{\mathbf{0}}\mathcal{M}_c$ to obtain geodesic polar coordinates $(r, \mathbf{u})$. At the trajectory endpoints, radial structural calibration aligns scale statistics via a 1D Wasserstein metric, while angular semantic alignment preserves class prototypes with confidence filtering and radial reliability weighting. For dynamic transport, source and target graphs are coupled through a class-conditioned Sinkhorn optimal transport formulation based on a normalized polar cost. A learned velocity field is then trained via metric-corrected Riemannian flow matching along analytic geodesics, jointly optimized with the source task cross-entropy loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source and Target Graphs<br/>G_S, G_T"] --> B["Riemannian Manifold Encoder HGCN<br/>Embed onto M_c & extract tangent polar (r, u)"]
    B --> C["Polar Endpoint Regularization<br/>1D Wasserstein radial calibration + masked angular alignment"]
    B --> D["Class-Conditioned Polar Coupling<br/>Sinkhorn coupling via normalized polar & confidence cost"]
    D --> E["Geodesic Polar Flow Matching<br/>Analytic geodesic interpolation & metric-corrected vector field regression"]
    C --> F["Joint Optimization Objective<br/>L_task + λ1 L_rad + λ2 L_ang + λ3 L_FM"]
    E --> F
```

### Key Designs

**1. Riemannian Polar Coordinate Decomposition & Endpoint Regularization: Disentangling Topological Scale from Semantic Direction**

Euclidean alignment conflates vector norm and orientation, leading to indiscriminate topological suppression during distribution alignment. DisRFM leverages the block-diagonal polar metric of a constant-curvature Riemannian manifold $\mathcal{M}_c$ on a geodesic normal ball:
$$ds^2 = dr^2 + S_c(r)^2 d\Omega^2, \quad S_c(r) = \begin{cases} \sin(\sqrt{c}r)/\sqrt{c}, & c>0 \\ r, & c=0 \\ \sinh(\sqrt{-c}r)/\sqrt{-c}, & c<0 \end{cases}$$
Mapping a graph representation $\mathbf{z} \in \mathcal{M}_c$ to the origin tangent space yields tangent vector $\mathbf{v} = \operatorname{Log}_{\mathbf{0}}^c(\mathbf{z})$, decomposed into geodesic radius $r = \|\mathbf{v}\|_{g_o}$ and normalized direction $\mathbf{u} = \mathbf{v}/\|\mathbf{v}\|_2$. The scalar radius $r$ serves as an operational proxy for graph structural scale and complexity. To calibrate target radial distribution to the source without structural collapse, DisRFM minimizes the 1D Wasserstein distance between sorted batch order statistics:
$$\mathcal{L}_{rad} = \frac{1}{B}\sum_{k=1}^B \left|\mathcal{R}_S[k] - \mathcal{R}_T[k]\right|$$
For the angular component $\mathbf{u}$, scale-normalized class prototypes $\mathbf{w}_k$ are aligned via cosine similarity. Unreliable target samples are screened out using indicator mask $M_i = \mathbb{I}(\max_k p(k|\mathbf{v}_T^{(i)}) > \zeta)$, while a soft radial reliability prior $\alpha_i = \exp(-\tau r_T^{(i)})$ downweights peripheral samples prone to confirmation bias:
$$\mathcal{L}_{ang} = \frac{\sum_{i=1}^B M_i \cdot \alpha_i \cdot \ell_{ce}(\gamma \cdot \mathbf{s}_i, \hat{y}_i)}{\sum_{i=1}^B M_i \cdot \alpha_i + \epsilon}$$
Crucially, Theorem 2 proves that pure radial and pure angular endpoint losses are first-order orthogonal under the polar Riemannian metric ($\langle \nabla_g \mathcal{L}_{rad}, \nabla_g \mathcal{L}_{ang} \rangle_g = 0$), preventing destructive gradient interference during multi-task adaptation.

**2. Class-Conditioned Stopped Polar Coupling: Establishing Reliable Cross-Domain Sample Pairs**

Before executing trajectory flow matching, source and target graphs must be coupled according to both semantic class compatibility and structural proximity. Within each class $y$, DisRFM constructs a normalized polar transport cost matrix:
$$C_{ij}^{(y)} = \widetilde{d}_{\mathcal{M}_c}(z_i^S, z_j^T)^2 + |\widetilde{r}_i^S - \widetilde{r}_j^T|^2 + \widetilde{d}_{\mathbb{S}}(u_i^S, u_j^T)^2 - \log(\rho_j + \epsilon)$$
where each component is z-score normalized within the class minibatch using stop-gradient statistics. This formulation balances manifold geodesic locality, radial topological matching, directional alignment, and pseudo-label confidence with equal unit weighting, removing hyperparameter tuning. The optimal entropic transport plan $\pi_y^\star$ is calculated via Sinkhorn iterations. In the backward pass, stop-gradient operator $\operatorname{sg}(\pi_B)$ is applied to the coupling matrix to eliminate destabilizing higher-order Sinkhorn gradient unrolling.

**3. Metric-Corrected Polar Flow Matching: Continuous Geodesic Velocity Regression**

To circumvent adversarial minimax oscillations, DisRFM employs continuous flow matching to guide domain transport along constant-speed geodesic interpolants. For coupled sample pairs $(\mathbf{z}_i^S, \mathbf{z}_j^T) \sim \operatorname{sg}(\pi_B)$, geodesic path $\mathbf{z}_t = \operatorname{Exp}_{\mathbf{z}_i^S}^c(t \operatorname{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$ exhibits analytic velocity $\xi_t$, decomposed into radial speed $\dot{r}_t$ and spherical angular velocity $\dot{u}_t$. A neural vector field $\mathbf{v}_\psi(\mathbf{z}_t, t) = a_\psi(\mathbf{z}_t, t)\partial_r + b_\psi(\mathbf{z}_t, t)$ is parameterized to predict these components, supervised by the unified curvature-weighted flow matching loss:
$$\mathcal{L}_{FM} = \mathbb{E}_{t, (\mathbf{z}_i^S, \mathbf{z}_j^T)}\left[ |a_\psi(\mathbf{z}_t, t) - \dot{r}_t|^2 + S_c(r_t)^2 \|b_\psi(\mathbf{z}_t, t) - \dot{u}_t\|_{\mathbb{S}}^2 \right]$$
By explicitly scaling the angular velocity regression error by the metric warping coefficient $S_c(r_t)^2$, the flow matching loss rigorously adheres to the Riemannian geometry, ensuring learned transport curves closely trace smooth manifold geodesics without trajectory distortion.

### Loss & Training
The framework is optimized end-to-end via a composite objective:
$$\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_1 \mathcal{L}_{rad} + \lambda_2 \mathcal{L}_{ang} + \lambda_3 \mathcal{L}_{FM}$$
where $\mathcal{L}_{task}$ is the standard cross-entropy loss computed on labeled source samples in the tangent space. Default hyperparameters across benchmark datasets are set to $\lambda_1 = \lambda_2 = \lambda_3 = 0.1$, curvature $c = -1.0$ (hyperbolic manifold $\mathbb{H}^n$), pseudo-label threshold $\zeta = 0.7$, and learning rate $1\times 10^{-4}$ with the Adam optimizer over a 3-layer HGCN backbone with GIN message passing.

## Key Experimental Results

### Main Results
DisRFM is evaluated against graph kernel methods, standard Euclidean GNNs, manifold-based GNNs, Euclidean GDA models, and manifold GDA models across node density, edge density, and feature distribution shifts. Table 1 reports classification accuracy (%) on Mutagenicity (topological shift) and six benchmark molecular/protein datasets (feature shift).

| Category | Method | Node Shift M0→M1 | Node Shift M0→M3 | Edge Shift M0→M1 | Edge Shift M0→M3 | Feature Shift P→D | Feature Shift B→BM |
|---|---|---|---|---|---|---|---|
| Graph Kernel | WL subtree | 34.3 | 52.7 | 34.4 | 52.7 | 43.0 | 51.3 |
| Standard GNN | GCN | 64.1±1.4 | 56.9±2.1 | 66.3±1.7 | 56.0±1.4 | 48.9±2.0 | 48.7±2.0 |
| Standard GNN | GIN | 66.5±2.1 | 53.7±1.7 | 67.1±1.7 | 55.4±1.9 | 57.3±2.2 | 49.9±2.4 |
| Euclidean GDA | DEAL | 77.1±0.9 | 60.3±1.1 | 76.6±1.6 | 60.2±2.1 | 61.7±2.0 | 52.4±2.9 |
| Euclidean GDA | SGDA | 77.5±0.6 | 65.5±0.8 | 75.9±1.6 | 64.4±0.4 | 48.3±2.0 | 50.3±2.1 |
| Euclidean GDA | GAA | 79.3±1.2 | 65.6±1.3 | 77.5±1.2 | 66.5±1.3 | 62.4±0.6 | 57.2±3.3 |
| Manifold GDA | GeoAdapt | 76.9±1.5 | 60.1±1.3 | 75.5±1.2 | 60.5±0.6 | 63.1±1.2 | 57.5±2.7 |
| Ours | DisRFM-$\mathbb{E}^n$ | 79.4±0.7 | 65.2±0.2 | 77.6±0.4 | 66.1±0.3 | 61.9±1.0 | 56.8±2.4 |
| Ours | DisRFM-$\mathbb{S}^n$ | 79.7±0.7 | 65.9±0.9 | 78.0±0.5 | 68.2±1.0 | **63.8±1.2** | 57.5±1.8 |
| Ours | DisRFM-$\mathbb{H}^n$ | **79.8±0.8** | **66.7±0.8** | **78.3±0.7** | **67.7±0.9** | 63.3±1.3 | **58.0±1.9** |

### Ablation Study
To verify the individual contributions of polar disentanglement, endpoint constraints, and flow matching transport, ablation studies were conducted on the Mutagenicity dataset across directional shift pairs.

| Model Variant | M0→M1 | M1→M0 | M0→M2 | M2→M0 | M0→M3 | M3→M0 | Description |
|---|---|---|---|---|---|---|---|
| DisRFM (Full) | **78.3** | **76.3** | **71.3** | **76.1** | **67.7** | **69.2** | Full model with hyperbolic polar flow matching |
| w/o FM | 76.2 | 73.6 | 69.6 | 74.0 | 65.3 | 66.2 | Removes continuous flow-based transport |
| w/o RA | 76.9 | 74.4 | 70.7 | 73.9 | 66.1 | 67.1 | Removes 1D Wasserstein radial alignment |
| w/o AA | 76.4 | 74.0 | 70.2 | 73.5 | 65.7 | 66.0 | Removes confidence-gated angular alignment |
| w/o PE | 75.9 | 72.9 | 69.0 | 72.5 | 64.6 | 64.8 | Fully disables polar coordinate disentanglement |

### Key Findings
- **Crucial Role of Polar Disentanglement**: Completely omitting polar coordinate disentanglement (`w/o PE`) leads to the sharpest performance collapse across all transfer tasks (e.g., a drop of 3.1% on M0→M3), underscoring that indiscriminate isotropic alignment damages label-critical graph topology.
- **Curvature Inductive Bias**: The hyperbolic variant DisRFM-$\mathbb{H}^n$ achieves the highest mean accuracy in 8 out of 12 benchmark transfer scenarios, confirming the natural capacity of negative curvature spaces to accommodate hierarchical graph topologies without coordinate overcrowding.
- **Counterfactual Latent Interventions**: In operational disentanglement probes, scaling radius $r$ from 0.5 to 2.0 while keeping angle $\mathbf{u}$ fixed produces a monotonic increase in predicted node count from 30.77 to 32.67 while leaving semantic class probabilities invariant (fixed at 68.52%). Conversely, interpolating angle $\mathbf{u}$ while freezing radius flips predicted class labels smoothly while keeping predicted structural metrics constant at 31.45.

## Highlights & Insights
- **Operational Polar Disentanglement of Non-Euclidean Graphs**: Rather than asserting unprovable global identifiability, DisRFM establishes an operational coordinate bias that isolates topology-sensitive scale into geodesic radius $r$ and semantic class margins into angle $\mathbf{u}$.
- **Replacement of Adversarial Minimax with Geodesic Flow Matching**: By reformulating domain transfer as metric-corrected velocity regression along geodesic interpolants, DisRFM eliminates adversarial gradient oscillations and stabilizes training.
- **Comprehensive Theoretical Guarantees**: Formalizes the total-variation lower bound of classification failure under unconditional domain confusion (Theorem 1), proves first-order gradient orthogonality between polar endpoint objectives (Theorem 2), and establishes finite-sample target risk bounds governed by transport flow error (Theorem 6).

## Limitations & Future Work
- **Fixed Global Curvature**: The current framework assumes a homogeneous, globally constant manifold curvature $c$, which cannot dynamically adapt to local subgraphs possessing heterogeneous topological densities.
- **Origin-Dependent Coordinate Reference**: Geodesic polar decomposition depends on the selection of origin $o$; systematic global drift in graph embeddings could perturb radial and angular interpretations.
- **Future Directions**: Exploring data-driven local curvature estimation, mixed-curvature product manifolds, and extending polar Riemannian flow matching to graph-to-graph generative modeling.

## Related Work & Insights
- **vs Euclidean Adversarial GDA (DEAL, GAA)**: Euclidean methods enforce unconstrained minimax domain confusion, which erodes structural topology and induces optimization instabilities. DisRFM maps data onto curved manifolds and performs class-consistent transport along geodesics.
- **vs Manifold Domain Adaptation (GeoAdapt, GOTDA)**: Prior manifold adaptation baselines focus primarily on static subspace moment matching on Grassmann or Siegel spaces. DisRFM is the first to integrate dynamic Riemannian flow matching with polar geometric regularization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of geodesic polar decomposition and Riemannian flow matching to graph domain transfer.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive benchmarks across node/edge density and feature shifts, paired with counterfactual latent interventions and trajectory ODE diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation, mathematically rigorous proofs, and coherent narrative from motivation to empirical validation.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational geometric transport paradigm for non-Euclidean graph representation learning under domain shift.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning Domain Trajectories with Flow Matching for Gradual Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/learning_domain_trajectories_with_flow_matching_for_gradual_domain_adaptation/)
- [\[NeurIPS 2026\] Total Variation Rates for Riemannian Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/total_variation_rates_for_riemannian_flow_matching/)
- [\[NeurIPS 2026\] Flowette: Flow Matching with Graphette Priors for Graph Generation](https://en.papernotes.org/NeurIPS2026/image_generation/flowette_flow_matching_with_graphette_priors_for_graph_generation/)
- [\[NeurIPS 2026\] Balancing Frequencies and Pixels in Flow Matching](balancing_frequencies_and_pixels_in_flow_matching.md)
- [\[NeurIPS 2026\] Contextual Flow Matching: Adaptive Step Selection in Flow Models](https://en.papernotes.org/NeurIPS2026/image_generation/contextual_flow_matching_adaptive_step_selection_in_flow_models/)

</div>

<!-- RELATED:END -->
