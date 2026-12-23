---
title: >-
  [Paper Note] Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds
distinctions: [Best Paper, Oral]
description: >-
  [NeurIPS 2026][Interpretability][Neural Representation Similarity] This paper introduces Metric Similarity Analysis (MSA), a Riemannian framework that compares the intrinsic geometry of neural representations using pullback metrics, the Fisher-Rao metric, and a bounded generalized eigenvalue spectral ratio distance across feedforward networks, nonlinear dynamical systems, and diffusion models.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Neural Representation Similarity"
  - "Riemannian Geometry"
  - "Intrinsic Geometry"
  - "Pullback Metric"
  - "Spectral Ratio"
date: 2026-12-19
content_hash: 5a1a1a798e7d57c4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/) for clean math rendering, diagrams, and cross-venue search.

# Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28764](https://arxiv.org/abs/2603.28764)  
**OpenReview**: [https://openreview.net/forum?id=evbVz4WWXN](https://openreview.net/forum?id=evbVz4WWXN)  
**Paper**: [https://arxiv.org/abs/2603.28764](https://arxiv.org/abs/2603.28764)  
**Area**: Interpretability  
**Keywords**: Neural Representation Similarity, Riemannian Geometry, Intrinsic Geometry, Pullback Metric, Spectral Ratio  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/](https://en.papernotes.org/NeurIPS2026/interpretability/geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/)  

## TL;DR
This paper introduces Metric Similarity Analysis (MSA), a Riemannian framework that compares the intrinsic geometry of neural representations via pullback metrics, the Fisher-Rao information metric, and a bounded generalized eigenvalue spectral ratio distance, cleanly separating underlying computational mechanisms across rich/lazy MLPs, RNN/SSM dynamical systems, and StableDiffusionXL where extrinsic measures fail.

## Background & Motivation
Comparing hidden-layer representations across neural networks is a central pillar of mechanistic interpretability. Even when two networks achieve comparable task accuracy, subtle shifts in initialization variance, architecture, or learning regime (such as rich feature learning versus lazy kernel learning) can induce distinct internal representations that govern generalization. Conventional similarity measures—including linear regression, Procrustes analysis, Centered Kernel Alignment (CKA), Canonical Correlation Analysis (CCA), and Representational Similarity Analysis (RSA)—evaluate activations over a finite set of inputs and compare the resulting point clouds as they are embedded in ambient state space.

Focusing solely on this extrinsic state-space geometry ignores the manifold hypothesis: the principle that data lie on an intrinsically low-dimensional manifold progressively warped by successive network layers or nonlinear dynamics. Extrinsic embeddings and intrinsic manifold geometry can diverge sharply. A two-dimensional sheet embedded as a flat plane or rolled into a Swiss roll has identical pairwise geodesic distances and local angles along the manifold, yet Procrustes and RSA report large dissimilarity; conversely, networks executing fundamentally different computations can exhibit nearly indistinguishable global state-space point-cloud envelopes while imposing radically different local geometric warps on the underlying manifold.

To disentangle true computational geometry from ambient embedding artifacts and discrete sampling noise, one must compare the intrinsic Riemannian geometries induced by the network mappings themselves. **Core idea: characterize local hidden-layer warping via the differential pullback metric (and its probabilistic counterpart, the Fisher-Rao information metric), compare symmetric positive definite metric tensors pointwise through a bounded generalized eigenvalue spectral ratio pseudodistance, and integrate over the manifold volume to obtain MSA—a metric similarity framework invariant to both state-space rotations and local coordinate choices.**

## Method

### Overall Architecture
MSA models a neural network as a smooth mapping from an $m$-dimensional input manifold $\mathcal{M}$ into hidden-layer activation space, $\mathcal{M} \xrightarrow{\psi} \mathbb{R}^{n_{\mathrm{in}}} \xrightarrow{\varphi} \mathbb{R}^{n} \xrightarrow{\zeta} \mathbb{R}^{n_{\mathrm{out}}}$, comparing networks directly through the Riemannian metric tensor fields they induce rather than finite state-space point clouds. The pipeline proceeds through four core stages: for static feedforward networks it performs **Pullback Metric Construction**, while for temporal and probabilistic models it applies **Dynamical & Statistical Extensions** to form input-time pullback metrics or Fisher-Rao information metrics; pointwise symmetric positive definite (SPD) tensors from two models are then compared via the **Generalized Eigenvalue Spectral Ratio**; finally, **Manifold Integration & Invariance** aggregates local distances across the manifold volume form to produce a bounded intrinsic similarity $1 - d_{\mathrm{MSA}} \in [0, 1]$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Manifold M<br/>Data or parameter manifold"] -->|Static feedforward| B["Pullback Metric Construction<br/>Pushforward Jacobian yields G(p)"]
    A -->|Dynamical or generative| C["Dynamical & Statistical Extensions<br/>Input-time pullback or Fisher-Rao"]
    B --> D["Generalized Eigenvalue Spectral Ratio<br/>Extremal ratio yields bounded d_SR"]
    C --> D
    D --> E["Manifold Integration & Invariance<br/>Volume normalization, dual invariance"]
    E --> F["Intrinsic Similarity<br/>1 - d_MSA in [0, 1]"]
```

### Key Designs

**1. Pullback Metric Construction: Isolating Intrinsic Warping via Pushforward Jacobians**

Standard point-cloud metrics treat activations as discrete vectors in Euclidean ambient space and therefore conflate intrinsic manifold distortion with arbitrary extrinsic bending. MSA instead adopts the pullback metric from Riemannian geometry to capture how $\varphi \circ \psi$ warps $\mathcal{M}$ locally. At any point $p \in \mathcal{M}$, the differential pushforward $(\varphi \circ \psi)_*$ maps tangent vectors in $T_p\mathcal{M}$ into hidden state space $\mathbb{R}^n$, where their standard Euclidean dot product is pulled back as the inner product on $T_p\mathcal{M}$. This equips $\mathcal{M}$ with the exact intrinsic geometry of its hidden-layer image while factoring out the ambient embedding entirely.

In local manifold coordinates, the pushforward is represented by the Jacobian $J(p) \in \mathbb{R}^{n \times m}$ of $\varphi \circ \psi$ at $p$, yielding the local pullback metric matrix:

$$G(p) = J(p)^\top J(p) \in \mathbb{R}^{m \times m}$$

Whenever the pushforward is injective (so the representational manifold is an immersion), $G(p)$ is strictly symmetric positive definite (SPD). Because $G(p)$ encodes all directional stretching, compression, and shearing around $p$, comparing two networks $\varphi^1$ and $\varphi^2$ reduces to comparing their SPD metric fields $G^{\varphi^1}(p)$ and $G^{\varphi^2}(p)$ across $\mathcal{M}$.

**2. Dynamical & Statistical Extensions: Unifying Nonlinear Flows and Diffusion Models**

A static pullback metric alone does not capture how recurrent architectures warp manifolds across time or how generative models shape families of probability distributions. For nonlinear dynamical systems such as RNNs and structured SSMs, the authors append time $t$ as an explicit manifold coordinate—expanding a 2D input manifold (such as the working-memory torus $\mathcal{M} = \mathbb{T}^2 = \mathbb{S}^1 \times \mathbb{S}^1$) into a 3D input-time manifold $\mathcal{M}'$ with $3 \times 3$ pullback metrics. This jointly compares representational geometry and temporal dynamics across architectures, and also supports within-model comparisons across distinct timepoints $t$ and $t'$.

For probabilistic generative and latent diffusion models, $\mathcal{M}$ becomes a statistical manifold whose points $\boldsymbol{\pi} \in \mathcal{M}$ (such as conditional text embeddings) parameterize generative densities $p_{\boldsymbol{\pi}}(\mathbf{x})$. For a fixed sample $\mathbf{x}$, the log-likelihood map $\boldsymbol{\pi} \mapsto \log p_{\boldsymbol{\pi}}(\mathbf{x})$ induces the local pullback $J_p(\boldsymbol{\pi})^\top J_p(\boldsymbol{\pi})$ with $J_p(\boldsymbol{\pi}) = (\nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x}))^\top$; taking the expectation over $\mathbf{x} \sim p_{\boldsymbol{\pi}}$ recovers the Fisher-Rao information metric (Fisher information matrix):

$$F(\boldsymbol{\pi}) = \mathbb{E}_{\mathbf{x} \sim p_{\boldsymbol{\pi}}}\left[\nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x}) \otimes \nabla_{\boldsymbol{\pi}} \log p_{\boldsymbol{\pi}}(\mathbf{x})\right] \in \mathbb{R}^{m \times m}$$

Since $F(\boldsymbol{\pi})$ is likewise an SPD tensor field over $\mathcal{M}$, it plugs directly into the exact same spectral-ratio comparison and manifold integration pipeline to track the information geometry of backward SDE probability flows.

**3. Generalized Eigenvalue Spectral Ratio: A Bounded Pseudodistance on the SPD Cone**

Comparing two SPD metric tensors $G, G' \in \mathbb{R}^{m \times m}$ on the SPD cone requires choosing a matrix distance. Although the classical Affine-Invariant Riemannian Metric (AIRM) is mathematically natural (and can optionally replace the local distance inside MSA), it is unbounded and does not directly produce normalized similarities in $[0, 1]$. The authors therefore propose the Spectral Ratio (SR) distance via the generalized eigenvalue equation $G\mathbf{v}_i = \lambda_i G'\mathbf{v}_i$ with positive eigenvalues ordered $\lambda_1 \ge \dots \ge \lambda_m > 0$:

$$d_{\mathrm{SR}}(G, G') = 1 - \sqrt{\frac{\lambda_m}{\lambda_1}} \in [0, 1]$$

Geometrically, $\lambda_m / \lambda_1$ quantifies the extremal anisotropy between how $G$ and $G'$ stretch tangent directions: identical metrics (or scalar multiples) yield $d_{\mathrm{SR}} = 0$ and similarity $1 - d_{\mathrm{SR}} = 1$, whereas mismatched ranks collapse similarity to $0$. Using left-multiplication invariance under $(G')^{-1}$ and Rayleigh quotient bounds (Appendix A1), the authors prove that $d_{\mathrm{SR}}$ satisfies separation, symmetry, and the triangle inequality (Proposition 2.2), forming a bounded pseudodistance over the SPD cone.

**4. Manifold Integration & Invariance: Global Normalization with Dual Geometric Invariance**

To compare two representations globally over the entire input manifold $\mathcal{M}$, MSA integrates the pointwise spectral ratio against the reference volume form $\mathrm{dvol}_g$ normalized by the manifold volume $\mathrm{Vol}_g(\mathcal{M})$:

$$d_{\mathrm{MSA}}(\varphi^1, \varphi^2) = \frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int_{\mathcal{M}} d_{\mathrm{SR}}\!\left(G_p^{\varphi^1}, G_p^{\varphi^2}\right) \mathrm{dvol}_g(p)$$

This yields a bounded global similarity $1 - d_{\mathrm{MSA}}(\varphi^1, \varphi^2) \in [0, 1]$ and inherits separation, symmetry, and the triangle inequality directly from Proposition 2.2 and linearity of integration (Proposition 2.4). MSA is purely a post-hoc analytical metric requiring no training objective; moreover, applying multidimensional scaling (MDS)—via eigendecomposition of the doubly-centered pairwise MSA similarity matrix—maps model collections or diffusion timepoints into interpretable low-dimensional embeddings.

Crucially, Section 4 proves two foundational invariances. First, **state-space rotation invariance** (Proposition 4.1) ensures that for any orthogonal transformations $Q_i \in O(n_i)$ (even when hidden widths $n_1 \neq n_2$, and more generally for any pointwise Euclidean isometry), $Q_i^\top Q_i = I$ preserves each pullback metric so $d_{\mathrm{MSA}}(Q_1 \circ \varphi^1, Q_2 \circ \varphi^2) = d_{\mathrm{MSA}}(\varphi^1, \varphi^2)$. Second, **local coordinate invariance** (Proposition 4.2) proves that under any smooth chart transition diffeomorphism $f$ with Jacobian $J_{kj}$, although individual coordinate matrices transform as $\tilde{G}^{\varphi^i} = J_{kj}^\top G^{\varphi^i} J_{kj}$, left-multiplying the generalized eigenvalue equation by $J_{kj}^{-\top}$ leaves every generalized eigenvalue unchanged—guaranteeing $d_{\mathrm{MSA}}(\varphi^1 \circ \psi \circ f, \varphi^2 \circ \psi \circ f) = d_{\mathrm{MSA}}(\varphi^1, \varphi^2)$ independent of local coordinate parameterization.

## Key Experimental Results

All numerical evaluations in Section 3 of the paper are presented as similarity heatmaps, MDS embeddings, and bar plots (Figs. 5–8) **without numeric tables**. The two structured tables below summarize the exact experimental settings and paper-reported empirical outcomes across all baselines without fabricating unprinted decimal figures.

### Main Results

| Experimental Setting | Manifold & Metric | Models & Task Setup | Baselines | Key Empirical Outcome (Paper Figures) |
|---|---|---|---|---|
| **Rich vs. Lazy Learning** (Figs. 5–6) | 2D square planar manifold $\mathcal{M} = [-1, 1]^2$; deterministic $2 \times 2$ pullback metric | 1-hidden-layer $\tanh$ MLP ($\mathbf{z}=\tanh(W_1\mathbf{x}),\,\mathbf{y}=W_2\mathbf{z}$) trained with cross-entropy to classify polar angle $\theta=\mathrm{atan2}(\mathbf{x})$ into $k \in \{2, 5\}$ angular sectors; small-variance init (rich) vs. large-variance init (lazy), across seeds and untrained models | Procrustes, RSA/CKA (equivalent when mean-centered; Williams, 2024), CCA | PCA embeddings look superficially similar while pullback geodesic grids diverge clearly (Fig. 5b,c); Procrustes reports near-perfect rich-vs-lazy similarity, whereas MSA cleanly separates regimes and captures the full hyperparameter hierarchy across seeds, regimes, task classes, and untrained models (Figs. 5d, 6a,b) |
| **Nonlinear Dynamical Systems** (Fig. 7) | 2D input torus $\mathcal{M} = \mathbb{T}^2 = \mathbb{S}^1 \times \mathbb{S}^1$ (angles $\theta_1, \theta_2$) expanded with time into a 3D input-time manifold $\mathcal{M}'$; $3 \times 3$ pullback metric | Delayed sequence working memory task ($\mathbf{u}(t) \in \mathbb{R}^3$ encoding $\cos/\sin$ angular pulses and Go cue); Gaussian-initialized vanilla RNN vs. 2-block $\tanh$ structured SSM initialized with HiPPO-LegS (trained, untrained, multiple seeds) | RSA (geometry), DSA (dynamics) | MSA clusters identical architectures across seeds and separates trained vs. untrained models, with MDS recovering both architecture and training hyperparameters (Fig. 7c,d); MSA scales with both architecture and training stage whereas RSA conflates trained and untrained SSMs and DSA is even less sensitive; within-model temporal MSA shows only the RNN preserves high delay-period self-similarity (Fig. 7e,f) |
| **Text-to-Image Diffusion Model** (Fig. 8) | 2D statistical manifold $\mathcal{M}$ of text embeddings via bilinear interpolation of 4 basis embeddings; Fisher-Rao information metric $F(\boldsymbol{\pi})$ | StableDiffusionXL backward SDE latent diffusion (decoded via VAE); pairwise timepoint analysis across the diffusion flow, plus varying classifier-free guidance (CFG) weight $\gamma$ against the guidance-free baseline ($\gamma = 1$) | Temporal self-comparison and guidance-free baseline ($\gamma = 1$) | Pairwise temporal MSA and MDS trace evolving information geometry throughout the backward flow (Fig. 8d,e); latent space collapses without guidance ($\gamma = 1$), and past a threshold $\gamma$—especially near $t = 0$—the manifold geometry becomes more similar to the guidance-free model again, pointing to an optimal intermediate $\gamma$ (Fig. 8f) |

### Comparative & Hierarchical Analysis

The table below contrasts MSA against Procrustes, RSA/CKA (which are mathematically equivalent when mean-centered, Williams 2024), CCA, and DSA across the diagnostic regimes reported in Figs. 5–7 (`—` indicates the baseline was not reported for that comparison in the paper).

| Diagnostic Regime | Ground-Truth Computational Relationship | Procrustes | RSA / CKA | CCA | DSA | MSA (Ours) |
|---|---|---|---|---|---|---|
| **Same Regime / Architecture Across Seeds** (e.g., Rich S1 vs. S2; same-architecture RNN or SSM seeds; Figs. 5d, 6a, 7c) | Same task and computational mechanism, differing only in random seed | Reports high similarity, nearly indistinguishable from rich vs. lazy | Fails to capture the MLP hyperparameter hierarchy; separates trained architectures in dynamics | Fails to capture the hierarchical structure across hyperparameters (Fig. 6a) | Even less sensitive than RSA across model comparisons (Fig. 7e) | Reports higher similarity than cross-regime pairs and clusters identical architectures across seeds |
| **Rich vs. Lazy Regime** (same 2D input manifold & task; Figs. 5d, 6a) | Fundamentally distinct strategies (structured feature learning vs. lazy kernel overfitting) | Reports **near-perfect** similarity (fails to distinguish) | Unable to distinguish rich, lazy, and even untrained models | Fails to reflect the hierarchical regime split | — | Reports **low similarity** relative to same-regime seeds, cleanly separating both regimes |
| **Task Complexity Shift** (2-class vs. 5-class angular sectors; Fig. 6a,b) | Distinct task objectives and decision-manifold warping | — | Reports **intermediate** spurious similarity | Reports **intermediate** spurious similarity | — | Reports **zero similarity**, reflecting distinct task computations |
| **Trained vs. Untrained Models** (MLP control; Fig. 6a) | Learned representation vs. random untrained baseline | — | Reports **intermediate** similarity (cannot separate from rich/lazy) | Reports **intermediate** spurious similarity | — | Reports **zero similarity**, eliminating spurious ambient correlation |
| **Trained RNN vs. Trained / Untrained SSM** (working memory; Fig. 7c–e) | Distinct dynamical mechanisms (continuous attractor vs. non-normal bias) and training stages | — | Separates trained architectures, but insensitive to training stage: **reports the same similarity for trained RNN vs. untrained SSM and trained RNN vs. trained SSM** | — | **Even less sensitive** than RSA to model differences | Similarities scale smoothly with **both architecture and training stage** |

### Key Findings
- **The Extrinsic Trap and Hierarchical Sensitivity**: In the rich-versus-lazy MLP experiments, PCA visualizations suggest closely matching global point clouds in state space (Fig. 5b), causing Procrustes to assign near-perfect similarity and RSA to blur rich, lazy, and even untrained models together. Pullback geodesic grids instead expose sharp intrinsic divergences (Fig. 5c), enabling MSA to track the exact hyperparameter hierarchy (seed → regime → class count → untrained) and assign zero similarity to trained-vs-untrained and 2-class-vs-5-class pairs where RSA and CCA report intermediate values (Figs. 5d, 6a,b).
- **Attractor vs. Non-Normal Rotational Dynamics in Working Memory**: Incorporating time as a third manifold coordinate ($\mathcal{M}'$) lets MSA simultaneously outperform geometry-only RSA and dynamics-only DSA across RNNs and SSMs (Fig. 7e). Comparing timepoints $t$ and $t'$ within a single model further reveals that **only the RNN maintains high self-similarity throughout the delay period**, whereas the SSM's intrinsic geometry shifts over time (Fig. 7f), consistent with non-normal rotational dynamics shearing representations during memory maintenance.
- **Non-Monotonic CFG Information Geometry in Diffusion Models**: On StableDiffusionXL's 2D bilinear text-embedding statistical manifold, operating without guidance ($\gamma = 1$) collapses the latent geometry. As CFG strength $\gamma$ increases, the Fisher-Rao geometry initially diverges from the guidance-free baseline, but beyond a certain $\gamma$—particularly near $t = 0$—it becomes more similar to the guidance-free model again (Fig. 8f), suggesting an optimal intermediate guidance regime for balancing prompt alignment against diversity.
- **Interpretable Low-Dimensional Geometry via MDS**: Applying multidimensional scaling to doubly-centered pairwise MSA matrices recovers clean architecture-and-training clusters in dynamical systems (Fig. 7d) and continuous information-geometry trajectories across diffusion time (Fig. 8e), demonstrating MSA's utility beyond scalar pairwise scores.

## Highlights & Insights
- **Reframing Representation Similarity from Extrinsic Clouds to Intrinsic Metric Fields**: Rather than aligning finite activation samples in ambient Euclidean space, MSA compares the continuous Riemannian pullback metrics induced on the input manifold. This directly resolves Swiss-roll embedding distortions and uncovers subtle local geometric differences that separate fundamentally distinct learning mechanisms.
- **A Bounded, Logarithm-Free Pseudodistance on the SPD Cone**: By measuring extremal generalized eigenvalue spread via $1 - \sqrt{\lambda_m/\lambda_1}$, the spectral ratio avoids the unboundedness of the classical AIRM while satisfying separation, symmetry, and the triangle inequality. Equally importantly, the algebraic cancellation of coordinate transition Jacobians in the generalized eigenvalue problem automatically guarantees local chart invariance.
- **Unified Geometric Lens Across Static, Dynamical, and Generative Paradigms**: Treating time as a manifold coordinate and generalizing deterministic pullbacks to the expected log-likelihood pullback (the Fisher-Rao metric) brings feedforward MLPs, continuous-time RNNs/SSMs, and large-scale latent diffusion models like StableDiffusionXL under one mathematically principled framework.

## Limitations & Future Work
- **Dependence on Explicit or Densely Sampled Input Manifolds**: MSA requires an explicit characterization of the input manifold or sufficiently dense data to fit a parametric manifold model first. On sparsely sampled domains where the underlying manifold is unknown (such as certain neuroscience recordings; Barbosa et al., 2025), sampling-based measures like Procrustes and CCA remain easier to apply; introducing a probabilistic model of data sampling is a natural direction to extend MSA to data-poor regimes.
- **Agnostic to Downstream Readout and Decoder Nullspaces**: Because MSA inspects the intrinsic geometry of a single hidden layer in isolation, it does not capture how later layers or a rank-deficient, low-dimensional decoder exploit or ignore specific geometric directions. Unlike shape metrics with established ties to linear decodability (Harvey et al., 2024), combining MSA with downstream decoding analysis is needed for a complete account of functional computation.
- **Correlational Rather Than Causal**: Like other representational similarity metrics, MSA provides an observational geometric lens rather than direct causal proof of how representations drive behavior. Nevertheless, similarity analysis can guide the discovery of alternative model solutions (e.g., Qian & Pehlevan, 2025), and future work could actively manipulate intrinsic geometries using MSA insights to engineer more performant or robust networks.

## Related Work & Insights
- **vs Procrustes / CKA / RSA / CCA**: Classical measures sample finite point clouds $M_1, M_2$ in ambient state space and compare extrinsic embeddings, making them vulnerable to ambient curvature or shared global envelopes (such as assigning near-perfect rich-vs-lazy similarity or intermediate trained-vs-untrained similarity). MSA operates directly on function-induced pullback metrics without point-cloud sampling, achieving strict rotation and coordinate invariance at the cost of requiring a characterized or densely sampled input manifold.
- **vs DSA / Koopman Alignment / Vector-Field Diffeomorphisms**: Dynamics-specific methods such as DSA (Ostrow et al., 2023), KoopSTD, and Dform align Koopman modes or vector fields across dynamical systems. Although MSA is not dynamics-specific, augmenting the manifold with time unifies geometry and dynamics, delivers stronger sensitivity than DSA on working-memory RNN/SSM benchmarks, and enables cross-paradigm comparison.
- **vs Prior Riemannian & Information-Geometric Similarity Methods**: Prior works have applied AIRM to compare representational covariance matrices in RSA (Shahbazi et al., 2021) or used information geometry in output prediction space (Mao et al., 2024). MSA is the first Riemannian similarity framework defined directly on hidden-layer representational manifolds, introducing the bounded spectral ratio distance (while remaining compatible with AIRM variants).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified Riemannian framework combining pullback metrics, Fisher-Rao geometry, and a bounded generalized eigenvalue spectral ratio with proven pseudometric axioms and dual geometric invariances.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validated across three distinct paradigms (rich/lazy MLPs, RNN/SSM dynamics, and StableDiffusionXL), though Section 3 reports results solely via figures without numeric tables and leaves unconstrained high-dimensional real-data manifolds to future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from geometric intuition (flat sheet vs. Swiss roll) through complete Appendix proofs to three complementary empirical case studies.
- Value: ⭐⭐⭐⭐⭐ Establishes an illuminating intrinsic-geometry paradigm for mechanistic interpretability, computational neuroscience, and generative model analysis.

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
