---
title: >-
  [Paper Note] Uncovering Challenges of Solving the Continuous Gromov-Wasserstein Problem
description: >-
  [NeurIPS 2026][Learning Theory][Gromov-Wasserstein] The paper reveals that existing continuous Gromov-Wasserstein (GW) solvers catastrophically collapse when data lacks paired correlation, and develops NeuralGW, the first purely continuous solver built on minimax adversarial dual reformulation without discrete optimal transport approximations.
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Gromov-Wasserstein"
  - "Optimal Transport"
  - "Minimax Optimization"
  - "Adversarial Training"
date: 2026-10-31
content_hash: eca8237992debdd0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/uncovering_challenges_of_solving_the_continuous_gromov-wasserstein_problem/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/uncovering_challenges_of_solving_the_continuous_gromov-wasserstein_problem/) for clean math rendering, diagrams, and cross-venue search.

# Uncovering Challenges of Solving the Continuous Gromov-Wasserstein Problem

**Conference**: NeurIPS 2026  
**arXiv**: [2303.05978](https://arxiv.org/abs/2303.05978)  
**Code**: [https://github.com/applied-ai-lab/neural-gw](https://github.com/applied-ai-lab/neural-gw)  
**Area**: Learning Theory  
**Keywords**: Gromov-Wasserstein distance, optimal transport, continuous transport solvers, data correlation artifact, minimax adversarial optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/uncovering_challenges_of_solving_the_continuous_gromov-wasserstein_problem/](https://en.papernotes.org/NeurIPS2026/learning_theory/uncovering_challenges_of_solving_the_continuous_gromov-wasserstein_problem/)  

## TL;DR

The paper reveals that existing continuous Gromov-Wasserstein (GW) solvers catastrophically collapse when data lacks paired correlation, and introduces NeuralGW, the first purely continuous solver built on minimax adversarial dual reformulation without discrete optimal transport approximations.

## Background & Motivation

Optimal Transport (OT) provides a mathematically rigorous foundation for cross-domain representation alignment and distribution matching. However, standard Monge or Kantorovich OT formulations require an explicit inter-domain cost function between the source and target spaces, confining their practical applicability to spaces of identical dimension and requiring handcrafted cost geometries across disparate domains. Gromov-Wasserstein Optimal Transport (GWOT) overcomes this limitation by evaluating pairwise intra-domain relational structures (such as inner products or metrics) separately within each space and seeking the most isometric transport map between them, serving as a cornerstone for unsupervised cross-lingual word alignment, single-cell multi-omics integration, and cross-space manifold matching.

Despite their apparent empirical success, virtually all existing solvers claiming to handle "continuous" GWOT (such as FlowGW, AlignGW, and StructuredGW) fundamentally rely on discrete optimization approximations: they first solve a discrete quadratic assignment or entropic Sinkhorn matrix on small sample subsets and subsequently extrapolate to continuous distributions via barycentric projection or conditional flow matching. This computational reliance conceals a critical statistical vulnerability: standard evaluation benchmarks (e.g., dictionary pair matching or gene expression profiling on identical donors) generate source and target sets via an unknown permutation of mutually paired samples—a regime defined as "correlated" data. When deployed in statistically sound and practically realistic "uncorrelated" setups where samples from source and target distributions are mutually independent, the metric spaces induced by discrete empirical measures deviate severely from the true underlying geometry, causing all existing continuous solvers to suffer catastrophic performance breakdown.

To liberate continuous GWOT from the computational bottleneck of discrete quadratic assignment and eliminate reliance on artificial sample correlations, a principled, purely continuous formulation is needed. **Core idea: reformulate the continuous inner-product Gromov-Wasserstein problem into an equivalent three-player minimax dual game over a norm-constrained matrix, a dual potential critic, and a transport push-forward map, enabling end-to-end continuous neural optimization without discrete coupling approximations.**

## Method

### Overall Architecture

Focusing on the quadratic continuous inner-product Gromov-Wasserstein problem ($\operatorname{innerGW}_2^2$), the proposed approach avoids the traditional two-stage "discrete assignment followed by continuous extrapolation" paradigm. Instead, it directly derives a semi-dual variational minimax reformulation in the continuous measure space over a constrained isometry matrix $P$, a continuous dual potential function (critic) $f$, and a parameterized continuous transport map $T$.

The learning pipeline follows an alternating stochastic gradient update scheme: in each training iteration, mini-batches are drawn independently from source distribution $\mathbb{P}$ and target distribution $\mathbb{Q}$ without any pairing assumption. The algorithm alternates between updating the Frobenius-norm constrained matrix $P$ to capture global structural rotation, optimizing the neural transport generator $T$ to minimize inner-product transportation distortion, and training the critic $f$ with an $R_1$ gradient penalty to enforce marginal distribution matching between the push-forward measure $T_\sharp \mathbb{P}$ and the target measure $\mathbb{Q}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Independent Empirical Sampling<br/>X ~ ℙ, Y ~ ℚ (Unpaired mini-batches)"] --> B["Matrix Optimization: Constrained Isometry<br/>Update P with Frobenius norm constraint"]
    B --> C["Continuous Push-forward Map: Cost Minimization<br/>Optimize neural transport map T(x)"]
    C --> D["Continuous Dual Critic: Marginal Matching<br/>Update potential f(y) with R1 regularization"]
    D -->|Adversarial alternating gradient feedback| E["End-to-end Continuous GW Map Convergence<br/>T* recovers isometric cross-domain alignment"]
```

### Key Designs

**1. Minimax Dual Reformulation of InnerGW: Eliminating Discrete Quadratic Bottlenecks**

For absolutely continuous source and target distributions supported on compact domains $\mathbb{R}^{d_x}$ and $\mathbb{R}^{d_y}$ ($d_x \ge d_y$), the paper leverages Vayer's (2020) continuous innerGW equivalence theorem, which reformulates the quartic distortion minimization over the set of matrices with fixed Frobenius norm $F_{d_x, d_y} = \{P \in \mathbb{R}^{d_x \times d_y} \mid \|P\|_{\mathcal{F}} = \min(\sqrt{d_x}, \sqrt{d_y})\}$ and transport coupling $\pi$. By integrating the Kantorovich semi-dual optimal transport representation, the inner maximization is transformed into a continuous minimax optimization problem:
$$
\operatorname{innerGW}_2^2(\mathbb{P}, \mathbb{Q}) = \operatorname{Const}(\mathbb{P}, \mathbb{Q}) + \min_{P \in F_{d_x, d_y}} \max_{f: \mathbb{R}^{d_y} \to \mathbb{R}} \min_{T: \mathbb{R}^{d_x} \to \mathbb{R}^{d_y}} \mathcal{L}(P, f, T)
$$
with the augmented objective functional:
$$
\mathcal{L}(P, f, T) \stackrel{\text{def}}{=} \int_{\mathbb{R}^{d_y}} f(\mathbf{y}) d\mathbb{Q}(\mathbf{y}) - \int_{\mathbb{R}^{d_x}} \left[ \langle P\mathbf{x}, T(\mathbf{x}) \rangle_{d_y} + f(T(\mathbf{x})) \right] d\mathbb{P}(\mathbf{x})
$$
Theorem 5.2 establishes that whenever an optimal GW map exists, the saddle-point solution $T^*$ of this minimax objective is an optimal Gromov-Wasserstein transport map. This formulation circumvents $O(N^3)$ discrete quadratic programming, allowing direct stochastic gradient descent on continuous parameterizations.

**2. Pure Neural Parameterization with Manifold-Constrained Optimization**

To scale to large empirical datasets, the transport map $T_\gamma: \mathbb{R}^{d_x} \to \mathbb{R}^{d_y}$ and dual potential $f_\theta: \mathbb{R}^{d_y} \to \mathbb{R}$ are parameterized as deep multi-layer perceptrons (MLPs). The projection matrix $P_\omega$ is modeled as a single-layer linear network, with GeoTorch manifold constraints enforcing each row to lie on the unit sphere to maintain row-wise normalization and satisfy the Frobenius norm bound.

Under independent mini-batch sampling, the transport loss balances cross-domain inner-product alignment against the push-forward potential response:
$$
\mathcal{L}_T = -\frac{1}{N} \sum_{n=1}^N \langle P_\omega \mathbf{x}_n, T_\gamma(\mathbf{x}_n) \rangle - \frac{1}{N} \sum_{n=1}^N f_\theta(T_\gamma(\mathbf{x}_n))
$$
Computing this objective requires only $O(B \cdot d)$ linear operations per batch rather than full pairwise distance matrices, enabling scaling to hundreds of thousands of uncurated samples.

**3. Dual Critic $R_1$ Gradient Regularization: Stabilizing Adversarial Minimax Dynamics**

Because the three-player nested minimax optimization ($\min_P \max_f \min_T$) is prone to mode collapse and adversarial instability, standard stochastic gradient ascent-descent readily oscillates. To stabilize the game, the critic loss incorporates an $R_1$ zero-centered gradient penalty computed on real target samples:
$$
\mathcal{L}_f = -\frac{1}{N} \sum_{n=1}^N f_\theta(T_\gamma(\mathbf{x}_n)) - \frac{1}{N} \sum_{n=1}^N f_\theta(\mathbf{y}_n) - \lambda \frac{1}{N} \sum_{i=1}^N \|\nabla_{\mathbf{y}_i} f_\theta(\mathbf{y}_i)\|_2^2
$$
with regularization strength $\lambda = 0.1$. This penalty penalizes sharp potential fluctuations on the true target manifold, regularizing the curvature of the adversarial landscape and enabling robust convergence on high-dimensional word embedding alignments.

### Loss & Training

The training algorithm executes an alternating schedule tailored to the nested structure: inner transport updates are run more frequently than the outer variables ($k_P = 1$, $k_f = 1$, $k_T = 10$). The models are trained using the Adam optimizer with a learning rate of $1 \times 10^{-4}$ and batch size of 512 over 100 epochs, where each epoch iterates over the full training pool.

## Key Experimental Results

### Main Results

The methods are benchmarked on cross-dimensional embedding alignment (source dimension 100 $\to$ target dimension 50) using Twitter-GloVe (400K corpus) and MUSE-BPEmb (90K corpus) under various correlation levels $\alpha \in [0.0, 1.0]$. Evaluation metrics comprise Top-$k$ accuracy, cosine similarity, and Fraction of Samples Closer Than the True Match (FOSCTTM, lower is better). The table below reports performance in the strictly uncorrelated setup ($\alpha = 0.0$, no paired information during training) evaluated over the complete reference space:

| Dataset & Task | Metric | NeuralGW (Ours) | RegGW | CycleGW | FlowGW (minibatch) |
|---|---|---|---|---|---|
| Twitter-GloVe (100$\to$50, $\alpha=0$) | Top-10 Accuracy ($\uparrow$) | **0.051** | 0.000 | 0.000 | 0.000 |
| Twitter-GloVe (100$\to$50, $\alpha=0$) | Cosine Similarity ($\uparrow$) | **0.312** | 0.084 | 0.091 | 0.086 |
| Twitter-GloVe (100$\to$50, $\alpha=0$) | FOSCTTM ($\downarrow$) | **0.368** | 0.461 | 0.457 | 0.465 |
| MUSE-BPEmb (100$\to$50, $\alpha=0$) | Top-10 Accuracy ($\uparrow$) | **0.064** | 0.000 | 0.000 | 0.000 |
| MUSE-BPEmb (100$\to$50, $\alpha=0$) | Cosine Similarity ($\uparrow$) | **0.328** | 0.092 | 0.089 | 0.090 |
| MUSE-BPEmb (100$\to$50, $\alpha=0$) | FOSCTTM ($\downarrow$) | **0.354** | 0.455 | 0.459 | 0.462 |

Note: Baseline solvers (AlignGW, StructuredGW, FlowGW) trained with $N_{\text{train}}=6\text{K}$ achieve near-zero Top-10 accuracy ($\le 0.001$) under $\alpha=0.0$, equivalent to random guessing.

### Ablation & Stress Studies

**1. Cross-Lingual Word Embedding Alignment (MUSE English 100D $\to$ Spanish 100D, 60K Full Space)**

| Solver Category | Method | Correlatedness $\alpha=0.0$ (Top-10 / FOSCTTM) | Correlatedness $\alpha=0.5$ (Top-10 / FOSCTTM) | Correlatedness $\alpha=1.0$ (Top-10 / FOSCTTM) |
|---|---|---|---|---|
| Discrete / Barycentric | FlowGW | 0.0013 / 0.4222 | 0.0029 / 0.3983 | 0.0267 / 0.3321 |
| Discrete / Barycentric | AlignGW | 0.0012 / 0.4056 | 0.0022 / 0.3768 | 0.0146 / 0.3085 |
| Discrete / Barycentric | StructuredGW | 0.0000 / 0.5037 | 0.0006 / 0.4541 | 0.0009 / 0.4443 |
| Continuous Neural | RegGW | 0.0001 / 0.4521 | 0.0009 / 0.4411 | 0.0013 / 0.4384 |
| Continuous Neural | FlowGW (mb) | 0.0006 / 0.4767 | 0.0007 / 0.4770 | 0.0008 / 0.4772 |
| Continuous Minimax Dual | NeuralGW (Ours) | **0.0518** / **0.3811** | **0.0284** / **0.4379** | **0.0748** / **0.3514** |

**2. Biological Single-Cell Multi-Omics Stress Test (Bone Marrow: ATAC+GEX 38D $\to$ ADT+GEX 50D)**

| Solver Method | $\alpha=0.2$ Top-10 / FOSCTTM | $\alpha=0.5$ Top-10 / FOSCTTM | $\alpha=1.0$ Top-10 / FOSCTTM | Empirical Status |
|---|---|---|---|---|
| FlowGW | 0.004 / 0.486 | 0.004 / 0.489 | 0.004 / 0.490 | Degenerates to random guessing (FOSCTTM $\approx 0.5$) |
| AlignGW | 0.004 / 0.488 | 0.004 / 0.483 | 0.004 / 0.484 | Degenerates to random guessing |
| StructuredGW | 0.001 / 0.489 | 0.004 / 0.487 | 0.004 / 0.490 | Degenerates to random guessing |
| NeuralGW (Ours) | 0.003 / 0.479 | 0.003 / 0.514 | 0.003 / 0.459 | Degenerates to random guessing |

### Key Findings

- **The Correlation Artifact**: The reported success of existing continuous GW solvers largely relies on implicit paired correlation in the training datasets ($\alpha=1.0$). When evaluated under realistic independent sampling ($\alpha \to 0$), all methods relying on discrete assignments or mini-batch discrete approximations collapse to near-random alignments.
- **Sample Complexity and Generalization**: Discrete solvers are constrained to small sample budgets ($N \le 6\text{K}$) where empirical measure geometries diverge drastically from true population geometries (sample complexity scale $O(N^{-2/\min(d_x, d_y)})$). NeuralGW scales to hundreds of thousands of points and is the sole solver demonstrating positive transfer in uncorrelated settings.
- **Fundamental Limitations on Incomparable Biological Modalities**: On single-cell multi-omics data with divergent intrinsic manifolds, all unsupervised GWOT solvers fail completely, confirming that purely geometry-preserving unsupervised transport cannot bridge heterogeneous biological domains without auxiliary supervision or fused cost guidance.

## Highlights & Insights

- **Purely Continuous Minimax Formulation**: By decoupling the quadratic distance tensor into a bilinear inner product with an auxiliary orthonormal matrix and applying semi-dual OT, the paper establishes the first principled continuous neural optimization objective for GWOT.
- **Rigorous Methodological Diagnosis**: By introducing the controlled correlatedness benchmark $\alpha$, the authors expose an evaluation artifact in the literature where permutation recovery on paired datasets was mistaken for true distribution alignment.

## Limitations & Future Work

- **Minimax Adversarial Instability**: The three-player adversarial training exhibits high variance across random seeds and struggles on small sample regimes ($N \le 6\text{K}$) where adversarial critics fail to generalize.
- **Domain Restriction to Inner-Product Costs**: The current theoretical derivation applies specifically to inner-product kernels ($\operatorname{innerGW}$) under dimension reduction setups ($d_x \ge d_y$), leaving arbitrary non-Euclidean metric spaces and low-to-high dimension expansions as open problems.

## Related Work & Insights

- **vs AlignGW / StructuredGW**: These methods solve discrete quadratic regularized transport and extrapolate via barycentric projection, which cannot scale to large datasets and collapses on uncorrelated samples; NeuralGW directly learns an end-to-end continuous neural push-forward map.
- **vs FlowGW / RegGW**: FlowGW fits conditional flow matching on mini-batch discrete GW solutions, while RegGW penalizes the Gromov-Monge gap on batches; both rely on intra-batch pairing correlations and fail under independent batch shuffling. NeuralGW removes all discrete coupling steps.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the first purely continuous adversarial dual formulation for Gromov-Wasserstein transport.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across varying correlation levels, dimensions, and realistic biological multi-omics stress tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical exposition accompanied by clear empirical diagnostics.
- Value: ⭐⭐⭐⭐⭐ Uncovers critical evaluation pitfalls in continuous GWOT and sets a benchmark for future general-purpose solvers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Revisiting Tree-Sliced Wasserstein Distance through the Lens of the Fermat–Weber Problem](../../ICLR2026/learning_theory/revisiting_tree-sliced_wasserstein_distance_through_the_lens_of_the_fermatweber_.md)
- [\[ICLR 2026\] Slicing Wasserstein over Wasserstein via Functional Optimal Transport](../../ICLR2026/learning_theory/slicing_wasserstein_over_wasserstein_via_functional_optimal_transport.md)
- [\[NeurIPS 2026\] Computing All Optimal Partial p-Wasserstein Matchings on the Line](https://en.papernotes.org/NeurIPS2026/learning_theory/computing_all_optimal_partial_p_wasserstein_matchings_on_the_line/)
- [\[NeurIPS 2026\] Geometry-Aware Optimal Transport: Fast Intrinsic Dimension and Wasserstein Distance Estimation](https://en.papernotes.org/NeurIPS2026/learning_theory/geometry_aware_optimal_transport_fast_intrinsic_dimension_and_wasserstein_distan/)
- [\[NeurIPS 2026\] Disentangling Continuous-Time Latent Dynamics: Identifiability of Latent SDEs via Diffusion Shifts](https://en.papernotes.org/NeurIPS2026/learning_theory/disentangling_continuous_time_latent_dynamics_identifiability_of_latent_sdes_via/)

</div>

<!-- RELATED:END -->
