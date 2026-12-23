---
title: >-
  [Paper Note] SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings
description: >-
  [NeurIPS 2026][Self-Supervised Learning][hyperspherical uniformity] Addressing the issue where Euclidean isotropic Gaussian priors in self-supervised learning introduce local density-skewed biases into nearest-neighbor estimation, this paper proves from a minimax prediction risk perspective that a uniform distribution on the hypersphere is the uniquely optimal representation geometry across linear regression, k-nearest neighbors, and exponential-kernel ridge regression…
tags:
  - "NeurIPS 2026"
  - "Self-Supervised Learning"
  - "hyperspherical uniformity"
  - "Joint Embedding Predictive Architecture"
  - "minimax optimality"
  - "Cramér-Wold theorem"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/sphere-jepa_spherical_prediction_with_homogeneous_embeddings/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/sphere-jepa_spherical_prediction_with_homogeneous_embeddings/) for clean math rendering, diagrams, and cross-venue search.

# SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26900](https://arxiv.org/abs/2605.26900)  
**OpenReview**: [https://openreview.net/forum?id=yZ1VgiAJie](https://openreview.net/forum?id=yZ1VgiAJie)  
**Area**: Others  
**Keywords**: self-supervised learning, hyperspherical uniformity, Joint Embedding Predictive Architecture, minimax optimality, Cramér-Wold theorem  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/sphere-jepa_spherical_prediction_with_homogeneous_embeddings/](https://en.papernotes.org/NeurIPS2026/self_supervised/sphere-jepa_spherical_prediction_with_homogeneous_embeddings/)  

## TL;DR
Addressing the issue where Euclidean isotropic Gaussian priors in self-supervised learning introduce local density-skewed biases into nearest-neighbor estimation, this paper proves from a minimax prediction risk perspective that a uniform distribution on the hypersphere is the uniquely optimal representation geometry across linear regression, k-nearest neighbors, and exponential-kernel ridge regression, and introduces SPHERE-JEPA with Sketched Uniform Spherical Regularization (SUSReg) to achieve substantial gains on ImageNet-1K linear probing and nonparametric retrieval.

## Background & Motivation
Self-supervised learning (SSL) has emerged as a cornerstone of modern machine learning by maximizing consistency across augmented views of the same sample in a latent embedding space, achieving transferable representations without relying on expensive human annotations. A persistent fundamental challenge across SSL paradigms is preventing representation collapse and establishing an optimal latent geometric structure. Traditional approaches predominantly lean on heuristic strategies—such as negative sample repulsion in contrastive frameworks, stop-gradient operators and asymmetric predictors in non-contrastive pipelines, or variance and covariance decorrelation penalties. Recently, LeJEPA (Balestriero & LeCun, 2025) made a seminal theoretical step toward formalizing representation geometry by demonstrating from a minimax risk perspective that an isotropic Gaussian distribution in Euclidean space $\mathbb{R}^d$ minimizes worst-case prediction bias for both linear ridge regression and k-nearest neighbor (k-NN) regression.

However, LeJEPA's theoretical derivation fundamentally relies on smoothness assumptions for probability densities over unbounded Euclidean spaces, leaving representation geometries supported on compact lower-dimensional Riemannian submanifolds—such as the hypersphere $\mathcal{S}^{d-1}$—entirely unexplored. More critically, Gaussian distributions exhibit a radially decaying probability density whose non-zero gradient $\nabla \log p(x)$ pulls k-NN neighborhoods toward regions of higher density. This phenomenon introduces severe directional anisotropy and design bias into local neighborhood estimates. Given that k-NN evaluation is widely recognized as the definitive benchmark for probing local geometric structure and cluster clustering quality in self-supervised latent spaces, this non-uniform density gradient fundamentally distorts nonparametric estimators.

To resolve the optimal representation geometry on manifolds, this paper extends the minimax evaluation framework to smooth distributions on Riemannian manifolds, demonstrating that on any compact, boundaryless Riemannian manifold, a uniform density is the unique pointwise asymptotic minimizer of the worst-case integrated squared bias (ISB) for k-NN regression. Furthermore, under kernel ridge regression with the exponential dot-product kernel, the uniform distribution on the hypersphere $\text{Unif}(\mathcal{S}^{d-1})$ emerges as the uniquely optimal solution. **Core idea: shift the latent representation prior from Euclidean Gaussian to hyperspherical uniform, introducing the SPHERE-JEPA framework that enforces hyperspherical uniformity on 1D random projection slices via Cramér–Wold characterization and Epps–Pulley tests while performing cross-view alignment in normalized latent space, completely eliminating density-skewed neighborhood bias.**

## Method

### Overall Architecture
The SPHERE-JEPA framework is built upon the Joint Embedding Predictive Architecture (JEPA) principle, combining multi-view image augmentation, an encoder backbone, an MLP projection head, spherical $L_2$ normalization, and a dual-objective training loss. Input images are transformed into multiple global and local crops, which are mapped through the encoder and projection head into embeddings that are normalized onto the unit hypersphere $\mathcal{S}^{d-1}$. The training objective integrates two complementary components: an invariant prediction loss computed via mean squared error against a global-view mean prototype to preserve semantic invariance across views, and Sketched Uniform Spherical Regularization (SUSReg), which samples random 1D projection directions and penalizes deviations from the exact theoretical 1D marginal density using the Epps–Pulley test to enforce global hyperspherical uniformity and prevent collapse. Downstream tasks directly evaluate frozen backbone representations without the projection head.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Multi-View Images<br/>Global views Vg + Local views Vl"] --> B["Backbone & MLP Projection Head<br/>Extract features and L2-normalize to sphere"]
    B --> C["Hyperspherical Cross-View Alignment<br/>Global-view mean prototype and MSE alignment"]
    B --> D["Sketched Uniform Spherical Regularization<br/>Random 1D projection slicing & Epps-Pulley test"]
    C --> E["Joint Optimization Objective<br/>Balance geometric prior and semantic invariance"]
    D --> E
```

### Key Designs

**1. Minimax Optimal Geometry on Riemannian Manifolds: Proving Hyperspherical Uniformity as the Unique Universal Prior**

While LeJEPA demonstrated that isotropic Gaussian embeddings are optimal for linear probing in Euclidean space, the non-uniform density gradient $\nabla \log p(x) = -x$ inevitably injects an intractable design bias into local nonparametric estimators like k-NN. By employing covariant Taylor series expansions in normal coordinates on a compact Riemannian manifold $(M, g)$ with spatially varying bandwidth $r_k(x)$, the authors derive the leading-order asymptotic pointwise bias:

$$\text{bias}(x; r_k(x)) = \frac{r_k(x)^2}{2(m+2)} \left( \Delta_M f(x) + 2 \langle \nabla f(x), \nabla \log p(x) \rangle_g \right) + O(r_k(x)^3)$$

On any compact, connected, boundaryless Riemannian manifold, minimizing the worst-case integrated squared bias (ISB) over smooth target functions requires $\nabla \log p(x) = 0$ everywhere, establishing that the uniform density $p_0 = \text{vol}(M)^{-1}$ is the unique pointwise asymptotic minimizer. Conversely, for any non-degenerate Gaussian density in $\mathbb{R}^m$, the worst-case ISB functional diverges to infinity as sample size $n \to \infty$. Furthermore, under kernel ridge regression (KRR) with the exponential dot-product kernel $K(x, y) = e^{\kappa x^\top y}$, minimizing the worst-case ISB corresponds to minimizing the top eigenvalue $\mu_1$ of the population covariance operator. Utilizing rotational symmetrization under the Haar measure of $O(d)$ and Jensen's inequality, the authors establish that the global minimizer is uniquely achieved by the uniform distribution on the hypersphere $\text{Unif}(\mathcal{S}^{d-1})$, thereby establishing a unified geometric foundation across linear regression, k-NN, and non-linear kernel regression.

**2. Sketched Uniform Spherical Regularization (SUSReg): Lightweight High-Dimensional Uniformity via Cramér–Wold Slicing**

Directly measuring divergence or estimating empirical densities over high-dimensional continuous manifolds is computationally intractable and prone to numerical instabilities. Motivated by the Cramér–Wold theorem, an embedding random variable $X$ is distributed according to $\text{Unif}(\mathcal{S}^{d-1})$ if and only if every 1D projection $a^\top X$ along arbitrary unit vectors $a \in \mathcal{S}^{d-1}$ adheres to an analytic marginal reference density:

$$\rho_d(t) = C_d (1 - t^2)^{\frac{d-3}{2}}, \quad t \in (-1, 1)$$

where $C_d = \frac{\Gamma(d/2)}{\sqrt{\pi}\Gamma((d-1)/2)}$. By the central limit theorem, this density rapidly converges to $\mathcal{N}(0, 1/d)$ when $d > 256$. In practice, SUSReg samples a set of $|A|$ random directions $a \sim \text{Unif}(\mathcal{S}^{d-1})$ per training step ($|A|=1024$) and evaluates the discrepancy between projected scalar features and the reference distribution $\rho_d$ using the Epps–Pulley test:

$$\mathcal{L}_{\text{SUSReg}} = \frac{1}{V_a} \sum_{v=1}^{V_a} \frac{1}{|A|} \sum_{a \in A} \text{EP}\left( a^\top X_v, Y \right)$$

This metric computes the weighted $L_2$ distance between the empirical and reference characteristic functions, yielding a smooth, fully differentiable, and negative-sample-free global regularizer that rigorously discourages representation collapse.

**3. Hyperspherical Invariant Prediction Loss: Local Geodesic Metric Approximation and Stable Target Alignment**

Global uniformity alone cannot preserve semantic consistency across augmented views of an entity. To establish stable predictive alignment on the manifold, SPHERE-JEPA discards unnormalized Euclidean mean squared error and strictly projects all latent features to the unit hypersphere: $\tilde{z}_{n,v} = z_{n,v} / \|z_{n,v}\| \in \mathcal{S}^{d-1}$. For each sample, the model aggregates representations from its $V_g$ global views into a mean prototype:

$$\mu_n = \frac{1}{V_g} \sum_{v=1}^{V_g} \tilde{z}_{n,v}$$

and minimizes the mean squared distance between all $V_a$ views and this centroid:

$$L_{\text{inv}} = \frac{1}{V_a} \sum_{v=1}^{V_a} \|\mu_n - \tilde{z}_{n,v}\|_2^2$$

On the unit sphere, the squared Euclidean distance $\|\mu_n - \tilde{z}_{n,v}\|_2^2 = 2 - 2 \langle \mu_n, \tilde{z}_{n,v} \rangle$ serves as a local second-order approximation to the squared geodesic Riemannian distance, ensuring well-behaved and bounded gradients. When an exponential moving average (EMA) teacher network ($\tau=0.996$) is employed, $\mu_n$ is produced by the momentum encoder to provide stable optimization targets.

### Loss & Training
The overall training objective of SPHERE-JEPA is governed by balancing parameter $\lambda \in [0, 1]$:

$$\mathcal{L}_{\text{SPHERE-JEPA}} = (1 - \lambda) L_{\text{inv}} + \lambda L_{\text{SUSReg}}$$

In all standard configurations, $\lambda$ is fixed to $0.05$. For ViT-B/14 (pretrained for 100 epochs on ImageNet-1K), training uses AdamW with batch size 512, peak learning rate $5 \times 10^{-4}$, weight decay $5 \times 10^{-2}$, a 5-epoch linear warmup, and cosine annealing schedule. Multi-crop augmentation comprises 2 global ($224 \times 224$) and 6 local ($96 \times 96$) views. For ResNet-18/50 models (200 epochs), 2 global views are utilized with a learning rate of $5 \times 10^{-2}$ and weight decay $5 \times 10^{-4}$. The 3-layer MLP projection head adopts dimensions [2048, 2048, 256] with GELU non-linearities.

## Key Experimental Results

### Main Results
The framework is comprehensively evaluated across standard ImageNet-1K benchmarks, downstream transfer datasets, and a controlled procedural texture retrieval task specifically designed to inspect nearest-neighbor geometry.

| Dataset / Evaluation Task | Metric | SPHERE-JEPA (Ours) | LeJEPA (Baseline) | Gain |
|---------------------------|--------|-------------------|-------------------|------|
| ImageNet-1K (ViT-B/14, w/o EMA) | Linear Probing (%) | 61.0 | 59.2 | +1.8 |
| ImageNet-1K (ViT-B/14, w/o EMA) | k-NN Top-1 (%) | 50.4 | 50.4 | +0.0 |
| ImageNet-1K (ViT-B/14, with EMA) | Linear Probing (%) | 69.3 | 68.2 | +1.1 |
| ImageNet-1K (ViT-B/14, with EMA) | k-NN Top-1 (%) | 62.6 | 61.7 | +0.9 |
| Texture Retrieval (Avg 4 Datasets) | Recall@1 (%) | 89.0 | 78.2 | +10.8 |
| Texture Retrieval (Avg 4 Datasets) | mAP (Projected Head) | 92.9 | 85.6 | +7.3 |
| Texture Retrieval (Avg 4 Datasets) | mAP (Backbone Embedding)| 91.8 | 85.5 | +6.3 |
| Downstream 7 Datasets Linear Probing | Mean Accuracy (%) | 54.1 | 52.4 | +1.7 |

On ImageNet-1K without EMA, SPHERE-JEPA achieves 61.0% linear-probing accuracy, outperforming LeJEPA (59.2%) by +1.8 percentage points. Across 7 diverse downstream transfer datasets (DTD, Aircraft, CIFAR10/100, Flowers, Food, Pets), SPHERE-JEPA consistently maintains an advantage, averaging 54.1% compared to LeJEPA's 52.4%.

### Ablation Study
To investigate sensitivity with respect to the regularizer balancing parameter $\lambda$, single-seed pretraining of ResNet-18 on ImageNet-100 was conducted across a wide spectrum of $\lambda$ values:

| Regularizer Weight $\lambda$ | Linear Probing Top-1 (%) | k-NN Top-1 (%) | Note |
|------------------------------|--------------------------|----------------|------|
| $\lambda = 0.003$ | 68.8 | 61.7 | Insufficient geometric regularization |
| $\lambda = 0.005$ | 69.6 | 64.2 | Geometric constraint begins taking effect |
| $\lambda = 0.007$ | 70.6 | 64.4 | Enters robust plateau |
| $\lambda = 0.009$ | 70.7 | 65.7 | Peak k-NN performance |
| $\lambda = 0.010$ | 70.5 | 65.2 | Stable performance regime |
| $\lambda = 0.030$ | 70.8 | 65.7 | Optimal joint balance |
| $\lambda = 0.050$ (Default) | 70.8 | 64.8 | Default configuration, peak linear probe |
| $\lambda = 0.070$ | 70.0 | 64.3 | Excessive regularizer starts penalizing alignment |
| $\lambda = 0.090$ | 68.8 | 62.4 | Degrades semantic view-invariance |

Furthermore, in dense spatial prediction evaluations on ADE20K using ViT-Tiny pretrained on ImageNet-100 (4 seeds), SPHERE-JEPA achieves 12.88 ± 0.39% mIoU, clearly surpassing LeJEPA (11.76 ± 0.24%), VICReg (9.20 ± 0.56%), and InfoNCE (7.81 ± 0.45%).

### Key Findings
- **Hyperspherical uniformity drastically unlocks nonparametric retrieval**: In the controlled texture retrieval benchmark specifically structured to probe k-NN neighborhoods, SPHERE-JEPA boosts mean Average Precision in the backbone embedding space from 85.5% to 91.8% (+6.36 percentage points), alongside a +10.8 percentage point increase in Recall@1. This empirically validates the theoretical prediction that Gaussian density gradients skew local neighborhood geometry, whereas hyperspherical uniformity restores local isotropy.
- **Improved global linear separability and spatial transferability**: Despite standard benchmarks probing linear rather than non-linear boundaries, the uniform spherical prior confers a +1.8% accuracy gain on ImageNet-1K and +1.12% mIoU on ADE20K semantic segmentation, suggesting that spherical uniformity naturally aids dimensional decorrelation and feature disentanglement.
- **Broad hyperparameter stability window**: Ablation shows that model performance remains solid across $\lambda \in [0.007, 0.05]$, exhibiting graceful degradation only under extreme under- or over-regularization.
- **Architectural inductive biases interact with embedding geometry**: On ResNet architectures on ImageNet-100 and Galaxy10, LeJEPA slightly edges out SPHERE-JEPA. This indicates that convolutional architectures may naturally leverage unconstrained Euclidean feature magnitudes, whereas ViT backbones benefit substantially from isotropic spherical constraints.

## Highlights & Insights
- **Theoretical leap from Euclidean spaces to Riemannian manifolds**: Expands representation learning theory beyond flat Euclidean geometries, rigorously proving via covariant expansions and spectral operator theory that uniform distributions on compact manifolds uniquely minimize worst-case prediction bias for both local nearest-neighbor and radial kernel regressors.
- **Elegant 1D slicing and characteristic function matching**: By leveraging the Cramér–Wold theorem, high-dimensional spherical density matching is decoupled into random 1D projections evaluated via Epps–Pulley characteristic function tests, achieving numerical stability without computationally prohibitive non-parametric entropy estimation or negative sample pairs.
- **Plug-and-play regularization paradigm**: SUSReg is fundamentally architecture-agnostic and loss-agnostic; its negative-free, projection-based nature allows it to replace contrastive temperature parameters or replace KoLeo entropy estimation in clustering-based SSL models like DINO.

## Limitations & Future Work
- **Lack of multi-seed, long-schedule validation at scale**: ImageNet-1K evaluations were restricted to a single seed on ViT-B/14 for 100 epochs without extensive hyperparameter optimization, leaving long-schedule convergence properties (e.g., 300–800 epochs) and scalability to ViT-Large/Giant unexplored.
- **Suboptimal performance on convolutional backbones and narrow domains**: The performance gap on ResNet models and the Galaxy10 galaxy classification benchmark suggests that spherical uniformity may conflict with specific inductive biases or intrinsic low-dimensional manifold dynamics.
- **Theory-practice gap in adaptive deep learning**: The optimality proofs assume frozen kernel operators and metric predictors, whereas modern deep learning feature representations undergo dynamic adaptation during fine-tuning.

## Related Work & Insights
- **vs LeJEPA (Balestriero & LeCun, 2025)**: LeJEPA claims isotropic Gaussian embeddings are minimax optimal in Euclidean space and applies SIGReg; SPHERE-JEPA shows that Gaussian density gradients bias local k-NN neighborhoods, proving that hyperspherical uniformity is universally optimal on compact manifolds and implementing SUSReg.
- **vs DINO / KoLeo (Sablayrolles et al., 2018; Caron et al., 2021b)**: DINO employs KoLeo entropy regularization to spread representations across the sphere, but its k-NN logarithmic distance estimator is prone to numerical instability and requires epsilon guards; SPHERE-JEPA offers a smoother, closed-form, and robust 1D projection alternative.
- **vs VICReg (Bardes et al., 2021)**: VICReg imposes only low-order variance and covariance statistics to prevent collapse; SPHERE-JEPA enforces full-distribution alignment via empirical characteristic functions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation extending SSL representation optimality to Riemannian manifolds and kernel ridge regression.
- Experimental Thoroughness: ⭐⭐⭐⭐ Broadly evaluated on ImageNet-1K, ImageNet-100, ADE20K, and specialized texture retrieval, though larger ViT scales and multi-seed ImageNet-1K runs remain to be explored.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate, clearly structured, and accompanied by illustrative diagrams explaining geometric bias.
- Value: ⭐⭐⭐⭐⭐ Establishes a principled theoretical cornerstone for representation geometry design in self-supervised learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] CSRv2: Unlocking Ultra-Sparse Embeddings](../../ICLR2026/self_supervised/csrv2_unlocking_ultra-sparse_embeddings.md)
- [\[ECCV 2026\] DSeq-JEPA: Discriminative Sequential Joint-Embedding Predictive Architecture](https://en.papernotes.org/ECCV2026/self_supervised/dseq-jepa_discriminative_sequential_joint-embedding_predictive_architecture/)
- [\[ECCV 2026\] V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://en.papernotes.org/ECCV2026/self_supervised/v-jepa_21_unlocking_dense_features_in_video_self-supervised_learning/)
- [\[NeurIPS 2026\] Beyond Isotropy in JEPAs: Hamiltonian Geometry and Symplectic Prediction](https://en.papernotes.org/NeurIPS2026/self_supervised/beyond_isotropy_in_jepas_hamiltonian_geometry_and_symplectic_prediction/)
- [\[NeurIPS 2026\] RABBiT: Rapidly adaptive BOLD foundation model via brain-tuning for accurate zero-shot and few-shot prediction of speech-elicited responses in the brain](https://en.papernotes.org/NeurIPS2026/self_supervised/rabbit_rapidly_adaptive_bold_foundation_model_via_brain-tuning_for_accurate_zero/)

</div>

<!-- RELATED:END -->
