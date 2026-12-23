---
title: >-
  [Paper Note] From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows
description: >-
  [ICLR 2027][Self-Supervised Learning][Unsupervised Disentanglement] Entropy-Ordered Flows (EOFlows) pair stochastic Hadamard Jacobian orthogonality with noise inflation to scale geometric disentanglement to image dimensions, reproducing up to 154 sparse features across seeds on CelebA with an inference-time entropy bottleneck.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - Unsupervised Disentanglement
  - Normalizing Flows
  - Independent Mechanism Analysis
  - Manifold Entropy
date: 2026-12-19
content_hash: a5ad8d0cf72300a2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/) for clean math rendering, diagrams, and cross-venue search.

# From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows

**Conference**: ICLR 2027  
**arXiv**: [2602.06940](https://arxiv.org/abs/2602.06940)  
**OpenReview**: [https://openreview.net/forum?id=gXi2tEYJiw](https://openreview.net/forum?id=gXi2tEYJiw)  
**Area**: Self-Supervised Learning  
**Keywords**: Unsupervised Disentanglement, Normalizing Flows, Independent Mechanism Analysis, Manifold Entropy, Nonlinear PCA  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/](https://en.papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/)  

## TL;DR
This paper introduces Entropy-Ordered Flows (EOFlows), a bijective normalizing flow framework that combines a stochastic Hadamard orthogonality regularizer with noise inflation to achieve unsupervised geometric disentanglement and post-hoc manifold-entropy ordering at image scale, reproducing up to 154 sparse, interpretable features across random seeds on CelebA (an order of magnitude more than tuned $\beta$-VAE variants).

## Background & Motivation
Discovering latent features that are both semantically meaningful and reproducible across random seeds without supervision remains a central open problem in representation learning. Classical identifiability results (Hyvärinen & Pajunen, 1999; Locatello et al., 2019) prove that purely unsupervised disentanglement is impossible without an inductive bias: in any generative model with a standard normal prior, rotational invariance means an arbitrary latent rotation leaves the data distribution unchanged, giving intrinsic factors no reason to align with coordinate axes. Dominant unsupervised approaches such as $\beta$-VAE, $\beta$-TCVAE, FactorVAE, and AnnealedVAE rely on a fixed low-dimensional bottleneck that trades reconstruction fidelity against disentanglement, and even after careful tuning they reliably reproduce at most 10–20 features on natural images like CelebA.

Independent Mechanism Analysis (IMA) offers a principled geometric inductive bias: requiring the columns of the decoder Jacobian to be pairwise orthogonal almost everywhere induces an orthogonal curvilinear coordinate system in data space, breaking rotational symmetry and reducing to Principal Component Analysis (PCA) in the linear regime. However, earlier efforts to embed the IMA contrast (the Hadamard regularizer) into normalizing flows—notably Principal Component Flows (PCF)—failed to scale beyond low-dimensional synthetic benchmarks ($D < 10$) due to Jacobian computation costs and manifold overfitting. Meanwhile, injective manifold flows ($\mathcal{M}$-flows, Rectangular Flows) and Nested Dropout Flows (NDFlows) must commit to a reconstruction loss and a fixed bottleneck or training-time ordering schedule, lacking an information-theoretic ranking of learned directions.

The authors approach this by decoupling geometric disentanglement from dimension ordering within a full-dimensional bijective flow. **Core idea: train a fully connected normalizing flow with learnable $D \times D$ mixing layers on noise-inflated images using a single-column stochastic Jacobian-vector product (JVP) estimator of the Hadamard orthogonality regularizer, then rank all $D$ latent coordinates post-hoc by their 1D manifold entropy from "core" to "detail" to obtain a nonlinear generalization of PCA with an inference-time adjustable bottleneck and no reconstruction loss.**

## Method

### Overall Architecture
EOFlows learn an invertible mapping $\bar{\bm{z}} = \bar{\bm{f}}(\bar{\bm{x}})$ and $\bar{\bm{x}} = \bar{\bm{g}}(\bar{\bm{z}}) = \bar{\bm{f}}^{-1}(\bar{\bm{z}})$ between data space $\mathbb{R}^D$ and a standard normal latent space $\mathbb{R}^D$. During training, each clean image is first perturbed with freshly sampled isotropic Gaussian noise to prevent manifold collapse, then passed through a coupling flow equipped with learnable QLU mixing matrices to optimize maximum likelihood alongside a single-column stochastic JVP estimate of the Hadamard orthogonality penalty on the decoder Jacobian. After training finishes, all $D$ latent dimensions are sorted in descending order of their 1D manifold entropy $H_i$; truncating to the top $C$ high-entropy "core" dimensions and zeroing out the remaining $D-C$ "detail" dimensions at inference time turns the bijective flow into a flexible autoencoder for compression, denoising, and controllable generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clean image x"] --> B["Noise Inflation & Anti-Overfitting<br/>Fresh σ_ε Gaussian noise per step"]
    B --> C["Learnable QLU-Mixing Coupling Flow<br/>12 affine coupling blocks + W=QLU"]
    C --> D["Stochastic Hadamard Regularizer<br/>MLE + 1-column JVP orthogonality gap"]
    D -->|Post-training| E["Manifold Entropy Ordering & Bottleneck<br/>Sort by H_i and truncate to top C dims"]
    E --> F["Disentangled features, compression & denoising"]
```

### Key Designs

**1. Noise Inflation & Anti-Overfitting: Preventing manifold collapse and memorization in bijective flows**

Natural images reside near low-dimensional manifolds, and any finite dataset is a zero-dimensional point cloud where a flexible bijective flow can drive likelihood to infinity by collapsing off-manifold directions or memorizing training points. EOFlows counter this by inflating every image with fresh isotropic Gaussian noise $\bar{\bm{x}}_{\bm{\epsilon}} = \bar{\bm{x}} + \sigma_{\bm{\epsilon}} \bm{\epsilon}$ at every training step ($\sigma_{\bm{\epsilon}} = 0.05$ in the main CelebA experiments), which converts maximum likelihood into fitting a smooth, bounded Gaussian kernel density estimate $\frac{1}{N}\sum_n \mathcal{N}(\bar{\bm{x}}_n, \sigma_{\bm{\epsilon}}^2 \bm{I}_D)$.

Unlike convolutional architectures that combat overfitting by hard-coding spatial locality, isotropic noise is invariant to orthogonal rotations of the data space and imposes no pixel-basis bias. It also establishes a clear noise floor $H_{\sigma_{\bm{\epsilon}}} = \frac{1}{2}\log(2\pi e\,\sigma_{\bm{\epsilon}}^2)$ in the manifold entropy spectrum: dimensions carrying true data variation sit above this floor, while noise-dominated detail coordinates straighten into lines orthogonal to the data manifold and can be discarded cleanly at inference time.

**2. Learnable QLU-Mixing Coupling Flow: Giving the regularizer freedom to rotate the latent basis**

While maximum likelihood is invariant to latent rotations, the Hadamard regularizer explicitly depends on the latent coordinate basis. Standard Real NVP / GLOW affine coupling layers transform only half of the coordinates element-wise conditioned on the other half; if inter-block mixings are frozen or omitted, the regularizer cannot rotate the representation into an orthogonal coordinate frame, causing different seeds to settle into incompatible compromises. EOFlows therefore pair 12 fully connected affine coupling blocks (two-hidden-layer MLPs of width 1024, deliberately avoiding convolutions) with 12 learnable dense $D \times D$ mixing layers inserted between blocks and after the final block.

To avoid $O(D^3)$ determinants and inverses during training while sidestepping the severe ill-conditioning of direct LU factorizations of random orthogonal matrices, each mixing matrix is parameterized as $W = QLU$. Here $Q$ is a fixed random orthogonal matrix, $L$ is unit lower triangular, and $U$ is upper triangular with positive diagonal entries $\exp(s_i)$, with both $L$ and $U$ initialized to the identity. This yields an exact log-determinant $\sum_i s_i$, fast inversion via two triangular solves, and well-conditioned optimization from initialization.

**3. Stochastic Hadamard Regularizer: Scaling IMA orthogonality to image dimensions with a PCA guarantee**

Geometric disentanglement requires the decoder Jacobian $\bar{\bm{J}}(\bar{\bm{z}}) = \partial \bar{\bm{g}} / \partial \bar{\bm{z}}$ to have pairwise orthogonal columns almost everywhere. Invoking Hadamard's inequality $|\bm{A}| \le \prod_{i=1}^D \|\bm{A}_i\|_2$ (with equality iff the columns are orthogonal), EOFlows augment negative log-likelihood $\bar{\mathcal{L}}_{\text{ML}}$ with a soft orthogonality penalty:

$$\bar{\mathcal{L}}_{\text{EO}}(\bar{\bm{x}}) = \bar{\mathcal{L}}_{\text{ML}}(\bar{\bm{x}}) + \bar{\lambda}\cdot\bar{\mathcal{L}}_{\text{H}}(\bar{\bm{x}}), \qquad \bar{\mathcal{L}}_{\text{H}}(\bar{\bm{x}}) = \sum_{i=1}^D \log \big\|\bar{\bm{J}}_i(\bar{\bm{f}}(\bar{\bm{x}}))\big\|_2 - \log \big|\bar{\bm{J}}(\bar{\bm{f}}(\bar{\bm{x}}))\big| \ge 0$$

Evaluating all $D$ Jacobian columns per sample is prohibitive at $D=2352$ or $12288$. Because the log-determinant term is already computed by the likelihood pass, EOFlows estimate the column-norm sum by sampling one uniform column index $i_j \sim \mathcal{U}\{1,\dots,D\}$ per batch item $j$ and running a single batched forward-mode Jacobian-vector product $\texttt{jvp}(\bar{\bm{g}}, \bar{\bm{z}}^j, \hat{\bm{e}}_{i_j})$ through the decoder, yielding $\widehat{\mathcal{L}}_{\text{H}} = \frac{1}{B}\sum_{j=1}^B (D \log \|\bar{\bm{J}}_{i_j}(\bar{\bm{z}}^j)\|_2 - \log |\bar{\bm{J}}(\bar{\bm{z}}^j)|)$. This estimator is strictly unbiased for any batch size $B$ and adds only a $2.5\times$ wall-clock overhead over a plain fully connected NF ($4.2\times$ for the convolutional model). In Appendix C, the authors prove that for an affine decoder $\bar{\bm{g}}(\bar{\bm{z}}) = A\bar{\bm{z}} + b$, the global minimizer of $\bar{\mathcal{L}}_{\text{EO}}$ for any $\bar{\lambda} > 0$ is exact PCA up to permutations and sign flips, and that the objective is strictly equivariant to orthogonal changes of the data basis.

**4. Manifold Entropy Ordering & Bottleneck: Post-hoc nonlinear compression and denoising without a reconstruction loss**

When decoder Jacobian columns are nearly orthogonal, the total model entropy decomposes additively into 1D manifold entropies along each coordinate line $\mathcal{U}_i$, $H(q) = \sum_{i=1}^D H_i - \mathcal{I}$, where the residual redundancy $\mathcal{I} = \mathbb{E}[\bar{\mathcal{L}}_{\text{H}}]$ is driven close to zero. The manifold entropy of latent coordinate $i$ is:

$$H_i = \mathbb{E}_{\bar{\bm{z}} \sim p(\bar{\bm{z}})}\!\left[\frac{1}{2}(1 + \log 2\pi) + \log \big\|\bar{\bm{J}}_i(\bar{\bm{z}})\big\|_2\right]$$

In the linear limit, sorting by $H_i$ is identical to sorting PCA components by explained variance. After training, ranking all $D$ coordinates by decreasing $H_i$ separates high-entropy "core" semantics from low-entropy "detail" noise. At inference time, selecting any bottleneck $C < D$ and decoding $\widehat{\bm{x}}_{\downarrow C} = \bar{\bm{g}}([\bar{\bm{f}}_{\le C}(\bar{\bm{x}}), \mathbf{0}])$ performs an approximate orthogonal projection onto the $C$-dimensional reconstruction manifold, delivering competitive rate–distortion compression and denoising despite having no reconstruction term in the objective.

### Loss & Training
- **Objective**: Per-sample, per-dimension loss $(\bar{\mathcal{L}}_{\text{ML}} + \bar{\lambda}\widehat{\mathcal{L}}_{\text{H}})/(BD)$ with $\bar{\lambda}=1$ as default (swept over $\{0, 0.01, 0.1, 1, 3, 10\}$).
- **Optimization & Scaling**: On CelebA $28\times 28\times 3$ ($D=2352$), the fully connected flow (178M effective / 245M stored parameters) is trained for 300–500 epochs with batch size 512, schedule-free AdamW (lr $6\times 10^{-4}$, 100 warm-up steps), and $\sigma_{\bm{\epsilon}}=0.05$, evaluated with averaged weights. For $64\times 64$ CelebA ($D=12288$, $\sigma_{\bm{\epsilon}}=0.1$), a 69.1M-parameter 3-stage Haar + convolutional GLOW flow feeds its coarsest 768 dimensions into a 12-block fully connected flow.

## Key Experimental Results

### Main Results
Comparison of cross-seed feature stability, core orthogonality (Hadamard gap), pixel sparsity (ENZ: effective percentage of non-zero pixels), and disentanglement metrics on CelebA ($28\times 28$, fully connected, 300 epochs) and dSprites / Shapes3D ($64\times 64$, convolutional, 100 epochs) (Table 1):

| Model | CelebA Stability $\uparrow$ | CelebA Orthog. $\downarrow$ | CelebA Sparsity min/mean $\downarrow$ | CelebA TAD $\uparrow$ | dSprites MIG / DCI $\uparrow$ | Shapes3D MIG / DCI $\uparrow$ |
|-------|------|------|------|------|------|------|
| **EOFlow ($\bar{\lambda}=1$)** | **121 ± 5** (500ep: **154 ± 10**) | **0.041 ± .001** | **0.03 / 0.20** | 0.72 ± .01 | 0.14 / 0.07 | 0.15 / **0.52** |
| **EOFlow ($\bar{\lambda}=0.1$)** | 25.0 ± 3.6 | 0.17 ± <.01 | 0.09 / 0.32 | **1.00 ± .01** | **0.26** / 0.19 | 0.17 / 0.41 |
| NDFlow ($\nu=1$) | 8.5 ± 1.8 | 0.29 | 0.30 / 0.40 | 0.24 ± .01 | – | – |
| NDFlow ($\nu=0.1$) | 1.7 ± 1.2 | 0.46 ± <.01 | 0.32 / 0.41 | 0.58 ± .07 | – | – |
| Plain NF ($\bar{\lambda}=0$) | 0 | 1.6 ± <.1 | 0.37 / 0.41 | 0.00 ± .00 | – | – |
| FactorVAE | 15.7 ± 1.2 | 0.38 ± .07 | 0.28 / 0.37 | 0.72 ± .12 | 0.15 / 0.14 | 0.13 / 0.14 |
| $\beta$-TCVAE | 10.3 ± 1.2 | 0.55 ± .01 | 0.33 / 0.41 | 0.44 ± .01 | **0.26 / 0.25** | 0.31 / 0.42 |
| $\beta$-VAE | 9.7 ± 2.5 | 0.50 ± .01 | 0.32 / 0.41 | 0.46 ± .03 | 0.06 / 0.06 | 0.22 / 0.25 |
| AnnealedVAE (100ep) | 5.4 ± 1.4 | 0.77 ± .05 | 0.36 / 0.43 | 0.40 ± .10 | 0.06 / 0.04 | **0.35** / 0.20 |
| Noisy PCA (linear ref.) | (653 ± 9) | (0) | 0.30 / 0.47 | 0.52 | – | – |

Rate–distortion denoising error on held-out CelebA images (Table F.2; noisy input $\sigma_{\bm{\epsilon}}=0.05$ to clean target, MSE $\times 10^{-3}$). A single EOFlow truncated at inference time outperforms dedicated denoising autoencoders trained separately for each bottleneck size $C$ once $C \ge 100$:

| Model | $C=10$ | $C=20$ | $C=50$ | $C=100$ | $C=200$ | $C=500$ |
|-------|------|------|------|------|------|------|
| Small Denoising AE (9M, 1 model per $C$) | **11.95** | **7.98** | **4.76** | 3.17 | 2.02 | 1.65 |
| Large Denoising AE (122M, 1 model per $C$) | 18.58 | 13.41 | 8.68 | 6.12 | 4.21 | 3.14 |
| **EOFlow ($\bar{\lambda}=1$, single model)** | 14.66 | 9.40 | 4.96 | **3.00** | **1.77** | **0.99** |

### Ablation Study
Mixing-layer architecture ablation on CelebA (Table G.1, 100 epochs, 3 seeds per arm; stable features counted via Hungarian-matched polar-factor $\cos^2 \ge 0.5$):

| Config | Held-out NLL $\downarrow$ | Hadamard Gap $\bar{\mathcal{L}}_{\text{H}}/D \downarrow$ | $C=100$ Prior FID $\downarrow$ | Stable Features (3 seed pairs) | Note |
|--------|------|------|------|------|------|
| `ref` (12 learnable QLU mixings) | **-1.291** | **0.012** | 29 | **54 / 46 / 40** (mean 46.7) | 39.0 lie within the top-100 core dims |
| `last1` (only final mixing learnable) | -1.285 | 0.017 | **28** | 9 / 11 / 7 (mean 9.0) | Matches NLL/FID, but 5× fewer stable features |
| `frozen` (all 12 mixings frozen) | -1.262 | 0.030 | 42 | 2 / 3 / 5 (mean 3.3) | Cannot rotate latent basis across seeds |
| `nomix` (permutations only) | -1.251 | 0.027 | 37 | *1827 / 1828 / 1824* | Spurious pixel-tail lock-in; only 9.3 in top-100 |
| `noperm` (couplings only) | -1.247 | 0.025 | 38 | *1834 / 1838 / 1843* | Spurious pixel-axis lock-in; only 4.0 in top-100 |

### Key Findings
- **Learnable mixings buy reproducibility rather than likelihood**: Keeping only the final mixing learnable (`last1`) comes within 0.006 nats/dim in NLL and 1 FID point of the full model, yet cross-seed stability collapses from 46.7 to 9.0 features. Conversely, removing mixings (`nomix`/`noperm`) creates a deceptive 1800+ stability score solely because identity-initialized coupling blocks stay locked onto single-pixel noise axes beyond rank 300, reproducing only 4.0–9.3 of the top-100 core features.
- **$\bar{\lambda}=1$ is a sharp sweet spot between NF and PCA**: Sweeping $\bar{\lambda}$ from $0$ to $10$ monotonically improves orthogonality and coordinate linearity, while held-out NLL, stability, and sparsity peak at $\bar{\lambda}=1$. At $\bar{\lambda}=10$, the stochastic estimator's variance overwhelms the likelihood term by $\sim 4000\times$ in per-step loss variance, degrading both FID and stability despite PCA residing in the model class.
- **Pixel sparsity emerges from the data distribution, not spatial architecture**: Training a fully connected EOFlow on CelebA images with all pixels scrambled by a fixed random permutation $\bm{P}$ and un-shuffling the learned coordinates via $\bm{P}^T$ recovers the exact same local features (eyes, mouth, eyeglasses, ENZ down to 0.06) and identical cross-seed stability (65.6 vs 63).
- **Noise floor necessity and $64\times 64$ scaling**: Lowering $\sigma_{\bm{\epsilon}}$ to 0.01 or 0.002 causes most runs to diverge or severely overfit (train–val NLL gap jumps from 0.035 to 0.214). At $64\times 64$ ($D=12288$), the multiscale convolutional EOFlow preserves the full PCA entropy span (4.81 nats), achieves a 0.0079 Hadamard gap, and cuts $C=100$ denoising MSE by $13.5\times$ relative to an unregularized flow.

## Highlights & Insights
- **Solving both the scalability and evaluation traps of IMA**: A single batched forward-mode JVP per sample scales unbiased Hadamard regularization to $D=12288$ at $2.5\times$–$4.2\times$ cost. Equally important, the authors show that naive raw squared-cosine Jacobian matching is severely inflated by the data variance spectrum (producing 338 spurious matches on randomly rotated PCA), and fix it by matching polar (orthonormal) factors instead.
- **Decoupling representation geometry from bottleneck selection**: Unlike $\beta$-VAEs or injective flows that must lock in a latent dimension $C$ before training, EOFlows learn an orthogonal full-dimensional geometry first and let manifold entropy reveal the intrinsic signal-vs-noise boundary after training—turning bottleneck size into a free inference-time slider.
- **Empirical proof that local image features are intrinsic**: Recovering localized facial parts (3%–6% pixel support) with a pixel-agnostic MLP flow trained on randomly permuted pixels provides compelling evidence that sparse local semantics arise from the interaction of the data distribution with geometric orthogonality, rather than from convolutional inductive biases.

## Limitations & Future Work
- **Topological mismatch on multi-modal data (author-acknowledged)**: Bijective normalizing flows struggle to map disconnected modes (e.g., distinct digit or object classes in MNIST or ImageNet) onto a unimodal Gaussian prior because the Jacobian determinant must diverge between modes, directly conflicting with the Hadamard penalty's push for smooth orthogonal grids. CelebA's single connected "face" manifold avoids this issue.
- **High-$\bar{\lambda}$ estimator variance and $O(D^2)$ mixing cost**: Single-column JVP variance dominates training at large $\bar{\lambda}$ (stratified sampling in Remark B.1 cuts variance $24$–$380\times$ only when $B \ge D$, which rarely holds for images). Meanwhile, dense QLU mixings scale quadratically in $D$, necessitating multiscale convolutional architectures at higher resolutions that partly sacrifice exact pixel-basis equivariance.
- **Future directions**: Combining EOFlows with mixture priors, class-conditional flows, or continuous normalizing flows could address multi-modal topology, while control variates or multi-column JVP sampling could stabilize stronger orthogonality regimes.

## Related Work & Insights
- **vs $\beta$-VAE / FactorVAE / $\beta$-TCVAE**: These injective models benefit from an implicit orthogonality bias but suffer from fixed bottlenecks and posterior collapse, reproducing at most 10–16 features on CelebA; EOFlows make orthogonality explicit in a bijective flow, scaling to 150+ stable features while remaining competitive on dSprites and Shapes3D.
- **vs Principal Component Flows (PCF)**: PCF introduced the IMA contrast to normalizing flows using encoder-row VJPs without noise inflation or entropy ordering, remaining limited to $D < 10$; EOFlows use decoder-column JVPs directly tied to manifold entropies alongside QLU mixings and noise inflation, scaling to $D=2352$–$12288$.
- **vs Nested Dropout Flows (NDFlows)**: NDFlows enforce dimension ordering during training via stochastic reconstruction losses, which hurts training stability, saturates denoising at larger $C$, and yields fewer than 9 stable features; EOFlows achieve stronger compression, denoising, and $14\times$ higher stability purely from local orthogonality and post-hoc entropy ranking.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies IMA orthogonality, unbiased 1-column JVP estimation, QLU mixings, noise inflation, and post-hoc manifold-entropy bottlenecks into a principled nonlinear PCA framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers CelebA (28×28 and 64×64), dSprites, Shapes3D, pixel-permutation/rotation equivariance, rate–distortion denoising, and thorough mixing/noise ablations with rigorous polar-factor stability and ENZ sparsity metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear geometric intuition, honest failure analysis, a rigorous linear-to-PCA proof, and a minimal PyTorch implementation in the appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling bijective-flow alternative to $\beta$-VAEs for unsupervised disentanglement, offering transferable tools for scalable Jacobian regularization and post-hoc representation compression.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Disentanglement of Variations with Multimodal Generative Modeling](../../ICLR2026/self_supervised/disentanglement_of_variations_with_multimodal_generative_modeling.md)
- [\[ICLR 2026\] Maximizing Incremental Information Entropy for Contrastive Learning](../../ICLR2026/self_supervised/maximizing_incremental_information_entropy_for_contrastive_learning.md)
- [\[ICLR 2026\] ZeroSiam: An Efficient Asymmetry for Test-Time Entropy Optimization without Collapse](../../ICLR2026/self_supervised/zerosiam_an_efficient_asymmetry_for_test-time_entropy_optimization_without_colla.md)
- [\[AAAI 2026\] BCE3S: Binary Cross-Entropy Based Tripartite Synergistic Learning for Long-tailed Recognition](../../AAAI2026/self_supervised/bce3s_binary_cross-entropy_based_tripartite_synergistic_learning_for_long-tailed.md)
- [\[ECCV 2024\] Rethinking Unsupervised Outlier Detection via Multiple Thresholding](../../ECCV2024/self_supervised/rethinking_unsupervised_outlier_detection_via_multiple_thresholding.md)

</div>

<!-- RELATED:END -->
