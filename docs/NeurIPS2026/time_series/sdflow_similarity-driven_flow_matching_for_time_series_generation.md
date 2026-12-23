---
title: >-
  [Paper Note] SDFlow: Similarity-Driven Flow Matching for Time Series Generation
description: >-
  [NeurIPS2026][Time Series][Flow Matching] Addresses exposure bias in autoregressive VQ time series generation via non-autoregressive flow matching over a low-rank manifold anchor prior with categorical variational supervision, achieving state-of-the-art long-sequence fidelity and 3-10x speedups.
tags:
  - NeurIPS2026
  - "Time Series"
  - Generative Models
  - Flow Matching
  - Vector Quantization
  - Non-Autoregressive
date: 2026-11-30
content_hash: 7c2a1e948d3b5f60
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity-driven_flow_matching_for_time_series_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity-driven_flow_matching_for_time_series_generation/) for clean math rendering, diagrams, and cross-venue search.

# SDFlow: Similarity-Driven Flow Matching for Time Series Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05736](https://arxiv.org/abs/2605.05736)  
**Code**: [https://github.com/William-Liwei/SDFlow](https://github.com/William-Liwei/SDFlow)  
**Area**: Time Series  
**Keywords**: Time Series Generation, Flow Matching, Vector Quantization, Low-Rank Manifold, Non-Autoregressive Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity-driven_flow_matching_for_time_series_generation/](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity-driven_flow_matching_for_time_series_generation/)  

## TL;DR

To eliminate cascading exposure bias in autoregressive vector-quantized time series generation, SDFlow performs non-autoregressive flow matching directly in the frozen VQ latent space using a learned low-rank manifold anchor prior and categorical velocity field supervision, delivering state-of-the-art long-sequence fidelity with 3–10× inference speedups.

## Background & Motivation

Multivariate time series generation provides critical data infrastructure across algorithmic finance, medical patient telemetry, and renewable power grid dispatch. Among generative modeling paradigms, discrete tokenization via vector-quantized autoencoders (e.g., VQ-VAE, VQGAN) has demonstrated remarkable utility by compressing continuous temporal measurements into finite codebook tokens, stripping out high-frequency sensor noise, and creating highly structured latent representations. Recent state-of-the-art architectures such as SDformer combine similarity-driven vector quantization with autoregressive Transformer modeling, establishing new performance records across standard benchmarks and proving the power of discrete representations for sequential data.

However, scaling this autoregressive discrete paradigm to long-horizon generation exposes a fundamental vulnerability: exposure bias. During training, the sequence model relies on teacher forcing with ground-truth token history, whereas during inference it must iteratively condition on its own self-generated past predictions. This train-test discrepancy causes early decoding errors to cascade and compound over long rollouts, resulting in severe distributional drift, pattern decay, and degraded long-term fidelity.

Transitioning to parallel, non-autoregressive generative models such as continuous Flow Matching directly in the VQ latent space encounters severe geometric hurdles. In standard VQ configurations, the ambient latent dimension is high ($D = L \times d_c > 3000$), yet the intrinsic data manifold is low-rank; initializing flows from standard isotropic Gaussian noise causes massive norm mismatch ($\sqrt{D}$ versus $\sqrt{L}$) and forces the velocity field to traverse an intractable probability transport distance across high-dimensional void space. Furthermore, VQ latents exhibit a dual nature—continuous spatial embeddings tied to discrete categorical assignments—making continuous MSE regression oblivious to codebook clustering while purely discrete diffusion sacrifices smooth transport trajectories. **Core idea: construct non-autoregressive flow matching over the frozen similarity-quantized VQ latent space, using a learned low-rank manifold scaffold with a kernel-smoothed anchor prior for topology-preserving local initialization, coupled with a categorical posterior that bridges discrete cross-entropy supervision to continuous velocity fields to eliminate exposure bias entirely.**

## Method

### Overall Architecture

SDFlow operates as a decoupled two-stage non-autoregressive generation pipeline. In Stage 1, a similarity-driven VQ-VAE tokenizer is pre-trained and frozen, compressing input time series sequences into normalized discrete codebook embeddings. In Stage 2, non-autoregressive flow matching is trained entirely within this frozen latent space. The latent space is factorized into a global basis and learnable low-rank coordinates to discover the low-dimensional data manifold. An auxiliary kernel-smoothed anchor prior over these coordinates provides geometrically calibrated, topology-preserving initialization points close to the data manifold. A Diffusion Transformer (DiT) conditioned on scalar timestep embeddings predicts categorical posteriors over the codebook entries, inducing a smooth continuous velocity field via expectation embeddings. Finally, the terminal continuous latents are mapped to nearest codebook vectors via cosine similarity and passed to the frozen decoder to reconstruct multivariate time series in parallel.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Multivariate Time Series"] --> B["Similarity-Driven VQ-VAE Tokenizer<br/>Cosine similarity quantization + frozen codebook"]
    B --> C["Low-Rank Manifold Decomposition & Regularization<br/>End-to-end intrinsic subspace discovery U V^T"]
    C --> D["Topology-Preserving Kernel Anchor Prior<br/>Geometrically calibrated bandwidth generates initial state z0"]
    D --> E["Categorical Flow Matching & Velocity Field Induction<br/>Cross-entropy loss drives continuous ODE integration"]
    E --> F["Nearest-Neighbor Quantization & Decoding<br/>Frozen decoder reconstructs generated series in parallel"]
```

### Key Designs

**1. Low-Rank Manifold Decomposition & Topology-Preserving Anchor Prior: Resolving the Ambient Dimension Mismatch**

Standard flow matching transports samples from standard Gaussian noise $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D)$. In typical VQ latent spaces with ambient dimension $D = L \times d_c > 3000$, unit-normalized VQ codes yield latent norm $\|\mathbf{z}^*\| = \sqrt{L}$, while Gaussian samples concentrate around $\|\mathbf{z}_0\| \approx \sqrt{D}$, creating an extreme norm disparity factor of $\sqrt{d_c} \approx 22$. Spectral analysis reveals that the true data manifold is concentrated in only dozens of principal components, meaning isotropic Gaussian samples have virtually zero probability of landing near the data manifold. SDFlow resolves this by learning a low-rank factorization of the latent space $\mathbf{Z} \approx \mathbf{U}\mathbf{V}^\top$, where $\mathbf{V} \in \mathbb{R}^{D \times r}$ forms a shared basis and $\mathbf{U} \in \mathbb{R}^{M \times r}$ provides learnable coordinates for intrinsic rank $r \ll D$.

To ensure that the coordinates form a regularized, well-behaved support for sampling, SDFlow imposes a zero-mean and unit-variance penalty:
$$\mathcal{L}_{\text{reg}} = \lambda_\mu \|\bar{\mathbf{u}}\|^2 + \lambda_\sigma |\text{std}(\mathbf{U}) - 1|$$
Over these low-rank coordinates, a continuous anchor prior is established via kernel density smoothing:
$$p_{\text{anchor}}(\mathbf{u}) = \frac{1}{N}\sum_{i=1}^N \mathcal{K}_h(\mathbf{u} - \mathbf{u}_i)$$
Crucially, this smoother serves as an auxiliary continuous initializer rather than a memory-based generator. Its bandwidth is dynamically calibrated from the average coordinate nearest-neighbor distance ($h = \alpha \bar{d}_{\text{NN}}$), bridging local gaps between anchors without over-smoothing global topology. Drawing $\mathbf{u} \sim p_{\text{anchor}}$ and projecting to $\mathbf{z}_0 = \text{normalize}_{\ell_2}(\mathbf{u}\mathbf{V}^\top)$ establishes the flow starting state. Theorem 4.1 formally proves that while Gaussian initialization incurs expected squared transport distance scaling linearly with the ambient dimension $\mathbb{E}[\|\mathbf{z} - \mathbf{z}_0\|^2] = \Theta(D)$, the manifold-anchored initialization is completely dimension-free: $\mathbb{E}[\|\mathbf{z} - \mathbf{z}_0\|^2] \leq \sigma_{\max}^2(\mathbf{V})h^2 + \epsilon^2 = O(h^2 + \epsilon^2)$, converting intractable global transport into tractable local manifold interpolation.

**2. Categorical Flow Matching for VQ Latents: Unifying Discrete Supervision with Continuous Transport**

Because VQ-VAE endpoints $\mathbf{z}_1$ correspond to discrete codebook vectors $\{\mathbf{c}_k\}_{k=1}^K$, applying standard continuous MSE regression fails to respect categorical code boundaries, resulting in blurry averaging across unrelated codes. SDFlow implements variational flow matching by modeling the endpoint distribution as a categorical posterior $q_\theta(c \mid \mathbf{z}_t) = \text{Cat}(c \mid \boldsymbol{\pi}_\theta^t(\mathbf{z}_t))$. The network outputs sequence-level logits over the $K$ codebook entries, converted to categorical probabilities via temperature-scaled softmax:
$$\pi_\theta^{t,k}(\mathbf{z}_t) = \frac{\exp(f_\theta^k(\mathbf{z}_t, t)/\tau)}{\sum_{j=1}^K \exp(f_\theta^j(\mathbf{z}_t, t)/\tau)}$$
This categorical posterior naturally induces a continuous velocity field defined through the probability-weighted expectation embedding $\boldsymbol{\mu}_\theta(\mathbf{z}_t) = \sum_{k=1}^K \pi_\theta^k(\mathbf{z}_t)\mathbf{c}_k$:
$$\mathbf{v}_\theta(\mathbf{z}_t, t) = \frac{\boldsymbol{\mu}_\theta(\mathbf{z}_t) - \mathbf{z}_t}{1 - t}$$
Under this formulation, training utilizes discrete cross-entropy loss against ground-truth token indices $\mathcal{L}_{\text{CE}}$, providing explicit code-level supervision, native uncertainty quantification, and temperature-controlled inference. Proposition 4.2 establishes that minimizing the time-weighted categorical cross-entropy directly minimizes the upper bound on the induced velocity-field mean squared error: $\mathbb{E}[\|\mathbf{v}_\theta - \mathbf{v}^*\|_2^2] \leq 2R^2(\mathcal{L}_{\text{wCE}}(\theta) - \mathcal{L}_{\text{wCE}}^*)$.

**3. Sequential Diffusion Transformer & Parallel Numerical Solver**

SDFlow employs a Diffusion Transformer (DiT) parameterized for sequential latent dynamics. The continuous latent $\mathbf{z}_t \in \mathbb{R}^{L \times d_c}$ is processed as a token sequence of length $L$. Continuous timesteps $t \in [0, 1)$ are sampled via cosine scheduling $t = 1 - \cos(\pi u^2 / 2)$ to avoid boundary singularities and injected via Adaptive Layer Normalization (AdaLN). A learnable global token prepends the sequence to capture sequence-level correlations. Training incorporates manifold mixup and pairwise normalized distance alignment $\mathcal{L}_{\text{str}}$. At inference time, parallel generation requires only $S=20$ Euler ODE integration steps, followed by nearest-codebook assignment and one-pass decoding through the frozen VQ-VAE decoder, completely bypassing sequential auto-regressive decoding loops.

### Loss & Training

Stage 2 training optimizes the combined objective:
$$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_\mu \mathcal{L}_\mu + \lambda_\sigma \mathcal{L}_\sigma + 10 \mathcal{L}_{\text{str}}$$
with hyperparameter coefficients $\lambda_\mu = 0.1$ and $\lambda_\sigma = 10.0$. Flow network weights $\theta$ are updated with learning rate $\eta_\theta = 10^{-4}$, while the manifold coordinates and basis $\mathbf{U}, \mathbf{V}$ are updated end-to-end with learning rate $\eta_{UV} = 10^{-3}$.

## Key Experimental Results

### Main Results

SDFlow was evaluated on standard short sequences ($L=24$) and challenging long sequences ($L \in \{64, 128, 256\}$) across four established benchmarks: Sines (synthetic sinusoidal signals), Stocks (financial pricing series), ETTh (industrial transformer temperatures), and Energy (multivariate sensor telemetry). Evaluation metrics include Discriminative Score (DS ↓, via a post-hoc 2-layer LSTM classifier distinguishing real from synthetic sequences; optimal is 0), Predictive Score (PS ↓, train-on-synthetic, test-on-real next-step prediction error), and Context-FID (C-FID ↓, distributional Wasserstein distance in TS2Vec contextualized embedding space).

On the critical long-sequence evaluation (Table 2), autoregressive baselines suffer pronounced degradation due to cascading exposure bias, whereas SDFlow maintains stable, high-fidelity synthesis:

| Dataset | Length | Metric | SDFlow (Ours) | SDformer-ar (AR SOTA) | TimeMAR-L (Multi-scale AR) | Relative Gain / Observation |
|---|---|---|---|---|---|---|
| **ETTh** | $L=64$ | DS ↓<br/>C-FID ↓ | **0.003 ± .000**<br/>**0.001 ± .000** | 0.018 ± .007<br/>0.018 ± .003 | 0.005 ± .004<br/>0.002 ± .002 | 83.3% DS improvement<br/>94.4% C-FID reduction |
| **ETTh** | $L=128$ | DS ↓<br/>C-FID ↓ | **0.007 ± .003**<br/>**0.001 ± .000** | 0.013 ± .005<br/>0.024 ± .001 | 0.008 ± .001<br/>0.002 ± .001 | Error accumulation eliminated<br/>95.8% C-FID reduction |
| **ETTh** | $L=256$ | DS ↓<br/>C-FID ↓ | **0.005 ± .002**<br/>**0.001 ± .000** | 0.008 ± .006<br/>0.021 ± .001 | 0.006 ± .006<br/>0.002 ± .001 | 37.5% better DS than SDformer-ar<br/>95.2% C-FID reduction |
| **Energy** | $L=64$ | DS ↓<br/>C-FID ↓ | **0.004 ± .001**<br/>**0.002 ± .000** | 0.010 ± .007<br/>0.031 ± .002 | 0.006 ± .004<br/>0.002 ± .000 | Substantially outperforms diffusion baselines |
| **Energy** | $L=128$ | DS ↓<br/>C-FID ↓ | **0.005 ± .004**<br/>**0.002 ± .000** | 0.013 ± .007<br/>0.036 ± .002 | **0.005 ± .005**<br/>0.003 ± .000 | 94.4% C-FID reduction |
| **Energy** | $L=256$ | DS ↓<br/>C-FID ↓ | **0.007 ± .006**<br/>**0.002 ± .000** | 0.017 ± .003<br/>0.041 ± .003 | 0.009 ± .005<br/>0.008 ± .001 | 58.8% better DS than SDformer-ar<br/>95.1% C-FID reduction |

In wall-clock inference speed (generating 1,024 samples at $L=24$), SDFlow completes generation in 0.04–0.05 seconds across datasets, delivering a 3.0× to 10.0× speedup over SDformer-ar (0.15–0.40s) and outperforming iterative diffusion models (Diffusion-TS: 9.57–34.92s) by over two orders of magnitude.

### Ablation Study

Controlled component ablations on Energy ($L=24$) isolate the contribution of each architectural mechanism (Table 3):

| Configuration Variant | Discriminative Score (DS) ↓ | Key Insight & Mechanism |
|---|---|---|
| **SDFlow (Full Model)** (Low-rank scaffold + learned anchor prior) | **0.006** | Full model: manifold-anchored prior + categorical flow matching |
| Flow matching in raw data space | 0.453 | Continuous flow fails in noisy, uncompressed ambient trajectory space |
| VQ latent space + Gaussian prior (no low-rank) | 0.218 | Isotropic noise suffers from norm mismatch and extreme manifold sparsity |
| VQ latent space + Anchor prior (without low-rank) | 0.173 | Uncompressed ambient dimension impairs local anchor connectivity |
| Low-rank scaffold + Gaussian prior | 0.218 | Subspace compression alone cannot overcome uninformative initial noise |
| Low-rank scaffold + Learned MLP prior | 0.213 | Parameterized neural density estimator adds non-convex optimization burdens |
| Low-rank scaffold + Linear interpolation prior | 0.047 | Validates the principle of localized latent manifold interpolation |
| Static SVD decomposition ($r=42$) | 0.094 | Heuristic offline truncation is inferior to end-to-end learned decomposition |
| KDE-only initialization (No flow integration) | 0.462 | Proves anchor prior is merely an initialization scaffold; flow is indispensable |

Regarding supervision format, categorical cross-entropy (CE) outperforms continuous MSE on latents (DS 0.006 vs 0.009 on Sines; 0.002 vs 0.005 on ETTh). In solver step ablations, $S=20$ steps (DS 0.006) fully matches $S=50$ steps (DS 0.006) and is notably superior to $S=10$ steps (0.018).

### Key Findings

- **The low-rank scaffold and anchor prior are mutually essential**: Operating in VQ space with a Gaussian prior yields poor fidelity (DS 0.218), as does using anchors without low-rank dimensionality reduction (DS 0.173). Only their synergy compresses the ambient space to its intrinsic manifold rank and bridges localized support gaps, achieving dimension-free transport complexity.
- **Anchor-based initialization does not replicate training data**: Continuous nearest-neighbor audits reveal that generated-to-train sample distances match the empirical real-to-train leave-one-out distance distribution, with copy rates remaining strictly under 1.5% (1.2% on ETTh, 0.8% on Energy). Furthermore, training Stage 2 on only 10% of latent anchors degrades DS by only 0.003 on the held-out 90%, proving that the anchor set acts as a generalizable geometric scaffold rather than a lookup memorization bank.

## Highlights & Insights

- **Theoretical resolution of the latent curse of dimensionality**: The paper mathematically proves that standard Gaussian flow matching in high-dimensional VQ spaces suffers from an ambient-dependent transport complexity of $\Theta(D)$. By anchoring the initial distribution to a learned semi-orthogonal low-rank manifold, SDFlow shrinks transport distance to an intrinsic bound $O(h^2 + \epsilon^2)$, converting global density transport into local interpolation.
- **Categorical posterior inducing continuous velocity fields**: Formulating flow endpoints as categorical posteriors allows the model to utilize discrete cross-entropy loss while inducing expected embedding velocities that govern smooth ODE integration, elegantly bridging discrete VQ codebooks with continuous flow dynamics.
- **Broad architectural transferability**: This paradigm—combining frozen discrete codebook tokenization, low-rank manifold factorization, kernel-smoothed anchor initialization, and categorical flow matching—is directly transferable to other high-dimensional generation domains hindered by autoregressive exposure bias, including 3D motion synthesis, point cloud generation, and discrete molecular modeling.

## Limitations & Future Work

- **Dataset-specific tokenization dependency**: SDFlow currently relies on dataset-specific VQ-VAE tokenizers and codebooks. Developing a universal, foundation-scale time-series tokenizer with a unified shared codebook would enable SDFlow to operate across heterogeneous multi-domain datasets without re-training Stage 1.
- **Inductive biases for non-stationary open-loop extrapolation**: While SDFlow excels at sequence generation and zero-shot historical conditioning for forecasting, it lacks specialized physical or causal inductive biases required for extreme out-of-distribution forecasting under non-stationary regime shifts.

## Related Work & Insights

- **vs SDformer**: SDformer employs similarity-driven VQ-VAE with autoregressive Transformer modeling, excelling on short sequences but deteriorating severely on long sequences due to exposure bias and sequential latency; SDFlow retains the effective tokenizer but replaces autoregression with parallel flow matching, yielding up to 95% Context-FID reduction and 3–10× faster inference.
- **vs FlowTS**: FlowTS applies rectified flow directly to raw continuous time series, lacking discrete semantic compression and suffering from high-frequency noise interference (DS 0.053–0.081); SDFlow operates on structured discrete latent manifolds, achieving far superior discriminative fidelity (DS 0.002–0.005).

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates the first low-rank manifold-anchored flow matching framework for vector-quantized time series, supported by dimension-free complexity bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across short and long sequences, spectral decay analysis, nearest-neighbor non-copying audits, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, clean mathematical derivations, and tight alignment between motivation, theory, and empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Sets a new state-of-the-art benchmark for high-fidelity, highly efficient non-autoregressive long-sequence time series generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PrismFlow: Residual Dynamics for Flow Matching in Time-Series Generation](https://en.papernotes.org/NeurIPS2026/generative_model/prismflow_residual_dynamics_for_flow_matching_in_time-series_generation/)
- [\[NeurIPS 2026\] MissPath-FM: Flow Matching with Structured Priors for Partially Observed Time Series](https://en.papernotes.org/NeurIPS2026/generative_model/misspath-fm_flow_matching_with_structured_priors_for_partially_observed_time_ser/)

</div>

<!-- RELATED:END -->
