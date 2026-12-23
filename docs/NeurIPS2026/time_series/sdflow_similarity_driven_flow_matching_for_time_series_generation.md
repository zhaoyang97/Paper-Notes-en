---
date: 2026-10-28
content_hash: b364545b648758c2
description: '[NeurIPS 2026][Time Series][Time Series Generation] Addressing the cascading
  error accumulation from exposure bias and high-dimensional transport challenges
  in autoregressive discrete time-series generation, SDFlow introduces a non-autoregressive
  flow matching framework operating entirely within a frozen VQ-VAE latent space.
  By coupling an end-to-end low-rank manifold decomposition with a topology-preserving
  anchor prior and categorical posterior supervision…'
tags:
- NeurIPS 2026
- Time Series
- Time Series Generation
- Flow Matching
- Vector Quantization (VQ-VAE)
- Non-autoregressive Generation
- Exposure Bias
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity_driven_flow_matching_for_time_series_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity_driven_flow_matching_for_time_series_generation/) for clean math rendering, diagrams, and cross-venue search.

# SDFlow: Similarity-Driven Flow Matching for Time Series Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05736](https://arxiv.org/abs/2605.05736)  
**OpenReview**: [https://openreview.net/forum?id=kVQQScjr8o](https://openreview.net/forum?id=kVQQScjr8o)  
**Code**: [https://github.com/William-Liwei/SDFlow](https://github.com/William-Liwei/SDFlow)  
**Area**: Time Series  
**Keywords**: Time Series Generation, Flow Matching, Vector Quantization (VQ-VAE), Non-autoregressive Generation, Exposure Bias  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity_driven_flow_matching_for_time_series_generation/](https://en.papernotes.org/NeurIPS2026/time_series/sdflow_similarity_driven_flow_matching_for_time_series_generation/)  

## TL;DR
Addressing the cascading error accumulation from exposure bias and high-dimensional transport challenges in autoregressive discrete time-series generation, SDFlow introduces a non-autoregressive flow matching framework operating entirely within a frozen VQ-VAE latent space. By coupling an end-to-end low-rank manifold decomposition with a topology-preserving anchor prior and categorical posterior supervision, SDFlow delivers state-of-the-art long-horizon fidelity alongside a 3–10× inference speedup.

## Background & Motivation
Time series generation underpins high-stakes applications spanning algorithmic financial modeling, clinical physiological monitoring, and power grid energy dispatch. Among modern generative paradigms, the vector-quantized variational autoencoder (VQ-VAE) combined with autoregressive (AR) sequence modeling—exemplified by SDformer—has established a competitive standard for high-fidelity generation. By mapping continuous multivariate signals into compact codebook tokens via cosine-similarity-driven quantization, this approach discards redundant noise and yields clean, discrete representations.

However, scaling this autoregressive paradigm to long-horizon temporal generation encounters three fundamental roadblocks. The primary obstacle is exposure bias: during training, AR models condition on ground-truth historical tokens via teacher forcing, whereas during inference they must condition on their own self-generated predictions. This fundamental discrepancy causes early minor deviations to compound sequentially across long horizons, leading to catastrophic degradation in extended generation. The second barrier is the curse of dimensionality: while transitioning to non-autoregressive flow matching enables global parallel sequence synthesis, flattening the VQ latent space across time yields an ambient dimension $D = L \times d_c > 3000$. Conventional isotropic Gaussian initialization exhibits severe norm mismatch ($\sqrt{D} \gg \sqrt{L}$) and sparse manifold coverage, rendering the learning of continuous transport trajectories computationally intractable. Finally, there is a structural geometric disconnect between discrete codebook supervision and continuous transport: treating discrete token embeddings with pure Euclidean MSE regression leads to mode collapse and blurred predictions, whereas purely discrete transitions destroy smooth temporal geometries.

To overcome this triad of challenges, standard flow matching in either raw data space or isotropic latent noise proves ineffective. **The core idea is to learn an end-to-end low-rank manifold decomposition with a topology-preserving anchor prior within the frozen VQ-VAE latent space, converting ambient high-dimensional transport into tractable local manifold interpolation while supervising continuous velocity fields through discrete categorical cross-entropy.**

## Method

### Overall Architecture
SDFlow operates via a decoupled two-stage generative pipeline. In Stage 1, a similarity-driven VQ-VAE tokenizer is pre-trained and completely frozen, discretizing continuous multivariate time series into compact codebook tokens. In Stage 2, non-autoregressive categorical flow matching is conducted on the frozen latent manifold. During inference, rather than decoding tokens step-by-step autoregressively, the framework samples continuous coordinates from a kernel-smoothed anchor prior, maps them onto the learned low-rank subspace to establish the initial state $\mathbf{z}_0$, and parallelly integrates a learned velocity field parameterized by a Diffusion Transformer (DiT) across minimal numerical ODE steps. The transported endpoints are mapped to nearest codebook entries and reconstructed into raw series by the frozen decoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Time Series X in R^(ℓ×d)"] --> B["Similarity-Driven VQ-VAE Encoding and Quantization<br/>Frozen continuous-discrete latent space"]
    B --> C["End-to-End Low-Rank Manifold Decomposition<br/>Learnable basis V and anchor coordinates U"]
    C --> D["Topology-Preserving Anchor Prior Sampling<br/>Kernel-smoothed local interpolation for z0"]
    D --> E["Categorical Posterior Flow Matching<br/>DiT predicts codebook distribution and velocity field"]
    E --> F["Parallel Numerical ODE Integration<br/>Euler solver with cosine time scheduling"]
    F --> G["Codebook Nearest-Neighbor Quantization & Decoding<br/>Generated time series X_hat"]
```

### Key Designs

**1. Similarity-Driven VQ-VAE Encoding and Quantization: Establishing Compact Latent Tokens**

Standard Euclidean VQ-VAE architectures frequently suffer from codebook collapse and uneven utilization when processing multivariate temporal signals, as latent vectors cluster into high-norm subregions. Stage 1 adopts a 1D convolutional residual encoder $\mathcal{E}$ to compress raw series $\mathbf{X}_{1:\ell} \in \mathbb{R}^{\ell \times d}$ into latent feature sequences $\mathbf{H}_{1:L} \in \mathbb{R}^{L \times d_c}$ at downsampling rate $s = \ell / L$. Both latent features and codebook entries $\mathcal{C} = \{\mathbf{c}_k\}_{k=0}^{K-1} \subset \mathbb{R}^{d_c}$ are normalized to unit $\ell_2$ norm, and quantization maximizes cosine similarity:
$$y_i = Q(\mathbf{h}_i) := \arg\max_{k=0,\ldots,K-1} \frac{\mathbf{h}_i}{\|\mathbf{h}_i\|} \cdot \frac{\mathbf{c}_k}{\|\mathbf{c}_k\|}$$
Combined with exponential moving average (EMA) codebook updates and dead-code resets, this design guarantees complete codebook utilization and arranges latent representations across a unit hypersphere. Once trained, the tokenizer is fully frozen, providing a clean, noise-suppressed geometric substrate for subsequent flow matching.

**2. End-to-End Low-Rank Manifold Decomposition: Bypassing High-Dimensional Transport Curse**

When the flattened latent space dimension $D = L \times d_c$ exceeds 3,000, Gaussian noise vectors concentrate at radius $\|\mathbf{z}_0\| \approx \sqrt{D}$, whereas unit-normalized data points concentrate at $\|\mathbf{z}^*\| = \sqrt{L}$, yielding a substantial norm mismatch factor of $\sqrt{d_c} \approx 22$. To resolve this discrepancy, SDFlow incorporates a low-rank factorization $\mathbf{Z} \approx \mathbf{U}\mathbf{V}^\top$, where $\mathbf{V} \in \mathbb{R}^{D \times r}$ spans a global semi-orthogonal subspace basis ($r \ll D$, typically $r \in [256, 1024]$) and $\mathbf{U} \in \mathbb{R}^{M \times r}$ constitutes a learnable matrix of continuous coordinate anchors. Crucially, $\mathbf{U}$ and $\mathbf{V}$ are not extracted via static offline SVD but are optimized end-to-end alongside the flow objective under coordinate regularization:
$$\mathcal{L}_{\text{reg}} = \lambda_{\mu} \|\bar{\mathbf{u}}\|^2 + \lambda_{\sigma} (|\text{std}(\mathbf{U}) - 1|)$$
Theoretically (Theorem 4.1), standard isotropic Gaussian flow matching incurs an expected squared transport distance scaling linearly with the ambient dimension, $\mathbb{E}[\|\mathbf{z} - \mathbf{z}_0\|^2] = D + C = \Theta(D)$. In contrast, manifold-anchored initialization bounds the transport distance strictly by the intrinsic coordinate sampling radius and subspace residual error: $\mathbb{E}[\|\mathbf{z} - \mathbf{z}_0\|^2] \le \sigma_{\max}^2(\mathbf{V})h^2 + \epsilon^2 = \mathcal{O}(h^2 + \epsilon^2)$, effectively decoupling transport complexity from ambient dimensionality.

**3. Topology-Preserving Anchor Prior Sampling: Continuous Local Initialization via Kernel Smoothing**

To sample continuous generation start points on the low-rank manifold without degenerating into an empirical lookup table or nearest-neighbor retriever, SDFlow formulates a continuous anchor prior via Gaussian kernel smoothing over normalized support coordinates $\mathbf{U}$:
$$p_{\text{anchor}}(\mathbf{u}) = \frac{1}{N} \sum_{i=1}^N \mathcal{K}_h(\mathbf{u} - \mathbf{u}_i)$$
Rather than choosing an arbitrary noise scale, the smoothing bandwidth $h$ is geometrically calibrated against the empirical local manifold connectivity: $h = \alpha \bar{d}_{\text{NN}}(\mathbf{U})$, where $\bar{d}_{\text{NN}}$ is the average nearest-neighbor Euclidean distance among support anchors. As established by classical non-parametric density estimation theory, kernel smoothing in the intrinsic $r$-dimensional space enjoys a fast mean integrated squared error rate $\mathcal{O}(N^{-4/(r+4)})$, avoiding the severe curse of dimensionality incurred in the raw ambient space $\mathcal{O}(N^{-4/(D+4)})$. Sampling proceeds by drawing a support center index uniformly, injecting perturbation $\epsilon \sim \mathcal{N}(0, h^2 \mathbf{I}_r)$, and mapping through $\mathbf{z}_0 = \text{normalize}_{\ell_2}(\mathbf{u}_{\text{new}}\mathbf{V}^\top)$. This scaffold supplies well-posed initialization points, while generative dynamics and novelty are governed entirely by the learned continuous flow.

**4. Categorical Posterior Flow Matching: Unifying Discrete Supervision and Continuous Dynamics**

To reconcile the discrete categorical nature of codebook assignments with continuous ODE velocity fields, the framework deploys a Diffusion Transformer (DiT) with adaptive layer normalization (AdaLN). At each time step $t$, the network outputs categorical logits over the $K$ codebook indices across all $L$ positions: $q_\theta(c \mid \mathbf{z}_t) = \text{Cat}(c \mid \pi_\theta^t(\mathbf{z}_t))$, normalized through temperature $\tau$. This discrete posterior analytically defines an expected continuous endpoint embedding $\mu_\theta(\mathbf{z}_t) = \sum_{k=1}^K \pi_\theta^k(\mathbf{z}_t) \mathbf{c}_k$, inducing the continuous velocity field:
$$v_\theta(\mathbf{z}_t, t) = \frac{\mu_\theta(\mathbf{z}_t) - \mathbf{z}_t}{1 - t}$$
Training is supervised directly via the cross-entropy loss against ground-truth endpoint tokens $c^*$: $\mathcal{L}_{\text{CE}} = -\mathbb{E}_{t, \mathbf{z}_t} [\sum_{i=1}^L \log \pi_\theta^{c_i^*}(\mathbf{z}_t)]$. Proposition 4.2 proves via Pinsker's inequality that minimizing this time-weighted categorical cross-entropy provides a formal upper bound on the mean squared error of the induced velocity field:
$$\mathbb{E}_{t, \mathbf{z}_t}\big[\|v_\theta(\mathbf{z}_t, t) - v^*(\mathbf{z}_t, t)\|_2^2\big] \le 2 R^2 \cdot \big(\mathcal{L}_{\text{wCE}}(\theta) - \mathcal{L}_{\text{wCE}}^*\big)$$
This structural synergy eliminates the spatial blurring associated with continuous MSE regression while preserving continuous transport and temperature-steerable inference.

### Loss & Training
The joint Stage-2 training objective combines cross-entropy with geometric regularizers:
$$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\mu} \mathcal{L}_{\mu} + \lambda_{\sigma} \mathcal{L}_{\sigma} + 10 \mathcal{L}_{\text{str}}$$
where $\mathcal{L}_{\text{str}}$ aligns normalized pairwise batch distances between low-rank coordinates and target latents, and Manifold Mixup is applied with probability $p = 0.5$. Time $t$ is sampled using a cosine schedule $t = 1 - \cos(\pi u^2 / 2)$ with $u \sim \text{Uniform}(0, 1)$ to bypass boundary singularities near $t = 1$. The network weights $\theta$ and low-rank matrices $\mathbf{U}, \mathbf{V}$ are updated with decoupled learning rates $\eta_\theta = 10^{-4}$ and $\eta_{UV} = 10^{-3}$, respectively.

## Key Experimental Results

### Main Results
Evaluations span four established benchmark datasets—Sines (synthetic), Stocks (financial), ETTh (industrial), and Energy (multivariate sensor)—evaluating unconditional generation across short sequences ($L=24$) and extended horizons ($L=64, 128, 256$). Metrics include Discriminative Score (DS ↓, post-hoc LSTM classification error from random chance, lower is better), Predictive Score (PS ↓, train on synthetic, test on real next-step forecasting error), and Context-FID (C-FID ↓, Fréchet Inception Distance evaluated on contextual TS2Vec representations). Results report mean ± standard deviation across 5 independent seeds.

Standard Short-Horizon Benchmarks ($L=24$):

| Dataset | Metric | SDFlow (Ours) | SDformer-ar (AR Baseline) | FlowTS (Flow Baseline) | Diffusion-TS (Diffusion Baseline) | TimeGAN (GAN Baseline) |
|---|---|---|---|---|---|---|
| Sines | DS ↓ | **0.006 ± .006** | 0.006 ± .004 | 0.005 ± .005 | 0.006 ± .007 | 0.011 ± .008 |
| Sines | PS ↓ | **0.092 ± .000** | 0.093 ± .000 | 0.092 ± .000 | 0.093 ± .000 | 0.093 ± .019 |
| Sines | C-FID ↓ | **0.0004 ± .000** | 0.001 ± .000 | 0.002 ± .000 | 0.006 ± .000 | 0.101 ± .014 |
| Stocks | DS ↓ | **0.003 ± .003** | 0.010 ± .006 | 0.019 ± .013 | 0.067 ± .015 | 0.102 ± .021 |
| Stocks | PS ↓ | **0.036 ± .000** | 0.037 ± .000 | 0.036 ± .000 | 0.036 ± .000 | 0.038 ± .001 |
| Stocks | C-FID ↓ | **0.001 ± .000** | 0.002 ± .000 | 0.015 ± .003 | 0.147 ± .025 | 0.103 ± .013 |
| ETTh | DS ↓ | **0.002 ± .003** | 0.003 ± .001 | 0.011 ± .015 | 0.061 ± .009 | 0.114 ± .055 |
| ETTh | PS ↓ | **0.118 ± .001** | 0.118 ± .002 | 0.118 ± .005 | 0.119 ± .002 | 0.124 ± .001 |
| ETTh | C-FID ↓ | **0.001 ± .000** | 0.008 ± .001 | 0.024 ± .001 | 0.116 ± .010 | 0.300 ± .013 |
| Energy | DS ↓ | **0.006 ± .002** | 0.006 ± .004 | 0.053 ± .010 | 0.122 ± .003 | 0.236 ± .012 |
| Energy | PS ↓ | **0.249 ± .000** | 0.249 ± .000 | 0.250 ± .000 | 0.250 ± .000 | 0.273 ± .004 |
| Energy | C-FID ↓ | **0.001 ± .000** | 0.003 ± .000 | 0.031 ± .004 | 0.089 ± .024 | 0.767 ± .103 |

Long-Horizon Scalability Comparisons ($L=64, 128, 256$):

| Dataset | Horizon | Metric | SDFlow (Ours) | TimeMAR-L (Large Model) | SDformer-ar | Diffusion-TS | TimeGAN |
|---|---|---|---|---|---|---|---|
| ETTh | $L=64$ | DS / C-FID ↓ | **0.003** / **0.001** | 0.005 / 0.002 | 0.018 / 0.018 | 0.106 / 0.631 | 0.227 / 1.130 |
| ETTh | $L=128$ | DS / C-FID ↓ | **0.007** / **0.001** | 0.008 / 0.002 | 0.013 / 0.024 | 0.144 / 0.787 | 0.188 / 1.553 |
| ETTh | $L=256$ | DS / C-FID ↓ | **0.005** / **0.001** | 0.006 / 0.002 | 0.008 / 0.021 | 0.060 / 0.423 | 0.442 / 5.872 |
| Energy | $L=64$ | DS / C-FID ↓ | **0.004** / **0.002** | 0.006 / 0.002 | 0.010 / 0.031 | 0.078 / 0.135 | 0.498 / 1.230 |
| Energy | $L=128$ | DS / C-FID ↓ | **0.005** / **0.002** | 0.005 / 0.003 | 0.013 / 0.036 | 0.143 / 0.087 | 0.499 / 2.535 |
| Energy | $L=256$ | DS / C-FID ↓ | **0.007** / **0.002** | 0.009 / 0.008 | 0.017 / 0.041 | 0.290 / 0.126 | 0.499 / 5.032 |

### Ablation Study
Ablation experiments on Energy ($L=24$) isolate the contribution of each architectural and prior component, rank settings, and solver budgets:

| Variant / Configuration | DS ↓ | C-FID ↓ | Note / Structural Impact |
|---|---|---|---|
| Direct Flow in raw data space | 0.453 | 3.210 | Fails without VQ latent discretization |
| VQ latent + Isotropic Gaussian prior | 0.218 | 1.840 | Severe norm mismatch and curse of dimensionality |
| VQ latent + Anchor prior w/o low-rank | 0.173 | 1.220 | High-dimensional ambient kernel smoothing fails |
| Low-rank scaffold + MLP prior | 0.213 | 1.560 | Amortized neural density estimator fails to converge |
| Low-rank scaffold + Naive interpolation | 0.047 | 0.410 | Preserves linear geometry but lacks topological smoothing |
| Static SVD decomposition ($r=42, h=0.06$) | 0.094 | 0.017 | Static matrix factorization underperforms dynamic joint learning |
| KDE-only baseline (No ODE flow) | 0.462 | 3.105 | Proves anchor prior only initializes; flow dynamics generate |
| **SDFlow Full Model ($r=256, h=0.06, S=20$)** | **0.006** | **0.001** | Full formulation achieves best DS and Context-FID |
| Solver budget $S=10$ ODE steps | 0.018 | 0.008 | Under-converged numerical integration |
| Solver budget $S=50$ ODE steps | 0.006 | 0.001 | Matches $S=20$ performance with 2.5× higher compute cost |

### Key Findings
- **Resilience to Exposure Bias Across Long Horizons**: At $L=256$, the autoregressive SDformer-ar exhibits notable degradation, with C-FID climbing to 0.021 on ETTh and 0.041 on Energy. SDFlow maintains steady C-FID scores of 0.001 and 0.002, achieving a 95.1%–95.2% relative error reduction and demonstrating the decisive advantage of parallel non-autoregressive transport.
- **Superiority Over Scaled AR Models**: The $\ge 40\text{M}$ parameter TimeMAR-L baseline fails to outperform the compact SDFlow (1–3 DiT layers, 4.8M parameters), highlighting the value of geometry-aware flow matching over brute-force parameter scaling.
- **Robust Generalization Without Memorization**: Training the Stage-2 flow and anchors on a restricted 10% subset of latent codes still achieves a DS of 0.009 and C-FID of 0.002 on 90% held-out test data. Raw-space nearest-neighbor distance auditing confirms that synthetic sequences mirror real held-out distance distributions, keeping sample duplication below 1.2%.
- **Order-of-Magnitude Inference Acceleration**: Generating 1,024 samples requires only 0.04–0.05 seconds, delivering a 3.0–10.0× speedup over SDformer-ar (0.15–0.40s) and a 200–800× speedup over Diffusion-TS (9.57–34.92s).

## Highlights & Insights
- **Turning High-Dimensional Transport into Local Manifold Interpolation**: By projecting into an intrinsic low-rank subspace (Theorem 4.1), transport costs shrink from an ambient dimension scaling $\Theta(D)$ down to a dimension-free manifold bound $\mathcal{O}(h^2 + \epsilon^2)$, resolving the primary failure mode of flow matching on complex discrete latent representations.
- **Pinsker Bound Bridging Discrete Tokens and Continuous Flows**: Formulating continuous velocity fields via categorical posterior expectations enables seamless discrete token supervision via cross-entropy while mathematically bounding the continuous velocity-field MSE (Proposition 4.2), avoiding spatial blurring common to continuous regression.
- **Geometrically Calibrated Anchor Smoothing**: Tying kernel bandwidth directly to the mean nearest-neighbor distance $\bar{d}_{\text{NN}}$ over normalized latent coordinates guarantees smooth manifold connectivity without manual hyperparameter search or complex auxiliary density networks.

## Limitations & Future Work
- **Tokenizer Dataset Specificity**: The current Stage-1 VQ-VAE codebook is optimized per dataset; developing a universal time-series tokenizer with shared multi-domain codebooks remains an open challenge.
- **Unconstrained Basis Optimization**: While theoretical bounds assume a semi-orthogonal basis $\mathbf{V}$, training currently uses unconstrained gradient descent; integrating explicit Stiefel manifold optimization could further solidify theoretical consistency on highly non-linear topologies.
- **Conditional Generation Extensions**: Although zero-shot forecasting via prefix-stitching was validated, extending the framework to classifier-free guided conditioning for multi-modal, text-to-time-series, or constraint-guided synthesis represents an exciting avenue.

## Related Work & Insights
- **vs. SDformer (Chen et al., NeurIPS 2024)**: While sharing similarity-driven VQ-VAE tokenization in Stage 1, SDformer employs an autoregressive transformer in Stage 2 that suffers from compounding exposure bias. SDFlow substitutes this with non-autoregressive flow matching, establishing robust long-horizon quality and parallel speedup.
- **vs. Diffusion-TS (Yuan & Qiao, 2024) / FlowTS (Hu et al., 2024)**: Diffusion-TS operates directly in continuous raw space requiring hundreds of iterative denoising steps. FlowTS applies rectified flow in raw space, struggling with complex multivariate distributions. SDFlow couples discrete VQ tokenization with manifold-anchored flow matching, dramatically outperforming both in Context-FID and inference latency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Integrates low-rank manifold discovery, kernel-smoothed anchor priors, and categorical flow matching for time-series synthesis)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Comprehensive short/long sequence evaluations, mathematical convergence proofs, strict held-out audits, and nearest-neighbor copy analysis)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear mathematical formulation, rigorous theorem proofs, and clean algorithmic exposition)
- Value: ⭐⭐⭐⭐⭐ (Effectively eliminates exposure bias in discrete sequence generation, offering both SOTA quality and millisecond-level parallel inference)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PrismFlow: Residual Dynamics for Flow Matching in Time-Series Generation](https://en.papernotes.org/NeurIPS2026/time_series/prismflow_residual_dynamics_for_flow_matching_in_time_series_generation/)
- [\[ICLR 2026\] TrajFlow: Nationwide Pseudo GPS Trajectory Generation with Flow Matching Models](../../ICLR2026/time_series/trajflow_nation-wide_pseudo_gps_trajectory_generation_with_flow_matching_models.md)
- [\[NeurIPS 2026\] MissPath-FM: Flow Matching with Structured Priors for Partially Observed Time Series](https://en.papernotes.org/NeurIPS2026/time_series/misspath_fm_flow_matching_with_structured_priors_for_partially_observed_time_ser/)
- [\[NeurIPS 2026\] Cylindrical Geodesic Flow Matching for Quasiperiodic Physiological Signal Transformation](https://en.papernotes.org/NeurIPS2026/time_series/cylindrical_geodesic_flow_matching_for_quasiperiodic_physiological_signal_transf/)
- [\[ICLR 2026\] Time-Gated Multi-Scale Flow Matching for Time-Series Imputation](../../ICLR2026/time_series/time-gated_multi-scale_flow_matching_for_time-series_imputation.md)

</div>

<!-- RELATED:END -->
