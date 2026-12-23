---
title: >-
  [Paper Note] Elastic Spectral State Space Models for Train-Once Budgeted Inference
description: >-
  [NeurIPS 2026][Others][State Space Models] Proposes ES-SSM, an operator-approximation elastic sequence framework combining Hankel spectral filtering, input-adaptive gating, and budget dropout for train-once budgeted inference.
tags:
  - NeurIPS 2026
  - Others
  - State Space Models
  - Elastic Inference
  - Operator Approximation
date: 2026-10-29
content_hash: 395d8df476351b36
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/elastic_spectral_state_space_models_for_train_once_budgeted_inference/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/elastic_spectral_state_space_models_for_train_once_budgeted_inference/) for clean math rendering, diagrams, and cross-venue search.

# Elastic Spectral State Space Models for Train-Once Budgeted Inference

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22488](https://arxiv.org/abs/2601.22488)  
**Area**: LLM Efficiency  
**Keywords**: State space models, elastic inference, Hankel spectral filtering, operator approximation, budget dropout  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/elastic_spectral_state_space_models_for_train_once_budgeted_inference/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/elastic_spectral_state_space_models_for_train_once_budgeted_inference/)  

## TL;DR
Addressing the deployment bottleneck across heterogeneous platforms, ES-SSM leverages Hankel spectral operator approximation coupled with input-adaptive gating and log-scale budget dropout to enable train-once, export-many budgeted inference without search or fine-tuning.

## Background & Motivation
Modern sequence models are overwhelmingly trained at a monolithic computational capacity, yet real-world production environments require deployment across profoundly heterogeneous platforms ranging from high-throughput cloud clusters to edge accelerators and power-constrained microcontroller units. Traditional engineering approaches tackle this gap either by training an ensemble of separate model variants across predetermined capacities or by distilling large teacher models into specialized students. Although capable of delivering satisfactory accuracy at targeted checkpoints, each discrete operational budget demands independent training cycles, data calibration, and maintenance overhead, severely restricting dynamic workload adaptation and multiplying development costs.

Elastic neural networks offer an appealing train-once alternative by embedding multiple operational configurations within a single shared parameter supernet. Prominent architectural frameworks such as Slimmable Networks, Once-for-All, MatFormer, and MatMamba achieve flexibility by shrinking physical dimensions, namely attention width, network depth, feed-forward network expansion ratios, or SSM hidden state dimensions. However, because these architectural modifications prune parameter matrices with only an indirect connection to the functional degradation of the underlying sequence operator, they frequently induce severe representational collapse at aggressive reduction budgets and require intricate multi-stage optimization schedules.

This paper approaches sequence elasticity from a foundational operator-approximation perspective. In long-sequence modeling—particularly within state space models (SSMs)—the critical computational primitive is long-range token mixing via causal convolution. Spectral SSMs represent this convolutional operator using an ordered basis derived from a positive semidefinite Hankel matrix, where each spectral channel naturally reflects a level of operator resolution. Nonetheless, standard full-capacity training scatters essential predictive signals arbitrarily across channels or relies on destructive cross-channel cancellations, causing naive channel truncation to fail catastrophically. **The core idea is to pair a fixed Hankel spectral eigenbasis with input-adaptive channel-wise gating and train the network via log-scale budget dropout, forcing low-index channels to form self-sufficient predictive representations while high-index channels supply progressive refinements under larger budgets.**

## Method

### Overall Architecture
ES-SSM establishes an operator-approximation paradigm for budgeted sequence modeling within a standard pre-norm residual block backbone. The macro-architecture alternates between the elastic spectral sublayer $\mathcal{S}_K$ and standard tokenwise feed-forward network (FFN) blocks. The input sequence $u_{1:L}$ is first normalized via LayerNorm and fed into the spectral sublayer. Inside the sublayer, fixed Hankel spectral filters perform causal temporal convolution across the entire sequence via an efficient real-valued fast Fourier transform (rFFT), while a lightweight gating MLP evaluates tokenwise hidden features to emit input-adaptive channel modulation weights. For any specified inference budget $K \le \overline{K}$, direct prefix truncation slices the first $K$ spectral channels and their associated projections, immediately producing a standalone, mechanically prefix-consistent compact model without retraining.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Sequence u"] --> LN1["Pre-LN LayerNorm"]
    LN1 --> GBF["Fixed Hankel Spectral Convolution<br/>Shared 2L real-FFT temporal filtering"]
    LN1 --> MLP["Input-Adaptive Channel Gating<br/>Lightweight MLP predicts tokenwise logits"]
    GBF --> BPT["Direct Prefix Truncation & Scaling<br/>Keep leading K channels with 1/√K norm"]
    MLP --> BPT
    BPT --> CP["Channel Projection & Summation<br/>Stack projections into output dimension"]
    CP --> Res1["Residual Connection + DropPath"]
    Res1 --> FFN["Two-layer FFN Block + Pre-LN"]
    FFN --> Out["Block Output r(out)"]
```

### Key Designs

**1. Hankel Spectral Operator Parameterization: Replacing Architectural Pruning with Operator Resolution**

A discrete-time linear dynamical state space model $x(t) = A x(t-1) + B u(t), y(t) = C x(t) + D u(t)$ with symmetric stable state transition matrix $A = U \Lambda U^\top$ decomposes into a causal convolution kernel $G(\tau) = C A^\tau B = \sum_{\ell=1}^N \lambda_\ell^\tau (C U)_{:\ell} (U^\top B)_{\ell:}$. Rather than learning volatile system matrices directly, ES-SSM leverages the fact that the time-dependent scalar traces are geometric vectors $\nu(\lambda) = [1, \lambda, \dots, \lambda^{L-1}]^\top$. By computing the leading eigenvectors of the positive semidefinite Hankel matrix $Z_{ij} = \int_0^1 (1-\rho)^2 \rho^{i+j-2} d\rho = \frac{2}{(i+j)^3 - (i+j)}$, the model extracts universal, data-independent causal spectral channels $\Phi_k = \{\phi_k(\tau)\}_{\tau=0}^{L-1}$. The sequence kernel is approximated as:
$$G(\tau) \approx \sum_{k=1}^K M_k \phi_k(\tau)$$
where $M_k \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ denotes the learned channel projection matrix. Because Hankel eigenvalues decay exponentially, retaining the first $K$ spectral channels provides an operator-level approximation with provable error bounds, grounding elasticity in functional approximation theory rather than heuristic parameter pruning.

**2. Input-Adaptive Channel Gating with Mechanically Consistent Prefix Truncation**

Static channel mixing cannot modulate spectral contributions across varying linguistic contexts and temporal dynamics. ES-SSM integrates an input-adaptive scalar gate for every retained channel. For an input token $u(t)$, an MLP computes channel logits:
$$s(t) = W_{g,2} \text{GELU}(W_{g,1} u(t) + b_{g,1}) + b_{g,2}$$
with hidden dimension $d_g = d_{\text{in}} / 2$ and output bias initialized to $b_{g,2} \equiv -2$ to prevent disruptive initial perturbations. Under runtime budget $K$, the applied gate coefficient for channel $k \le K$ is defined as:
$$g_k^{(K)}(t) = \frac{1}{\sqrt{K}} \operatorname{sigmoid}(s_k(t))$$
This formulation guarantees mechanical prefix consistency: because logit $s_k(t)$ is produced strictly by the $k$-th row of $W_{g,2}$ and $b_{g,2}$, slicing away rows and parameters for indices $j > K$ leaves the forward computation of retained channels $k \le K$ completely identical up to the deterministic normalizer $1/\sqrt{K}$. An exported compact model requires no parameter re-tuning or channel re-indexing.

**3. Budget Dropout Training with Full-Capacity Anchor Cadence**

To ensure that direct prefix truncation remains reliable after training, ES-SSM matches training execution to inference-time truncation via budget dropout. Following an initial warmup period of $E_{\text{warmup}}$ epochs at full capacity $\overline{K}$, every $n_{\text{full}}$ optimization steps (default $n_{\text{full}} = 8$) executes a full-capacity anchor update with $K_{\text{train}} = \overline{K}$. For all remaining steps, a target budget is drawn via log-scale sampling:
$$K_{\text{train}} = \arg\min_{k \in \mathcal{K}} \Big| k - K_{\min} \left(\overline{K} / K_{\min}\right)^\xi \Big|, \quad \xi \sim \text{Unif}[0, 1]$$
Log-scale sampling exerts heavy gradient pressure on small-budget prefixes where each channel has a large marginal impact. Under this nested sampling regime, early channels are updated across a vast majority of minibatches ($p_i \ge p_j$ for $i < j$), forcing them to capture dominant low-frequency sequence dependencies independently, while the periodic anchor step guarantees a minimum update cadence of $1/n_{\text{full}}$ for tail channels to prevent higher-order refinements from withering.

### Loss & Training
ES-SSM trains end-to-end using standard cross-entropy or task-specific supervised loss without auxiliary distillation objectives:
$$\mathcal{L}_{\text{train}}(\theta) = \mathcal{L}_{\text{task}}(F_\theta(u; K_{\text{train}}), y)$$
Temporal convolutions are executed in parallel via length-$2L$ real fast Fourier transforms (rFFT) and complex multiplications. Because the eigenvalues of the Hankel matrix span several orders of magnitude, running spectral arithmetic in half precision introduces severe numerical truncation bias on fine-grained channels. ES-SSM implements an exact precision policy: the backbone operates in bfloat16 under PyTorch AMP, whereas the FFTs, complex multiplies, and inverse FFTs inside the spectral branch are strictly cast to float32. Training utilizes AdamW with cosine decay and gradient norm clipping.

## Key Experimental Results

### Main Results
On byte-level language modeling using the SlimPajama 627B dataset ($L=2048$, 30B byte-tokens, ~1.3B parameter scale at full capacity), ES-SSM is trained once at $\overline{K}=32$ and exported to ten runtime budgets $K \in \{2, 3, 4, 5, 6, 8, 12, 16, 24, 32\}$, compared against elastic architectures (MatFormer, MatMamba) and independently trained non-elastic models.

| Model Family | Budget $K$ | Params (M) | Val BPB ↓ | Test BPB ↓ | Latency (ms) | Throughput (kt/s) | Memory (GB) |
|---|---|---|---|---|---|---|---|
| **ES-SSM (Ours)** | 2 | 335.0 | 1.40 | 1.41 | 6.18 | 331.4 | 0.87 |
| **ES-SSM (Ours)** | 4 | 398.7 | 1.10 | 1.10 | 8.65 | 236.8 | 1.00 |
| **ES-SSM (Ours)** | 8 | 526.2 | 0.99 | 0.99 | 14.13 | 144.9 | 1.25 |
| **ES-SSM (Ours)** | 16 | 781.1 | 0.96 | 0.97 | 28.60 | 71.6 | 1.76 |
| **ES-SSM (Ours)** | 32 (Full) | 1291.0 | 0.95 | 0.96 | 59.83 | 34.2 | 2.78 |
| MatFormer | 2 | 341.8 | 5.32 | 5.35 | 4.52 | 453.1 | 0.84 |
| MatFormer | 8 | 577.4 | 3.76 | 3.78 | 7.19 | 284.8 | 1.40 |
| MatFormer | 32 | 1310.7 | 0.98 | 0.99 | 14.32 | 143.0 | 3.20 |
| MatMamba | 2 | 262.0 | 1.63 | 1.65 | 3.02 | 678.1 | 0.58 |
| MatMamba | 8 | 689.0 | 1.02 | 1.04 | 7.27 | 281.7 | 1.52 |
| MatMamba | 32 | 1310.0 | 1.00 | 1.00 | 11.96 | 171.2 | 2.89 |
| Transformer++ (Independent) | 2 | 354.4 | 1.04 | 1.06 | 5.11 | 400.6 | 0.75 |
| Transformer++ (Independent) | 32 | 1323.8 | 0.93 | 0.94 | 11.49 | 178.3 | 2.63 |
| GLA (Independent) | 2 | 335.0 | 1.07 | 1.08 | 3.94 | 519.8 | 0.62 |
| GLA (Independent) | 32 | 1300.0 | 0.96 | 0.97 | 8.27 | 247.6 | 2.39 |

On the Long Range Arena (LRA, ~50M parameter scale) benchmark, ES-SSM surpasses all baselines across all six tasks at full capacity, most notably solving Path-X ($L=16,384$) where Transformers fail completely:

| Model | ListOps | Text | Retrieval | sCIFAR | Pathfinder | Path-X (16k) |
|---|---|---|---|---|---|---|
| Transformer (FA-2) | 48.70 | 76.38 | 70.84 | 61.21 | 84.12 | FAIL |
| Mamba-2 | 49.60 | 85.05 | 81.31 | 78.08 | 81.03 | 74.02 |
| STU (Static Hankel) | 60.10 | 89.25 | 89.68 | 91.24 | 94.28 | 88.01 |
| **ES-SSM (Ours, Full)** | **61.70** | **92.77** | **91.49** | **92.88** | **94.44** | **93.08** |

### Ablation Study
On a 770M-parameter diagnostic setting trained on SlimPajama for 400M tokens, isolating individual components confirms the absolute necessity of budget dropout and adaptive gating:

| Configuration / Variant | $K=2$ Val BPB ↓ | $K=4$ Val BPB ↓ | $K=8$ Val BPB ↓ | $K=32$ Val BPB ↓ | Note |
|---|---|---|---|---|---|
| **ES-SSM Full Reference** | **1.965** | **1.847** | **1.822** | **1.826** | Adaptive gating + Budget Dropout |
| No Budget Dropout (Train at $\overline{K}$) | 3.974 | 4.596 | 2.797 | **1.796** | Severe low-budget collapse & non-monotonicity |
| Uniform Gating ($g_k^{(K)} = 1/\sqrt{K}$) | 2.246 | 2.091 | 2.049 | 2.052 | Loss of tokenwise adaptivity degrades all $K$ |
| Per-Channel Static Scalar Gating | 2.104 | 1.965 | 1.933 | 1.940 | Lacks input-context responsiveness |
| Anchor Cadence $n_{\text{full}} = 1$ (Always full) | 3.974 | 4.596 | 2.797 | 1.796 | Identical to no budget dropout |
| Anchor Cadence $n_{\text{full}} = \infty$ (No anchor) | 1.955 | 1.845 | 1.823 | 1.834 | Tail channels slightly undertrained at full budget |

### Key Findings
- **Elimination of Low-Budget Collapse**: Without budget dropout, naive truncation yields severe performance collapse ($K=4$ deteriorates from 1.847 to 4.596 BPB) and non-monotonic quality degradation ($K=4$ performs worse than $K=2$). Budget dropout successfully forces low-index channels to act as self-contained representations.
- **Sparsification via Input-Adaptive Gating**: Diagnostics on validation gate activity demonstrate that adaptive gating concentrates activation mass into early channels (participation ratio of 3.84 vs. 28.25 for static scalars), while still allowing high-index channels to opportunistically open on specialized tokens.
- **Substantial Training Cost Reductions**: In D4RL offline reinforcement learning, a single ES-SSM training run produces five competitive policy models matching or outperforming independently trained Decision Transformers, slashing total training wall-clock from 107.84 hours to 23.99 hours (a 77.8% saving).

## Highlights & Insights
- **Operator Approximation as an Elastic Primitive**: ES-SSM reframes sequence model elasticity away from heuristic physical dimension pruning to the functional approximation order of a linear dynamical convolution operator.
- **Strict Mechanical Consistency**: By structuring gate parameter matrices such that early channel logits are mathematically invariant to the removal of subsequent rows, exported compact models operate out-of-the-box without calibration.
- **Log-Scale Training Balances Gradient Allocation**: Log-scale sampling naturally weights subnetwork optimization according to marginal capacity gain, presenting an elegant optimization scheme broadly applicable to routing in mixture-of-experts models.

## Limitations & Future Work
- **Lack of Fused Custom Kernels**: Due to the absence of dedicated hardware-fused Triton/CUDA kernels for channel-stacked FFT contractions, ES-SSM's inference latency at small budgets does not match its theoretical parameter reduction compared to mature FlashAttention engines.
- **Discrete Budget Grids**: The current implementation operates over a predetermined discrete budget set $\mathcal{K}$, leaving continuous runtime budget adaptation for future investigation.
- **Scaling to Multi-Billion Regimes**: Experiments reach 1.3B parameters on 30B tokens; scaling the operator-elastic paradigm to multi-billion and trillion-token foundation scales remains an open frontier.

## Related Work & Insights
- **vs MatFormer / MatMamba**: While MatFormer and MatMamba nest parameter slices across FFN or SSM dimensions, they exhibit severe collapse boundaries at low capacities; ES-SSM provides smooth, monotonic quality-cost curves across extreme truncation levels.
- **vs Spectral SSM (STU)**: STU introduced fixed Hankel spectral bases for static sequence modeling; ES-SSM introduces input-adaptive gating and budget dropout to turn the spectral operator into an export-many elastic inference framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking formulation of sequence model elasticity rooted in functional operator approximation rather than architectural slicing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive cross-domain evaluation spanning language modeling, LRA, audio classification, and offline reinforcement learning.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, crystal-clear motivation, and thoroughly documented implementation details.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, train-once deploy-many solution for deploying efficient sequence models on edge and heterogeneous compute clusters.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Fractional State Space Transition for Long Sequence Modeling](https://en.papernotes.org/NeurIPS2026/llm_efficiency/fractional_state_space_transition_for_long_sequence_modeling/)
- [\[NeurIPS 2026\] PatchKV: Weight-Space Compensation of KV Cache](https://en.papernotes.org/NeurIPS2026/llm_efficiency/patchkv_weight_space_compensation_of_kv_cache/)
- [\[NeurIPS 2026\] Intrinsic Selection and Particle Resampling for Inference-Time Scaling Beyond Domain Verifiability](https://en.papernotes.org/NeurIPS2026/llm_efficiency/intrinsic_selection_and_particle_resampling_for_inference_time_scaling_beyond_do/)
- [\[NeurIPS 2026\] MARS: Enabling Autoregressive Models Multi-Token Generation](https://en.papernotes.org/NeurIPS2026/llm_efficiency/mars_enabling_autoregressive_models_multi_token_generation/)
- [\[NeurIPS 2026\] Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs](https://en.papernotes.org/NeurIPS2026/llm_efficiency/memory_inception_latent_space_kv_cache_manipulation_for_steering_llms/)

</div>

<!-- RELATED:END -->
