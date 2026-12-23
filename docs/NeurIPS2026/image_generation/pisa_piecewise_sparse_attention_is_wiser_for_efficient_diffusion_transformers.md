---
title: >-
  [Paper Note] PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Transformer] Addressing the severe quality degradation of conventional block sparse attention caused by truncating unselected blocks under high sparsity, PISA introduces a training-free piecewise sparse attention framework that combines exact computation for critical blocks with block-wise Taylor expansion for unselected blocks within a unified online Softmax, delivering 1.2×–2.57× lossless end-to-end acceleration across Wan2.1…
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Diffusion Transformer"
  - "Sparse Attention"
  - "Piecewise Approximation"
  - "Taylor Expansion"
  - "Training-free Acceleration"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/) for clean math rendering, diagrams, and cross-venue search.

# PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers

**Conference**: NeurIPS 2026  
**arXiv**: [2602.01077](https://arxiv.org/abs/2602.01077)  
**Code**: [https://github.com/xie-lab-ml/piecewise-sparse-attention](https://github.com/xie-lab-ml/piecewise-sparse-attention)  
**Area**: Image Generation  
**Keywords**: Diffusion Transformer, Sparse Attention, Piecewise Approximation, Taylor Expansion, Training-free Acceleration  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/](https://en.papernotes.org/NeurIPS2026/image_generation/pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/)  

## TL;DR
Addressing the severe quality degradation of conventional block sparse attention caused by truncating unselected blocks under high sparsity, PISA introduces a training-free piecewise sparse attention framework that combines exact computation for critical blocks with block-wise Taylor expansion for unselected blocks within a unified online Softmax, delivering 1.2×–2.57× lossless end-to-end acceleration across Wan2.1, Hunyuan-Video, and FLUX.

## Background & Motivation
Diffusion Transformers (DiTs) have emerged as the foundational backbone for high-fidelity visual synthesis across images and videos. However, scaling to high resolutions such as 2K/4K and generating longer video sequences leads to quadratic sequence length expansion, turning self-attention computation and high bandwidth memory (HBM) traffic into the primary inference bottleneck. While recent block sparse attention methods leverage spatiotemporal redundancy to evaluate only critical key-value blocks via static heuristics or dynamic routing, they inevitably drop unselected blocks completely.

This standard "keep-or-drop" paradigm creates a fundamental tension: dropping unselected blocks discards contextual background mass, causing severe frame flickering, blurring, and metric collapse at high sparsity ratios (e.g., >85%), while offering diminishing speedups on moderately sized sequences (e.g., 4K tokens). Conversely, linear attention approximations or naive hybrid schemes (such as $\bm{O}_{\text{sparse}} + \bm{O}_{\text{linear}}$) severely disrupt the intrinsic Softmax probability normalization of pre-trained models, precluding weight reuse and mandating expensive retraining.

Analyzing pre-trained DiTs reveals that pre-softmax scores of non-critical blocks exhibit symmetric, zero- or negative-centered distributions that are well-suited for Taylor approximation around block centroids. **Core idea: shift from the "keep-or-drop" paradigm to an "exact-or-approximate" piecewise sparse attention (PISA), executing exact attention for critical blocks and hybrid-order Taylor approximations for the long-tail mass within a single online Softmax to cover the full attention span with negligible overhead.**

## Method

### Overall Architecture
PISA partitions the input query, key, and value matrices into blocks of size $B$. For any query token, key-value blocks are dynamically partitioned into a critical set $\mathcal{S}_i$ (computed exactly) and an unselected long-tail set $\mathcal{U}_i$. Rather than dropping $\mathcal{U}_i$, PISA approximates its contribution via Taylor series expansion centered at block centroids, seamlessly integrating exact and approximate terms into the numerator and denominator of a unified online Softmax.

To overcome the severe memory bandwidth bottlenecks of block-wise first-order expansions, PISA introduces a hybrid-order approximation (block-wise zeroth-order aggregation coupled with a single global first-order correction) and implements it in a four-phase fused GPU kernel running entirely in SRAM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Q, K, V Sequences<br/>Partitioned into blocks of size B"] --> B["Prepare Phase: Statistics Pre-computation<br/>Pre-compute block means, sums, and global covariance H"]
    B --> C["Covariance-Aware Block Selection<br/>Select critical blocks S_i via semantic score and covariance norm"]
    C --> D["Phase 1: Exact Sparse Attention<br/>Load S_i blocks to SRAM, compute exact scores, update running stats"]
    D --> E["Phase 2: Grouped Zeroth-Order Approximation<br/>Scan aggregated KV vectors with column masks excluding S_i"]
    E --> F["Phase 3: Global First-Order Injection<br/>Inject global covariance H via a single GEMM per query block"]
    F --> G["Unified Online Normalization<br/>Normalize by joint denominator to yield output O"]
```

### Key Designs

**1. Piecewise Sparse Attention in Unified Online Softmax: Preserving Intrinsic Normalization**
Existing hybrid methods sum separate sparse and linear outputs, violating the weighted sum property of Softmax. PISA embeds the piecewise formulation directly into the numerator and denominator. For query $\bm{q}_t$, key-value blocks are divided into critical set $\mathcal{S}_i$ and unselected set $\mathcal{U}_i$. Unselected blocks $j \in \mathcal{U}_i$ are approximated around the key centroid $\bar{\bm{k}}_j = \frac{1}{B} \sum_{n=1}^B \bm{k}_{j,n}$ with expansion factor $\alpha_{t,j} = \exp(\bm{q}_t \bar{\bm{k}}_j^{\top})$:
$$\bm{o}_t = \frac{\mathcal{N}_t}{\mathcal{D}_t}, \quad \mathcal{D}_t = \sum_{j \in \mathcal{S}_i} \sum_{n=1}^B \exp(\bm{q}_t \bm{k}_{j,n}^{\top}) + \sum_{j \in \mathcal{U}_i} B \cdot \exp(\bm{q}_t \bar{\bm{k}}_j^{\top})$$
Crucially, because mean-centering guarantees $\sum_{n=1}^B (\bm{k}_{j,n} - \bar{\bm{k}}_j) = \mathbf{0}$, the first-order perturbation in the denominator $\mathcal{D}_t$ cancels out exactly. The denominator thus preserves probability mass strictly via zeroth-order accumulation, while the numerator $\mathcal{N}_t$ retains exact terms, zeroth-order block sums, and first-order corrections, ensuring flawless training-free compatibility with pre-trained weights.

**2. Hybrid Approximation via Global First-Order Collapse: Alleviating Memory-Bound Bottlenecks**
While block-wise first-order Taylor expansion offers theoretical linear complexity, its practical implementation is heavily memory-bound: each unselected block requires handling a distinct outer-product matrix $\bm{H}_j = \sum_{n=1}^B (\bm{k}_{j,n} - \bar{\bm{k}}_j)^{\top} \bm{v}_{j,n} \in \mathbb{R}^{d \times d}$ scaled by block-specific coefficients. Streaming these matrices between HBM and SRAM collapses arithmetic intensity. PISA solves this via hybrid approximation: retaining block-wise zero-order expansion for spatial fidelity while pooling first-order terms globally across all unselected blocks. Accounting for Jensen's Inequality, PISA defines the unified expansion coefficient $\beta_t$ as the mean slope of the unselected blocks and approximates the unselected mean of $\bm{H}_j$ with a query-independent global statistic $\bar{\bm{H}} = \frac{1}{N} \sum_{j=1}^N \bm{H}_j$:
$$\mathcal{N}_t = \sum_{j \in \mathcal{S}_i} \sum_{n=1}^B \exp(\bm{q}_t \bm{k}_{j,n}^{\top}) \bm{v}_{j,n} + \sum_{j \in \mathcal{U}_i} \alpha_{t,j} \Big(\sum_{n=1}^B \bm{v}_{j,n}\Big) + \bm{q}_t \bar{\bm{H}} \sum_{j \in \mathcal{U}_i} \alpha_{t,j}$$
The global statistic $\bar{\bm{H}}$ is pre-computed in a single pass before attention execution, allowing each query block to inject first-order information via a single $O(B \cdot d^2)$ matrix multiplication, eliminating streaming bottlenecks.

**3. Covariance-Aware Block Selection: Mitigating Approximation Error Divergence**
Standard dynamic sparse routers prioritize blocks solely on downsampled attention logits $\bm{q}_t \bar{\bm{k}}_j^{\top}$. Theoretical error analysis proves that Taylor approximation error is upper-bounded not only by the tail mass fraction but also by the block covariance heterogeneity $M_j = \|\bm{H}_j - \bar{\bm{H}}\|_2$. Approximating blocks with moderate attention scores but high internal feature variance causes severe local distortion. PISA introduces a covariance-aware routing score:
$$\text{Score}_{t,j} = \text{Softmax}\left(\frac{\bm{q}_t \bar{\bm{k}}_j^{\top}}{\sqrt{d}} + \log(M_j + \epsilon)\right)$$
This routing criterion balances semantic relevance with internal variance, ensuring that turbulent blocks are routed to exact computation $\mathcal{S}_i$ while smooth blocks are delegated to Taylor approximation, minimizing overall approximation error.

**4. Hardware-Aware Fused Kernel: Zero-Bubble Single-Kernel Streaming in SRAM**
To convert theoretical gains into wall-clock speedup, PISA executes within a single fused GPU kernel across four phases. In the Prepare Phase, block centroids and the global statistic $\bar{\bm{H}}$ are pre-computed and critical sets $\mathcal{S}_i$ are indexed. Next, each thread block processes a query tile $\bm{Q}_i$ in SRAM: Phase 1 streams only blocks $j \in \mathcal{S}_i$ to compute exact attention, updating running maximum $m_i$ and normalizer $\ell_i$; Phase 2 streams pre-aggregated key-value vectors in coalesced groups of size $C$, applying column-wise dynamic masks to exclude $\mathcal{S}_i$ and accumulating zeroth-order tail mass $\ell_i^{\text{tail}}$; Phase 3 injects the global first-order correction $\bm{R}_i = \text{diag}(\ell_i^{\text{tail}})(\bm{Q}_i \bar{\bm{H}})/L$ once before final scaling. All operations reside in SRAM without intermediate roundtrips to HBM.

## Key Experimental Results

### Main Results
Evaluated on video generation backbones Wan2.1 (1.3B and 14B) and Hunyuan-Video (13B), as well as image generation models SD 3.5 and FLUX.1. Under ~87.5% sparsity, PISA achieves state-of-the-art visual fidelity, matching or surpassing dense full attention while outperforming SpargeAttn and SVG2 in latency and speedup.

| Model & Task | Sparsity | VBench I.Q.↑ | VBench A.Q.↑ | SSIM↑ | PSNR↑ | LPIPS↓ | Latency↓ | Speedup↑ |
|---|---|---|---|---|---|---|---|---|
| **Wan2.1-1.3B (480P)** | | | | | | | | |
| Dense-Attn | 0.00% | 66.09 | 60.79 | – | – | – | 98 s | 1.00× |
| SpargeAttn | 87.5% | 64.89 | 58.66 | 0.761 | 20.75 | 0.138 | 51 s | 1.92× |
| SVG | 87.5% | 64.01 | 58.83 | 0.806 | 22.14 | 0.121 | 55 s | 1.78× |
| SVG2 | 87.1% | 64.51 | 59.09 | 0.809 | 22.85 | 0.104 | 62 s | 1.58× |
| **PISA (Ours)** | **87.5%** | **65.94** | **60.03** | **0.800** | **22.62** | **0.111** | **48 s** | **2.04×** |
| **Wan2.1-14B (720P)** | | | | | | | | |
| Dense-Attn | 0.00% | 67.71 | 63.08 | – | – | – | 1564 s | 1.00× |
| SpargeAttn | 87.5% | 67.11 | 62.72 | 0.766 | 21.47 | 0.144 | 844 s | 1.85× |
| SVG2 | 87.1% | 66.97 | 61.92 | 0.796 | 22.92 | 0.121 | 882 s | 1.77× |
| **PISA (Ours)** | **87.5%** | **67.88** | **63.38** | **0.787** | **22.69** | **0.124** | **818 s** | **1.91×** |
| **Hunyuan-13B (720P)** | | | | | | | | |
| Dense-Attn | 0.00% | 67.65 | 61.55 | – | – | – | 1651 s | 1.00× |
| SpargeAttn | 87.5% | 67.37 | 61.35 | 0.837 | 24.85 | 0.107 | 658 s | 2.51× |
| SVG2 | 87.1% | 63.10 | 58.58 | 0.848 | 26.40 | 0.109 | 649 s | 2.54× |
| **PISA (Ours)** | **87.5%** | **68.16** | **61.85** | **0.840** | **26.17** | **0.106** | **641 s** | **2.57×** |

On text-to-image synthesis using FLUX.1 (1024×1024, 85% sparsity), Dense-Attn attains FID 16.35 in 8.32s; MInference degrades to FID 20.02 (7.60s); SpargeAttn degrades to FID 22.13 (7.47s); while PISA achieves FID **15.91**, ImageReward **1.001** (surpassing Dense-Attn's 0.965), and runs in **6.87s** (1.21× speedup), scaling to 1.62× speedup at 2048×2048.

### Ablation Study
Ablations on FLUX.1-dev and Wan2.1-14B validate the fidelity and efficiency trade-offs across approximation orders and covariance routing:

| Model | Approximation Scheme | SSIM↑ | PSNR↑ | LPIPS↓ | Speedup↑ | Note |
|---|---|---|---|---|---|---|
| **FLUX.1-dev** | 0th-order only | 0.643 | 16.10 | 0.274 | 1.24× | Fast but sacrifices high-frequency texture and attention detail |
| | Block-wise 1st-order (exact) | 0.679 | 17.04 | 0.246 | 0.96× | Accurate but memory-bound streaming leads to runtime regression |
| | Hybrid (hyd, w/o covariance) | 0.677 | 17.01 | 0.248 | 1.22× | Matches 1st-order fidelity while recovering hardware throughput |
| | **Full Hybrid + Covariance (hyd†)** | **0.682** | **17.09** | **0.241** | **1.22×** | **Optimal fidelity and perceptual quality with high throughput** |
| **Wan2.1-14B** | 0th-order only | 0.772 | 21.68 | 0.136 | 1.93× | Slight degradation in motion consistency and fine details |
| | Block-wise 1st-order (exact) | 0.788 | 22.84 | 0.122 | 0.91× | Severe memory bandwidth penalty degrades overall latency |
| | Hybrid (hyd, w/o covariance) | 0.784 | 22.41 | 0.127 | 1.92× | Bridges the gap between accuracy and ~2× acceleration |
| | **Full Hybrid + Covariance (hyd†)** | **0.787** | **22.69** | **0.124** | **1.91×** | **Best video consistency and generative fidelity** |

In routing ablations (Table 8), random routing achieves PSNR 11.815, covariance-only routing achieves 15.871, attention-only achieves 16.572, while the combined router achieves **17.266** (SSIM 0.6290), validating the role of covariance priors in curbing approximation drift.

### Key Findings
- **Bypassing the First-Order Memory Wall**: Directly computing exact block-wise first-order Taylor expansion regressions to 0.91×–0.96× speedup compared to dense attention due to memory traffic; PISA's global statistic collapse incurs only an imperceptible 0.03dB PSNR difference while restoring full hardware speedups.
- **Robustness Without Warmup**: Even without a dense warmup phase, PISA maintains robust generation stability, achieving a 2.75× speedup on Wan2.1-14B with LPIPS 0.398 (vs. 0.520 for SpargeAttn).
- **Efficiency Across Sequence Lengths**: Unlike conventional sparse attention which underperforms FlashAttention-3 on short 4K sequences, PISA remains faster at 4K via dense grouped GEMMs, reaching up to 3.5× acceleration at 32K sequence lengths.

## Highlights & Insights
- **From Binary Truncation to Continuous Approximation**: Replacing "keep-or-drop" with piecewise Taylor expansion allows non-critical blocks to maintain ambient context at minimal compute cost, resolving high-sparsity artifacts and visual flickering.
- **Mathematical First-Order Cancellation in Denominator**: Expanding around block centroids causes first-order perturbations in the Softmax denominator to cancel to zero due to zero-mean centering, ensuring strict probability preservation without complex denominator adjustments.
- **Covariance-Guided Attention Routing**: Introducing block covariance matrix norms into routing decisions addresses the limitation of purely score-based filtering, offering strong transferability to multimodal fusion and long-context transformer architectures.

## Limitations & Future Work
- **Reliance on Dense Warmup**: For peak visual fidelity, early diffusion timesteps and sensitive layers retain dense attention, somewhat limiting acceleration margins in few-step distilled setups (e.g., 1–4 step models).
- **Global First-Order Averaging Across Layers**: Replacing block-specific first-order matrices with a single global statistic $\bar{\bm{H}}$ averages out head-specific variance, which could marginally cap representational nuance in highly intricate multi-agent visual interactions.
- **Future Directions**: The authors suggest co-designing PISA with few-step diffusion distillation (such as DMD and FastLightGen) and feature caching mechanisms (such as TaylorSeers), as well as extending piecewise sparse attention to autoregressive and prefilling phases in large language models (LLMs).

## Related Work & Insights
- **vs SpargeAttn / SVG / SVG2**: Traditional block sparse methods drop unselected blocks by assigning $-\infty$, causing severe degradation at high sparsity; PISA adopts an exact-or-approximate strategy, retaining long-tail background mass via Taylor expansion to achieve higher visual fidelity and faster execution.
- **vs SLA / NHA**: Prior hybrid approaches sum sparse and linear branches externally (violating Softmax normalization) or insert recurrent memory slots, which distorts pre-trained weight distributions and requires retraining; PISA fuses piecewise computation directly within the Softmax normalizer, ensuring strict training-free compatibility.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering exact-or-approximate piecewise sparse attention for DiTs with sound mathematical formulation and hardware co-design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation across Wan2.1, Hunyuan-Video, SD3.5, and FLUX.1 with kernel-level profiling and fine-grained ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, tightly linked formulas and diagrams, and rigorous analysis of hardware constraints.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, training-free acceleration primitive for scaling high-resolution DiTs and long-sequence Transformers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] SPRINT: Sparse-Dense Residual Fusion for Efficient Diffusion Transformers](../../ICLR2026/image_generation/sprint_sparse-dense_residual_fusion_for_efficient_diffusion_transformers.md)
- [\[NeurIPS 2026\] SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers](sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_.md)
- [\[ICCV 2025\] EDiT: Efficient Diffusion Transformers with Linear Compressed Attention](../../ICCV2025/image_generation/edit_efficient_diffusion_transformers_with_linear_compressed_attention.md)
- [\[NeurIPS 2026\] Disentangled Sparse Representations for Concept-Separated Diffusion Unlearning](https://en.papernotes.org/NeurIPS2026/image_generation/disentangled_sparse_representations_for_concept-separated_diffusion_unlearning/)
- [\[ICCV 2025\] DiTFastAttnV2: Head-wise Attention Compression for Multi-Modality Diffusion Transformers](../../ICCV2025/image_generation/ditfastattnv2_head-wise_attention_compression_for_multi-modality_diffusion_trans.md)

</div>

<!-- RELATED:END -->
