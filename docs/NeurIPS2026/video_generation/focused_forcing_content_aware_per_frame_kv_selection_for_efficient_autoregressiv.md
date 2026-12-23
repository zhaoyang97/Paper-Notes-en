---
title: "Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion"
date: 2026-10-30
content_hash: ab381028423b656e
description: "Focused Forcing introduces a training-free, content-aware per-frame KV cache compression framework for autoregressive video diffusion, resolving chunk-level context mismatch and RoPE temporal bias by combining per-frame attention scoring with key diversity and distribution-matching-guided head budgeting to reach up to 1.48x end-to-end speedup."
tags:
  - Video Generation
  - Autoregressive Video Diffusion
  - KV Cache Compression
  - Training-Free Acceleration
  - Content-Aware Selection
  - Diffusion Inference
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/) for clean math rendering, diagrams, and cross-venue search.

# Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Video Diffusion

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18346](https://arxiv.org/abs/2605.18346)  
**Code**: [https://github.com/sjtu-caipl/focused-forcing](https://github.com/sjtu-caipl/focused-forcing)  
**Area**: Video Generation  
**Keywords**: Autoregressive Video Diffusion, KV Cache Compression, Content-Aware Selection, Per-Frame History Retrieval, Variable-Length FlashAttention  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/](https://en.papernotes.org/NeurIPS2026/video_generation/focused_forcing_content_aware_per_frame_kv_selection_for_efficient_autoregressiv/)  

## TL;DR

Focused Forcing introduces a training-free KV cache compression framework that pairs per-frame attention scoring with key diversity to decouple temporal bias, allocating head-adaptive budgets via distribution matching loss to deliver up to 1.48× end-to-end acceleration across autoregressive video diffusion models while boosting visual fidelity.

## Background & Motivation

Autoregressive video diffusion models have emerged as an appealing paradigm for streaming, interactive, and long-horizon video generation by synthesizing frames causally while maintaining temporal context through Key-Value (KV) caching. However, as rollout horizon expands, historical KV entries accumulate linearly, leading to prohibitive memory footprints and quadratic attention computation latency during multi-step denoising. To prevent out-of-memory failures and maintain real-time throughput, existing methods predominantly resort to sliding-window pruning, rolling-KV discarding, attention sinks, or coarse attention-based cache evictions.

Despite reducing raw memory overhead, current KV cache compression strategies suffer from significant granularity mismatch and structural blind spots in causal video diffusion. First, existing chunk-wise generators enforce a shared historical frame selection uniformly across all query frames within a generated chunk, ignoring the fact that earlier and later frames in the same chunk exhibit sharply distinct historical dependencies. Second, under causal Rotary Position Embeddings (RoPE), raw attention scores do not solely reflect semantic relevance; rather, the temporal inner product is an explicit periodic function of the relative temporal distance $\Delta t = t_k - t_q$. Consequently, critical historical frames with unique content are systematically down-weighted simply because they reside further back in the sequence. Third, attention heads exhibit severe heterogeneity in generation degradation sensitivity, yet current approaches allocate budgets either uniformly or via heuristic attention-variance rules without directly estimating generation impact.

To overcome these structural limitations, the authors reformulate long-video KV compression as a fine-grained, two-dimensional allocation problem over query-frame and head axes. **The core idea is to perform query-frame-wise history selection, combining attention relevance with historical key feature diversity to counterbalance position-induced score decay, while dynamically calibrating head-wise KV budgets via distribution matching loss (DM Loss) and executing irregular context lengths seamlessly via variable-length FlashAttention.**

## Method

### Overall Architecture

The end-to-end pipeline of Focused Forcing operates across two principal phases: an offline head-importance profiling stage and an online content-aware sparse attention computation stage. In the offline phase, each attention head across all transformer layers is individually masked on a small calibration set of denoising trajectories, and the resulting generation degradation is quantified using the Distribution Matching Loss ($\mathcal{L}_{\mathrm{DM}}$); these continuous sensitivity values are then mapped into a discrete, head-specific KV capacity table $\Pi_{\mathrm{KV}}$. In the online generation phase, for each newly generated chunk, the algorithm pools tokens into spatial groups to compute normalized frame-level attention scores between each query frame and candidate historical frames, while concurrently deriving key diversity scores against the historical mean key representation. These two metrics are convexly blended to rank and retain Top-K historical frames under the assigned head budget; finally, the resulting irregular key-value sequences are packed into continuous memory layouts and evaluated with Variable-Length FlashAttention kernels.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline Profiling: Single-Head Masked Denoising Rollouts"] --> B["Head Importance Estimation via DM Loss<br/>Map Continuous Loss to Head KV Budget Table"]
    B --> C["Online Generation: Current Chunk Query Frames and Historical KV Cache"]
    C --> D["Per-Query-Frame Attention and Key Diversity Scoring<br/>Convex Score Combination and Top-K Selection"]
    D --> E["Variable-Length FlashAttention Packed Computation<br/>Execute Irregular KV Lengths with Cu-Seqlens"]
    E --> F["Denoised Latent Representation Output and Autoregressive Rollout"]
```

### Key Designs

**1. Head Importance Estimation via DM Loss: Degradation-Driven Adaptive KV Budget Allocation**

Uniform budget allocation across all attention heads invariably over-compresses critical heads while wasting precious memory buffers on insensitive heads. Rather than relying on heuristic attention entropy or gradient approximations from classification tasks, Focused Forcing utilizes the Distribution Matching Loss ($\mathcal{L}_{\mathrm{DM}}$) from one-step diffusion distillation as a direct proxy for generation degradation. For each layer-head pair $m=(\ell, h)$, the head output is masked out during denoising rollout to obtain a perturbed latent trajectory $\tilde{\mathbf{z}}^{(m)}$. The degradation gradient is then computed using the discrepancy between clean predictions under real and fake score functions:
$$g_{\mathrm{DM}}(x_t, t) = w_t \alpha_t (s_{\mathrm{fake}}(x_t, t) - s_{\mathrm{real}}(x_t, t))$$
where the real prediction incorporates classifier-free guidance (CFG). The accumulated loss across prompts and temporal windows yields the head importance score $I_m$. After min-max normalization, a power mapping with curvature $\gamma$ assigns discrete budgets:
$$b_m = \mathrm{round}\left(b_{\min} + \hat{I}_m^\gamma (b_{\max} - b_{\min})\right)$$
Profiling shows that head sensitivities follow a pronounced heavy-tailed distribution: most heads cluster near the median while a select subset of critical heads produces immense DM Loss spikes when masked, justifying their expanded KV cache allocations.

**2. Per-Query-Frame Attention and Key Diversity Scoring: Decoupling Semantic Salience from Temporal Decay**

In chunk-wise autoregressive video generation, multiple frames ($F_q = 3$) are predicted in parallel. Historical dependencies drift noticeably across these query frames. Furthermore, mathematical derivation demonstrates that temporal RoPE introduces an explicit dependence on the relative temporal distance $\Delta t = t_k - t_q$ into the attention logit, which inherently biases attention toward immediate neighbors and artificially depresses distant keyframes. To correct this, Focused Forcing pools intra-frame tokens into $P$ spatial groups to calculate frame-level attention scores $A_{b, q_f, h, k_f}$ per query frame $q_f$ and historical frame $k_f$, followed by historical-dimension standardization. Simultaneously, it measures historical key redundancy by calculating cosine similarity between each historical frame key $K^{(k_f)}$ and the global mean key $\bar{K}^{\mathrm{mean}}$, defining diversity as negative redundancy:
$$D_{b, h, k_f} = - \frac{1}{L} \sum_{l=1}^L \left\langle \frac{K^{(k_f)}_{b,l,h}}{\|K^{(k_f)}_{b,l,h}\|_2 + \epsilon}, \frac{\bar{K}^{\mathrm{mean}}_{b,l,h}}{\|\bar{K}^{\mathrm{mean}}_{b,l,h}\|_2 + \epsilon} \right\rangle$$
The final composite score blends standardized attention $\tilde{A}$ and diversity $\tilde{D}$ via balancing factor $\lambda$:
$$S_{b, q_f, h, k_f} = \lambda \tilde{A}_{b, q_f, h, k_f} + (1 - \lambda) \tilde{D}_{b, q_f, h, k_f}$$
After preserving designated anchor and local neighbor frames, the highest-scoring entries fill the head budget $b_{\ell,h}$, ensuring that unique motion cues and semantic references are retained regardless of temporal distance.

**3. Variable-Length FlashAttention Packed Computation: Hardware-Efficient Kernel Execution**

Because selected historical frames differ independently across query frames and attention heads, the retained key-value lengths are inherently non-uniform. Padding tensors to a uniform upper bound would introduce wasted floating-point operations and inflate memory traffic, nullifying sparse efficiency gains. Focused Forcing resolves this by adapting Variable-Length FlashAttention. The algorithm flattens and concatenates the selected query, key, and value tensors along the token dimension into contiguous packed buffers $Q_{\mathrm{pack}}, K_{\mathrm{pack}}, V_{\mathrm{pack}}$, accompanied by cumulative boundary offset arrays $\mathrm{cu\_q}$ and $\mathrm{cu\_k}$. The underlying GPU kernel directly indexes into these variable-length sequence tiles without dense padding or redundant computation, scattering the attended outputs back to the original layout. For a representative 30-layer model with 21-frame dense windows, packed attention executes only 25.9% of dense frame-level operations (a theoretical 3.86× speedup) while requiring a negligible average intermediate packing buffer of 162.86 MiB per layer.

## Key Experimental Results

### Main Results

Evaluations were performed on the VBench-Long benchmark (128 prompts expanded from MovieGen generating 486-frame, 16 FPS, 832×480 videos of ~30 seconds duration) across four autoregressive diffusion backbones on 8 NVIDIA A100 GPUs.

| Method / Backbone | Gen. Latency (s) | Gen. Speedup | Visual Quality | Dynamic Degree | Subject Consistency | Background Consistency | Motion Smoothness | Text Alignment |
|---|---|---|---|---|---|---|---|---|
| NOVA | 2558.21 | 1.00× | 66.56 | 34.08 | 90.15 | 93.35 | 98.81 | 24.63 |
| SkyReels-V2 | 1244.40 | 1.00× | 75.38 | 38.22 | 96.93 | 96.15 | 98.68 | 27.54 |
| MAGI-1 | 6740.65 | 1.00× | 74.87 | 39.10 | 97.29 | 96.53 | 99.10 | 29.41 |
| CausVid | 61.69 | 1.00× | 77.85 | 48.61 | 97.88 | 96.82 | 98.08 | 27.19 |
| **Self Forcing** (Baseline) | 78.06 | 1.00× | 76.58 | 41.55 | 96.61 | 96.17 | 98.27 | 28.03 |
| **+ Focused Forcing (Ours)** | **53.90** | **1.45×** | **80.00** | **61.39** | 95.84 | 95.49 | 98.04 | **28.75** |
| LongLive (Baseline) | 90.06 | 1.00× | 76.18 | 35.42 | 97.60 | 96.36 | 98.90 | 29.06 |
| **+ Focused Forcing (Ours)** | **68.60** | **1.31×** | **77.91** | **46.03** | 96.26 | 95.79 | 98.30 | **29.40** |
| Rolling Forcing (Baseline) | 83.35 | 1.00× | 75.71 | 29.67 | 97.88 | 96.47 | 98.77 | 28.85 |
| **+ Focused Forcing (Ours)** | **58.20** | **1.43×** | **77.97** | **50.03** | 96.21 | 95.40 | 97.91 | **28.99** |
| Causal Forcing (Baseline) | 77.99 | 1.00× | 84.40 | 94.05 | 95.66 | 94.34 | 97.56 | 26.80 |
| **+ Focused Forcing (Ours)** | **52.68** | **1.48×** | **84.81** | **97.77** | 94.53 | 94.11 | 96.63 | **28.27** |

When benchmarked directly against competing inference acceleration and sparse attention paradigms on chunk-wise Self Forcing:

| Acceleration Method | Attn. Latency (s) | Attn. Speedup | Gen. Latency (s) | Gen. Speedup | Temporal Quality | Frame Quality | Visual Quality | Text Alignment |
|---|---|---|---|---|---|---|---|
| Self Forcing (Dense) | 37.29 | 1.00× | 78.06 | 1.00× | 83.15 | 63.44 | 76.58 | 28.03 |
| + Attention Sink | 37.15 | 1.00× | 78.07 | 1.00× | 86.46 | 64.68 | 79.20 | 28.42 |
| MonarchRT | 33.13 | 1.13× | 72.61 | 1.08× | 85.95 | 64.04 | 78.65 | 29.24 |
| TaylorSeer | 29.77 | 1.25× | 68.88 | 1.13× | 85.67 | 64.38 | 78.57 | 28.85 |
| Dummy Forcing | 13.35 | 2.79× | 53.64 | 1.46× | 84.79 | 65.55 | 78.38 | 28.57 |
| **Focused Forcing (Ours)** | **13.48** | **2.77×** | **53.90** | **1.45×** | **87.69** | **64.61** | **80.00** | **28.75** |

### Ablation Study

Comprehensive ablations across budget boundaries $(b_{\min}, b_{\max})$, attention weight $\lambda$, and head budgeting strategies highlight key trade-offs:

| Ablation Dimension / Setting | Attn. Latency (s) | Attn. Speedup | Gen. Latency (s) | Visual Quality | Dynamic Degree | Text Alignment | Notes |
|---|---|---|---|---|---|---|---|
| Dense Baseline (Self Forcing) | 37.29 | 1.00× | 78.06 | 76.58 | 41.55 | 28.02 | Uncompressed baseline |
| Budget $(b_{\min}, b_{\max}) = (4, 6)$ | 11.42 | 3.27× | 52.11 | 74.67 | - | 29.44 | Severe context starvation |
| Budget $(b_{\min}, b_{\max}) = (4, 9)$ | 12.84 | 2.90× | 53.26 | 79.71 | - | 29.19 | Highly competitive speedup |
| **Budget $(b_{\min}, b_{\max}) = (4, 12)$ (Default)** | **13.48** | **2.77×** | **53.90** | **80.00** | **61.39** | **28.75** | Optimal quality-speed equilibrium |
| Budget $(b_{\min}, b_{\max}) = (8, 15)$ | 19.30 | 1.93× | 59.75 | 78.38 | - | 28.58 | Diminishing speedup returns |
| Diversity Only ($\lambda = 0.0$) | - | - | - | 77.66 | 51.95 | 28.91 | Tracks distinct frames, lacks semantic focus |
| **Balanced Scoring ($\lambda = 0.5$) (Default)** | - | - | - | **80.00** | **61.39** | **28.75** | Ideal synergy of salience and diversity |
| Attention Only ($\lambda = 1.0$) | - | - | - | 79.31 | 56.75 | 28.75 | Vulnerable to RoPE locality bias |
| Head Budget: Uniform $(8, 8)$ | - | - | - | 78.85 | 53.28 | 28.53 | Fails to exploit head specialization |
| Head Budget: Reversed $(4, 12)$ | - | - | - | Degraded | - | - | Starves critical heads, severe collapse |

### Key Findings

- **Counter-Intuitive Quality Gains from KV Pruning**: Integrating Focused Forcing into Self Forcing improves Visual Quality from 76.58 to 80.00 and boosts Dynamic Degree from 41.55 to 61.39. This indicates that dense long-range attention in autoregressive models accumulates redundant, near-static historical background features, which disperse attention probability mass and introduce drift. Selective eviction of redundant tokens actively clarifies motion pathways.
- **Attention and Diversity Are Strictly Complementary**: Sweeping $\lambda$ reveals an inverted U-curve peaking at $\lambda=0.5$. Diversity scoring preserves salient changing regions that RoPE's relative-distance attenuation would otherwise discard, while attention relevance prevents the model from attending to irrelevant background clutter.
- **Head Heterogeneity Requires Differentiated Budgets**: Under identical average memory capacities, allocating variable budgets guided by offline DM Loss outperforms uniform budgeting (80.00 vs 78.85), whereas inverted budgeting leads to immediate visual degradation, demonstrating that head importance must be explicitly measured and matched.

## Highlights & Insights

- **Mathematical Proof of RoPE Distance Bias**: The paper rigorously derives that under causal RoPE, the temporal logit component is a sum of periodic sinusoids modulated by the relative step offset $\Delta t$. This theoretical finding provides solid ground for why historical attention alone is an unreliable selection metric in causal video generation.
- **Distribution Matching Loss as a Head Saliency Metric**: Repurposing DM Loss—originally formulated for one-step diffusion distillation—into a zero-training head importance probe offers a principled, score-matching-grounded alternative to empirical activation magnitudes.
- **Practical High-Throughput Engineering**: By unifying query-frame-dependent Top-K filtering with GPU variable-length FlashAttention layouts, Focused Forcing converts theoretical sparsity directly into an end-to-end 1.45×–1.48× speedup with minimal intermediate VRAM overhead.

## Limitations & Future Work

- **Static Calibration Bounds**: The current framework uses fixed global hyperparameter bounds ($(b_{\min}, b_{\max}) = (4, 12)$ and $\lambda = 0.5$). While robust across tested benchmarks, dynamically tuning these bounds across differing video resolutions, aspect ratios, or latency budgets could yield further optimization.
- **Time-Invariant Head Importance Assumption**: The offline DM loss profiling assumes head importance remains static throughout rollout; dynamic head re-ranking during dramatic camera cuts or scene transitions presents a promising avenue for research.
- **Finer Spatial Granularity**: History selection currently operates at the frame level. Extending content-aware selection down to patch- or token-cluster levels could yield even higher compression ratios.

## Related Work & Insights

- **vs Dummy Forcing**: Dummy Forcing applies aggressive head-wise pruning via static heuristic patterns and treats the entire chunk uniformly. Focused Forcing introduces per-query-frame discrimination, key diversity compensation, and formal DM-loss estimation, delivering higher visual quality (80.00 vs 78.38) at comparable inference throughput.
- **vs Relax Forcing**: Relax Forcing categorizes temporal memory into coarse semantic buckets (Sink, History, Tail). In contrast, Focused Forcing operates directly at the core attention mechanism level, systematically resolving RoPE-induced temporal logit distortions.
- **vs TaylorSeer / MonarchRT**: TaylorSeer forecasts activations across denoising steps, whereas MonarchRT enforces fixed polynomial sparse masks. Focused Forcing targets causal KV cache explosion specifically, making it fully orthogonal to temporal step-skipping and cache prediction techniques.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates per-frame context variance and RoPE position bias in causal video diffusion, offering an elegant training-free resolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across four autoregressive diffusion architectures, leading acceleration baselines, and complete ablation breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent structural flow, and intuitive visual explanations.
- Value: ⭐⭐⭐⭐⭐ Directly addresses the primary memory and latency bottleneck obstructing real-time streaming video foundation models and world simulators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Dynamics-Aware Sparse Attention for Efficient Autoregressive Video Diffusion](https://en.papernotes.org/NeurIPS2026/video_generation/dynamics_aware_sparse_attention_for_efficient_autoregressive_video_diffusion/)
- [\[CVPR 2026\] Content-Aware Dynamic Patchification for Efficient Video Diffusion](../../CVPR2026/video_generation/content-aware_dynamic_patchification_for_efficient_video_diffusion.md)
- [\[ECCV 2026\] Direct Autoregressive Diffusion Distillation via Error-aware Causal Pretraining](https://en.papernotes.org/ECCV2026/video_generation/direct_autoregressive_diffusion_distillation_via_error-aware_causal_pretraining/)
- [\[CVPR 2026\] Accelerating Autoregressive Video Diffusion via History-Guided Cache and Residual Correction](../../CVPR2026/video_generation/accelerating_autoregressive_video_diffusion_via_history-guided_cache_and_residua.md)
- [\[ICML 2026\] Light Forcing: Accelerating Autoregressive Video Diffusion via Sparse Attention](../../ICML2026/video_generation/light_forcing_accelerating_autoregressive_video_diffusion_via_sparse_attention.md)

</div>

<!-- RELATED:END -->
