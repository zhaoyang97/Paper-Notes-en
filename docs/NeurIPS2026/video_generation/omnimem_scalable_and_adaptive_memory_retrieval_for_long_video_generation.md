---
title: >-
  [Paper Note] OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation
description: >-
  [NeurIPS 2026][Video Generation][Long Video Generation] OmniMem introduces explicit full-range sparse KV memory retrieval with adaptive window exclusion, query sharing, and per-head scattered access for chunk-based AR video generation.
tags:
  - NeurIPS 2026
  - Video Generation
  - Long Video Generation
  - Autoregressive Video Generation
  - Sparse Memory Retrieval
date: 2026-10-31
content_hash: 85530fbc74fe45fc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# OmniMem: Scalable and Adaptive Memory Retrieval for Long Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30519](https://arxiv.org/abs/2605.30519)  
**Paper**: [https://arxiv.org/abs/2605.30519](https://arxiv.org/abs/2605.30519)  
**Code**: [https://wuyushuwys.github.io/OmniMem](https://wuyushuwys.github.io/OmniMem)  
**Area**: Video Generation  
**Keywords**: long video generation, autoregressive video generation, explicit memory retrieval, local bias mitigation, sparse attention  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/omnimem_scalable_and_adaptive_memory_retrieval_for_long_video_generation/)  

## TL;DR
Addressing the twin bottlenecks of local bias and union explosion in chunk-based autoregressive video generation, OmniMem proposes an explicit full-range memory retrieval framework combining adaptive window exclusion, query-shared retrieval, and per-head scattered access, boosting Dynamic Degree by 52.3% with only 1.7% extra VRAM overhead.

## Background & Motivation
Autoregressive (AR) video generation models built on Diffusion Transformer (DiT) backbones have emerged as a dominant paradigm for transcending the fixed temporal horizon of conventional bidirectional models. However, generating long video sequences autoregressively causes the key-value (KV) cache to grow linearly with the accumulation of generated chunks, incurring prohibitive computational overhead and memory footprints. Existing mitigation strategies primarily fall into two camps: truncating the context via sliding window attention (SWA) or retaining fixed attention sinks as anchors, and compressing past frames into compact latent states via auxiliary modules like State Space Models (SSMs) or 3D convolutional encoders. Yet sliding windows discard distant context and cause severe subject identity drift; fixed sink tokens over-anchor the generation, inducing repetitive, frozen motion patterns; and implicit compression unavoidably discards fine-grained visual details necessary for long-horizon fidelity.

The fundamental tension lies in the requirement to explicitly access fine-grained historical representations across long temporal horizons while strictly bounding per-step computation and active memory. Adapting sparse KV retrieval (such as Native Sparse Attention, NSA) from token-by-token LLM decoding to chunk-based AR video generation encounters two acute roadblocks. First, **local bias**: visual tokens exhibit strong spatiotemporal correlation, the current noisy latent exhibits an asymmetric signal gap against clean historical tokens, and chunk lengths vastly exceed KV block sizes. As a consequence, compression-based Top-K retrieval collapses entirely onto blocks immediately adjacent to the current chunk, duplicating sliding-window coverage and forfeiting long-range retrieval. Second, **union explosion**: unlike LLM decoding with a single query token per step, chunk-based video DiTs process thousands of query tokens in parallel. Because diverse queries and distinct attention heads exhibit divergent retrieval preferences across visual regions, the union of selected blocks across all queries and heads rapidly inflates, wiping out the memory benefits of sparse computation.

To overcome these roadblocks, this work decouples the retrieval candidate space and redesigns block-level physical memory layout. **Core idea: isolate long-range fine-grained memory from the local window via Adaptive Window Exclusion, and simultaneously tame cross-query and cross-head divergence using Query-Shared KV Selection and Per-Head Scattered KV Access, achieving scalable explicit retrieval under a bounded memory footprint.**

## Method

### Overall Architecture
OmniMem is built on a chunk-based causal DiT autoregressive video generation architecture. For the current chunk queries $Q$, the model maintains three parallel, complementary attention branches: Sliding-Window Attention (SWA) covers recent local visual context; Compression Attention (CMP) maintains a coarse global historical summary via 2D spatial mean pooling; and Selection Attention (SLC) explicitly retrieves informative full-resolution historical KV blocks based on compression attention scores. The outputs of these three branches are adaptively fused via learnable gating coefficients:
$$o = \sum_{c\in\{\text{CMP}, \text{SLC}, \text{SWA}\}} g^c \cdot \text{Attn}(Q, K^c, V^c)$$

To make this explicit retrieval feasible and scalable during chunk-level generation, OmniMem introduces Adaptive Window Exclusion to circumvent local bias, applies Query-Shared KV Selection to bound cross-query union expansion, and develops Per-Head Scattered KV Access with a pointer table to eliminate cross-head buffer materialization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current-chunk Queries Q and Historical KV Cache"] --> B["Sliding-Window Attention SWA<br/>covers recent local context"]
    A --> C["Compression Attention CMP<br/>2D spatial pooling over global history"]
    C --> D["Adaptive Window Exclusion<br/>masks out SWA candidate blocks"]
    D --> E["Query-Shared Selection<br/>adjacent G_q query groups share Top-K"]
    E --> F["Per-Head Scattered Access<br/>pointer table fetches non-contiguous KV"]
    B --> G["Learnable Gated Fusion"]
    C --> G
    F --> G
    G --> H["Current Chunk Denoised Latent Output"]
```

### Key Designs

**1. Adaptive Window Exclusion: Eliminating local bias while safeguarding warm-up stability**  
In chunk-based AR video generation, compressed attention scores are overwhelmingly dominated by recent chunks. Under standard configurations, the local window covers far more KV blocks than the sparse selection budget (e.g., a 3-chunk window spans 234 KV blocks, while Top-K is typically set to 4 or 8). Without explicit candidate constraints, Top-K selection collapses into the local window, making selection attention redundant with SWA. Adaptive Window Exclusion restricts the selection candidate set exclusively to historical blocks outside the sliding window:
$$\Omega_{\text{SLC}}^{(n)} = \begin{cases} \mathcal{H}^{(n)} \setminus \mathcal{W}^{(n)}, & \text{if } |\mathcal{H}^{(n)} \setminus \mathcal{W}^{(n)}| \ge K \\ \mathcal{H}^{(n)}, & \text{otherwise} \end{cases}$$
Crucially, exclusion is applied conditionally: during early rollout steps before sufficient history accumulates outside the local window, unconditional exclusion would abruptly perturb the selection input distribution and destabilize multi-branch fusion training. Activating exclusion only after at least $K$ valid outside-window blocks exist ensures a smooth transition across all generation stages.

**2. Query-Shared KV Selection: Constraining intra-chunk multi-query union expansion**  
Unlike token-wise LLM decoding, generating a video chunk involves processing $S$ latent query tokens simultaneously ($S \approx 4000 \sim 5000$). If each query independently retrieved Top-K historical blocks, the worst-case union of requested blocks across the chunk could reach $S \cdot K$, exhausting GPU memory. Because spatio-temporally adjacent query tokens share visual semantics and exhibit similar contextual preferences, OmniMem partitions the $S$ query tokens into $R = \lceil S / G_q \rceil$ adjacent query groups and average-pools compression attention scores across each group:
$$\bar{s}_{h, r, b} = \operatorname{AvgPool}_{q \in \mathcal{G}_r} s_{h, q, b}, \quad \mathcal{I}_{h, r}^{(n)} = \operatorname{TopK}_{b \in \Omega_{\text{SLC}}^{(n)}} \bar{s}_{h, r, b}$$
This strictly bounds the worst-case cross-query union size from $S \cdot K$ down to $R \cdot K$ (e.g., shrinking retrieval diversity by $15\times$ with $G_q = 15$). Moreover, group-shared selection regularizes memory access, enabling custom Triton attention kernels to execute over larger dense tiles and maximize GPU Tensor Core utilization.

**3. Per-Head Scattered KV Access: Decoupling head specialization from GPU residency via pointer tables**  
Under Multi-Head Attention (MHA), attention heads exhibit distinct functional specialization: some track distant anchor cues, while others monitor fine-grained local transitions. Forcing all heads to share a unified selection severely degrades generation expressiveness. However, independent head selections materialized into a head-aligned, cross-head dense tensor inflate GPU memory according to $M_{\text{merge}} \propto N_h |\bigcup_{h=1}^{N_h} \mathcal{U}_h^{(n)}|$, introducing massive unused padding slots. OmniMem resolves this with Per-Head Scattered KV Access. It organizes full-resolution storage as native per-head chunk tensors and constructs a lightweight GPU int64 pointer table $\Pi_\ell$ that maps each head's selected block indices directly to physical memory addresses:
$$M_{\text{scatter}} \propto \sum_{h=1}^{N_h} |\mathcal{U}_h^{(n)}|$$
The Triton sparse attention kernel reads non-contiguous memory blocks directly via pointers and computes online Softmax without materializing intermediate cross-head tensors. Paired with host CPU pinned memory offloading and an LRU GPU cache, unselected chunks residing in host memory are skipped or reloaded on demand, eliminating redundant PCIe bandwidth consumption.

### A Worked Example
Consider generating 480P video chunks with $S = 4680$ latent tokens per chunk (3 frames) and a KV block size of 30 ($15 \times 2$ spatial shape):
1. **Compression and Window Exclusion**: After 10 chunks are generated, the sliding window $\mathcal{W}$ spans the most recent 3 chunks (468 KV blocks). The outside-window history contains 7 chunks (1092 KV blocks). Since $1092 \ge K$ ($K=4$), Adaptive Window Exclusion activates, restricting candidate retrieval strictly to the 1092 long-range blocks.
2. **Group-Shared Retrieval**: The $4680$ query tokens are grouped by $G_q = 15$ into $R = 312$ groups. Each group selects Top-4 long-range blocks based on group-averaged scores. In the worst case, per-head selection is capped at $312 \times 4 = 1248$ blocks, down from an unconstrained upper bound of $4680 \times 4 = 18720$ blocks.
3. **Pointer Resolution and Execution**: A GPU kernel writes the physical int64 byte addresses of chosen blocks into the pointer table. If an evicted chunk is currently offloaded on host memory, it is reloaded via NUMA-bound PCIe transfers. The selection kernel navigates the pointers directly to execute online Softmax on non-contiguous blocks, requiring zero merged cross-head tensor buffers.

### Loss & Training
OmniMem is developed on Wan2.1-T2V-1.3B through a three-stage training pipeline:
1. **ODE Initialization**: Fine-tuning the base model equipped with the multi-branch memory module on VidProM prompts for 10K steps (batch size 128, learning rate $1 \times 10^{-5}$, AdamW), initializing gate weights from a normal distribution;
2. **Self-Forcing Stage**: Training for 600 steps with generator learning rate $4 \times 10^{-7}$ and fake score learning rate $2 \times 10^{-6}$ to close the train-test rollout distribution gap;
3. **Long-Video Tuning**: Training for 500 steps following the LongLive recipe to optimize long-horizon coherence. Training is executed across 4 nodes with $8 \times$ NVIDIA H100 GPUs. Forward and backward passes of selection attention run on identical Triton 3.5.1 kernels, ensuring full consistency between training and inference paths.

## Key Experimental Results

### Main Results
On the official 60-second long video generation benchmark VBench-Long evaluated on an NVIDIA H100 GPU:

| Model | VRAM (GB) | Total Score | Quality Score | Semantic Score | Subject Consistency | Imaging Quality | Dynamic Degree |
|---|---|---|---|---|---|---|---|
| SkyReels-V2 | 28.7 | 79.70 | 82.89 | 66.97 | 94.99 | 60.01 | 53.19 |
| RollingForcing | 25.3 | 82.46 | 84.34 | 74.95 | 94.97 | 72.22 | 47.64 |
| LongLive | 22.9 | 82.28 | 83.79 | 76.23 | 95.00 | 69.94 | 53.47 |
| MemFlow | 26.2 | 82.56 | 84.14 | 76.24 | 94.49 | 70.67 | 54.03 |
| **OmniMem** | **23.3** | **83.08** | **84.74** | **76.46** | **95.09** | **71.49** | **82.29** |

In multi-prompt 60-second video generation across 100 sequential prompt scripts (six 10-second segments):

| Model | Imaging Quality (IQ) | Subject Consistency (SC) | Background Consistency (BC) | CLIP (0-10s) | CLIP (20-30s) | CLIP (50-60s) |
|---|---|---|---|---|---|---|
| LongLive | 71.94 | 97.09 | 96.08 | 27.51 | 25.67 | 24.78 |
| MemFlow | 71.44 | 97.78 | 96.51 | 27.35 | 25.79 | 24.67 |
| **OmniMem** | **73.85** | **97.72** | **96.55** | **27.43** | **26.03** | **24.99** |

### Ablation Study

**1. Attention branch contribution ablation (20-second generation setting):**

| Branch Configuration | Imaging Quality (IQ) | Subject Consistency (SC) | Background Consistency (BC) | CLIP Score | Note |
|---|---|---|---|---|---|
| SWA | 66.74 | 96.76 | 95.85 | 24.05 | Sliding-window only, degraded |
| CMP + SWA | 69.31 | 97.89 | 96.80 | 24.89 | Coarse global context aids consistency |
| SLC + SWA | 71.13 | 97.85 | 97.02 | 25.37 | Fine-grained retrieval boosts alignment |
| **CMP + SLC + SWA** | **71.38** | **98.34** | **97.30** | **26.53** | Tri-branch synergy achieves best scores |

**2. Window exclusion size and query-group size ablations:**

| Experiment | Variant Setting | Imaging Quality (IQ) | Subject Consistency (SC) | Background Consistency (BC) | CLIP Score |
|---|---|---|---|---|---|
| **Excluded Chunks** | 0 chunks (no exclusion) | 66.13 | 96.78 | 96.52 | 24.51 |
| | 1 chunk | 68.95 | 97.77 | 96.58 | 24.67 |
| | 2 chunks | 71.41 | 97.90 | 96.71 | 26.38 |
| | **3 chunks (default)** | **71.38** | **98.45** | **97.30** | **26.53** |
| **Query Group $G_q$** | 1 (no sharing) | 71.43 | 98.52 | 97.24 | 26.47 |
| | **15 (default)** | **71.38** | **98.45** | **97.30** | **26.53** |
| | 30 | 70.14 | 98.34 | 97.01 | 25.98 |
| | 60 | 69.52 | 98.26 | 96.93 | 24.80 |

### Key Findings
- **Resolving the zero-sum tradeoff between consistency and motion dynamics**: Prior methods relied on fixed anchor sinks or compressed buffers, depressing Dynamic Degree below 55 due to repetitive, stagnant frame rollouts. OmniMem's on-demand fine-grained retrieval propels Dynamic Degree to 82.29 (+52.3%), unlocking fluid motion while maintaining superior subject consistency.
- **Superior throughput-memory scalability**: At 717 frames, OmniMem consumes $3.3\times$ less memory and achieves $2.7\times$ speedup over full-history attention, while running at near-identical latency to unconstrained sparse attention and requiring only 1.7% more VRAM than LongLive (23.3 GB vs 22.9 GB).
- **Validation of query grouping and head independence**: Setting $G_q = 15$ slashes cross-query union expansion by an order of magnitude with zero quality drop. Conversely, grouping across attention heads ($G_h = 12$) triggers sharp drops across all metrics, validating the critical role of head-level retrieval specialization.

## Highlights & Insights
- **Heuristic-free window exclusion principle**: By uncovering three foundational causes of local bias (spatiotemporal continuity, SNR asymmetry between noisy queries and clean cache, and block-versus-chunk granularity mismatch), filtering the sliding window from retrieval candidates cleanly activates long-range memory.
- **Pointer-table-driven scattered memory layout**: Rather than gathering non-contiguous blocks into padded cross-head dense tensors, OmniMem maps int64 physical addresses directly into a lightweight table consumed by Triton kernels, elegantly resolving Union Explosion at the system level.
- **Zero-shot long-horizon extrapolation**: Because explicit retrieval performs dynamic re-ranking over an expanding candidate pool without altering architectural mechanics, OmniMem generalizes zero-shot to 20-second rollouts from models trained only on 5-second clips.

## Limitations & Future Work
- **Backbone scale coverage**: The empirical validation is conducted on Wan2.1-T2V-1.3B. The behavior of head specialization and sparse retrieval overhead across larger foundation backbones (e.g., 14B) remains to be investigated.
- **Hardware-specific kernel tuning**: The Triton kernels are tailored to NVIDIA H100 tensor core matrix shapes via tile padding; porting to other hardware architectures or mobile accelerators requires customized tile configurations.

## Related Work & Insights
- **vs LongLive / RollingForcing**: These rely on static attention sink tokens or rolling windows to anchor generation, which inevitably suppresses long-horizon motion diversity and induces looping; OmniMem dynamically retrieves full-resolution historical blocks on demand, preserving high dynamics without drift.
- **vs MemFlow / VideoSSM**: These compress the entire past KV cache into learned recurrent/SSM hidden states, losing high-frequency spatiotemporal details; OmniMem maintains lossless full-resolution cache retrieval at modest overhead.
- **vs Native Sparse Attention (NSA)**: NSA targets token-by-token LLM decoding with GQA; OmniMem addresses the chunk-based parallel query regime and MHA architectures characteristic of video DiTs, resolving the unique local bias and union explosion challenges.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates and solves the twin challenges of local bias and union explosion for explicit memory retrieval in chunk-based video DiTs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 60-second evaluations on VBench-Long, multi-prompt adherence, short-video benchmarks, and rigorous system-level profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, structured design rationale, and thorough theoretical proofs for spatial reordering and RoPE equivariance.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly practical architectural foundation for ultra-long video generation, world models, and interactive simulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DynamicRad: Content-Adaptive Sparse Attention for Long Video Diffusion](https://en.papernotes.org/NeurIPS2026/video_generation/dynamicrad_content_adaptive_sparse_attention_for_long_video_diffusion/)
- [\[NeurIPS 2026\] Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory](advancing_narrative_long_video_generation_via_training-free_identity-aware_memor.md)
- [\[CVPR 2026\] Free-Lunch Long Video Generation via Layer-Adaptive O.O.D Correction](../../CVPR2026/video_generation/free-lunch_long_video_generation_via_layer-adaptive_ood_correction.md)
- [\[CVPR 2026\] OneStory: Coherent Multi-Shot Video Generation with Adaptive Memory](../../CVPR2026/video_generation/onestory_coherent_multi-shot_video_generation_with_adaptive_memory.md)
- [\[NeurIPS 2026\] Equilibrium Forcing: Adaptive Video Generation Without Noise Conditioning](https://en.papernotes.org/NeurIPS2026/video_generation/equilibrium_forcing_adaptive_video_generation_without_noise_conditioning/)

</div>

<!-- RELATED:END -->
