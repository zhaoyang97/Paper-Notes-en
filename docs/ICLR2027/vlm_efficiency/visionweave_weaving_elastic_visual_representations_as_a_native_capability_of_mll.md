---
title: >-
  [Paper Note] VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs
description: >-
  [ICLR 2027][VLM Efficiency][Elastic Visual Representations] VisionWeave introduces a gated spatial pooler, a multi-depth granularity router, and three-stage self-distillation to enable native content-adaptive visual token weaving in MLLMs, saving 43.0% tokens on Qwen3.8-27B while preserving 98.9% performance and delivering a 2.30x SGLang throughput speedup.
tags:
  - ICLR 2027
  - VLM Efficiency
  - Elastic Visual Representations
  - Visual Token Compression
  - Self-Distillation
date: 2026-12-19
content_hash: 09c6e2b29115918c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/) for clean math rendering, diagrams, and cross-venue search.

# VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs

**Conference**: ICLR 2027  
**arXiv**: [2610.07987](https://arxiv.org/abs/2610.07987)  
**OpenReview**: [https://openreview.net/forum?id=fWZhqCfsio](https://openreview.net/forum?id=fWZhqCfsio)  
**Code**: [https://github.com/FFY0/VisionWeave](https://github.com/FFY0/VisionWeave)  
**Area**: Multimodal Efficiency  
**Keywords**: Elastic Visual Representations, Visual Token Compression, Gated Spatial Pooler, Granularity Routing, Self-Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/](https://en.papernotes.org/ICLR2027/vlm_efficiency/visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll/)  

## TL;DR
VisionWeave equips native-resolution MLLMs with content-adaptive elastic visual representation weaving via a gated spatial pooler, a multi-depth granularity router, and three-stage self-distillation, saving 43.0% of visual tokens on Qwen3.8-27B while retaining 98.9% native performance and achieving a 2.30x end-to-end throughput speedup on SGLang.

## Background & Motivation
Multimodal large language models (MLLMs) increasingly operate on high-resolution images and long video sequences across visual question answering, document analysis, and GUI grounding, yet they still partition visual inputs into fixed-size patches and encode them into dense token sequences. This uniform encoding causes prefill compute and KV cache memory to grow rapidly even though visual information density varies sharply across space: dense tables or interface icons demand fine-grained detail, whereas uniform backgrounds or large headings admit compact summaries. Input downsampling sacrifices fine detail indiscriminately, while heuristic visual token pruning and merging methods such as FastV and VisionZip suffer from training-inference mismatch and discard task-critical regions (dropping nearly 48% on ScreenSpotV2 for Qwen3.8-27B). Moreover, preset compression ratios ignore input-level complexity, and reliance on explicit attention weights or in-LLM token eviction clashes with FlashAttention, dynamic batching, and chunked prefill in modern serving engines like SGLang and vLLM.

Prior efforts toward content-adaptive visual representations also fall short of becoming a native capability for frontier MLLMs. Methods that vary ViT patch sizes via low-level image statistics such as edge density or entropy target standalone vision tasks and are not optimized for diverse multimodal objectives. ViCO is closer in spirit by assigning adaptive token resolutions per image tile, but its tile-based design does not fit modern native-resolution MLLMs such as Qwen and Kimi, and a single resolution per tile is too coarse when detail-rich foregrounds and low-information backgrounds are finely interleaved. Establishing end-to-end, block-level granularity allocation that preserves full spatial coverage and translates directly into real serving speedups remains the central challenge.

This paper aims to make elastic visual representation weaving a native foundation-model capability satisfying three requirements: autonomous content-adaptive token savings with near-native quality, consistently stronger efficiency-quality trade-offs than downsampling across tasks and resolutions, and seamless compatibility with modern serving infrastructure. **Core idea: pair native fine-grained visual tokens with coarse-grained tokens from a gated spatial pooler inside a shared MRoPE coordinate frame, use a multi-depth granularity router over ViT features to weave mixed-granularity sequences block by block, internalize the behavior purely through three-stage off-policy self-distillation, and deploy it natively on SGLang via half-integer RoPE rescaling and pre-admission layout slicing.**

## Method

### Overall Architecture
VisionWeave inserts two lightweight modules between the ViT encoder and LLM backbone of a native-resolution MLLM to turn dense visual tokens into mixed-granularity sequences. A single ViT forward pass yields features at early, middle, and final layers: the final-layer features pass through the native 2x2 merger to produce fine-grained tokens, and simultaneously through the gated spatial pooler followed by the same native merger to produce 4x-compressed coarse-grained tokens in the shared MRoPE frame. In parallel, the multi-depth granularity router predicts a coarse-routing probability for each 4x4 patch block, selects either one coarse token or four native fine tokens by thresholding, gathers them in raster order, and feeds the resulting sequence into the LLM through an SGLang-compatible half-integer RoPE and pre-admission slicing integration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image / Video Frames<br/>ViT extracts X^(0), X^(L/2), X^(L)"] --> B["Native Merger<br/>Fine-grained tokens V_fine"]
    A --> C["Gated Spatial Pooler<br/>2x2 gated pooling + shared Merger -> V_coarse"]
    A --> D["Multi-Depth Granularity Router<br/>Local-global cross-attention -> block prob p_IJ"]
    B --> E["Mixed-Granularity Sequence Weaving<br/>Shared MRoPE (coarse if p_IJ > t)"]
    C --> E
    D -->|threshold t| E
    E --> F["SGLang Native Deployment<br/>2x-scaled half-integer RoPE + pre-admission slicing"]
    F --> G["LLM Backbone<br/>Autoregressive response generation"]
```

### Key Designs

**1. Gated Spatial Pooler: constructing expressive coarse tokens in the shared MRoPE embedding space**

Naive mean pooling or pixel-unshuffle over a 4x4 patch block is easily dominated by high-magnitude outlier ViT tokens and struggles to preserve salient local structure. The gated spatial pooler first applies learnable LayerNorm to each of the four patch features in a 2x2 neighborhood to equalize magnitudes, then concatenates them and passes them through a two-layer MLP plus a position-specific bias to form a local global context. A gating MLP takes each normalized patch feature and its local context to produce channel-wise softmax weights $\alpha_k$ across the four spatial positions, while a residual value MLP refines each feature; the pooled output is their channel-wise weighted sum:

$$\alpha_k = \operatorname*{softmax}_{k=1,\dots,4} f_{\mathrm{gate}}([u_k; g_k]), \qquad \mathcal{P}(x_{1:4}) = \sum_{k=1}^{4} \alpha_k \odot \big(u_k + f_{\mathrm{val}}([u_k; g_k])\big)$$

Feeding the pooled feature map through the frozen native 2x2 merger directly produces coarse-grained visual tokens $V_{\mathrm{coarse}}$ in the same LLM embedding space, where each coarse token replaces four fine-grained tokens (75% local reduction). To preserve geometric alignment in mixed sequences, each coarse token is placed at the geometric center of its four fine-grained counterparts via positional interpolation, receiving half-integer MRoPE coordinates $(\tau, 2I+\frac{1}{2}, 2J+\frac{1}{2})$. Zero-initializing the final layers of $f_{\mathrm{gate}}$ and $f_{\mathrm{val}}$ reduces the pooler to mean pooling over normalized patches at initialization, giving a stable optimization starting point.

**2. Multi-Depth Granularity Router: block-level allocation combining low-level detail and high-level semantics**

Deciding whether a spatial block needs fine detail requires both low-level cues (text strokes, edges) from early ViT layers and high-level semantic importance from deeper layers. The router assigns each 4x4 patch block a query state initialized from a shared learnable vector with block-center MRoPE coordinates $(4I+\frac{3}{2}, 4J+\frac{3}{2})$, and sequentially probes ViT features at depths $\ell \in \{0, L//2, L\}$ (`[0, 13, 27]` on Qwen3.8-27B). At each depth, the query runs a local cross-attention layer restricted to the block's own 4x4 patch features followed by a global cross-attention layer over the entire frame (with KV-side LayerNorm keeping multi-depth feature scales comparable), totaling six independently parameterized layers before an FP32 linear head outputs the coarse-routing probability $p_{IJ}$.

At inference time, a block uses its single coarse token if $p_{IJ} > t$ (default $t=0.5$) and retains its four native fine tokens otherwise, gathered in native raster order. Unlike token pruning, which leaves spatial holes over click targets or text characters, mixed-granularity weaving maintains complete spatial coverage across the image. Furthermore, sweeping $t$ at inference time provides training-free control over the efficiency-quality operating point, recovering near-native full-retention performance at $t=1$.

**3. SGLang Native Deployment: zero-custom-kernel support for half-integer RoPE and variable-length mixed sequences**

Translating visual token savings into production serving speedups requires solving two engine-level obstacles. First, half-integer block-center MRoPE coordinates cannot index SGLang's integer-indexed RoPE cache tables. By exploiting phase invariance $\theta \cdot \text{pos} = (\theta/2) \cdot (2\cdot\text{pos})$, VisionWeave doubles all position coordinates and halves rotary frequencies during cache construction, growth, prefill, and decode position updates, reusing standard RoPE and attention kernels unchanged.

Second, content-adaptive routing makes visual sequence lengths input-dependent. The authors extend SGLang's encoder-disaggregated stage to attach mixed-granularity layout metadata to visual outputs, enabling pre-admission embedding slicing and MRoPE construction before scheduling. Finalizing layouts prior to admission preserves dynamic batching, chunked prefill, KV-cache management, and CUDA-graph decoding without disrupting the serving loop.

### Loss & Training
VisionWeave is trained purely via three-stage off-policy self-distillation, using the frozen native model conditioned on all fine-grained tokens $V_{\mathrm{fine}}$ as the teacher. At each position of a teacher-generated rollout, the distillation loss computes forward KL divergence (temperature 1) renormalized over the teacher's top-512 vocabulary entries:

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{|y|} \sum_{t} \mathrm{KL}\Big(\widehat{p}_{\bar{\theta}}(\cdot \mid y_{<t}, c, V_{\mathrm{fine}}) \;\Big\|\; \widehat{p}_{\theta}(\cdot \mid y_{<t}, c, V_{\mathrm{student}})\Big)$$

The three stages progress smoothly from coarse representation learning to inference-matched hard routing:
- **Stage 1 (Coarse-Grained Self-Distillation)**: Bypass the router and force all blocks to use coarse tokens (25% visual tokens), training only the gated spatial pooler to maximize information preservation inside the native merger and LLM space.
- **Stage 2 (Soft-Mixing Self-Distillation)**: Freeze all parameters except the granularity router and replace hard routing with a differentiable surrogate that decouples feature magnitude and direction—linearly interpolating L2 norms $m_{ij}$ and unit directions separately via $p_{IJ}$, broadcasting each coarse token to its four fine positions. A per-sample MoE-style balance loss $\mathcal{L}_{\mathrm{bal}} = \frac{F}{\rho} G + \frac{1-F}{1-\rho}(1-G)$ (with coarse fraction $F$, mean probability $G$, target $\rho=0.8$, weight 0.02) prevents large high-resolution inputs from dominating batch statistics.
- **Stage 3 (Mixed-Granularity Self-Distillation)**: Offline-calibrate a fixed scalar coarse-routing bias on the router head targeting 50% visual-token savings on a training subset, then freeze the ViT, native merger, and router while jointly fine-tuning the pooler and LLM on hard-routed mixed-granularity sequences with true block-center MRoPE coordinates.

On Qwen3.8-27B, all three stages share ~777K multimodal samples (246K LLaVA-OneVision image, 281K LLaVA-Video-178K video, 250K UGround GUI grounding) with budgets of 4,096 tokens/image and 512 tokens/frame (up to 64 frames). Training uses BF16 and Adam (zero weight decay, cosine decay) with peak learning rates $1\times 10^{-4}$ / $1\times 10^{-5}$ / $3\times 10^{-6}$ over 5,257 / 2,500 / 1,000 steps, totaling over 30K A100 GPU-hours.

## Key Experimental Results

### Main Results
Evaluated at a 512-token/image (or frame) input budget with default routing threshold $t=0.5$ across eight benchmarks spanning natural images, documents/infographics, GUI grounding, hallucination, video OCR, and long-video understanding, compared against downsampling, FastV† (post-encoder selection for SGLang compatibility), and VisionZip at fixed 50% savings:

| Model / Benchmark | Native | Downsampling (s=50%) | FastV† (s=50%) | VisionZip (s=50%) | VisionWeave | Token Savings (%) |
|---|---|---|---|---|---|---|
| **Qwen3.5-4B** RealWorldQA | 74.64 | 72.16 (-3.32%) | 70.98 (-4.90%) | 70.72 (-5.25%) | **73.46** (-1.58%) | 43.2 |
| **Qwen3.5-4B** DocVQA | 91.92 | 82.71 (-10.02%) | 78.69 (-14.39%) | 76.57 (-16.70%) | **91.03** (-0.97%) | 16.0 |
| **Qwen3.5-4B** InfoVQA | 67.44 | 52.87 (-21.60%) | 51.75 (-23.27%) | 50.89 (-24.54%) | **66.11** (-1.97%) | 10.6 |
| **Qwen3.5-4B** ScreenSpotV2 | 89.86 | 80.42 (-10.51%) | 72.56 (-19.25%) | 70.44 (-21.61%) | **89.47** (-0.43%) | 24.1 |
| **Qwen3.5-4B** 8-Bench Avg | 73.25 | 67.87 (-7.11%) | 66.86 (-7.96%) | 65.97 (-9.08%) | **72.59** (-0.90%) | 35.8 |
| **Qwen3.8-27B** RealWorldQA | 78.82 | 74.64 (-5.30%) | **78.43** (-0.49%) | 77.65 (-1.48%) | 77.91 (-1.15%) | 43.1 |
| **Qwen3.8-27B** DocVQA | 92.47 | 83.19 (-10.04%) | 77.05 (-16.68%) | 76.01 (-17.80%) | **91.33** (-1.23%) | 27.3 |
| **Qwen3.8-27B** InfoVQA | 74.13 | 58.48 (-21.11%) | 55.49 (-25.15%) | 53.96 (-27.21%) | **71.61** (-3.40%) | 16.5 |
| **Qwen3.8-27B** ScreenSpotV2 | 94.42 | 91.04 (-3.58%) | 49.53 (-47.54%) | 49.21 (-47.88%) | **91.43** (-3.17%) | 55.1 |
| **Qwen3.8-27B** HallusionBench | 73.25 | 72.10 (-1.57%) | 71.92 (-1.82%) | 71.66 (-2.17%) | **73.60** (+0.48%) | 44.9 |
| **Qwen3.8-27B** VideoOCR | 70.72 | 65.59 (-7.25%) | 69.69 (-1.46%) | 69.54 (-1.67%) | **70.51** (-0.30%) | 49.6 |
| **Qwen3.8-27B** Video-MME | 70.89 | 70.41 (-0.68%) | 70.70 (-0.27%) | 70.96 (+0.10%) | **71.04** (+0.21%) | 54.2 |
| **Qwen3.8-27B** LongVideoBench | 66.49 | 64.70 (-2.69%) | 65.74 (-1.13%) | 65.45 (-1.56%) | **66.42** (-0.11%) | 53.0 |
| **Qwen3.8-27B** 8-Bench Avg | 77.65 | 72.52 (-6.53%) | 67.32 (-11.82%) | 66.81 (-12.46%) | **76.73** (-1.08%) | 43.0 |

End-to-end serving benchmark on SGLang with two A100-80GB GPUs (BF16, TP=2, client concurrency 4) running LongVideoBench (2 FPS, up to 256 frames, 1,024 tokens/frame):

| Model (Qwen3.8-27B on SGLang) | Throughput (req/min) ↑ | Mean TTFT (s) ↓ | P95 TTFT (s) ↓ | Mean TPOT (ms) ↓ | P95 TPOT (ms) ↓ |
|---|---|---|---|---|---|
| Native Model | 0.90 | 169.90 | 281.41 | 355.64 | 715.58 |
| VisionWeave | **2.07 (2.30x)** | **77.54 (-54.4%)** | **120.59 (-57.1%)** | **140.29 (-60.6%)** | **289.19 (-59.6%)** |

### Ablation Study
Summary of key component and stage ablations (512-token input budget, 8-benchmark average):

| Config | Model | 8-Bench Avg | ScreenSpotV2 | DocVQA | Note |
|---|---|---|---|---|---|
| Full model (VisionWeave) | Qwen3.8-27B | **76.73** | **91.43** | **91.33** | Default setup (Stage 3 + learned routing) |
| Shuffled block routing scores | Qwen3.8-27B | 71.37 (-5.36) | 59.28 (-32.15) | 88.35 (-2.98) | Same per-input savings, broken spatial alignment |
| w/o Stage 3 mixed-granularity distillation | Qwen3.8-27B | 73.15 (-3.58) | 66.59 (-24.84) | 90.76 (-0.57) | Degrades 7/8 benchmarks, largest drop on grounding |
| Full model (VisionWeave) | Qwen3.5-4B | **72.59** | **89.47** | **91.03** | Default setup |
| Shuffled block routing scores | Qwen3.5-4B | 70.28 (-2.31) | 80.03 (-9.43) | 88.70 (-2.32) | Still drops 1.30 pts excluding ScreenSpotV2 |
| Matched dataset savings (FastV† / VisionZip) | Qwen3.8-27B | 70.10 / 70.33 | 43.79 / 45.68 | 88.26 / 88.51 | Still lags sharply even with VisionWeave's savings ratios |

Additional ablations show that after Stage 1 on Qwen3.5-4B (fixed 75% savings), the gated spatial pooler outperforms a pixel-unshuffle projector across all eight benchmarks (+2.64 on DocVQA, +2.77 on VideoOCR). Comparing on-policy versus off-policy self-distillation in Stage 3 on Qwen3.5-4B yields nearly identical averages (each leading on four benchmarks), justifying off-policy training for efficiency.

### Key Findings
- **Where to allocate granularity matters more than how much to save**: Shuffling block routing scores while keeping per-input token savings identical drops Qwen3.8-27B by 5.36 points (-32.15 on ScreenSpotV2), and even granting FastV† and VisionZip VisionWeave's exact dataset-level saving ratios leaves them 6.4-6.6 points behind.
- **Stage 3 is essential for spatial grounding**: Removing Stage 3 slashes ScreenSpotV2 on Qwen3.8-27B from 91.43 to 66.59 (-24.84 points), confirming that the LLM must adapt to hard-routed mixed sequences and half-integer block-center MRoPE coordinates.
- **Consistent Pareto gains across resolutions and video frame caps**: VisionWeave stays strictly above the input-downsampling trade-off curve across all evaluated resolutions and frame budgets; on LongVideoBench, 256-frame VisionWeave beats the 128-frame native model by 1.20 points using fewer visual tokens.
- **Training-free inference-time elasticity**: Setting $t=1$ closely matches the full-retention native ceiling, while lowering $t$ from 0.5 to 0.25 on Video-MME raises Qwen3.8-27B token savings from 54.2% to 66.0% for only a 0.37-point drop.

## Highlights & Insights
- **Changing granularity instead of dropping tokens preserves spatial integrity**: Rather than pruning away regions and leaving blind spots over click buttons or characters, VisionWeave represents low-information blocks with center-anchored coarse tokens, directly explaining its large lead on GUI grounding and dense documents.
- **Magnitude-direction decoupled soft mixing**: Interpolating L2 norms and unit directions separately in Stage 2 prevents norm mismatch between fine and coarse tokens from skewing router gradients; paired with per-sample MoE load balancing, router entropy drops from 0.658 to 0.427 nats.
- **Zero-custom-kernel half-integer MRoPE**: Doubling coordinates and halving rotary frequencies cleanly supports half-integer positions inside SGLang's integer-indexed RoPE cache while preserving FlashAttention, chunked prefill, and CUDA-graph decoding—a reusable trick for any multi-scale VLM.
- **Pure off-policy self-distillation at frontier scale**: Scaling elastic visual weaving to a 27B MLLM without human labels or online RL rollouts demonstrates that content-adaptive representational granularity is viable as a native foundation-model primitive.

## Limitations & Future Work
- **Restricted to two granularity levels**: The current architecture switches only between 1x fine and 1/4 coarse tokens; extending to three or more spatial scales could unlock further savings on ultra-high-resolution images and long-scroll interfaces.
- **High post-training compute cost limits architecture search**: Exceeding 30K A100 GPU-hours on Qwen3.8-27B constrained systematic ablations over alternative router depths and attention topologies.
- **Vision-only routing without query conditioning**: The router probes only ViT visual features and ignores the user's text prompt; adding lightweight query conditioning could compress irrelevant regions of dense documents much more aggressively.
- **Post-training retrofit rather than pretraining-native**: Implanting elastic weaving during base model pretraining rather than post-training distillation remains an open direction that could reduce both training and inference compute.

## Related Work & Insights
- **vs FastV / VisionZip (visual token pruning and merging)**: They discard or merge tokens via attention or feature similarity under fixed budgets, complicating serving integration and severely hurting grounding and OCR; VisionWeave learns block-wise mixed granularity with full spatial coverage and native SGLang support, at the cost of requiring post-training rather than being plug-and-play.
- **vs ViCO (semantic-aware dynamic high-resolution)**: ViCO also adapts visual token resolution to content, but operates at the image-tile level, making it incompatible with native-resolution MLLMs like Qwen and too coarse when foreground detail and background interleave; VisionWeave routes at the 4x4 patch-block level natively.
- **vs Matryoshka MLLM / PARCEL**: These multi-budget methods require an externally specified token budget, whereas VisionWeave autonomously adapts savings from 16.5% on InfoVQA to 54.2% on Video-MME at a single default threshold while still exposing $t$ for manual control.
- **vs KV-cache compression (e.g., AdaKV, DeepSeek-V4)**: KV compression reduces memory footprint and decode bandwidth without shortening prefill compute, whereas VisionWeave shortens the input visual sequence itself; the two are orthogonal and complementary.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Establishes content-adaptive mixed-granularity visual weaving as a native frontier-MLLM capability with clean architecture-system co-design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 4B and 27B scales, 8 diverse benchmarks, resolution/frame sweeps, targeted ablations, and real SGLang end-to-end serving metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, complete mathematical and systems details, and clear visual case studies contrasting mixed granularity against hard pruning.
- Value: ⭐⭐⭐⭐⭐ Bridges frontier VLM architecture and production SGLang acceleration, offering a practical blueprint for information-adaptive multimodal foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs](../../AAAI2027/vlm_efficiency/drivesink_visual_token_compression_with_attention-sink_compensation_for_driving_.md)
- [\[ICLR 2026\] Enhancing Visual Token Representations for Video Large Language Models via Training-free Spatial-Temporal Pooling and Gridding](../../ICLR2026/vlm_efficiency/enhancing_visual_token_representations_for_video_large_language_models_via_train.md)
- [\[NeurIPS 2025\] ElasticMM: Efficient MLLM Serving with Elastic Multimodal Parallelism](../../NeurIPS2025/vlm_efficiency/elasticmm_efficient_multimodal_llms_serving_with_elastic_multimodal_parallelism.md)
- [\[ICLR 2027\] Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models](just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models.md)
- [\[ICLR 2027\] WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs](wire_weight_space_implicit_representation_encoding_of_frozen_video_llms.md)

</div>

<!-- RELATED:END -->
