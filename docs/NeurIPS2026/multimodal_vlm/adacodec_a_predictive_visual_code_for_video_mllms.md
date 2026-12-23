---
distinctions: [Spotlight]
date: 2026-10-29
content_hash: 2c86a1c54e01df96
description: '[NeurIPS 2026][Multimodal VLM][Video MLLM] AdaCodec introduces an MLLM-oriented
  predictive visual code interface that allocates full ViT tokens solely to unpredictable
  reference frames and compact motion-residual P-tokens to intermediate frames, slashing
  visual token counts by over 84% while cutting latency and outperforming per-frame
  RGB baselines.'
tags:
- NeurIPS 2026
- Multimodal VLM
- Video MLLM
- Predictive Coding
- Motion and Residual Representation
- Adaptive GOP
- Efficient Video Understanding
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/) for clean math rendering, diagrams, and cross-venue search.

# AdaCodec: A Predictive Visual Code for Video MLLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02569](https://arxiv.org/abs/2606.02569)  
**Paper**: [https://arxiv.org/abs/2606.02569](https://arxiv.org/abs/2606.02569)  
**Code**: [https://HaowenHou.github.io/AdaCodec-Page/](https://HaowenHou.github.io/AdaCodec-Page/)  
**Area**: Multimodal VLM  
**Keywords**: Video MLLM, Predictive Coding, Motion and Residual Representation, Adaptive GOP, Efficient Video Understanding  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/)  

## TL;DR
AdaCodec represents reference frames with full ViT tokens and predictable frames with compact motion-and-residual P-tokens. It uses 84.7% fewer visual tokens and reduces time to first token in an efficiency study on five general video benchmarks, and it beats the per-frame RGB baseline on all eleven benchmarks at comparable token budgets.

## Background & Motivation
As video multimodal large language models (video MLLMs) expand from brief clips toward hour-scale understanding, continuous event tracking, and latency-sensitive dialogue, the demand for extensive temporal coverage and dense frame rates has grown dramatically. Nevertheless, current video MLLMs overwhelmingly rely on an unexamined interface: decomposing videos into sampled RGB frames, encoding each frame independently through a vision transformer (ViT) into hundreds of tokens, and concatenating these tokens into the language model's context window. Because adjacent frames in natural video share nearly identical backgrounds, persistent objects, and global scene layouts, this per-frame paradigm repeatedly transmits redundant information already established by earlier context, causing visual token consumption to scale linearly with sampling density and trapping models in a crippling trade-off between temporal coverage and computational throughput.

Prior efficiency efforts typically mitigate context pressure by subsampling keyframes, compressing tokens via dynamic pruning or spatial pooling, or maintaining streaming memory banks across long horizons. However, regardless of where compression occurs, the retained visual tokens remain grounded in independently encoded RGB snapshots, leaving the underlying temporal redundancy unresolved. Another research line explores traditional video codec primitives (e.g., H.264, HEVC) to leverage motion vectors as lightweight cues. Yet, these methods consume playback-oriented bitstreams designed for human perceptual reconstruction and network bandwidth, whose heterogeneous block partitions and specialized syntax mismatch the regular patch grids and representation spaces of modern vision backbones.

Drawing inspiration from biological predictive coding—in which the visual cortex transmits prediction errors rather than raw sensations—this work advocates redesigning the visual interface itself to transmit only what prior context fails to explain. **Core idea: build AdaCodec, an MLLM-oriented predictive visual code that partitions videos into content-adaptive Groups of Pictures (GOPs) via prediction cost, allocates full ViT tokens only to high-cost reference frames, and compresses predictable intermediate frames into compact motion-and-residual P-tokens to eliminate temporal redundancy before entering the language model.**

## Method

### Overall Architecture
Instead of producing a full set of RGB tokens for every sampled frame, AdaCodec first uses motion and residual encoding to estimate how much of the current frame the preceding sampled frame can explain. It then reuses that predictive cost for adaptive group-of-pictures (GOP) construction. Each group opens with an independently encoded I-frame, while subsequent P-frames describe motion and residuals relative to the preceding sampled frame. Dual-branch visual tokenization produces full I-frame tokens and compact P-tokens, which enter the large language model (LLM) in temporal order. Two-stage alignment is used only at training time; inference needs neither the teacher nor the auxiliary predictor.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sampled RGB frames"] --> B["Motion and Residual Encoding<br/>Match blocks in adjacent frames"]
    A -->|Original RGB| C["Adaptive GOP Construction"]
    B -->|Motion, residuals, and predictive cost| C
    C -->|I-frame RGB / five-channel P-frame tensor| D["Dual-Branch Visual Tokenization<br/>Main ViT / P-tokenizer"]
    D -->|Assemble tokens in temporal order| F["LLM generates an answer"]
    D -.->|Training only| E["Two-Stage Alignment<br/>Teacher-feature alignment and instruction tuning"]
```

### Key Designs

**1. Motion and Residual Encoding: Use the preceding sampled frame to explain what changed**

A playback codec produces a bitstream for transmission and reconstruction. AdaCodec instead uses $16\times 16$ macroblocks aligned with the ViT patch grid. For each block $b$ in the current frame, it uses hexagonal search with local refinement in an enlarged window of the preceding sampled frame, rather than always going back to the first frame in the GOP. Search compares the sum of absolute pixel differences (SAD) plus a displacement penalty:

$$\ell_t^b(d) = \mathrm{SAD}(x_t^b, x_{t-1}^{b+d}) + \lambda \|d\|_1$$

The larger window accommodates greater displacements at low sampling rates, while the penalty favors smaller displacements when matches are otherwise similar. The selected displacement $m_t^b$ points from the current block to its match. Subtracting the matched block from the current block yields a signed three-channel RGB residual. AdaCodec broadcasts the two displacement components across each block and concatenates them with the residual into the five-channel tensor $u_t=[r_t,M_t]$. The P-tokenizer consumes this tensor directly, without generating or parsing a playback bitstream.

**2. Adaptive GOP Construction: Reuse the matching cost to decide when to refresh the reference**

A fixed schedule repeatedly sends similar views in static clips and may treat a cut as an incremental change. AdaCodec sums the costs of the selected block matches to obtain the frame-level predictive cost (pcost) $\ell_t = \sum_b \ell_t^b(m_t^b)$, without a separate scene-analysis pass. The first frame is always an I-frame. After that, if $\ell_t>\gamma$ or the current group already contains $K_{\max}=16$ P-frames, the current frame starts a new group as an I-frame. Otherwise, its five-channel tensor is retained as a P-frame. The threshold is calibrated on the training split to target a median of 8 P-frames per group and is reused for evaluation. The cap allows 16 P-frames, or 17 frames including the I-frame.

**3. Dual-Branch Visual Tokenization: Preserve the full reference view and compress changes**

The frozen main ViT encodes I-frame RGB into $N_I=256$ tokens. The P-tokenizer starts from a pretrained ViT: its five-channel input layer copies the RGB kernels and zero-initializes the two new motion-channel weights. It appends $N_L$ learnable latent tokens to the patch sequence. A block attention mask lets the latents read all patches, but prevents patches from reading the latents. Only the latent outputs are kept. The Qwen3-VL implementation duplicates each single-frame input to fit Conv3D and preserves the intermediate DeepStack injections. Both branches use the native $2\times 2$ spatial merger, yielding $N_P=N_L/4=16$ P-tokens per P-frame.

P-tokens receive temporal position embeddings and are inserted alongside the I-frame tokens in the multimodal prompt in temporal order. A group with $K$ P-frames needs $N_I+KN_P$ tokens instead of $(K+1)N_I$ for per-frame RGB. Table 3 reports an 88.2% reduction at the 17-frame cap and a reduction of 84.6% calculated from the mean GOP length across all evaluation videos.

### A Worked Example

Suppose the eight frames after the first all have predictive costs below the threshold. The first frame uses 256 tokens and the next eight use 16 P-tokens each: 384 tokens for the group, versus 2,304 for per-frame RGB. If a cut at frame 10 pushes the cost above the threshold, that frame starts a new group as full RGB rather than entering the model as an update to frame 9. The next frame is then block-matched against this new view. The sequence is illustrative; the token counts use the paper's configuration.

### Loss & Training

Two-stage alignment first teaches the P-tokens to preserve visual changes, then teaches the LLM to read them. In Stage 1, the reference encoder and target-frame teacher share frozen weights. Only the P-tokenizer and an auxiliary Transformer are trained. The auxiliary Transformer predicts the target frame's RGB teacher feature $z^T$ from the I-frame feature and intervening P-tokens, minimizing the sum of the prediction error and cosine distance:

$$\mathcal{L}_{\text{stage1}} = \|\hat{z}^T - z^T\|_1 + \big(1 - \cos(\hat{z}^T, z^T)\big)$$

In Stage 2, the auxiliary predictor is removed and all visual modules are frozen. Multiple GOPs are sampled uniformly over the video timeline within a fixed visual-token budget and kept in order. Only the LLM is updated, using standard autoregressive next-token loss on the answer conditioned on the mixed visual tokens and text instruction.

## Key Experimental Results

### Main Results
The paper compares two Qwen3-VL-8B settings across eleven benchmarks. When both methods sample at 2 FPS, the long-video budget caps are 32k versus 224k; for temporal and general tasks, AdaCodec uses about 1/7 of the baseline's tokens. It scores higher on nine benchmarks but trails Video-MME and NExT-QA by 0.2 and 0.3 points, respectively. Under comparable visual-token budgets, both use a 224k cap for long videos, while AdaCodec goes from 2 FPS to 16 FPS on temporal and general tasks to approximately match the baseline's total token usage. In this setting, AdaCodec outperforms per-frame RGB on all eleven benchmarks.

| Category | Benchmark | Metric | Qwen3-VL-8B Baseline (224k) | AdaCodec (1/7 Budget) | AdaCodec (Matched Budget) | Gain (Matched) |
|----------|-----------|--------|-----------------------------|-----------------------|---------------------------|----------------|
| Long-Video | MLVU (test) | Macro Avg | 62.2 | 62.7 | **65.3** | +3.1 |
| Long-Video | LongVideoBench (val) | Accuracy | 62.4 | 63.2 | **67.8** | +5.4 |
| Long-Video | LVBench (test) | Accuracy | 58.0 | 58.2 | **58.4** | +0.4 |
| Temporal | TempCompass (test) | MCQ Acc | 74.3 | 75.8 | **75.9** | +1.6 |
| Temporal | MotionBench (val) | Accuracy | 56.9 | 58.8 | **59.9** | +3.0 |
| Temporal | TOMATO (test) | Accuracy | 35.7 | 39.8 | **40.0** | +4.3 |
| General | Video-MME (test) | Accuracy | 75.2 | 75.0 | **75.5** | +0.3 |
| General | MVBench (test) | Accuracy | 68.7 | 75.3 | **76.6** | +7.9 |
| General | NExT-QA (test) | Accuracy | 83.4 | 83.1 | **84.2** | +0.8 |
| General | PerceptionTest (val) | Accuracy | 72.7 | 75.1 | **80.5** | +7.8 |
| General | EgoSchema (test) | Accuracy | 69.8 | 70.2 | **70.4** | +0.6 |

Table 4 reports results on 11,347 unique videos across five general benchmarks: mean visual tokens per video fall from 55,893.2 to 8,550.4 (84.7% fewer), and the mean score rises from 74.0 to 75.7. Time to first token (TTFT) drops from 9.26 to 1.62 seconds; including 0.12 seconds to build the predictive code on the CPU brings TTFT to 1.74 seconds, still 5.3 times faster. Reported end-to-end latency falls from 11.18 to 3.20 seconds, but peak GPU memory rises from 34.6 to 36.5 GB. Appendix E attributes the extra memory to the roughly 576M-parameter P-tokenizer branch.

### Ablation Study
The representation ablation holds GOP coverage and the RGB I-frame representation fixed, changing only the P-frame input. The codec-design variants are all trained on one-third of the training data (Appendix G), so compare them within the second table rather than comparing absolute scores across the two tables.

| Representation Setting | P-Frame Representation | Long-Video (Mean) | Temporal (Mean) | General (Mean) | Note |
|-----------------------|------------------------|-------------------|-----------------|----------------|------|
| I-only | Discarded | 52.7 | 48.5 | 68.2 | Severe loss of intermediate dynamics |
| Per-frame RGB | Full RGB (YaRN extrapolated) | 58.6 | 55.6 | 74.0 | Attention dilution from excessive prefix length |
| Thumbnail P (untrained) | Low-res RGB (16 tokens) | 58.2 | 53.8 | 73.6 | Blurring loses high-frequency motion cues |
| Thumbnail P (trained) | Low-res RGB with alignment (16 tokens) | 61.4 | 54.4 | 73.2 | Lacks explicit motion/residual factorization |
| **AdaCodec** | **P-tokens (Motion + Residual)** | **63.8** | **58.2** | **75.7** | Substantially outperforms all baselines |

| Mechanism Setting | Variation | Long-Video (Mean) | Temporal (Mean) | General (Mean) |
|-------------------|-----------|-------------------|-----------------|----------------|
| **AdaCodec (Default)** | $16\times 16$ ViT Macroblocks + Adaptive GOP | **60.3** | **56.2** | **74.1** |
| Dynamic Macroblocks | H.264-style variable block sizes | 58.4 (-1.9) | 54.8 (-1.4) | 72.6 (-1.5) |
| Fixed GOP ($n_P=8$) | Forced I-frame every 8 P-frames | 58.2 (-2.1) | 56.0 (-0.2) | 73.7 (-0.4) |
| Fixed GOP ($n_P=16$) | Forced I-frame every 16 P-frames | 59.7 (-0.6) | 55.4 (-0.8) | 72.3 (-1.8) |

### Key Findings
- **Predictive Coding Outperforms Direct Downsampling**: When matched to the identical 16-token budget per frame, AdaCodec outperforms trained RGB thumbnails by +3.8 points on temporal benchmarks. Explicitly decoupling motion vectors from pixel residuals proves far more informative for fine-grained temporal reasoning than spatial downsampling.
- **Adaptive GOP Aligns with Content Entropy**: On static scenes such as MLVU anomaly recognition, the adaptive GOP length extends to an average of 16.69 frames, allowing the model to capture vastly longer temporal horizons within context limits and boosting accuracy by +20.6 points (71.8 vs 51.2). On rapid egocentric videos, GOP length contracts to 9.07 frames to prevent residual drift.
- **ViT-Aligned Macroblocks Are Essential**: Adopting H.264-style variable macroblock partitions causes a 1.4 to 1.9 point drop across all categories because irregular spatial patches break the uniform spatial inductive bias expected by the ViT patch embedding.

## Highlights & Insights
- **First-Principles Reform of the MLLM Visual Interface**: Translates biological predictive coding into an engineering reality for video transformers, shifting video understanding from expensive static frame sampling to an information-incremental paradigm.
- **Zero-Overhead Content-Adaptive Scheduling**: Reuses block-matching SAD values calculated during motion estimation to establish the global frame predictive cost $\ell_t$, achieving scene-aware GOP boundaries without external detectors or redundant preprocessing passes.
- **Seamless Drop-In Architectural Compatibility**: Adapts cleanly to complex visual stems (such as Qwen3-VL's Conv3D, DeepStack intermediate layer taps, and $2\times 2$ spatial mergers) with minimal parameter overhead (576M), ensuring immediate deployability.

## Limitations & Future Work
- **Static Spatial Resolution**: Experiments currently operate at fixed $512\times 512$ inputs; incorporating dynamic resolution or AnyRes visual patch slicing remains unexplored.
- **Uniform P-Token Allocation**: Each P-frame currently generates a fixed $N_P=16$ tokens regardless of motion intensity; dynamic token budgeting conditioned on frame residual complexity could yield further gains.
- **Streaming Pipeline Deployment**: While the causal forward-predicted I/P architecture naturally suits online video streams, full evaluation was conducted on offline batch datasets.

## Related Work & Insights
- **vs CoPE-VideoLM & ReMoRa (Codec-Aware MLLMs)**: Prior methods treat existing playback H.264/HEVC bitstreams as fixed black-boxes and learn modules to parse noisy motion vectors; AdaCodec fundamentally redesigns the predictive coding pipeline (regular ViT macroblocks, expanded search windows, RGB residual tensors) for direct neural consumption.
- **vs LLaMA-VID & LongVU (Token Pruning / Compression)**: These methods compress token sequences post-hoc but still derive tokens from independently encoded RGB images; AdaCodec eliminates redundancy prior to the visual encoder, offering an orthogonal and complementary compression axis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering reformulation of the video MLLM visual interface using tailored predictive coding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 11 benchmarks, rigorous representation controls, and detailed efficiency profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative structure, precise mathematical formulations, and compelling design justifications.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative and highly practical blueprint for overcoming the context-length bottleneck in video foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Animation2Code: Evaluating Temporal Visual Reasoning in Video-to-Code Generation](animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation.md)
- [\[CVPR 2026\] CodePercept: Code-Grounded Visual STEM Perception for MLLMs](../../CVPR2026/multimodal_vlm/codepercept_code-grounded_visual_stem_perception_for_mllms.md)
- [\[ECCV 2026\] Adapting MLLMs for Nuanced Video Retrieval](https://en.papernotes.org/ECCV2026/multimodal_vlm/adapting_mllms_for_nuanced_video_retrieval/)
- [\[NeurIPS 2026\] Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/triggering_generalist_reasoning_via_predictive_uncertai/)
- [\[CVPR 2026\] Widget2Code: From Visual Widgets to UI Code via Multimodal LLMs](../../CVPR2026/multimodal_vlm/widget2code_from_visual_widgets_to_ui_code_via_multimodal_llms.md)

</div>

<!-- RELATED:END -->
