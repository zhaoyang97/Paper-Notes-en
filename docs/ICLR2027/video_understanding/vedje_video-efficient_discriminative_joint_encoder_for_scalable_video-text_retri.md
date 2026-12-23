---
title: >-
  [Paper Note] VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval
description: >-
  [ICLR 2027][Video Understanding][Video-Text Retrieval] VEDJE builds a compact frame-indexed offline video cache with training-only feature-change supervision and a 33M joint reranker, lifting fine-tuned VideoCLIP-XL MSR-VTT T2V R@1 from 56.2 to 59.8 at 5.79 ms query latency.
tags:
  - ICLR 2027
  - Video Understanding
  - Video-Text Retrieval
  - Cached Reranking
  - Joint Encoder
date: 2026-12-19
content_hash: 48d90b9dc37def70
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/) for clean math rendering, diagrams, and cross-venue search.

# VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval

**Conference**: ICLR 2027  
**arXiv**: [2610.11850](https://arxiv.org/abs/2610.11850)  
**OpenReview**: [https://openreview.net/forum?id=1OW8KrZY8s](https://openreview.net/forum?id=1OW8KrZY8s)  
**Area**: Video Understanding  
**Keywords**: Video-Text Retrieval, Cached Reranking, Joint Encoder, Feature-Change Supervision, Frame-Indexed Cache  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/](https://en.papernotes.org/ICLR2027/video_understanding/vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri/)  

## TL;DR
VEDJE introduces an offline frame-indexed video cache trained with a discarded future feature-change objective and scored online by a lightweight 33M joint reranker, removing visual encoding from the query path while raising fine-tuned VideoCLIP-XL MSR-VTT T2V R@1 from 56.2 to 59.8 and preserving recall within 0.2 points at just 12 KiB per video.

## Background & Motivation
Large-scale video-text retrieval typically runs in two stages: a dual-encoder first stage (such as CLIP4Clip, VideoCLIP-XL, or VideoPrism) embeds videos and queries independently for fast inner-product recall, followed by a second-stage verifier that distinguishes videos with similar scenes but different actions, state changes, or specific moments. Dual encoders lock the video representation before the query arrives and lack cross-modal token interaction. Joint rerankers (such as BLIP-style models or CrossTVR) and multimodal LLM rerankers (such as LamRA and CaRe-DPO) restore fine-grained pairwise inspection, but they either re-encode video candidates online or place multi-billion-parameter decoders directly on the latency-critical query path.

A practical alternative is to remove the visual backbone from the query path entirely by encoding each video once offline into a compact cache and running only a small joint encoder online. While Edje demonstrated this cached reranking recipe for static images, extending it to video creates a sharp tension: a video cache must be written before future queries are known, so it must preserve evidence for diverse objects, actions, and moments across time while staying tiny enough to store and attend over at scale (storing uncompressed 16-frame VideoPrism patch features takes 6.02 MiB per video).

VEDJE reframes online video reranking as a query-blind cache organization and supervision problem: rather than pooling frames together or adding heavy inference-time temporal modules, the cache should keep frame-level evidence separated and be explicitly trained to retain temporal dynamics. **Core idea: compress each sampled frame's patch features offline into a tiny learned token bank concatenated in temporal order, supervise the compressor during training with a discarded future feature-delta predictor, and rerank candidates online with a 33M joint encoder fused with a residual first-stage score prior.**

## Method

### Overall Architecture
VEDJE divides video retrieval into three parts: offline indexing, training-only auxiliary supervision, and online reranking. Offline, a frozen visual backbone processes each 16-frame video once, and a shared frame-indexed compressor maps each frame's patch features into $M$ learned tokens, concatenating them in temporal order into a reusable cache $Z(v)$. During training, a lightweight future-delta head predicts patch-level feature changes across frames from each single-frame cache slice and is discarded before deployment. At query time, a first-stage retriever returns the top-$N_c$ candidates and coarse scores; VEDJE fetches their cached tokens, passes them alongside the query text through a 33M MiniLM-L12 joint encoder, and adds the embedded first-stage score as a residual prior before a nonlinear score head—running zero visual backbone inference online.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["16-Frame Input Video<br/>Frozen Visual Backbone"] --> B["Frame-Indexed Cache Compression<br/>M Tokens per Frame in Temporal Order"]
    B --> C["Reusable Video Cache Z(v)<br/>48 KiB or 12 KiB per Video"]
    B -.->|"Training Only"| D["Feature-Change Supervision<br/>Predict Future Patch Feature Deltas"]
    E["Query Text + Stage-1 Candidates & Scores"] --> F["Cached Joint Reranking with Residual Prior<br/>33M Joint Encoder + Residual Score Fusion"]
    C --> F
    F --> G["Reranked Video / Caption List"]
```

### Key Designs

**1. Frame-Indexed Cache Compression: preserving temporal evidence under a fixed storage budget**

To keep per-video storage small without collapsing distinct moments into a single clip vector, VEDJE avoids pooling across frames. Instead, a shared 2-layer transformer decoder uses $M$ learned queries to cross-attend to the projected patch tokens of each sampled frame independently, producing a per-frame bank $Z_t \in \mathbb{R}^{M \times d_\ell}$ that is concatenated in temporal order as $Z(v) = [Z_1; \dots; Z_T] \in \mathbb{R}^{TM \times d_\ell}$.

This layout bounds BF16 tensor storage strictly to $B_{\mathrm{cache}} = 2TMd_\ell$ bytes per video, independent of the backbone's spatial patch count. With $T=16$ and $d_\ell=384$, the default $M=4$ (64 tokens) occupies 48 KiB—128.5 times smaller than the 6.02 MiB uncompressed VideoPrism representation—while the ultra-compact $M=1$ (16 tokens) takes only 12 KiB yet still allocates a separate slot to every sampled timestamp.

**2. Feature-Change Supervision: forcing tight caches to retain dynamics at zero inference cost**

Because the cache is query-independent and heavily compressed, retrieval losses alone can leave the compressor focused on dominant static scenes while dropping subtle motion or state transitions. VEDJE attaches a training-only 2-layer transformer decoder predictor that takes fixed sinusoidal `(horizon, patch)` queries, cross-attends only to a single frame's compressed tokens $Z_t$, and regresses the frozen-backbone feature difference to a future sampled frame:

$$\Delta_{t,h} = X_{t+h} - X_t, \qquad \mathcal{L}_{\mathrm{delta}} = \frac{1}{|\Omega|}\sum_{(t,h)\in\Omega}\big\|\widehat{\Delta}_{t,h}-\Delta_{t,h}\big\|_{2}^{2}$$

Subtracting $X_t$ cancels static background components shared across both timestamps, pushing the limited token budget to capture what actually changes in the clip without requiring motion labels. Because the visual backbone stays frozen, gradients update only the predictor and compressor; after training, the predictor is thrown away, adding zero latency or storage at query time.

**3. Cached Joint Reranking with Residual Prior: refining coarse retrieval with lightweight cross-attention**

Online, VEDJE uses a 12-layer, ~33M-parameter MiniLM-L12 transformer as a joint encoder over the concatenated text tokens and cached video tokens. Its learned sequence-position embeddings span the full text-plus-video input, exposing the temporal cache layout directly to self-attention and yielding a pooled pairwise representation $c(q,v)$.

Because the first-stage retriever already provides a strong corpus-wide relevance prior—and a standalone joint-only branch underperforms it (43.8 vs. 50.1 T2V R@1)—VEDJE embeds the scalar stage-1 score $\rho(q,v)$ via a 2-layer GELU MLP and adds it as a residual vector in representation space before a 2-layer nonlinear score head:

$$\tilde{c}(q,v) = c(q,v) + e_{\rho}(\rho(q,v)), \qquad s_{\theta}(q,v) = h_{\psi}(\tilde{c}(q,v))$$

Fusing the prior before the nonlinear head lets the scorer calibrate coarse relevance using fine-grained cross-modal evidence while adding fewer than 0.2M parameters beyond the 33M joint encoder.

### Loss & Training
VEDJE trains the compressor, joint encoder, prior embedding, score head, and auxiliary heads jointly in a single stage while keeping the visual backbone frozen. Four equally weighted losses form the total objective:

$$\mathcal{L} = \mathcal{L}_{\mathrm{vtm}} + \mathcal{L}_{\mathrm{vtc}} + \mathcal{L}_{\mathrm{mlm}} + \mathcal{L}_{\mathrm{delta}}$$

Here $\mathcal{L}_{\mathrm{vtm}}$ applies cross-entropy over candidate scores ($\tau=1.0$); $\mathcal{L}_{\mathrm{vtc}}$ aligns projected text CLS features with frozen video embeddings from the matched backbone via symmetric in-batch InfoNCE (logit scale 20.0); $\mathcal{L}_{\mathrm{mlm}}$ performs masked language modeling conditioned on the cached video tokens; and $\mathcal{L}_{\mathrm{delta}}$ regresses patch-level future feature deltas at default horizon $h=3$ (selected via 3-fold cross-validation on the MSR-VTT training split). Optimization uses AdamW (weight decay 0.02), 400 warmup steps to $3\times 10^{-4}$, per-epoch 0.9 decay, batch size 64, and 4 epochs (16–24 hours on a single 48 GB NVIDIA L40S).

## Key Experimental Results

### Main Results
Across MSR-VTT, MSVD, DiDeMo, and ActivityNet, VEDJE (default $N_c=20$ candidates, 64-token BF16 cache) consistently improves both T2V and V2T R@1 over every matched first-stage retriever. The table below summarizes MSR-VTT results alongside published reference systems:

| Method / Stage-1 Setup | Online Params | MSR-VTT T2V R@1 | MSR-VTT V2T R@1 | Gain over Stage 1 (T2V / V2T) |
|---|---|---|---|---|
| VideoPrism (Stage 1) → **VEDJE-VP** | ~143M (33M reranker) | **54.6** (50.1→54.6) | **54.6** (49.8→54.6) | +4.5 / +4.8 |
| PE-Core-B (Stage 1) → **VEDJE-PE** | ~387M | **53.9** (47.6→53.9) | **53.9** (47.3→53.9) | +6.3 / +6.6 |
| VideoCLIP-XL (ZS) → **VEDJE-VCLIP (ZS)** | ~157M | **56.5** (50.1→56.5) | **57.1** (49.9→57.1) | +6.4 / +7.2 |
| VideoCLIP-XL (FT) → **VEDJE-VCLIP (FT)** | ~157M | **59.8** (56.2→59.8) | **58.8** (55.1→58.8) | +3.6 / +3.7 |
| VEDJE-CLIP (frozen CLIP ViT-B/16) | — | 49.8 | **49.6** | Matched backbone vs. fine-tuned EERCF: 49.9 / 47.8 |
| LamRA (VideoChat-Flash-7B repro.) | 7.6B | 59.7 | 60.7 | Reference (~49× online params) |
| CaRe-DPO (VideoChat-Flash-7B) | 7.6B | 64.1 | 63.8 | Reference (MLLM reranker) |

On cross-dataset benchmarks with zero-shot VideoCLIP-XL, VEDJE lifts T2V R@1 by +4.9 on MSVD (51.9→56.8), +8.9 on DiDeMo (47.7→56.6), and +5.2 on ActivityNet (46.4→51.6). Complete-query latency on one NVIDIA L40S (host RAM, $N_c=20$) is 5.79 ms, adding only ~1.5 ms over the ~4.3 ms first-stage retrieval alone.

### Ablation Study
Controlled ablations on MSR-VTT with VideoPrism stage 1 (3-seed mean ± SD where applicable) isolate cache structure, cache budget, feature-change supervision, and scoring rules:

| Config | Cache Budget | MSR-VTT T2V R@1 | MSR-VTT V2T R@1 | Note |
|---|---|---|---|---|
| FrameSet-EDJE: Mean Pooling (w/o $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 51.7 ± 0.2 | 51.6 ± 0.2 | Cross-frame pooling loses temporal separation |
| FrameSet-EDJE: Attention Pooling (w/o $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 52.0 ± 0.2 | 51.6 ± 0.2 | Trails separate frame groups by 2.0 points |
| VEDJE Separate Frame Groups (w/o $\mathcal{L}_{\mathrm{delta}}$) | 64 tokens (48 KiB) | 54.0 ± 0.1 | 53.6 ± 0.1 | Retaining frame slots adds +2.0 both ways |
| **Full VEDJE (with $\mathcal{L}_{\mathrm{delta}}$)** | **64 tokens (48 KiB)** | **54.6 ± 0.1** | **54.6 ± 0.1** | Delta supervision adds +0.6 / +1.0 |
| Compact VEDJE (w/o $\mathcal{L}_{\mathrm{delta}}$) | 16 tokens (12 KiB) | 52.5 ± 0.1 | 52.6 ± 0.1 | Tight budget degrades without dynamic supervision |
| **Compact VEDJE (with $\mathcal{L}_{\mathrm{delta}}$)** | **16 tokens (12 KiB)** | **54.4 ± 0.1** | **53.1 ± 0.1** | +1.9 T2V gain; 4× smaller cache loses only 0.2 |
| Trained MaxSim + Residual Prior (same cache) | 64 tokens (48 KiB) | 51.9 | — | Late interaction lags joint encoder by 2.7 points |
| Prior-Only / Joint-Only (independent) | 64 tokens (48 KiB) | 50.1 / 43.8 | 49.8 / 41.6 | Complementary signals; full model hits 54.6 |

### Key Findings
- **Cache structure outweighs reranker size**: At a fixed 64-token budget, keeping frame groups separate beats attention pooling by 2.0 R@1 points in both directions. By contrast, scaling the reranker 3.3× from 33M MiniLM to 110M BERT-base actually drops MSR-VTT T2V R@1 from 54.6 to 52.9 (-1.7), showing that cached visual organization is the primary lever.
- **Feature-change supervision shines most under tight budgets**: Adding $\mathcal{L}_{\mathrm{delta}}$ yields +0.6 T2V R@1 at 64 tokens but +1.9 at 16 tokens (12 KiB), keeping T2V recall within 0.2 points of the 4× larger cache. Regressing the delta $\Delta_{t,h}$ also beats current-frame reconstruction (54.2/53.9) and absolute future feature prediction (52.8/53.8).
- **Quantization-friendly with minimal I/O overhead**: Quantizing the 16-token cache to FP8 leaves recall intact (54.4 T2V / 53.2 V2T), and FP4 (3.07 GB per million videos) keeps T2V R@1 at 54.0. At $N_c=20$, cache fetching and transfer account for just 1.2%–2.4% of end-to-end query latency.
- **Loss synergy and horizon sensitivity**: Loss-stack ablations confirm cumulative gains from VTM (+2.7), VTC (+1.3/+2.2), and $\mathcal{L}_{\mathrm{delta}}$ (+0.6/+1.0). However, performance is sensitive to the prediction offset: only $h=3$ beats the no-auxiliary baseline in both directions ($h=2$ and $h=4$ both dip to 53.0 on V2T R@1).

## Highlights & Insights
- **Reframing video reranking as offline cache design**: Combining a 12–48 KiB frame-indexed cache with a 33M joint reranker lets a ~157M-parameter online system reach 59.8 MSR-VTT T2V R@1, matching the 7.6B-parameter LamRA baseline (59.7) without placing an MLLM on the query path.
- **Zero-inference-cost future-delta supervision**: Regressing frozen patch-level feature differences requires no optical flow or action annotations, packs temporal dynamics into as little as one token per frame, and disappears completely at deployment; the same recipe can transfer directly to long-video QA memory compression or streaming video caches.
- **Exceptionally disciplined controlled evaluation**: Beyond headline numbers, the authors lock candidates, lock caches, and lock backbones (frozen CLIP ViT-B/16 vs. fine-tuned EERCF), isolating each component's exact gain and benchmarking complete-query latency including warm and cold NVMe reads.

## Limitations & Future Work
- **Query-blind cache and backbone coupling**: Because $Z(v)$ is written once offline, it cannot adaptively expand for rare fine-grained queries, and upgrading either the visual backbone or compressor requires re-indexing the entire corpus (whereas updating only the reranker can reuse the cache).
- **Disjoint stages and horizon sensitivity**: First- and second-stage models are not jointly trained, and the fixed delta horizon $h=3$ under uniform 16-frame sampling shows sensitivity that may require multi-scale or adaptive horizons for long or variable-frame-rate videos.
- **Benchmark scope**: All four evaluation datasets consist of English web videos, leaving multilingual video retrieval, audio-visual retrieval, and true million-scale distributed index throughput untested.
- **Asymmetric compression drop in V2T**: Shrinking the cache to 12 KiB barely affects T2V (-0.2) but drops V2T by 1.5 points (54.6→53.1), and a brand-new video query for V2T still requires online visual encoding before reranking.

## Related Work & Insights
- **vs Edje (ICLR 2026)**: Edje established compact cached tokens plus lightweight joint reranking for static images, but naive single-frame or pooled-frame extensions lose temporal evidence; VEDJE bridges this gap with frame-indexed token groups and future-delta supervision.
- **vs Video-ColBERT / EERCF**: Multi-vector late interaction and text-gated aggregation avoid heavy cross-encoders, yet never let query and video tokens attend jointly. On the exact same 64-token cache, VEDJE's 33M joint encoder beats trained MaxSim by 2.7 T2V R@1 points, and frozen-backbone VEDJE-CLIP surpasses fine-tuned EERCF on V2T by 1.8 points.
- **vs LamRA / CaRe-DPO**: Multi-billion-parameter MLLM rerankers achieve a higher absolute ceiling (64.1 T2V R@1 for CaRe-DPO), but incur ~49× higher online parameter footprint; VEDJE offers a far more deployable accuracy-latency frontier at ~5.8 ms per query.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean and principled extension of cached joint reranking to video via frame-indexed caches and training-only feature-change supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive bidirectional evaluation across four benchmarks, multiple backbones, tight controlled ablations, and end-to-end latency with NVMe I/O.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, consistent notation, and transparent reporting of controls and limitations.
- Value: ⭐⭐⭐⭐⭐ 12–48 KiB per-video storage and ~5.8 ms query latency make this directly actionable for scalable production video search.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Optimizing Factorized Encoder Models: Time and Memory Reduction for Scalable and Efficient Action Recognition](../../ECCV2024/video_understanding/optimizing_factorized_encoder_models_time_and_memory_reduction_for_scalable_and_.md)
- [\[ICLR 2027\] VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings](vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed.md)
- [\[CVPR 2025\] Learning Audio-Guided Video Representation with Gated Attention for Video-Text Retrieval](../../CVPR2025/video_understanding/learning_audio-guided_video_representation_with_gated_attention_for_video-text_r.md)
- [\[ECCV 2024\] Rethinking Video-Text Understanding: Retrieval from Counterfactually Augmented Data](../../ECCV2024/video_understanding/rethinking_video-text_understanding_retrieval_from_counterfactually_augmented_da.md)
- [\[CVPR 2026\] Attend Before Attention: Efficient and Scalable Video Understanding via Autoregressive Gazing](../../CVPR2026/video_understanding/autogaze_attend_before_attention_efficient_video.md)

</div>

<!-- RELATED:END -->
