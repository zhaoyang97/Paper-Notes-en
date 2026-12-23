---
title: >-
  [Paper Note] CoTAC: Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding
description: >-
  [AAAI 2027][Multimodal Reasoning][Streaming Video Understanding] CoTAC uses codec priors to sample frames, triage visual tokens, and compress the KV cache without training, reaching 81.96% on StreamingBench and 62.32% on OVO-Bench with Qwen3-VL-8B.
tags:
  - AAAI 2027
  - Multimodal Reasoning
  - Streaming Video Understanding
  - Codec Priors
  - KV Cache
content_hash: d809b9caada2c73d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders/) for clean math rendering, diagrams, and cross-venue search.

# CoTAC: Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding

**Conference**: AAAI 2027 (acceptance reported by the authors)  
**arXiv**: [2612.05248](https://arxiv.org/abs/2612.05248)  
**Code**: [https://github.com/Yinghao-Pro/CoTAC](https://github.com/Yinghao-Pro/CoTAC)  
**Area**: Video Understanding  
**Keywords**: Streaming video understanding, codec priors, non-uniform sampling, visual tokens, KV cache  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders/](https://en.papernotes.org/AAAI2027/video_understanding/cotac_codec-prior-guided_token_triage_and_compression_for_streaming_video_unders/)  

## TL;DR

CoTAC uses frame bit counts to decide when to sample and texture and motion vectors to guide visual token selection and type-aware KV cache compression, allowing Qwen3-VL-8B to reach 81.96% on StreamingBench and 62.32% on OVO-Bench with a 6,000-token cache and no training.

## Background & Motivation

Streaming video QA differs from offline QA in more than video length. A question can arrive at any time, so the system cannot watch the entire video before choosing frames, and it does not know which historical details it will need. Methods such as ReKV focus on retrieving or managing historical KV states, but compression after the fact cannot recover the compute already spent encoding frames or running language-model prefill. Uniform sampling also assigns the same sampling density to a stretch of still video and to a brief action.

Video encoders already deal with related forms of redundancy: poorly predicted frames tend to cost more bits, and macroblock motion vectors indicate where the encoder borrows content from a reference. Coding cost is not semantic importance, however, and a motion vector is not an action label. Stationary text might answer a question, while a moving patch with little texture might not deserve a full set of tokens. Rather than combining both signals into a single importance score, CoTAC assigns them different roles in time and space and passes the resulting token types on to the cache.

**Core Idea**: Use coding cost to trigger observation, use texture and motion priors to decide which local evidence to retain, and compress the resulting history according to the different redundancies of static positions and action sequences.

## Method

### Overall Architecture

CoTAC receives compressed video sequentially and answers each query using only the video available by its timestamp. Bit-triggered sampling selects frames, and motion-guided triage uses macroblock signals to guide visual token selection within approved P-frames; these steps reduce the number of frames sent to the visual encoder and the number of tokens sent to language-model prefill, respectively. Type-aware cache compression then manages static and dynamic KV states differently after they are written, and the original multimodal large language model answers using the retained context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Incoming bitstream"] --> B["Bit-Triggered Sampling"]
    B -->|Approved P-frame| C["Motion-Guided Triage"]
    B -->|All I-frame tokens| D["Prefill and write KV states"]
    C -->|Retained labeled tokens| D
    D --> E["Type-Aware Cache<br/>Compression"]
    E --> F["Context for question answering"]
```

### Key Designs

**1. Bit-Triggered Sampling: spend observations on change**

Independently coded I-frames always serve as scene anchors, each consuming $N$ visual input tokens. An approved P-frame retains only $n_p=N/2$. As P-frames arrive, CoTAC accumulates their coding bits in a pool and maintains an online mean $\bar b_t$ and standard deviation $\sigma_t$ of P-frame bit counts. A sampling request is raised when the pool meets the threshold in Eq. (2) or the current frame meets the burst condition in Eq. (3):

$$
\mathrm{pool}_t \ge \frac{n_p}{r_{\mathrm{tok}}} f\bar b_t
\qquad\text{or}\qquad
b_t > \bar b_t + k_{\sigma}\sigma_t.
$$

Here $f$ is the video frame rate, $b_t$ is the current frame's bit count, $r_{\mathrm{tok}}$ is the token replenishment rate set by the uniform baseline, and $k_{\sigma}$ controls burst sensitivity. The first condition converts the time needed to accrue a P-frame's allotment into an expected historical bit count; sustained change fills the pool faster. The second catches abrupt changes without waiting for the pool to fill. A trigger does not guarantee admission: CoTAC admits a P-frame only if the balance covers $n_p$, then deducts the tokens and clears the pool. I-frames bypass this check and can temporarily put the balance in deficit, delaying later P-frames. Eq. (4) uses the maximum temporary I-frame deficit as the constant term in an upper bound on cumulative ingress. It is not a guarantee of uniform instantaneous ingress or a cap on cache size.

**2. Motion-Guided Triage: prevent large backgrounds from crowding out small details**

For each approved P-frame, CoTAC scores each macroblock by its mean pixel-gradient magnitude. Only the top 30% by texture score become foreground candidates; the rest are assigned to the background. The Triangle method determines an adaptive threshold on motion-vector magnitude within the foreground candidates. Blocks above it are labeled dynamic and the remainder static detail. The aim is not precise object segmentation: texture and motion answer separate questions, so a textured but stationary region still has a chance to survive.

After pooling the macroblock labels onto the visual token grid, CoTAC uses density peaks clustering with embedding cosine similarity to keep a quota of background representatives instead of ranking all background tokens against the foreground. The remaining P-frame budget is split between dynamic and static-detail tokens in proportion to candidate counts, and each type keeps its highest-ranked tokens by attention saliency. Texture and motion guide triage, but vision transformer (ViT) features and attention still participate in selection. This stage reduces the language model's prefill input; it does not mean every pruned token bypassed visual encoding.

**3. Type-Aware Cache Compression: compare static content by position and dynamic content by progression**

Static memory contains I-frame tokens, P-frame static details, and background representatives. For compression, only spatially co-located embeddings are compared across frames. Tokens are linked when their cosine similarity exceeds a threshold, and each connected component forms a cluster. A token's centrality is the sum of its cosine similarities to the other tokens in its cluster. A cluster with $m$ tokens keeps the $\lceil\rho m\rceil$ most central tokens; if more reduction is needed, the least attention-salient entries are removed first. Grouping by position avoids merging similar-looking details from different positions outright and does not force a new appearance at a location to replace an older one.

Dynamic memory groups the dynamic tokens of one approved frame into a pose, using their mean ViT feature as its descriptor. An incoming pose joins the action sequence with the most similar running mean descriptor if that similarity exceeds a threshold; otherwise it starts a new sequence. An action here is an online memory unit, not an output action class. Compression removes single-pose actions first, then repeatedly deletes the intermediate pose with the lowest detour cost. This cost compares the distance through the current pose with the direct distance between its neighbors:

$$
\delta(e_i)=\max\!\left(0,\,d(e_{i-1},e_i)+d(e_i,e_{i+1})-d(e_{i-1},e_{i+1})\right).
$$

Here $d$ is one minus the cosine similarity between descriptors. A pose that offers little beyond the progression described by its neighbors is more likely to be removed first. This step keeps the endpoints, but additional compression can still drop whole actions from shortest to longest. When the total cache exceeds $M$, CoTAC apportions the reduction by the current sizes of static and dynamic memory and reindexes rotary positional encoding (RoPE) for the retained tokens. The bound is on cache occupancy after compression, not a guarantee that every old event remains recoverable.

### A Worked Example

Consider a tabletop demonstration. The opening I-frame shows an instrument and its markings, the view stays still for some time, and then the operator turns a dial. The bit pool would typically fill more slowly in the still section; a spike in the bit count of a P-frame during the turn could trigger an immediate request. If an I-frame has just put the budget in deficit, that request might still be denied.

If the P-frame is admitted, motion-guided triage might assign the hand and dial to the dynamic class, keep clearly visible stationary markings as static details, and represent the table surface with a few tokens. Later, cache compression can deduplicate repeated views of the markings at the same location and remove intermediate poses during a smooth turn. This example illustrates the data flow: if a user asks about an instant that was never sampled, the cache cannot restore evidence it never received.

### Loss & Training

CoTAC introduces no loss function and does not update backbone parameters. The experiments process video causally in 16-frame chunks, truncating a chunk at the query timestamp when needed. PyNvVideoCodec extracts frame bit counts and macroblock motion vectors during decoding. Both backbones use a 6,000-token cache; the target ingress rates for LLaVA-OneVision-7B and Qwen3-VL-8B match uniform baselines of 0.5 fps and 2 fps, respectively. Frames for Qwen3-VL-8B are resized so that a full frame produces 196 visual tokens.

## Key Experimental Results

### Main Results

The selected results below are from Table 1. Accuracy is in percent and differences are in percentage points. The comparison uses HERMES with the same backbone and a 6,000-token cache. StreamingBench reports the real-time score here; the OVO-Bench average and backward subset are shown separately.

| Dataset / Backbone | Metric | CoTAC | HERMES | Difference |
|---|---|---:|---:|---:|
| StreamingBench / LLaVA-OneVision-7B | Real-Time | 74.62 | 72.63 | +1.99 |
| OVO-Bench / LLaVA-OneVision-7B | Average | 57.58 | 56.94 | +0.64 |
| OVO-Bench / LLaVA-OneVision-7B | Backward | 46.22 | 48.80 | -2.58 |
| StreamingBench / Qwen3-VL-8B | Real-Time | 81.96 | 81.32 | +0.64 |
| OVO-Bench / Qwen3-VL-8B | Average | 62.32 | 60.00 | +2.32 |
| OVO-Bench / Qwen3-VL-8B | Backward | 50.05 | 46.78 | +3.27 |

### Ablation Study

Table 3 compares OVO-Bench accuracy in percent with LLaVA-OneVision-7B. The uniform sampler uses approximately the same average visual token budget. The last row keeps non-uniform sampling, but selects tokens globally by attention saliency and manages the cache using one cosine-similarity rule.

| Config | Real-Time | Backward | Average | Average Change (pp) |
|---|---:|---:|---:|---:|
| Full CoTAC | 68.94 | 46.22 | 57.58 | 0.00 |
| Switch to uniform 0.5 fps sampling | 65.36 | 45.32 | 55.34 | -2.24 |
| Remove triage and type-aware compression together | 58.92 | 45.29 | 52.10 | -5.48 |

### Key Findings

- Removing token triage and type-aware compression together lowers average OVO-Bench accuracy with LLaVA-OneVision-7B from 57.58% to 52.10%; the joint ablation does not attribute the 5.48-point drop to either component individually.
- A higher average does not imply better performance on every historical question: with LLaVA-OneVision-7B, CoTAC trails HERMES by 2.58 points on OVO-Bench Backward. In the offline results of Table 2, adding CoTAC to Qwen3-VL-8B raises EgoSchema accuracy from 68.80% to 70.80%, but lowers MVBench accuracy from 68.60% to 65.72%.
- In the equal-budget efficiency comparison in Fig. 3, peak GPU memory and time to first token (TTFT) are up to 8.3% and 26.4% lower than with HERMES, respectively. These are maxima, not averages across stream lengths. With LLaVA-OneVision-7B on one A100 at batch size 1, the paper also reports a real-time factor of 0.429 over a 512-second interval after cache saturation. The real-time factor divides processing time by video duration and includes video decoding, prior extraction, triggering, triage, ViT encoding, prefill, and cache compression. It is not answer generation latency.

## Highlights & Insights

- Early decisions save different kinds of work. Skipping a frame saves its entire visual encoding pass, while selecting tokens within a frame primarily saves language-model prefill work; reporting these separately is more informative than a single pruning percentage.
- The same type label carries over from ingress selection to historical memory. A static detail can be checked for repetition by location, whereas dynamic content calls for preserving progression; a single global similarity rule treats both redundancies alike.
- Ingress rate and historical cache capacity are separate budgets. One regulates the work imposed by an ongoing stream; the other limits what past context remains visible at query time. Fixing either does not substitute for fixing the other.

## Limitations & Future Work

- Coding cost depends on encoder settings. Camera motion or a change in encoding parameters can raise the bit count; conversely, small changes in low-texture regions may be assigned to background at triage. Varying encoder settings on the same videos could help separate the effect of coding changes from that of semantic changes on frame selection.
- Removing single-pose actions can mistake a genuine one-frame event for noise. Mandatory I-frames can also put the budget in deficit at the expense of nearby P-frames. A follow-up could measure recall on brief events and questions about the distant past, and reserve a small quota for unusual poses.
- Evaluation covers two backbones, and the real-time factor comes from a single hardware and batch configuration. Future work could ablate triage and type-aware compression separately and measure frontend overhead and query latency across encoder settings and hardware.

## Related Work & Insights

- **vs CodecSight**: Both use bitstreams to make training-free decisions, but the paper describes CodecSight as an anomaly detector operating in a fixed sliding window, whereas CoTAC preserves compressed history for long-horizon streaming QA. The paper does not directly compare them on the same streaming QA benchmark.
- **vs LLaVA-OneVision-2 in codec mode**: The codec mode relies on pretrained alignment and full-video bitrate statistics; CoTAC uses coding signals from frames that have already arrived as controls outside the frozen backbone. Consequently, Table 1 is not an isolated component comparison with the same backbone and input protocol.

## Rating

- Novelty: 4/5. The main contribution is reusing a common set of online priors across sampling, triage, and historical memory management.
- Experimental Thoroughness: 4/5. Two backbones and offline and efficiency measurements give broad coverage, but the joint ablation cannot isolate component effects.
- Writing Quality: 4/5. The paper makes the data flow and order of compression steps clear and specifies how it measures the real-time factor.
- Value: 4/5. CoTAC saves resources for streaming QA without retraining, though practical gains still depend on the input bitstream and hardware.
