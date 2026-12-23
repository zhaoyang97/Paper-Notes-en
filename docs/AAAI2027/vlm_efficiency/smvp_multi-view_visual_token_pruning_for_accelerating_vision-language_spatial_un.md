---
title: >-
  [Paper Note] SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding
description: >-
  [AAAI 2027][VLM Efficiency][Visual token pruning] SMVP preserves distinctive cross-view matches while pruning visual tokens for faster spatial question answering.
tags:
  - AAAI 2027
  - VLM Efficiency
  - Visual token pruning
  - Cross-view correspondence
  - Spatial question answering
content_hash: 014f5777979cef29
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un/) for clean math rendering, diagrams, and cross-venue search.

# SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.06846](https://arxiv.org/abs/2612.06846)  
**Code**: [https://github.com/fanyunfeng-bit/SMVP](https://github.com/fanyunfeng-bit/SMVP)  
**Area**: Multimodal Efficiency  
**Keywords**: visual token pruning, multi-view input, cross-view correspondence, spatial question answering  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un/](https://en.papernotes.org/AAAI2027/vlm_efficiency/smvp_multi-view_visual_token_pruning_for_accelerating_vision-language_spatial_un/)  

## TL;DR

SMVP jointly prunes visual tokens across views before the language model; keeping about 10% of the tokens preserves 98.4% and 95.1% of the full-input mean relative score on InternVL3-8B and Qwen2.5-VL-7B, respectively.

## Background & Motivation

A vision-language model (VLM) sees objects that may be occluded in any one image by looking at a room from several directions, but it also processes the same wall or cabinet repeatedly. Every new frame adds visual tokens that the large language model (LLM) must process during prefill, even if the images overlap heavily. FastV uses language-model attention to select tokens, while VisPruner uses visual cues. Applying such single-view criteria frame by frame can preserve the same prominent object in several frames.

Yet recurrence does not always mean redundancy. If a corner can be uniquely identified in two views, the two observations together provide a cue for relating those views. Conversely, a repeating tile pattern can produce several near-ties within a view, so retaining more of it may not identify which two patches show the same point. With geometry estimated by VGGT and a fixed budget, Figure 2 tests both ideas: replacing half of a random selection with co-visible anchors improves on random selection, and dropping cross-view repeats in the same voxel improves on saliency selection without deduplication.

**Core idea: use the gap between the best and second-best matches in a joint token pool to distinguish useful cross-view correspondences from appearance repeats, and spend the remaining budget on coverage.**

## Method

### Overall Architecture

The input is a set of RGB frames of the same scene plus a natural-language question. A vision encoder and projector produce visual tokens. SMVP then applies Cross-View Anchor Selection, Deduplicated Saliency Selection, and Feature Coverage Completion to the joint pool. The selected tokens go to the language model in their original view and within-frame raster order, alongside the question, to generate an answer.

With $V$ views, $P$ tokens per view, and keep ratio $r$, the total budget is $K=V\cdot\operatorname{round}(rP)$. Although the calculation rounds a per-view token count first, $K$ is a global quota and imposes no minimum per view. The base method does not use the question to select tokens and has no training branch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view images"] --> B["Encoding and projection<br/>Joint token pool"]
    B --> C["Cross-View Anchor Selection"]
    C --> D["Deduplicated Saliency Selection"]
    D --> E["Feature Coverage Completion"]
    E --> F["Language model generates answer"]
    Q["Question"] --> F
```

### Key Designs

**1. Cross-View Anchor Selection: retain cues that can be uniquely reidentified**

SMVP normalizes the projected visual tokens and builds a cosine similarity Gram matrix over the joint pool. For any token $t$, it looks for the best and second-best candidates separately in each other view $u$, with similarities $s_1(t,u)$ and $s_2(t,u)$. A match is confident only if its similarity exceeds $\tau_a$ and its lead over the runner-up exceeds $m_a$. Let $U_t$ be the set of views meeting both conditions. The anchor score is:

$$
a(t)=\sum_{u\in U_t}\bigl(s_1(t,u)-s_2(t,u)\bigr).
$$

This rewards tokens that reappear in more views and matches that are easier to distinguish. SMVP scores tokens individually over the pooled views and keeps the top $\operatorname{round}(\rho_a K)$ without deduplicating the anchors; this does not force any anchor's partner into the subset. A token with at least one confident match is a matched token; the rest are fuzzy tokens. The rule is a feature-space proxy, not a mutual nearest-neighbor test or a way of computing actual 3D points.

**2. Deduplicated Saliency Selection: suppress appearance repeats only when matches are ambiguous**

An anchor may be an inconspicuous corner and cannot substitute for the visual details of an object. SMVP uses the vision encoder's `[CLS]`-to-patch attention as a saliency signal, aggregated onto the projected token grid. In this stage it aims to add $\operatorname{round}(\rho_s K)$ tokens, choosing the highest effective saliency among unselected tokens at each step.

The effective saliency of a fuzzy candidate becomes zero if its cosine similarity to any already selected token from another view exceeds $\tau_a$. Matched candidates are exempt. The maximum cross-view similarity is updated after each pick, so candidates are compared not just with the anchors but also with salient tokens that have just been added. Whether high similarity triggers suppression depends on the matching margin, not simply on how often the appearance recurs.

**3. Feature Coverage Completion: spend the remaining quota on underrepresented content**

High-saliency tokens can cluster around a few objects. The coverage stage tracks the best similarity each token in the pool has to the current subset. For a new candidate, it sums the positive improvements in coverage across the pool, greedily choosing the largest gain until the subset reaches $K$. This is not the same as picking outliers far from the subset: a candidate that represents many undercovered tokens can yield a higher gain.

A selected token's confident cross-view matches are marked as fully covered, so coverage does not reward spending more budget merely to repeat that correspondence. This does not remove correspondences selected earlier. The implementation updates candidate gains only for positions whose coverage changes, without changing the picks relative to full recomputation. The dense Gram matrix shared by all stages still costs $O(M^2C)$ time and $O(M^2)$ memory, where $M=VP$ and $C$ is the feature dimension.

### A Worked Example

Take the paper's setting of 16 frames with 256 tokens each. A nominal 10% keep rate gives $K=416$: under the default split, the stages select 83 anchors, 166 salient tokens, and 167 coverage tokens. Suppose a cabinet corner looks very similar across views and clearly outranks the runner-up in each, while the wall tiles look similar but offer no unique match. The corner may survive in more than one view; the tile's effective saliency can go to zero once a similar patch is kept in another view. If the area beneath a table is still underrepresented, a patch that improves coverage for many tokens there may be added last. The cabinet, tiles, and area under the table illustrate the selection rules; they are not reported examples.

### Loss & Training

Base SMVP does not update model parameters or require a loss, camera poses, depth, or an external geometry model. The paper selects $\rho_a=0.2$, $\rho_s=\rho_c=0.4$, $\tau_a=0.85$, and $m_a=0.12$ on VSI-Bench with Qwen2.5-VL-7B, then keeps them fixed for the other benchmarks, backbone, and budgets. Evaluation uses deterministic token selection and greedy decoding, with image delimiters and the original M-RoPE positions for Qwen2.5-VL preserved. VGGT is used for analysis and the geometry baseline, not base SMVP inference.

## Key Experimental Results

### Main Results

Tables 1–2 use 16 frames and 4,096 unpruned visual tokens. Avg. is the equally weighted mean of 9 scores, each divided by its full-token baseline on the same backbone; it is not raw question-answering accuracy. The 6 VSI-Bench metrics include multiple-choice accuracy and Mean Relative Accuracy for numerical answers. The latter averages whether relative error is less than one minus the threshold, across thresholds from 0.50 to 0.95 in steps of 0.05. ScanQA validation uses CIDEr and exact match (EM), and SQA3D test uses EM.

| Backbone | Nominal budget (actual token count) | SMVP Avg. | Strongest same-budget baseline Avg. | Gain (percentage points) |
|---|---:|---:|---|---:|
| InternVL3-8B | 25% (1,024) | 99.8% | VisPruner 99.1% | +0.7 |
| InternVL3-8B | 10% (416) | 98.4% | VisPruner 94.9% | +3.5 |
| InternVL3-8B | 5% (208) | 94.9% | VisPruner 89.3% | +5.6 |
| Qwen2.5-VL-7B | 25% (1,024) | 97.7% | MVPruner 96.5% | +1.2 |
| Qwen2.5-VL-7B | 10% (416) | 95.1% | MVPruner 93.2% | +1.9 |
| Qwen2.5-VL-7B | 5% (208) | 91.8% | VisPruner 88.2% | +3.6 |

With 416 tokens on InternVL3-8B, SMVP cuts LLM prefill from 26.5T to 3.5T FLOPs and time to first token from 1,197 ms to 457 ms. Table 4 reports median latency over 200 VSI-Bench samples on one RTX 3090. Selection takes 48 ms and total latency with 32 decoded tokens falls from 1,906 ms to 1,130 ms, but end-to-end peak memory does not decrease: it goes from 15.7 GB to 16.0 GB.

### Ablation Study

The cached text for Figure 4 does not provide exact bar values, so the table reports only directions supported by the main text. In Figure 5, after setting the anchor share, the remaining budget is split equally between saliency and coverage.

| Config | Evaluation setting | Result |
|---|---|---|
| Remove anchors and give their quota to coverage | VSI-Bench, 10% | Both backbones lose score; the drop is larger than removing deduplication on Qwen2.5-VL-7B |
| Remove deduplication and rank by raw saliency | VSI-Bench, 10% | Both backbones lose score; the drop is larger than removing anchors on InternVL3-8B |
| Vary the anchor ratio | VSI-Bench, Qwen2.5-VL-7B, 25% / 10% / 5% | The tested $\rho_a=0.2$ gives the best result at all three budgets |
| Vary the matching thresholds | VSI-Bench, InternVL3-8B, 10% | With $\tau_a\in[0.75,0.90]$ or $m_a\in[0.08,0.20]$, the average differs by at most 0.3 points from the default |

### Key Findings

- The tighter the budget, the larger the lead in mean relative score in Tables 1–2, but not every subtask leads. For example, at 10% on InternVL3-8B, relative direction still scores lower than with VisPruner.
- At the 10% budget, Table 5 reports anchor pairing of 0.936, the fraction whose most similar cross-view partner is also selected. The independent VGGT geometry check measures something else: when the point is visible in the target view, 37% of confident matches land within one token's 3D footprint of the same point, falling to 11% at the 5% budget. Selecting a partner does not imply a correct geometric match.
- Table 3 adds query-aware pruning in the middle of the decoder. At the final 5% budget on InternVL3-8B, VSI-Bench average goes from 37.6 to 38.2 and ScanQA CIDEr from 77.2 to 79.0. These are not results for base SMVP alone.

## Highlights & Insights

- The same similarity matrix finds both correspondences to preserve and repeats to remove; the distinction is whether the match is unique enough. The independent geometric check also shows where that proxy falls short.
- Shortening the sequence before the LLM avoids materializing LLM attention maps and remains compatible with FlashAttention. This separation lets researchers study token selection without modifying the decoder.

## Limitations & Future Work

- The joint pool still incurs quadratic memory cost. With InternVL3-8B and a 10% budget, selection at 64 views takes 600 ms and uses 3.3 GB of extra memory. The paper proposes sparse nearest neighbors but does not show whether they preserve matching margins and coverage.
- The matching rule depends on how distinctive visual features are; it neither guarantees geometric consistency nor explicitly protects low-saliency details visible in only one view. Examining question-answering errors under occlusion, low overlap, and repeating textures could reveal which of these details are being lost.
- The note relies on the cached main text; exact values for the bars in Figure 4 are unavailable, and the cache includes no supplementary appendix.

## Related Work & Insights

- **vs VisPruner**: Both estimate saliency from visual cues. SMVP additionally decides whether cross-view similarity is evidence of correspondence or repetition rather than selecting representatives only within each view.
- **vs Geo3DPruner**: Explicit back-projection uses 3D positions, whereas SMVP uses a feature-space proxy to avoid an extra geometry model. Table 6 compares against the authors' approximate port of an unreleased method, not the original trained model.
- **vs HoliTom**: HoliTom merges token clusters; SMVP keeps a subset of the original tokens. In Table 6, HoliTom scores higher on VSI-Bench at the 10% budget but lower at 5%, so the comparison depends on both budget and compression method.

## Rating

- Novelty: 4/5; matching uniqueness explains when cross-view repeats help and when they can be dropped.
- Experimental Thoroughness: 4/5; the paper covers two backbones, multiple budgets, and end-to-end timing, though its geometric validation is limited.
- Writing Quality: 4/5; the selection rules and budget are clear, and the ablations map back to the algorithm.
- Value: 4/5; the method speeds up multi-view visual question answering without retraining and reports the cost of selection itself.
