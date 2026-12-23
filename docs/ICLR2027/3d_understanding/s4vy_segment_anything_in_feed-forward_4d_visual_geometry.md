---
title: >-
  [Paper Note] S4VY: Segment Anything in Feed-Forward 4D Visual Geometry
description: >-
  [ICLR 2027][3D Representation & Scene Understanding][4D Instance Segmentation] S4VY builds a unified feed-forward 4D Segment Anything model on VGGT-Omega that combines exhaustive class-agnostic 4D segmentation, noise-robust point/box prompting, and an agentic language-grounding harness across static and dynamic scenes.
tags:
  - ICLR 2027
  - 3D Representation & Scene Understanding
  - 4D Instance Segmentation
  - Feed-Forward Visual Geometry
  - 4D Visual Grounding
  - Promptable Segmentation
date: 2026-12-19
content_hash: bbdd68aa2546dc20
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_understanding/s4vy_segment_anything_in_feed-forward_4d_visual_geometry/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_understanding/s4vy_segment_anything_in_feed-forward_4d_visual_geometry/) for clean math rendering, diagrams, and cross-venue search.

# S4VY: Segment Anything in Feed-Forward 4D Visual Geometry

**Conference**: ICLR 2027  
**arXiv**: [2609.36875](https://arxiv.org/abs/2609.36875)  
**OpenReview**: [https://openreview.net/forum?id=t62keNF6Zx](https://openreview.net/forum?id=t62keNF6Zx)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: 4D instance segmentation, feed-forward visual geometry, 3D/4D visual grounding, promptable segmentation, active tree search  
**Web**: [https://en.papernotes.org/ICLR2027/3d_understanding/s4vy_segment_anything_in_feed-forward_4d_visual_geometry/](https://en.papernotes.org/ICLR2027/3d_understanding/s4vy_segment_anything_in_feed-forward_4d_visual_geometry/)  

## TL;DR
S4VY builds a unified 4D Segment Anything model directly on feed-forward visual geometry (VGGT-$\Omega$), combining prompt-free exhaustive 4D instance segmentation, point/box-conditioned selection, and an agentic natural-language grounding harness to achieve state-of-the-art performance across static 3D and dynamic 4D benchmarks.

## Background & Motivation
Instance-level segmentation across space and time underpins perception and planning for embodied agents such as humanoid robots and autonomous vehicles. While the SAM family (SAM, SAM 2, SAM 3) has made promptable segmentation ubiquitous in images and videos, these models remain anchored in 2D mask prediction and sequential temporal memory propagation. Without explicit shared spatial geometry across observations, tracking breaks down when visually similar objects move simultaneously, disappear under extended occlusion, or arrive as sparse and unordered views. Conversely, explicit 3D segmentation methods (such as PointGroup and Mask3D) operate on point clouds or RGB-D scans produced by separate reconstruction pipelines or specialized sensors, which compounds geometric errors and restricts data scalability.

Feed-forward visual geometry models—including DUSt3R, VGGT, $\pi^3$, and VGGT-$\Omega$—recover consistent 3D and 4D geometric representations directly from raw RGB observations in a single forward pass, offering a promising substrate for scene understanding. Yet existing geometry-coupled segmenters (such as PanSt3R, IGGT, SegVGGT, and SAM-V) predominantly target static multi-view scenes; IGGT4D extends to dynamic 4D scenes but relies on post-hoc feature clustering to associate local masks and lacks flexible prompting interfaces. Moreover, grounding a natural-language expression inside a large 4D observation set—where the referent may appear in fewer than 30% of frames—remains unresolved by static 3D grounders or fixed-window multi-view models.

This paper leverages the fact that a feed-forward 4D visual geometry backbone already encodes cross-view and temporal correspondences within a shared representation, eliminating the need for sequential memory propagation or post-hoc clustering. **Core idea: decode persistent 4D instance identities end-to-end from feed-forward visual-geometric features via a Space-Time Query Decoder and a unidirectional Prompt Encoder, and pair this representation with an agentic grounding harness combining Active Tree Search, a geometry-conditioned dual-stream Grounder, and an antisymmetric Critic.**

## Method

### Overall Architecture
S4VY consists of a feed-forward 4D promptable instance segmenter paired with an agentic natural-language grounding harness. Given a set of RGB observations—potentially sparse or unordered—a VGGT-$\Omega$-1B backbone jointly contextualizes patch, camera, and register tokens via alternating within-frame and cross-frame attention. The Space-Time Query Decoder transforms the contextualized patch tokens into an exhaustive set of persistent 4D instance masks, while an optional Prompt Encoder maps point or box prompts from one or more frames into a promptable query to isolate any target instance. For natural-language grounding, Active Tree Search recursively locates target-relevant observation windows; a dual-stream Grounder fuses RGB frames with compact camera and register tokens to produce both persistent object-query matches and 2D bounding-box prompts; both streams are decoded into 4D mask candidates and adjudicated by an independent Critic.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    I["RGB Observations<br/>(ordered, sparse, or shuffled)"] --> B["VGGT-Ω Visual Geometry Backbone<br/>Patch + Camera + Register Tokens"]
    B --> D["Space-Time Query Decoder<br/>400 Global Queries → 4D Masks"]
    P["Point / Box Prompts<br/>(1 or multiple views)"] --> PE["Unidirectional Prompt Encoder<br/>Relevance-Weighted Aggregation"]
    B --> PE
    PE --> D
    D --> O1["Exhaustive / Prompted 4D Masks"]
    subgraph G["Agentic 4D Language Grounding"]
        direction TB
        T["Language Expression"] --> ATS["Active Tree Search (ATS)<br/>Presence-Driven Window Refinement"]
        ATS --> DG["Dual-Stream Grounder<br/>Query-Matching + Box Streams"]
        DG --> CR["Comparative Critic<br/>Antisymmetric Pairwise Selection"]
    end
    B -->|Camera + Register Tokens| DG
    D -->|Persistent Queries & Mask Decoding| CR
    CR --> O2["Grounded 4D Instance Mask"]
```

### Key Designs

**1. Space-Time Query Decoder: order-agnostic end-to-end 4D set prediction without clustering**

To remove both sequential temporal memory and IGGT-style post-hoc clustering, S4VY formulates exhaustive 4D instance segmentation as Mask2Former-style set prediction over the entire observation set. Contextualized patch tokens from the LoRA-adapted (rank 256) VGGT-$\Omega$ backbone split into two paths: a linear projection concatenates them into a joint global decoder memory, while a dense feature head fuses multi-layer features into per-observation spatial feature maps. Crucially, **no chronological or frame-order positional embedding** is added to the global memory, enabling the exact same decoder to handle ordered videos, sparse subsets, and randomly shuffled views uniformly.

A bank of 400 global learnable object queries interacts with this joint memory through masked cross-attention and query self-attention. Each refined query produces a single mask embedding that is dotted against every frame's dense feature map to predict a complete 4D mask and an objectness score. Because one shared query represents an entity across all views and timestamps, the query index itself serves as a persistent 4D identity, establishing a coherent scene partition before any prompt is supplied and avoiding SAM-style local over-segmentation.

**2. Unidirectional Prompt Encoder: multi-view noise-robust prompting without degrading exhaustive discovery**

To support image-level point and box prompts across one or more observations without disturbing the prompt-free discovery space, the Prompt Encoder samples local neighborhoods (for points) or regular grids (for boxes) from the per-observation dense feature maps and attaches prompt-type embeddings. Because prompts from different frames can suffer from occlusion, background clutter, or upstream detector noise, the encoder predicts a learned relevance score per prompt and computes a softmax-weighted sum—paired with a separate mean-coordinate positional embedding—to form a single promptable query $\mathbf{q}^p$.

When $\mathbf{q}^p$ is prepended to the 400 learnable object queries inside the decoder, a **unidirectional self-attention mask** $\mathbf{U}$ allows $\mathbf{q}^p$ to attend to all learnable queries so it can resolve the target against the globally discovered scene partition, while blocking all learnable queries from reading $\mathbf{q}^p$. This isolation guarantees that ambiguous or corrupted prompts never perturb prompt-free segmentation and allows the Prompt Encoder to be trained separately on top of a frozen segmenter with no loss in quality.

**3. Dual-Stream Grounder & Comparative Critic: fusing VLM priors with geometry-consistent instance features**

Standard VLMs excel at single-image spatial localization from RGB inputs but lack cross-view geometric consistency, whereas feeding every backbone patch token into a VLM creates severe context overhead. S4VY's Grounder (initialized from Qwen3-VL-4B) resolves this by injecting only the compact per-frame camera and register tokens from the frozen visual geometry backbone into each 8-observation window, alongside scene-geometry-guided chain-of-thought (CoT) supervision distilled from metric or relative object size, height, inter-object distance, and motion cues. Within each window, the Grounder runs two complementary streams: the query-matching stream scores each frame's grounding state against all persistent object queries (plus a learned null state for absence) and aggregates scores across visited windows to select a persistent query mask $\hat{\mathbf{M}}^q$; the box stream retains Qwen's native autoregressive interface to predict normalized boxes or absence tokens, consolidating repeated predictions via presence voting and coordinate-wise medians before decoding $\hat{\mathbf{M}}^p$ through the Prompt Encoder.

Because the query stream exploits global 4D geometry while the box stream preserves fine-grained VLM visual priors, neither stream dominates every case. An independent Critic (initialized from Qwen3-VL-2B) selects representative views by visible mask area, renders original frames beside colored mask overlays for both candidates, and predicts a pairwise preference logit. To eliminate VLM presentation-order bias, inference evaluates both candidate orderings and antisymmetrizes the logits:

$$s_{\mathrm{C}} = h_{\mathrm{C}}\!\left(x, \mathcal{R}(\hat{\mathbf{M}}^{q}), \mathcal{R}(\hat{\mathbf{M}}^{p})\right) - h_{\mathrm{C}}\!\left(x, \mathcal{R}(\hat{\mathbf{M}}^{p}), \mathcal{R}(\hat{\mathbf{M}}^{q})\right)$$

The Critic outputs $\hat{\mathbf{M}}^q$ when $s_{\mathrm{C}} > 0$ and $\hat{\mathbf{M}}^p$ otherwise.

**4. Active Tree Search (ATS): adaptive target discovery in large 4D observation spaces**

In long 4D captures spanning dozens or hundreds of observations, evaluating every fixed sliding window wastes compute on frames where the referent is absent, while video-agent retrievers rely heavily on dense temporal continuity. ATS starts with a root window of $N_w = 8$ uniformly sampled observations across $[1, T]$ and uses the Grounder's box-stream presence predictions to guide recursive refinement. Consecutive positive detections are grouped into child intervals bounded by their nearest sampled neighbors and resampled recursively until sampled indices become adjacent or the maximum depth is reached (with a uniform fallback partition at depth 0 if no target is initially detected). Predictions from all visited windows are pooled to form both candidate streams, concentrating compute on target-relevant regions.

### Loss & Training
To cover static multi-view scenes, dynamic videos, and open-world objects, the authors curate 19 datasets totaling 33,220 scenes/clips and 6,052,440 RGB observations across four supervision regimes: exhaustive multi-view (1.50M frames: Infinigen, ScanNet++, RealEstate10K), exhaustive video (83.1k frames: VIPSeg, Cityscapes-VPS, KITTI-STEP, JRDB-PanoTrack), partial video (958.6k frames: SA-V, YouTube-VOS, MeViS, MOSE, LVOS, DAVIS, etc.), and unlabelled multi-view (3.51M frames: DL3DV, Matterport3D).

Directly applying exhaustive set-prediction loss to partially annotated videos would erroneously penalize unlabelled foreground objects as background. S4VY therefore employs **three-band self-distillation**: a teacher trained on exhaustive sources generates temporally consistent pseudo-masklets for partial and unlabelled data. Human annotations take precedence and overlapping teacher masks are removed; teacher predictions with object probability above $0.7$ are kept (weighted by half their confidence), regions between $0.3$ and $0.7$ are ignored, and no-object supervision is retained below $0.3$. After Hungarian matching, the segmenter optimizes a weighted combination of classification, BCE, and soft Dice losses (weights $2, 5, 5$, no-object weight $0.1$):

$$\mathcal{L}_{\mathrm{seg}} = \mathcal{L}_{\mathrm{obj}} + \mathcal{L}_{\mathrm{BCE}} + \mathcal{L}_{\mathrm{Dice}}$$

The segmenter trains for 50,000 steps on 64 A100 GPUs (8–16 observations at 512px, batch size 64, peak LR $2.83\times 10^{-5}$ for rank-256 LoRA and $5.66\times 10^{-4}$ for the decoder), linearly shifting the exhaustive-to-incomplete sampling ratio from $1{:}10$ to $2{:}1$ so early diversity accelerates convergence while late clean supervision curbs label noise. The Prompt Encoder is trained separately for 15,000 steps on the frozen segmenter (40% box / 60% point prompts, 30% negative clicks on point prompts, coordinate jitter, and random prompt corruption to train relevance filtering). The Grounder fine-tunes Qwen3-VL-4B on 79,856 expressions across five datasets with $\mathcal{L}_{\mathrm{G}} = \mathcal{L}_{\mathrm{query}} + \mathcal{L}_{\mathrm{LM}}$; the Critic fine-tunes Qwen3-VL-2B with binary cross-entropy on 4,005 filtered candidate pairs (excluding double failures below 0.5 IoU/$\mathcal{J}\&\mathcal{F}$ and retaining 30% near-ties).

## Key Experimental Results

### Main Results
In prompt-free class-agnostic instance segmentation (Table 2), S4VY leads every metric across static multi-view (ScanNet) and dynamic video benchmarks (DAVIS, LVOS, VIPSeg), while running in 10.1 s per 100-observation clip on an A100-80GB—far faster than SAM 2 (175 s) and IGGT (272 s). On an 8-view ScanNet clip it takes 0.5 s, and on a GB200 it reaches 42.11 fps across four parallel 100-frame clips. On the full 312-scene ScanNet200 validation split (Table 4), S4VY achieves 0.517 T-mIoU / 0.376 T-SR / 0.454 $\mathcal{J}\&\mathcal{F}$ (+2.9 / +4.6 / +2.8 over IGGT4D). It also leads zero-shot egocentric (HOI4D 0.624 $\mathcal{J}\&\mathcal{F}$, VISOR 0.313) and driving (KITTI-STEP 0.501 vs. SAM 2's 0.274 and IGGT4D's 0.268) benchmarks, and reaches 0.588 $\mathcal{J}\&\mathcal{F}$ on the sparse, shuffled LVOS Hard benchmark (+12.6 over the strongest video baseline GLEE at 0.462).

| Method | ScanNet T-mIoU / T-SR / $\mathcal{J}\&\mathcal{F}$ | DAVIS 4D-IoU / 4D-SR / $\mathcal{J}\&\mathcal{F}$ | LVOS 4D-IoU / 4D-SR / $\mathcal{J}\&\mathcal{F}$ | VIPSeg STQ / mAP | Latency@100 (s) |
|--------|------|------|------|------|------|
| SAM 2 | 0.635 / 0.438 / 0.588 | 0.703 / 0.823 / 0.750 | 0.450 / 0.460 / 0.444 | 0.700 / 0.249 | 175.0 |
| GLEE | 0.127 / 0.038 / 0.178 | 0.710 / 0.870 / 0.754 | 0.329 / 0.225 / 0.367 | 0.207 / 0.214 | 36.8 |
| PanSt3R | 0.747 / 0.708 / 0.719 | 0.484 / 0.506 / 0.513 | 0.297 / 0.120 / 0.315 | 0.698 / 0.197 | 54.0 |
| IGGT4D | 0.781 / 0.708 / 0.726 | 0.543 / 0.667 / 0.604 | 0.154 / 0.047 / 0.192 | 0.729 / 0.190 | 18.5 |
| SAM-V | 0.729 / 0.692 / 0.685 | 0.307 / 0.145 / 0.336 | 0.197 / 0.070 / 0.174 | 0.344 / 0.083 | -- |
| **S4VY (Ours)** | **0.803 / 0.792 / 0.781** | **0.715 / 0.914 / 0.803** | **0.533 / 0.573 / 0.602** | **0.795 / 0.352** | **10.1** |

In language-guided grounding (Table 7), S4VY's lightweight 4B+2B VLM setup outperforms 30.5B baselines such as VLM+SAM 2 and Z3D across all four static and dynamic benchmarks, even surpassing Z3D with ground-truth point clouds on 3D mIoU and Mask@.25:

| Method | VLM Size | ScanRefer 3D mIoU / Box@.25 / Mask@.25 | ScanNet++ 3D mIoU / Box@.25 / Mask@.25 | Ref-DAVIS $\mathcal{J}\&\mathcal{F}$ | MeViS $\mathcal{J}\&\mathcal{F}$ |
|--------|------|------|------|------|------|
| VLM+SAM 2 | 30.5B | 0.308 / 34.9 / 42.6 | 0.170 / 15.1 / 26.2 | 0.709 | 0.483 |
| Sa2VA-8B | 8B | 0.124 / 14.9 / 17.9 | 0.040 / 3.4 / 6.4 | 0.732 | 0.542 |
| SAM 3 | N/A | 0.247 / 29.7 / 33.3 | 0.172 / 19.5 / 26.3 | 0.567 | 0.369 |
| MVGGT | N/A | 0.325 / 35.3 / 50.1 | 0.090 / 7.8 / 14.8 | 0.005 | 0.003 |
| Z3D (recon.) | 30.5B | 0.114 / 26.1 / 16.1 | 0.157 / 31.1 / 28.6 | 0.147 | 0.180 |
| Z3D (GT) | 30.5B | 0.431 / 52.4 / 58.1 | 0.266 / **33.7** / 40.2 | -- | -- |
| **S4VY (Ours)** | **4B+2B** | **0.461 / 56.2 / 59.4** | **0.293** / 30.4 / **44.9** | **0.755** | **0.573** |

For point- and box-prompted segmentation (Table 6), S4VY leads on clean point prompts (0.825 vs. SAM 2's 0.769 on ScanNet at $K=8$). While SAM 2 edges ahead under clean multi-view box prompts, S4VY is dramatically more resilient to noisy prompts: with 50% corrupted prompts on ScanNet, S4VY retains 0.665 (box) and 0.507 (point) $\mathcal{J}\&\mathcal{F}$, whereas SAM 2 collapses to 0.253 and 0.256.

### Ablation Study
The tables below summarize the Grounder input ablation on ScanRefer (Table 10a) and the dual-stream, Critic, and ATS breakdown across all four grounding benchmarks (Tables 10b–d):

| Config | ScanRefer 3D mIoU | ScanRefer Mask@.5 | ScanRefer Box@.5 | Note |
|--------|------|------|------|------|
| Single w/o $\mathbf{z}^{\mathrm{reg}}$ | 0.206 | 22.9 | 20.7 | baseline without geometric context |
| Single + $\mathbf{z}^{\mathrm{reg}}$ | 0.370 | 42.0 | 37.7 | register tokens yield +0.164 3D mIoU |
| Multi-view (8 frames) | 0.398 | 45.2 | 40.3 | cross-view context adds +0.028 |
| Multi-view + Geometry CoT | **0.407** | **46.0** | **41.1** | metric/spatial reasoning adds +0.009 |

| Benchmark | Query Stream | Box Stream | Dual + Critic | Sliding $\to$ ATS Windows (Presence %) |
|-----------|------|------|------|------|
| ScanRefer (3D mIoU) | 0.406 | 0.434 | **0.461** | 28.5 $\to$ **9.7** (27.9%) |
| ScanNet++ (3D mIoU) | 0.268 | 0.271 | **0.293** | 23.0 $\to$ **8.2** (19.1%) |
| Ref-DAVIS ($\mathcal{J}\&\mathcal{F}$) | 0.678 | 0.744 | **0.755** | 17.6 $\to$ **15.8** (93.7%) |
| MeViS ($\mathcal{J}\&\mathcal{F}$) | 0.524 | 0.543 | **0.573** | 15.5 $\to$ **11.4** (88.1%) |

### Key Findings
- **Compact geometric context is the single largest driver of grounding accuracy**: Injecting VGGT-$\Omega$ register/camera tokens jumps ScanRefer 3D mIoU from 0.206 to 0.370 (+16.4 points), showing that a handful of global geometry tokens suffice to anchor a 2D VLM into a consistent 3D/4D scene space.
- **Query and box streams are genuinely complementary**: Across every static and dynamic benchmark, the pairwise Critic beats the better individual stream by +1.1 to +3.0 points, confirming that persistent geometric queries and native VLM box priors cover distinct failure modes.
- **ATS cuts search cost sharply when targets are sparse**: On ScanNet++ and ScanRefer (target presence below 30%), ATS reduces Grounder window evaluations by roughly 65% (23.0$\to$8.2 and 28.5$\to$9.7) while maintaining or improving accuracy. In frame-level localization on ScanRefer (Table 9), the 4B S4VY model selects only 21.6% of frames yet achieves 0.573 F1 / 0.455 IoU, far surpassing the 235B VideoTree (0.341 F1 / 0.221 IoU at 56.6% frames).
- **LoRA and removing frame positional encodings outperform standard alternatives**: Appendix Table 13 on IGGT-Benchmark shows rank-256 LoRA (0.210 mAP / 0.260 AP75) beats full fine-tuning (0.200 / 0.233), and omitting frame positional embeddings (0.212 mAP) beats both learned (0.208) and sinusoidal (0.186) encodings.

## Highlights & Insights
- **Unidirectional attention cleanly reconciles promptable selection with exhaustive discovery**: Allowing the promptable query to read all learnable object queries while blocking the reverse direction lets prompts inherit global instance boundaries without corrupting prompt-free segmentation, enabling modular frozen-segmenter prompt training. This pattern transfers directly to any query-based multi-task or interactive decoder.
- **Bridging VLMs and 4D visual geometry via register tokens, dual streams, and an antisymmetric Critic**: Rather than overwhelming a VLM with dense 3D patch tokens, S4VY injects only compact camera and register tokens and lets an antisymmetric pairwise Critic arbitrate between geometric query matching and native VLM box prediction—a clean, generalizable recipe for eliminating VLM order bias.
- **Three-band self-distillation unlocks heterogeneous 4D training scale**: Partitioning teacher predictions at confidence thresholds $0.7$ and $0.3$ (positive, ignore, background) safely absorbs 958k partially labelled video frames and 3.51M unlabelled multi-view frames into exhaustive set-prediction training without penalizing unannotated objects.

## Limitations & Future Work
- **Constrained output mask resolution**: Jointly processing many observations at 512px limits the spatial sharpness of predicted masks compared to high-resolution single-image segmenters (visualizations in the appendix rely on RGB-guided filtering to sharpen mask boundaries).
- **Headroom under clean multi-view box prompts**: On clean multi-observation box prompts (Table 6), S4VY still trails SAM 2 on both ScanNet and DAVIS; combining S4VY's noise-robust multi-view aggregation with finer local boundary refinement is a clear next step.
- **Adjacency assumption in ATS**: Although the underlying segmenter is fully permutation-invariant, ATS partitions index intervals assuming neighboring input indices share spatiotemporal proximity. On completely unordered photo collections, replacing index-based intervals with camera-pose or feature-space spatial trees would make search truly order-free.

## Related Work & Insights
- **vs SAM 2 / SAM 3**: SAM models center on 2D masks and sequential memory propagation, excelling on high-resolution clean-prompt tracking but struggling with long occlusions, similar moving distractors, shuffled views, and noisy prompts. S4VY establishes global 4D identities in one feed-forward pass, running over 17$\times$ faster on 100-frame clips (10.1 s vs. 175 s) with far stronger robustness to shuffling and prompt corruption, at the cost of lower per-frame mask resolution.
- **vs IGGT4D / PanSt3R / SAM-V**: All build on feed-forward visual geometry, yet PanSt3R and SAM-V are restricted to static scenes, and IGGT4D relies on post-hoc feature clustering without promptable or language interfaces. S4VY removes clustering via a Space-Time Query Decoder and unifies exhaustive discovery, point/box prompting, and language grounding in one 4D representation.
- **vs Z3D / MVGGT**: Z3D depends on explicit 3D point-cloud proposals and collapses when ground-truth point clouds are replaced by reconstructed ones (ScanRefer 3D mIoU drops from 0.431 to 0.114); MVGGT assumes fixed sparse static views and fails on dynamic videos (0.005 on Ref-DAVIS). S4VY operates purely on RGB observations across both static and dynamic scenes without brittle external point-cloud reconstruction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified framework to combine exhaustive 4D instance segmentation, noise-robust point/box prompting, and agentic language grounding directly on feed-forward 4D visual geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers static 3D, dynamic video, zero-shot egocentric and driving, sparse/shuffled robustness, corrupted prompts, language grounding, ablations, and hardware scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing with transparent architectural, algorithmic (ATS), and data-curation details across main text and appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a strong RGB-only instance-level foundation for embodied perception and 4D scene understanding, with several immediately reusable design patterns.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](../../AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)
- [\[NeurIPS 2026\] Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control](../../NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_.md)
- [\[AAAI 2027\] In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments](../../AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human.md)
- [\[AAAI 2027\] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](../../AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)
- [\[ICLR 2027\] Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting](sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting.md)

</div>

<!-- RELATED:END -->
