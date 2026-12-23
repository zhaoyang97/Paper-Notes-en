---
title: >-
  [Paper Note] VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings
description: >-
  [ICLR 2027][Video Understanding][Video Object Trajectory Embedding] Proposes VTrajEmbed, a Slow-Fast dual-branch trajectory encoder trained with mask-guided bidirectional contrastive learning on Text2Traj-Bench, boosting T2Traj and Traj2T R@1 over Qwen3-VL-Embedding-8B by 15.48 and 18.05 percentage points.
tags:
  - ICLR 2027
  - Video Understanding
  - Video Object Trajectory Embedding
  - Cross-Modal Retrieval
  - Contrastive Learning
date: 2026-12-19
content_hash: 767138835f9bec7a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/) for clean math rendering, diagrams, and cross-venue search.

# VTrajEmbed: Aligning Text with Video Object Trajectories via Spatiotemporal Embeddings

**Conference**: ICLR 2027  
**arXiv**: [2610.22842](https://arxiv.org/abs/2610.22842)  
**OpenReview**: [https://openreview.net/forum?id=7kbo1DjUvJ](https://openreview.net/forum?id=7kbo1DjUvJ)  
**Area**: Video Understanding  
**Keywords**: video object trajectory embedding, cross-modal retrieval, Slow-Fast encoding, mask-guided contrastive learning, fine-grained video grounding  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/](https://en.papernotes.org/ICLR2027/video_understanding/vtrajembed_aligning_text_with_video_object_trajectories_via_spatiotemporal_embed/)  

## TL;DR
VTrajEmbed introduces a multimodal embedding model that treats individual video object trajectories as the basic alignment unit, combining a Slow-Fast dual-branch spatiotemporal encoder with mask-guided bidirectional contrastive learning to outperform Qwen3-VL-Embedding-8B by 15.48 and 18.05 R@1 points on text-to-trajectory and trajectory-to-text retrieval on Text2Traj-Bench while transferring to five global video retrieval benchmarks at 49.48% average R@1.

## Background & Motivation
Multimodal embedding models such as CLIP, SigLIP, LanguageBind, InternVideo2, and Qwen3-VL-Embedding have achieved strong performance on image-text and clip-level video-text retrieval. However, general-purpose video embedding models compress an entire video into a single global vector, entangling multiple objects and their spatiotemporal dynamics. Once the application shifts from "does this video match this sentence" to "which specific object in the scene corresponds to this description"—as required in autonomous driving, robotic manipulation, and content moderation—the granularity limit of global embeddings becomes evident. In static images, FG-CLIP and ObjEmbed align regions or decomposed objects with text, yet they cannot model cross-frame appearance shifts, geometric motion, and temporal context in videos. Conversely, spatio-temporal video grounding (STVG) models predict localized tubes directly rather than learning a reusable shared text-trajectory embedding space for bidirectional retrieval.

Two coupled tensions underlie this gap. On the representation side, distinguishing visually similar objects with different actions or interactions within the same video demands both high temporal density to capture continuous motion and high spatial resolution to capture surrounding scene context, but encoding every frame at high resolution is prohibitively expensive. On the supervision side, object-level video retrieval is inherently many-to-many and partially observed: a single query can match multiple perturbed or tracked trajectories of the same target as well as targets in other videos, so treating all off-diagonal batch pairs as negatives injects severe false-negative noise. Meanwhile, the lack of a human-verified trajectory-level benchmark with frozen candidate pools leaves ranking quality entangled with proposal recall.

To address these challenges, VTrajEmbed decouples candidate trajectory generation from cross-modal semantic ranking and aligns each object trajectory independently with text. **Core idea: combine a dense low-resolution Fast branch for ordered object appearance and geometric motion with a semantically pruned, sparse high-resolution Slow branch for object-conditioned scene context, and train the shared embedding space with a relation-masked contrastive objective that jointly optimizes within-video discrimination and bidirectional batch retrieval.**

## Method

### Overall Architecture
VTrajEmbed follows a two-stage proposal-and-ranking pipeline. In general deployment, a frozen lightweight query parser (Qwen3-0.6B) extracts appearance-only entity prompts from the user query (retaining attributes like clothing and color while discarding actions and interactions) to drive a frozen SAM 3 segmentation-and-tracking model, producing candidate trajectories; for controlled evaluation on Text2Traj-Bench, every model instead ranks the same query-independent candidate pool generated from fixed category prompts and frozen prior to query creation. Each candidate trajectory is independently encoded by the Slow-Fast dual-branch encoder, which fuses ordered local spatiotemporal evidence with sparse high-resolution scene context and feeds the resulting sequence into a shared language backbone (the language component of Qwen3-VL-4B-Instruct) to read out a unit-normalized trajectory embedding. In a separate text-only pass through the same backbone, the original query is mapped to a unit-normalized text embedding with strict input isolation, enabling similarity-based retrieval via cosine similarity scaled by a learned inverse temperature.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Input Video + Text Query"] --> PROP["Candidate Trajectory Generation<br/>Frozen Qwen3-0.6B Parser + SAM 3 Tracker"]
    IN --> TXT["Isolated Text Pass<br/>Shared LLM Backbone + Text Readout"]
    subgraph SF["Slow-Fast Trajectory Encoding"]
        direction TB
        FAST["Fast Branch<br/>Dense Low-Res + ROI Appearance + Geometry + Block Resampling"]
        SLOW["Slow Branch<br/>Pruned Sparse High-Res + Object-Conditioned Cross-Attention"]
        FUSE["Gated Residual Fusion<br/>Inject Scene Context into Valid Blocks"]
        FAST --> FUSE
        SLOW --> FUSE
    end
    PROP --> FAST
    PROP --> SLOW
    FUSE --> VLM["Shared LLM Backbone Aggregation<br/>LoRA Adapters + Visual Readout"]
    VLM --> SIM["Cross-Modal Similarity Retrieval<br/>& Mask-Guided Contrastive Learning"]
    TXT --> SIM
```

### Key Designs

**1. Slow-Fast Trajectory Encoding: balancing high-frequency motion and high-resolution scene context under a bounded vision budget**

To preserve both fine-grained object motion and rich surrounding semantics without encoding every frame at high resolution, both branches share the frozen SigLIP2-Large vision tower from Qwen3-VL-4B-Instruct under different per-frame pixel budgets. The Fast branch targets ordered appearance and motion: it uniformly samples up to 32 valid trajectory observations chronologically and encodes full frames at a low pixel budget ($P_f = 65{,}536$), tapping Transformer layers 12, 18, and 24. A frozen ObjEmbed-4B multi-scale $7\times 7$ ROI Align projector extracts a 2560-dimensional object appearance feature from each tracked box. To expose explicit motion beyond appearance, an 8-dimensional geometric vector—normalized box center, width, height, area, inter-observation Euclidean displacement, log area ratio, and normalized original timestamp—is embedded via a trainable geometry MLP and added to the appearance feature. Consecutive observations are grouped into temporal blocks of length 4 (at most $K_{\max}=8$ valid blocks) and pooled by a shared single-latent multi-head attention resampler.

The Slow branch supplies sparse high-resolution scene context. It uniformly preselects 1–4 frames from the ordered Fast observations and scans them chronologically using unit-normalized embeddings from a frozen auxiliary semantic image encoder: the first frame is kept, and any later frame whose cosine similarity to an already retained representative reaches threshold $\tau$ is discarded without replenishment. Only the $m_s \le n_s$ retained frames undergo high-resolution full-frame encoding ($P_s = 200{,}704$). At each retained timestamp, the matching Fast appearance feature queries the high-resolution full-frame token bank via multi-head cross-attention, and a Slow attention resampler pools these outputs into a single context vector $c$ injected into every valid Fast block via a zero-initialized learned scalar gate $\alpha$:

$$u_t = \operatorname{MHA}(W_q a_t, X_t^s, X_t^s), \qquad c = \operatorname{Resample}_s(\{u_t : t \in S\}), \qquad z_i = \operatorname{LN}(f_i + \alpha W_s c)$$

Initializing $\alpha = 0$ ensures training starts from a pure Fast representation and prevents unaligned context from disrupting temporal features early on. Lemma 1 formalizes a perturbation bound for this semantic pruning, explicitly accounting for preselection error, the semantic covering radius $\sqrt{2(1-\tau)}$, and the attention-multiplicity discrepancy $\varepsilon_{\mathrm{mult}}$ caused by removing duplicate frames—showing that top-1 rankings are preserved whenever the dense-context margin exceeds twice the worst-case distortion. Valid fused blocks are inserted into `<trajectory_step>` slots of the language backbone and read out at `<action_visual_readout>`, while queries run through an isolated text prompt read out at `<action_text_readout>`, allowing trajectory embeddings to be cached and reused across queries.

**2. Mask-Guided Contrastive Learning: preventing false negatives under multi-positive and partially verified relations**

In object-level video training, other trajectories in the same video or across different videos may still satisfy a query, so standard in-batch InfoNCE falsely penalizes unverified or cross-group matches. VTrajEmbed constructs query-centered training groups of four trajectory records—one clean ground truth, zero or one noisy-GT augmented trajectory, one or two identity-checked raw tracker positives satisfying coverage $C_{0.5} \ge 0.8$, and one confirmed within-video negative—and introduces a ternary batch relation mask $M_{bp} \in \{1, 0, \bot\}$ denoting confirmed matches, confirmed mismatches, and unverified pairs.

The joint objective couples a within-video multi-positive group loss $L_{\mathrm{group}}$ with a masked bidirectional batch retrieval loss $L_{\mathrm{bi}} = (L_{t\to v} + L_{v\to t})/2$. In $L_{\mathrm{group}}$, the numerator sums exponentiated logits over all positives in the group against confirmed group negatives. In $L_{\mathrm{bi}}$, both the text-to-trajectory row loss $L_{t\to v}$ and the symmetric trajectory-to-text column loss $L_{v\to t}$ include all confirmed matches ($M_{bp}=1$, even from other query groups) in both numerator and denominator, include confirmed mismatches ($M_{bp}=0$) in the denominator, and exclude all unverified pairs ($M_{bp}=\bot$) entirely:

$$L_{t\to v} = -\frac{1}{|\mathcal{B}|}\sum_{b\in\mathcal{B}}\log\frac{\sum_{p\in\mathcal{J}_b^+}\exp(s_{bp})}{\sum_{p\in\mathcal{J}_b}\exp(s_{bp})}, \qquad L = \lambda_g L_{\mathrm{group}} + \lambda_{\mathrm{bi}} L_{\mathrm{bi}}$$

where $\mathcal{J}_b^+=\{p:M_{bp}=1\}$ and $\mathcal{J}_b=\{p:M_{bp}\neq\bot\}$. Lemma 2 proves that this multi-positive joint loss deterministically upper-bounds a weighted sum of conservative top-1 ranking errors across all three comparison families (local groups, query rows, and trajectory columns), even when score pairs overlap across terms.

**3. Text2Traj-Bench: model-assisted, human-verified benchmark with frozen candidate pools**

To provide clean relation supervision and isolate representation quality from proposal recall, the authors build Text2Traj-Bench from videos sourced from HC-STVG, Kinetics-700, MammAlps, and other datasets, splitting source recordings into train, dev, and test sets before construction to prevent leakage. Construction proceeds in three stages. First, in trajectory curation, a frozen SAM 3 tracker generates proposals from fixed category prompts; three annotators independently vote (at least two approvals required) on usability and duplicate consolidation, merging only confirmed redundant tracks while keeping nonredundant fragments and unresolved identity pairs separate, after which each video's pool is permanently frozen.

Second, in verified description, a VLM generates structured appearance and motion facts from ordered crops and target-marked full frames, which three annotators verify against the video to produce human-approved facts $D_r^H$; an LLM then verbalizes queries solely from $D_r^H$ without seeing competing trajectories. Third, in relation construction, human annotators verify every query against the entire within-video candidate pool, admitting a query only when it uniquely matches its target trajectory and demonstrably mismatches all alternatives. Cross-video expansion then mines easy negatives, hard negatives, and potential matches via structured compatibility and similarity; in training, potential matches and hard negatives are individually human-verified while unverified pairs remain $\bot$, whereas in dev and test galleries every required cross-video relation for Traj2T and OCVR receives a confirmed binary label.

### Loss & Training
During training, the SigLIP2-Large vision encoder, ObjEmbed-4B ROI projector, and base Qwen3-VL-4B-Instruct language weights remain frozen. Only the lightweight spatiotemporal modules (geometry MLP, Fast/Slow resamplers, Slow cross-attention projections and gate, input/output projections, step/readout token deltas, and logit scale) plus LoRA adapters (rank 8, alpha 16, dropout 0.05) on the query and value projections of the last eight LLM layers are updated. The model is trained with $\lambda_g = 0.1$, $\lambda_{\mathrm{bi}} = 1.0$, and initial temperature $0.05$ ($\ell = \log 20$) using fused AdamW (initial learning rate $5\times 10^{-5}$, linear decay to zero, no warmup, zero weight decay) for 3 epochs on 8 NVIDIA A800 (80 GB) GPUs with an effective batch size of 32. Noisy-GT augmentation is enabled by default, removing a contiguous 10%–20% segment followed by independent 0.1 frame dropout, plus $\pm 5\%$ center jitter and $[0.9, 1.1]$ width/height scaling.

## Key Experimental Results

### Main Results
On Text2Traj-Bench, all models rank the exact same frozen candidate pools for T2Traj and Traj2T (baselines without native object inputs encode box-overlaid trajectory videos independently). For OCVR, conventional baselines use whole-video embeddings, whereas VTrajEmbed scores each video via maximum trajectory similarity $S(e,V)=\max_{r\in\mathcal{R}_{\mathrm{bench}}(V)}s(e,r)$.

| Model | T2Traj R@1 | T2Traj R@3 | T2Traj mAP | Traj2T R@1 | Traj2T R@3 | Traj2T mAP | OCVR R@1 | OCVR R@3 | OCVR mAP |
|-------|-----------|-----------|-----------|-----------|-----------|-----------|---------|---------|---------|
| Jina-v4 | 26.31 | 77.72 | 53.52 | 43.89 | 67.68 | 59.62 | 47.91 | 73.39 | 63.44 |
| BGE-VL | 60.66 | 92.73 | 76.79 | 39.56 | 57.31 | 53.93 | 60.85 | 84.08 | 73.88 |
| WeMM-4B | 46.61 | 87.20 | 67.59 | 21.46 | 38.83 | 37.20 | 44.13 | 62.38 | 57.41 |
| WeMM-9B | 46.76 | 86.81 | 67.56 | 18.09 | 33.92 | 33.52 | 45.26 | 62.86 | 58.36 |
| Qwen3E-2B | 44.79 | 86.56 | 66.01 | 43.66 | 57.54 | 51.53 | 65.86 | 84.58 | 76.35 |
| Qwen3E-8B | 54.19 | 89.57 | 72.24 | 48.29 | 61.54 | 55.21 | **69.65** | 87.32 | 79.28 |
| **VTrajEmbed-5B** | **69.67** | **98.51** | **83.72** | **66.34** | **94.65** | **80.27** | 68.04 | **95.21** | **81.43** |

To test transferability to standard global video-text retrieval, VTrajEmbed aligns multiple trajectory embeddings per video on each benchmark's training split and evaluates test-set R@1 (%):

| Method | Breakfast | HMDB51 | UCF101 | MSVD | MSR-VTT | Avg. R@1 |
|--------|-----------|--------|--------|------|---------|----------|
| WeMM-4B | 28.14 | **77.07** | **96.01** | 56.26 | **47.87** | **61.07** |
| WeMM-9B | 27.99 | 76.68 | 95.49 | **56.52** | 47.08 | 60.75 |
| Qwen3E-2B | 22.86 | 73.02 | 90.88 | 3.09 | 10.86 | 40.14 |
| Qwen3E-8B | 22.85 | 76.26 | 94.97 | 5.89 | 14.33 | 42.86 |
| **VTrajEmbed-5B** | **44.84** | 75.12 | 94.55 | 19.64 | 13.26 | 49.48 |

### Ablation Study
Ablations on T2Traj evaluate the Fast/Slow branches, Fast sampling density, and the two loss components (parentheses denote percentage-point drops from the full model):

| Config | R@1 (%) | R@3 (%) | mAP (%) | Note |
|--------|---------|---------|---------|------|
| Full model | **69.67** | **98.51** | **83.72** | full model |
| w/o Slow branch | 64.58 (-5.09) | 95.49 (-3.02) | 79.86 (-3.86) | drops sparse high-res scene context |
| w/o Fast branch | 41.08 (-28.59) | 87.01 (-11.50) | 64.94 (-18.78) | drops dense motion/geometry; largest degradation |
| Fast observations: 32 -> 16 | 64.31 (-5.36) | 95.05 (-3.46) | 79.81 (-3.91) | halving Fast frames weakens fine-grained ranking |
| w/o $L_{\mathrm{bi}}$ (group only) | 49.29 (-20.38) | 93.55 (-4.96) | 71.10 (-12.62) | preserves moderate R@3 but loses sharp R@1 |
| w/o $L_{\mathrm{group}}$ (bidirectional only) | 48.06 (-21.61) | 81.45 (-17.06) | 66.27 (-17.45) | weakens within-video distractor discrimination |

### Key Findings
- **The Fast branch anchors trajectory representation while the Slow branch adds essential context**: removing the Fast branch collapses T2Traj R@1 by 28.59 points (69.67% to 41.08%), confirming that ordered appearance, box geometry, and motion are indispensable for distinguishing competing objects. Removing the Slow branch or halving Fast frames from 32 to 16 still costs 5.09 and 5.36 R@1 points respectively, showing that both high-resolution context and dense temporal coverage matter.
- **Within-video and bidirectional objectives are strongly complementary**: dropping either $L_{\mathrm{bi}}$ or $L_{\mathrm{group}}$ cuts T2Traj R@1 by more than 20 points (to 49.29% and 48.06%). The group-only variant retains 93.55% R@3 because it directly trains within-video separation, yet without $L_{\mathrm{bi}}$ it lacks global semantic calibration; conversely, bidirectional supervision alone struggles against visually similar distractors in the same scene.
- **Bidirectional supervision delivers outsized gains on Traj2T**: compared with Qwen3E-8B, VTrajEmbed-5B improves Traj2T by +18.05 R@1, +33.11 R@3 (61.54% to 94.65%), and +25.06 mAP, demonstrating that trajectory embeddings remain semantically discriminative across the full test text gallery rather than only within small local pools.
- **Divergent behavior in video-level aggregation and global transfer**: on OCVR, simple max-similarity aggregation beats Qwen3E-8B in R@3 (+7.89) and mAP (+2.15) but trails slightly in R@1 (-1.61), indicating that max pooling leaves top-1 video ordering less stable. On global video retrieval, VTrajEmbed-5B outperforms its same-family baseline Qwen3E-8B (49.48% vs. 42.86% Avg. R@1, driven by +21.99 on Breakfast and +13.75 on MSVD), yet still trails global-retrieval-specialized WeMM-4B (61.07%, especially on MSVD and MSR-VTT).

## Highlights & Insights
- **Decoupled proposal generation and isolated dual-pass embeddings**: by isolating visual and text passes through dedicated prompts and attention masks, each trajectory is encoded once and cached for bidirectional retrieval, avoiding the repeated per-query joint localization cost of traditional STVG pipelines.
- **Theoretically grounded Slow-Fast fusion with zero-initialized gating**: rather than assuming semantic frame deduplication is lossless, Lemma 1 explicitly exposes and bounds the attention-multiplicity term $\varepsilon_{\mathrm{mult}}$, while initializing the residual gate $\alpha=0$ stabilizes early training of the Slow branch.
- **Ternary relation masking for noisy, multi-positive retrieval**: separating confirmed mismatches ($0$) from unverified pairs ($\bot$) inside a multi-positive log-sum-exp objective cleanly eliminates false-negative bias and transfers readily to region-level image retrieval, multi-granularity RAG, and open-vocabulary object search.
- **Strict candidate-pool freezing in benchmark construction**: freezing query-independent SAM 3 candidate pools before description verification and query generation—and refusing to modify pools upon query rejection—prevents subtle benchmark leakage where hard distractors are pruned to fit queries.

## Limitations & Future Work
- **Controlled evaluation omits end-to-end proposal errors**: main experiments rely on frozen candidate pools, leaving unmeasured how query-parser omissions, SAM 3 misses, fragmented tracks, and identity switches impact end-to-end retrieval accuracy in deployment.
- **Order-invariant Slow context and lack of explicit geometric attention**: pooling Slow features into a single permutation-invariant vector $c$ broadcast across all Fast blocks—and querying full-frame tokens with appearance $a_t$ without explicit spatial coordinates—limits sensitivity to tiny objects, fast high-resolution interactions, and nearby look-alike distractors.
- **Simple max aggregation and global-caption gap**: max-similarity scoring causes a small OCVR R@1 dip relative to Qwen3E-8B, motivating learned trajectory-set aggregation; moreover, the large gap behind WeMM-4B on scene-centric datasets like MSR-VTT (13.26% vs. 47.87%) and MSVD (19.64% vs. 56.26%) highlights the need to blend global scene cues with trajectory-level features.
- **Limited benchmark scale reporting and query diversity**: Text2Traj-Bench currently emphasizes person-centric scenarios with LLM-verbalized queries rather than organically collected user utterances across broad object categories, and the main paper omits exact dataset counts and a direct ablation of the ternary relation mask.

## Related Work & Insights
- **vs Qwen3-VL-Embedding / WeMM-Embedding / InternVideo2**: these general-purpose video embedding models compress an entire clip into one global vector, excelling at clip-level retrieval but entangling co-occurring objects; VTrajEmbed builds on the Qwen3-VL backbone to achieve object-trajectory granularity, gaining substantially on trajectory retrieval while trailing dedicated global models like WeMM on scene-level benchmarks.
- **vs ObjEmbed / FG-CLIP**: both target region- or object-level vision-language alignment in static images; VTrajEmbed directly reuses ObjEmbed's multi-scale ROI projector for per-frame appearance and extends it into video with explicit geometric motion, temporal block resampling, and sparse high-resolution scene context.
- **vs OmniGround / ReferDINO / SAM 3**: traditional STVG and referring video object segmentation systems output query-specific masks or spatio-temporal tubes in a coupled manner; VTrajEmbed uses SAM 3 purely as a frozen proposal generator and reformulates semantic matching as reusable bidirectional retrieval in a shared embedding space.

## Rating
- Novelty: ⭐⭐⭐⭐ Brings Slow-Fast spatiotemporal encoding and ternary relation-masked bidirectional contrastive learning to video object trajectory embeddings, cleanly bridging static object embeddings and global video embeddings.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers three object-centric retrieval tasks, five global retrieval benchmarks, and thorough branch/loss ablations, though it lacks end-to-end proposal evaluation, mask ablations, and explicit benchmark size statistics.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear notation, reproducible appendix details, and honest, restrained discussion of the assumptions and scope of both theoretical lemmas.
- Value: ⭐⭐⭐⭐ Provides a reusable representation paradigm and a disciplined human-verified benchmark design for fine-grained object retrieval in autonomous driving, embodied AI, and video understanding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] VEDJE: Video-Efficient Discriminative Joint Encoder for Scalable Video-Text Retrieval](vedje_video-efficient_discriminative_joint_encoder_for_scalable_video-text_retri.md)
- [\[ICCV 2025\] DeSPITE: Exploring Contrastive Deep Skeleton-PointCloud-IMU-Text Embeddings for Action Recognition](../../ICCV2025/video_understanding/despite_exploring_contrastive_deep_skeleton-pointcloud-imu-text_embeddings_for_a.md)
- [\[ECCV 2024\] Text-Guided Video Masked Autoencoder](../../ECCV2024/video_understanding/text-guided_video_masked_autoencoder.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[ICCV 2025\] Aligning Effective Tokens with Video Anomaly in Large Language Models](../../ICCV2025/video_understanding/aligning_effective_tokens_with_video_anomaly_in_large_language_models.md)

</div>

<!-- RELATED:END -->
