---
title: >-
  [Paper Note] Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection
description: >-
  [ICLR 2027][3D Representation & Scene Understanding][Scene Change Detection] Argos adapts frozen Geometric Foundation Model features with a co-visibility-aware comparator for sub-second joint change detection and 3D reconstruction, enabling online 4D mapping in Argos-SLAM with up to +42.01% change IoU.
tags:
  - ICLR 2027
  - 3D Representation & Scene Understanding
  - Scene Change Detection
  - Geometric Foundation Models
  - Online 4D Mapping
date: 2026-12-19
content_hash: 6ed65a97aba4665a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/) for clean math rendering, diagrams, and cross-venue search.

# Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection

**Conference**: ICLR 2027  
**arXiv**: [2610.10181](https://arxiv.org/abs/2610.10181)  
**OpenReview**: [https://openreview.net/forum?id=TOJUj2GbtX](https://openreview.net/forum?id=TOJUj2GbtX)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: Scene Change Detection, Geometric Foundation Models, 4D Mapping, Co-visibility Reasoning, Online SLAM  
**Web**: [https://en.papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/](https://en.papernotes.org/ICLR2027/3d_understanding/argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio/)  

## TL;DR
Argos adapts a frozen Geometric Foundation Model (VGGT-$\Omega$) with a co-visibility-aware spatio-temporal comparator to jointly predict per-frame change masks and 3D geometry in a single feedforward pass from unposed RGB sequences, and integrates into Argos-SLAM for real-time change-aware 4D mapping with gains of up to +42.01% change IoU and +27.91% F1.

## Background & Motivation
Robots operating over long horizons must continually update their spatial memory as environments evolve—a relocated tool invalidates a manipulation plan, and newly placed furniture blocks a previously clear route. Yet as scene change detection (SCD) moves from aligned image pairs to unposed multi-view robot videos, existing paradigms hit a persistent wall in geometric ambiguity and cross-domain transfer. Learned detectors such as C-3PO, RobustSCD, TERDNet, and VSCDNet primarily compare 2D image features across frames, making them prone to mistaking parallax, wide viewpoint shifts, and disocclusions for actual scene changes. Conversely, zero-shot explicit 3D pipelines like SceneDiff and O-SCD inject spatial context via offline Structure-from-Motion or 3D Gaussian Splatting paired with handcrafted comparison rules, which incurs heavy runtime overhead and frequently fails under sparse views or major rearrangements.

The underlying tension is that change detection is fundamentally a 3D co-visibility reasoning problem: confirming that an object was removed requires observing that the previously occupied 3D space is now empty, whereas failing to see an occluded object provides no evidence of change. Compounding this geometric challenge, long-sequence video change-detection annotations remain scarce, causing models trained on isolated benchmarks to overfit to domain-specific appearance rather than generalizing to real-world robot traversals.

This paper starts from a key observation about Geometric Foundation Models (GFMs) such as VGGT-$\Omega$: pretrained with cross-view matching objectives, their intermediate attention maps already encode sharp 3D correspondence across viewpoints within a session while dropping near zero in another session where an added object is absent—far cleaner than 2D backbones like DINOv2 or SAM. **Core idea: freeze VGGT-$\Omega$ and attach a lightweight Co-visibility-aware Spatio-Temporal Comparator that injects camera pose tokens and performs symmetric inter-session cross-attention, jointly outputting change masks and 3D geometry in sub-second feedforward time, backed by the large-scale Argos-CD benchmark and integrated into Argos-SLAM for online change-aware 4D mapping.**

## Method

### Overall Architecture
Given two unposed RGB image collections from a prior visit $v_0$ and a current visit $v_1$ (with arbitrary lengths, trajectories, and viewpoints), Argos processes all $n = K + N$ frames jointly through a frozen VGGT-$\Omega$ backbone to produce per-frame camera parameters, depth maps, and binary change masks. Changes are labeled symmetrically in the visit where the object is physically present—newly added objects in $v_1$ frames and removed objects in $v_0$ frames. Unprojecting predicted depths and filtering out changed points from the opposite visit disentangles a joint reconstruction into a state-consistent change-aware point-cloud map $\mathbb{P}(v)$. At the system level, Argos-SLAM reuses the exact same network for both submap geometry reconstruction and asynchronous background change detection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Two Unposed RGB Sequences<br/>Visits v0 and v1"] --> B["Frozen VGGT-Ω Backbone<br/>Multi-layer patch tokens + camera & depth heads"]
    subgraph C["Co-visibility-aware Spatio-Temporal Comparator"]
        direction TB
        C1["Camera Reader<br/>Inject camera tokens for co-visibility cues"] --> C2["Inter-session Cross-Attention<br/>Symmetric cross-visit feature comparison"]
        C2 --> C3["DPT Fusion Head<br/>Decode multi-scale binary change masks"]
    end
    B --> C1
    C3 --> D["Change-aware Point-cloud Disentanglement<br/>Remove stale geometry from opposite visit"]
    D --> E["Argos-SLAM Online Mapping<br/>Retrieval cascade + async 4D map updates"]
```

### Key Designs

**1. Camera Reader: Grounding intermediate patch tokens with co-visibility geometry**

Raw intermediate patch tokens from VGGT-$\Omega$ carry rich appearance and matching cues, yet without explicit camera context a change head cannot reliably tell whether a missing object was truly removed or simply fell outside the current viewing frustum. Inspired by DPT's readout operator, the Camera Reader extracts patch tokens from four backbone layers ($\ell \in \{4, 11, 17, 23\}$), broadcasts each image's normalized camera-head token (taken immediately before pose decoding) to every patch in that image, concatenates them channel-wise, and fuses them via a layer-specific two-layer GELU MLP ($4096 \to 1024 \to 2048$) in a residual update:

$$\tilde{x}_{r,q}^{\ell} = x_{r,q}^{\ell} + \mathrm{MLP}_{\ell}\big([c_{r}\,;\,x_{r,q}^{\ell}]\big)$$

Here $x_{r,q}^{\ell}$ is the $q$-th patch token of frame $r$ at layer $\ell$, and $c_r$ is its normalized camera token, while camera and register tokens pass through unaltered. This design equips every visual token with viewpoint context so subsequent comparison operates in geometric space rather than pure 2D appearance; ablations confirm that pose injection only unlocks its benefit when paired with cross-session interaction.

**2. Inter-session Cross-Attention: Enforcing explicit visit membership in symmetric comparison**

Because VGGT-$\Omega$ attends globally across all input frames without distinguishing which frames belong to $v_0$ versus $v_1$, its raw features blend cross-visit cues indiscriminately. At each of the four selected layers, Argos groups the camera, register, and camera-aware patch tokens by visit into two flattened sequences $Z_{v_0}^{\ell}$ and $Z_{v_1}^{\ell}$, then applies bidirectional 16-head pre-norm cross-attention where each visit queries the other visit's tokens, followed by a pre-norm feed-forward sublayer:

$$\bar{Z}_{v_{0}}^{\ell} = Z_{v_{0}}^{\ell} + \mathrm{CrossAttn}_{\ell}\big(Z_{v_{0}}^{\ell}, Z_{v_{1}}^{\ell}\big), \qquad \bar{Z}_{v_{1}}^{\ell} = Z_{v_{1}}^{\ell} + \mathrm{CrossAttn}_{\ell}\big(Z_{v_{1}}^{\ell}, Z_{v_{0}}^{\ell}\big)$$

Since change signals are inherently symmetric across visits, both directions share attention and FFN weights while each layer retains its own comparator block. Guided by the injected camera tokens, every patch actively probes the opposite visit for co-visible matching surfaces, converting geometric inconsistency directly into decodable change features.

**3. DPT Fusion Head & Change-aware Map Disentanglement: Decoding dense masks to purge ghost geometry**

The updated patch tokens across the four layers are fed into a lightweight DPT-style fusion head mirroring VGGT-$\Omega$'s depth decoder (warm-started from the pretrained depth head with only the final output layers re-initialized). It reshapes, resizes, and aggregates multi-scale spatial feature maps to output per-pixel change probabilities thresholded at $0.5$. Rather than naively merging point clouds from both visits—which creates overlapping ghost geometry whenever one object replaces another—querying visit $v$ identifies points from the opposite visit $v'$ whose fused change probability exceeds a threshold $\tau$ and removes that changed set $\mathbb{P}_{\Delta}^{v'}$ from the joint reconstruction, yielding a clean state-specific 3D map $\mathbb{P}(v)$.

**4. Argos-CD Benchmark & Argos-SLAM Online System: Scaling cross-domain training and real-time robot deployment**

To break the data bottleneck in long-trajectory video change detection, the authors introduce Argos-CD, combining two automated synthetic datasets (Argos-CD-HSSD and Argos-CD-SceneSmith, totaling 1,113 sequence pairs and 782K annotated views) with a challenging real-world test set (Argos-CD-real, 19 cluttered indoor scenes and 12,367 views including opposite-direction traversals). The synthetic pipeline samples physically plausible scene states via support graphs, selects object- and space-covering viewpoints connected by an open-path TSP for independent trajectories, and renders exact object-ID change masks—covering $4\times$ more distinct places on average and up to $2\times$ longer maximum durations than VSCD and SceneDiff.

For online robot deployment, Argos-SLAM extends VGGT-SLAM 2.0 by reusing Argos as both the submap geometry engine and the cross-visit change detector. As visit $v_1$ builds submaps and aligns to $v_0$ via SALAD loop closures, each new submap dispatches an asynchronous change-detection worker. To avoid comparing against the entire prior map, a four-stage retrieval cascade pairs current keyframes with relevant prior keyframes via cached SALAD L2 matching, $8\times 8$ strided geometric reprojection filtering ($\ge 0.5$ overlap within $15\%$ depth tolerance), nearest-$10$ scene-centroid coverage search, and a $5$-frame temporal fallback, capping total inputs at 64 images for sub-second inference ($0.59$ s). Per-pixel probabilities are projected to sparse 3D points and fused within world-space voxels via pairing-confidence-weighted averaging.

### Loss & Training
To counter severe class imbalance between sparse changed pixels and dominant static backgrounds, Argos optimizes a weighted binary cross-entropy loss with positive class weight $w^+ = 5$ computed strictly over valid labeled pixels $\Omega_r$ (unlabeled frames in single-sided SCD pairs are masked out):

$$\mathcal{L} = \frac{1}{\sum_{r}|\Omega_{r}|}\sum_{r}\sum_{u\in\Omega_{r}}\mathrm{BCE}_{w^{+}}\!\big(z_{r}(u),\,M_{r}(u)\big)$$

The entire VGGT-$\Omega$ backbone and its pretrained camera and depth heads remain frozen; only the three modules of the Co-visibility-aware Spatio-Temporal Comparator are trained. Three paired-image SCD datasets (VL-CMU-CD, PSCD, ChangeSim) and four video VSCD datasets (VSCD, SceneDiff, Argos-CD-HSSD, Argos-CD-SceneSmith) are interleaved via deficit scheduling with dynamic sequence lengths from 2 to 64 frames and aspect ratios in $[0.5, 2.0]$. Augmentations include color jitter, sequence-consistent horizontal flips, and a $0.5$ probability random visit-order swap so shared cross-attention weights see both directions evenly. Training uses AdamW (weight decay $0.05$, peak LR $10^{-5}$, 5% linear warm-up with cosine decay, bfloat16) for 50 epochs on two RTX 4090 GPUs (~3 days).

## Key Experimental Results

### Main Results
The table below summarizes Argos across video change detection (VSCD), real-world generalization, and paired-image (SCD) benchmarks (Change IoU / F1 in %; `†` denotes zero-shot methods):

| Dataset | Setting | Metric (Change IoU / F1) | Ours | Ours-foundation | Prev. SOTA | Gain (Ours vs. SOTA) |
|---------|---------|--------------------------|------|-----------------|------------|----------------------|
| Argos-CD-HSSD | Video VSCD | IoU / F1 | **78.64 / 62.16** | 75.51 / 60.69 | 42.71 / 41.77 (VSCDNet) | +35.93 / +20.39 |
| Argos-CD-SceneSmith | Video VSCD | IoU / F1 | **82.43 / 69.08** | 80.41 / 68.93 | 40.42 / 41.17 (SceneDiff† / VSCDNet) | **+42.01 / +27.91** |
| VSCD (bidirectional) | Video VSCD | IoU / F1 | **68.69 / 53.14** | 68.52 / **53.33** | 48.21 / 38.70 (SceneDiff†) | +20.48 / +14.63 |
| SceneDiff Dataset | Real-World Gen. | IoU / F1 | 59.91 / 44.73 (finetune) | **62.54 / 45.98** | 30.31 / 37.58 (SceneDiff†) | +32.23 / +8.40 |
| Argos-CD-real | Real-World OOD | IoU / F1 | **50.92 / 41.51** (finetune) | 47.74 / 41.24 | 32.92 / 35.52 (SceneDiff†) | +18.00 / +5.99 |
| PSCD | Paired SCD | IoU / F1 | **62.83 / 69.65** | 58.90 / 66.92 | 55.30 / 65.81 (TERDNet) | +7.53 / +3.84 |
| ChangeSim | Paired SCD | IoU / F1 | **50.03 / 61.73** | 46.33 / 54.97 | 35.07 / 46.24 (TERDNet) | +14.96 / +15.49 |
| VL-CMU-CD | Paired SCD | IoU / F1 | **77.80 / 86.30** | 73.33 / 81.61 | 73.80 / 83.43 (TERDNet) | +4.00 / +2.87 |

Even when trained solely on synthetic data, `Ours-synthetic-only` reaches 39.84% change IoU on SceneDiff and 31.18% on Argos-CD-real, substantially outperforming learned baselines fine-tuned on real data (VSCDNet-finetune at 20.70% on SceneDiff; RobustSCD-finetune at 13.50% on Argos-CD-real) while surpassing or matching zero-shot SceneDiff. On system-level evaluation across 90 Argos-CD-SceneSmith state pairs, Argos-SLAM achieves 68.86% change IoU (83.51% mIoU) and removes 38.2% of ghost points compared to naive multi-visit fusion (41.9% in room-scale scenes). On a single RTX 5090, a 64-image forward pass takes 0.59 s versus 485 s for SceneDiff and 194 s for O-SCD.

### Ablation Study
Ablation of frozen backbones and comparator components on wide-viewpoint VSCD and narrow-viewpoint PSCD:

| Config (Backbone / CrossAttn / CamReader) | VSCD Change IoU / F1 | PSCD Change IoU / F1 | Note |
|-------------------------------------------|----------------------|----------------------|------|
| SAM + Full Comparator | 27.89 / 30.64 | 46.08 / 58.59 | 2D segmentation backbone lacks 3D correspondence |
| DINOv2 + Full Comparator | 50.07 / 41.32 | 55.29 / 65.37 | 2D self-supervised backbone lags under wide viewpoints |
| $\pi^3$ + Full Comparator | 64.39 / 50.83 | 55.11 / 64.44 | Alternative GFM confirms geometric pretraining benefit |
| VGGT-$\Omega$ + DPTHead (w/o CrossAttn & CamReader) | 47.97 / 42.52 | 63.88 / 69.26 | Frozen GFM features alone already surpass 2D backbones |
| VGGT-$\Omega$ + CrossAttn (w/o CamReader) | 63.51 / 50.01 | 62.11 / 69.08 | Largest single gain (+7.49% F1 on VSCD) |
| VGGT-$\Omega$ + CamReader (w/o CrossAttn) | 25.96 / 29.37 | 63.53 / 69.16 | Pose injection alone hurts without cross-visit interaction |
| **VGGT-$\Omega$ + Full Comparator (full model)** | **68.69 / 53.14** | **64.56 / 69.89** | Camera cues guide cross-attention for +3.13% extra F1 |

### Key Findings
- **Implicit 3D priors drive wide-viewpoint and sim-to-real transfer**: Both geometric backbones ($\pi^3$ and VGGT-$\Omega$) dramatically outperform SAM and DINOv2 on VSCD, proving the gain stems from geometric pretraining rather than one specific model; VGGT-$\Omega$'s matching loss further suppresses spurious attention when an object is absent.
- **Camera Reader and Cross-Attention are strongly synergistic**: Adding the Camera Reader without Inter-session Cross-Attention degrades VSCD F1 from 42.52% to 29.37%, yet combining them lifts F1 from 50.01% to 53.14%, confirming that camera embeddings act as co-visibility conditioners during cross-visit comparison rather than standalone change indicators.
- **Architecture dominates over training data alone**: Training the closest baseline (`VSCDNet-foundation`) with the exact same multi-dataset recipe achieves only 19.27% change IoU on SceneDiff versus 62.54% for `Ours-foundation`, demonstrating that GFM feature adaptation is essential.
- **Real-time operational profile and failure boundaries**: On real robot and handheld captures, fewer than 2% of keyframes are skipped in 4 of 5 sequences (6.2% on a full-floor loop), with async change jobs completing in 6.9 s against an 8.2 s submap interval. Performance degrades primarily under extreme brightening/day-to-night lighting that breaks VGGT-$\Omega$ registration, or on tiny distant objects in clutter.

## Highlights & Insights
- **Adapting GFM internals instead of post-hoc 3D differencing**: Rather than treating a reconstruction model as a black box to build meshes before differencing them, Argos probes and adapts VGGT-$\Omega$'s frozen intermediate tokens directly, retaining full 3D reconstruction while achieving sub-second change detection.
- **Disentangling occlusion from removal via symmetric co-visibility reasoning**: Conditioning bidirectional cross-attention on camera tokens and labeling changes in the visit where objects physically exist cleanly separates true scene modifications from viewpoint-induced disocclusions.
- **Unified dual-role online 4D SLAM**: Reusing a single feedforward network for both submap geometry and asynchronous change inference—paired with a lightweight four-stage keyframe retrieval cascade—compresses offline 3D change pipelines into a practical real-time robotic loop.
- **Transferable recipe**: The pattern of freezing a geometric foundation model and attaching camera-conditioned symmetric cross-attention transfers naturally to cross-session 3D object re-localization, transient object filtering in lifelong localization, and multi-session scene editing verification.

## Limitations & Future Work
- **Quasi-static binary masks without instance tracking**: The framework only handles quasi-static inter-visit changes rather than live dynamic actors, and outputs binary pixel masks without instance IDs—meaning it cannot link a relocated object's old and new positions or build compact 4D scene graphs.
- **Indoor geometric bias**: Both existing benchmarks and Argos-CD predominantly cover indoor rigid object additions and removals; semantic changes (e.g., a laptop screen turning on or lights toggling), structural edits (repainted walls), outdoor scenes, and tiny cluttered objects remain inconsistent.
- **Dependence on SLAM registration and lighting stability**: Under long open-path trajectories without loop closures (e.g., House scenes in Argos-CD-SceneSmith), heavy furniture rearrangements, or extreme day-to-night illumination shifts, SLAM drift causes missed keyframe pairings (pushing mIoU from 91.91% down to 68.11% when skip rates exceed 20%).
- **Future directions**: Extending the head to instance-level change segmentation and cross-visit re-identification, enriching training data with semantic/illumination/outdoor variations, and decoupling local change reasoning from global SLAM pose graphs would substantially broaden real-world reliability.

## Related Work & Insights
- **vs SceneDiff / O-SCD (Zero-shot Explicit 3D SCD)**: These methods reconstruct scenes explicitly via $\pi^3$ or COLMAP + 3DGS before comparing views, requiring 194–485 s for 64 frames and frequently failing pose registration under sparse views or major removals; Argos operates in frozen GFM latent space in 0.59 s while outperforming them by +18% to +32% change IoU on real-world benchmarks.
- **vs VSCDNet / TERDNet / RobustSCD (Learned 2D / Video SCD)**: Relying on 2D visual features makes them vulnerable to large parallax, occlusions, and domain shift; by inheriting implicit 3D correspondence from VGGT-$\Omega$, Argos trained solely on synthetic data still beats these baselines fine-tuned on real data.
- **vs Khronos / SuperMap (Dynamic 4D SLAM)**: Classical spatio-temporal SLAM systems detect quasi-static changes through explicit TSDF volumetric differencing or 3D object matching, which is sensitive to depth noise; Argos-SLAM couples learned RGB change perception with feedforward geometric SLAM to filter ghost geometry more accurately.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly turns implicit 3D priors inside Geometric Foundation Models into a feedforward co-visibility-aware change detector and unifies it with online 4D SLAM.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 8 synthetic/real and paired/video benchmarks, sim-to-real transfer, backbone/module ablations, O-SCD failure analysis, ghost-point quantification, and live robot trials.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation backed by attention probing, well-structured methodology, and candid analysis of failure cases and system-level bottlenecks.
- Value: ⭐⭐⭐⭐⭐ Delivers a practical sub-second foundation-style baseline, a large-scale Argos-CD benchmark, and an open path toward real-time change-aware 4D robotic mapping.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](../../AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)
- [\[AAAI 2027\] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](../../AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)
- [\[AAAI 2027\] In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments](../../AAAI2027/3d_understanding/in4graph_incremental_global-temporal_4d_scene_graph_generation_for_dynamic_human.md)
- [\[ICLR 2027\] Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting](sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting.md)
- [\[ICLR 2027\] S4VY: Segment Anything in Feed-Forward 4D Visual Geometry](s4vy_segment_anything_in_feed-forward_4d_visual_geometry.md)

</div>

<!-- RELATED:END -->
