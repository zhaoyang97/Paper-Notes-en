---
title: >-
  [Paper Note] TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations
description: >-
  [ICLR 2027][Geometric Matching & Localization][3D Point Tracking] TrackEverything tracks all visible scene points across 1000+ frame videos within 40 GB GPU memory by maintaining a voxel-de-duplicated 3D world-space representation, decoupling endpoint and dynamic trajectory refinement, and using 3D WAFT feature sampling.
tags:
  - ICLR 2027
  - Geometric Matching & Localization
  - 3D Point Tracking
  - Dense Long-Horizon Tracking
  - Voxel De-Duplication
date: 2026-12-19
content_hash: dc77130eab2325b7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/) for clean math rendering, diagrams, and cross-venue search.

# TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations

**Conference**: ICLR 2027  
**arXiv**: [2609.30222](https://arxiv.org/abs/2609.30222)  
**OpenReview**: [https://openreview.net/forum?id=DmqCKGPSvS](https://openreview.net/forum?id=DmqCKGPSvS)  
**Paper**: [Project Page](https://trackeverything.github.io/)  
**Area**: Geometric Matching & Localization  
**Keywords**: 3D Point Tracking, Dense Long-Horizon Tracking, Voxel De-Duplication, 3D WAFT, Dynamic Scene Representation  
**Web**: [https://en.papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/](https://en.papernotes.org/ICLR2027/localization_slam/trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen/)  

## TL;DR
TrackEverything represents videos as persistent, voxel-de-duplicated 3D scene tracks in world coordinates—combining boundary voxel de-duplication, endpoint-before-trajectory static/dynamic decomposition, and 3D WAFT feature sampling—to become the first tracker capable of all-frame dense 3D tracking over 1000+ frames within 40 GB of GPU memory, outperforming all open-source all-frame dense baselines on TAPVid-3D short clips by over 20% APD-P while matching sparse SOTA on full-length videos.

## Background & Motivation
Point tracking models have long been trapped in a trade-off between temporal horizon and spatial density. Sparse trackers such as CoTracker3, TAPIP-3D, and SpatialTracker-v2 use sliding windows and recurrent refinement to track over extended sequences, but only for a small set of user-specified query points, leaving the rest of the scene unmodeled. Dense trackers, conversely, operate in frame-local pixel space where every incoming frame injects a full grid of redundant visual tokens, causing compute and memory to explode with video length. Existing dense methods therefore settle for one of two compromises: either tracking only points visible in the first frame (e.g., AllTracker, DeltaV2, Any4D), which ignores newly disoccluded surfaces, or tracking all points across all frames (e.g., VDPM, TraceAnything, D4RT) while remaining confined to 48–64 frame clips before running out of memory.

The root cause of this bottleneck is that frame-by-frame 2D representations ignore a basic physical fact: videos are 2D camera projections of a single underlying 3D world. Whether a camera lingers on a room for 50 frames or 1,000 frames, repeatedly observed tables and walls remain the same physical surfaces; encoding every pixel independently across time (on the order of $10^{10}$ predictions for a 200-frame $512 \times 512$ video) wastes capacity re-tracking already-seen geometry. An ideal all-frame dense tracker should scale with **unique physical scene geometry**, not with video duration.

TrackEverything approaches dense tracking from a scene-centric rather than frame-centric perspective by maintaining persistent 3D trajectories directly in world coordinates. **Core idea: within each sliding window, iteratively predict window-boundary endpoints and static/dynamic labels via 3D WAFT feature sampling, decode dense within-window trajectories exclusively for dynamic points, and voxelize predicted boundary positions across frames to merge co-located surfaces so that representation complexity decouples from video length.**

## Method

### Overall Architecture
Given an RGB video and per-frame world-coordinate 3D pointmaps (from onboard sensors or feedforward geometry estimators such as VGGT-$\Omega$ or Pi3), TrackEverything processes the sequence in non-overlapping sliding windows of length $L=16$ frames to output dense 3D trajectories, visibility logits, and static/dynamic labels for all unique scene points (while also accepting optional subpixel sparse query points). Inside each window, frames are encoded with a frozen DINOv3-small backbone plus a trainable ViT Adapter, unprojected into a globally normalized world frame anchored at the first camera `cam0`, and per-frame voxelized into a space-time feature cloud. A recurrent endpoint refiner and a dynamic-only trajectory refiner iteratively update the 3D tracks, and a cross-window voxel de-duplication step merges co-located tracks at the window boundary to form compact persistent 3D memory for the next window.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB Video + World Pointmaps<br/>(Sensor or VGGT-Ω)"] --> B["Window 3D Feature Encoding<br/>DINOv3-small + ViT Adapter + Per-Frame Voxelization"]
    B --> C["3D WAFT Feature Sampling<br/>Project & Sample Source/Target 2D Features"]
    C --> D["Endpoint Refiner<br/>Iterative 3D Offset + Visibility + Static/Dynamic"]
    D -->|Dynamic points| E["Trajectory Refiner<br/>Const-Vel Init + Temporal Self-Attn + Scene Cross-Attn"]
    D -->|Static points stay fixed| F["Cross-Window Voxel De-Duplication<br/>Mean-Pool Co-Located Tracks at Window Boundary"]
    E --> F
    F -->|Persistent 3D memory to next window| C
    F --> G["Full-Length Dense 3D Tracks<br/>Inverse Unvoxelization for Per-Pixel Export"]
```

### Key Designs

**1. 3D WAFT Feature Sampling: Replacing Memory-Prohibitive 4D Correlation Volumes**

Conventional trackers (such as RAFT, CoTracker, and SpatialTracker) rely on constructing and querying 4D correlation volumes between query features and dense video features, whose memory and compute scale poorly as query counts grow to dense all-frame point clouds. TrackEverything extends Warp-Aligned Feature Transforms (WAFT) to 3D point clouds: before each transformer iteration, every 3D point's current target-position estimate is projected onto the 2D feature map of the target frame using camera intrinsics and extrinsics, and bilinearly sampled to obtain a target appearance feature. This target feature is concatenated with the point's source feature (sampled once at its birth frame) and its latent point feature before entering self-attention.

Concatenating source and target features supplies an implicit template-matching signal without explicit correlation volumes. Under zero-velocity initialization in world space, camera projection already places static surfaces near their true 2D image locations, producing matched source and target features that keep static points stable; moving surfaces or misestimated points project onto background or shifted pixels, creating an appearance mismatch that drives the transformer to pull the 3D position toward the true surface. When ego-motion pushes a point outside the image frame, projected coordinates are clamped to an extended $[-2W, 2W] \times [-2H, 2H]$ canvas with boundary-replicate padding, whose resulting feature mismatch simultaneously cues the visibility head to predict occlusion or out-of-view status.

**2. Endpoint Refiner and Static/Dynamic Trajectory Refiner: Concentrating Dense Decoding on Moving Surfaces**

Most 3D surfaces in real-world scenes are stationary in world coordinates, and advancing a sliding window only requires knowing where each point lands at the window boundary so it can be handed off and de-duplicated. TrackEverything therefore factors within-window iterative refinement ($K$ iterations) into two sequential modules. First, the endpoint refiner operates over all active points: it enriches each point feature with four sinusoidal position embeddings (source 3D coordinate, current target 3D estimate, source frame index, and target frame index), runs multi-head self-attention across the full feature cloud, and decodes a 3D residual offset, a visibility logit, and a binary static/dynamic logit. During training, intermediate windows fix the target timestep to the window boundary $L-1$, whereas the final window samples the target timestep uniformly from $\{0, \dots, L-1\}$ to learn arbitrary-timestep flow.

Second, the trajectory refiner runs exclusively on points classified as dynamic, leaving static points stationary in world coordinates and avoiding wasteful $L$-frame decoding on static backgrounds. Each dynamic track is initialized via constant-velocity interpolation between its source and updated target positions, and constructs per-timestep tokens by concatenating the point's transformer feature, its source feature, and a bilinearly sampled 2D feature at the interpolated projection, alongside a `[cls]` summary token. The decoder alternates within-track temporal self-attention with cross-attention from the `[cls]` token to the full scene feature cloud. Because tracks do not attend to one another, training can decode a random subset of dynamic tracks while inference decodes all of them without distribution shift. Moreover, the binary classifier fails gracefully: a static point misclassified as dynamic merely incurs minor extra compute and outputs zero motion, while a missed dynamic point is re-evaluated in the next window.

**3. Cross-Window Voxel De-Duplication and Trajectory Reconstruction: Scaling with Unique Scene Geometry**

Even with sliding-window inference, carrying every prior point forward causes token counts to grow linearly with duration. While encoding can only voxelize within each single frame (to avoid merging distinct objects that occupy the same 3D region at different times), all active points at the end of a window have been tracked to the same target timestep $t_{\mathrm{tgt}} = L-1$. Invoking the physical constraint that two entities cannot occupy the same 3D position simultaneously, TrackEverything quantizes predicted boundary coordinates into integer lattice indices $\mathbf{k} = \lfloor \mathbf{x}/v \rfloor$ (default voxel size $v=0.02$) via sparse hashing—supporting unbounded, expanding scenes without spatial clipping—and merges co-located tokens across origin frames via mean-pooling before concatenating with newly observed points from the next window.

To release heavy 2D image feature maps immediately after each window without losing per-pixel tracking fidelity, streaming inference stores an integer point-to-voxel mapping array $\mathbf{p}$ and per-point spatial offset residuals $\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_{\lfloor \mathbf{x}_i/v \rfloor}$, while preserving the earliest birth timestep and initial coordinate via an argmin reduction over each merged cluster. Full-length dense trajectories for every original pixel are recovered by traversing the chained mappings in reverse and restoring the stored residuals:

$$\mathbf{X}_{\mathrm{orig}}(t) = \mathbf{X}_{\mathrm{vox}}[\mathbf{p}](t) + \mathbf{r}$$

Two practical extensions build on this mechanism: optional user-specified sparse queries $(t, x, y)$ are bilinearly sampled and processed identically to dense tokens while being excluded from voxel merging to preserve subpixel accuracy, and an optional static-only early merge (`voxelize_on_endpoints`) after endpoint iteration 0 prunes redundant static tokens before subsequent iterations, nearly doubling tracker throughput at zero accuracy cost.

### Loss & Training
TrackEverything has 61M total parameters: a frozen 20M DINOv3-small backbone and 41M trainable parameters (with transformer attention layers initialized from the last layers of DINOv2-small and the ViT Adapter and heads trained from scratch). Binary static/dynamic ground-truth labels are defined by whether the L2 diagonal of a trajectory's axis-aligned bounding box over the window, $\Delta_{\mathrm{motion}} = \|\max_t \mathbf{x}(t) - \min_t \mathbf{x}(t)\|_2$, exceeds $\tau_{\mathrm{dyn}} = 0.05$ in normalized scene units ($0.10$ for unnormalized synthetic clips).

The model is supervised on labeled points with an L2 coordinate loss plus cross-entropy losses for visibility, static/dynamic classification, and confidence:

$$\mathcal{L} = \mathcal{L}_{\mathrm{coord}} + \lambda_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}} + \lambda_{\mathrm{dyn}}\mathcal{L}_{\mathrm{dyn}} + \lambda_{\mathrm{conf}}\mathcal{L}_{\mathrm{conf}}$$

To train on long sequences without memory blow-up from backpropagation through time, recurrent states are detached at window boundaries while still supervising the 2D ViT Adapter end-to-end: full-sequence 2D features are wrapped in a detached leaf tensor $\mathbf{F}_{\mathrm{param}}$, gradients are accumulated window-by-window into $\mathbf{F}_{\mathrm{param}}.\mathrm{grad}$ (freeing intermediate activations immediately), and a single final backward pass through the scalar inner product $\langle \mathbf{F}_{\mathrm{param}}.\mathrm{grad}, \mathbf{F} \rangle$ updates the visual adapter. Training runs on 8 L40S-46GB GPUs (batch size 1 per GPU, learning rate $1\times 10^{-4}$) in two stages: 100k iterations on 32-frame clips followed by 300k iterations on a mix of 32- and 64-frame clips from Kubric, PointOdyssey (after programmatically fixing off-by-one camera extrinsics and corrupted visibility flags across 16 sequences), and Dynamic Replica.

## Key Experimental Results

### Main Results
Results on the official TAPVid-3D minival split (50 clips each from ADT, DriveTrack, and PStudio) across 48-frame short clips and full-length videos are summarized below ($\Omega$: unified VGGT-$\Omega$ geometry; `–`: native geometry; APD-P uses stricter depth-relative pixel thresholds than metric APD-M; D4RT is closed-source with 1B+ parameters and 48-frame only, excluded from open-source ranking):

| Paradigm | Method | Geo | 48f Avg APD-P | 48f Avg APD-M | Full ADT APD-P | Full DriveTrack APD-P | Full PStudio APD-P | Full Avg APD-P | Full Avg APD-M |
|----------|--------|-----|---------------|---------------|----------------|-----------------------|--------------------|----------------|----------------|
| Sparse | CoTracker3 | $\Omega$ | 34.1 | 72.8 | 34.5 | 27.4 | 27.1 | 29.7 | 72.1 |
| Sparse | SpatialTracker-v2 | $\Omega$ | 32.7 | 71.3 | 36.6 | 28.1 | 23.7 | 29.5 | 71.4 |
| Sparse | TAPIP-3D | $\Omega$ | 34.1 | 72.2 | 37.2 | 24.5 | 27.6 | 29.8 | 71.2 |
| First-Frame Dense | Any4D | $\Omega$ | 6.3 | 46.6 | N/A | N/A | N/A | N/A | N/A |
| First-Frame Dense | DeltaV2 | $\Omega$ | 34.4 | 73.0 | 34.7 | 27.3 | 27.7 | 29.9 | 70.7 |
| All-Frame Dense | D4RT (closed, 1B+) | – | 43.8 | – | N/A | N/A | N/A | N/A | N/A |
| All-Frame Dense | VDPM | – | 10.9 | 56.8 | N/A | N/A | N/A | N/A | N/A |
| All-Frame Dense | **TrackEverything (Ours)** | $\Omega$ | **34.7** | 72.6 | **40.0** | 26.5 | 27.2 | **31.2** | 72.0 |

On full-length 1000+ frame PointOdyssey sequences evaluated across all 10k+ labeled points, TrackEverything is the only baseline able to run, achieving 31.8 APD-P, 74.5 APD-M, and 91.2% static/dynamic accuracy (78.5% dynamic F1, 92.5% static F1). On 48-frame synthetic benchmarks with ground-truth geometry, TrackEverything reaches 85.2 APD-P on Dynamic Replica and 73.2 APD-P on PointOdyssey, outperforming DeltaV2 (67.3 and 33.2) by a wide margin.

### Ablation Study
Summary of architectural, static/dynamic decomposition, voxel-size (PointOdyssey), geometry-source (TAPVid-3D 48-frame), and inference acceleration ablations:

| Axis | Config | APD-P | Latency (s/fr) ↓ | Peak Mem ↓ | Note |
|------|--------|-------|------------------|------------|------|
| Components | Full model | 31.2 | 0.05 | 9.1 GB | full model ($L=16, v=0.02$) |
| Components | w/o 3D WAFT | 29.3 | – | – | -1.9 APD-P without projected feature sampling |
| Components | w/o iterative refinement | 26.4 | – | – | -4.8 APD-P without iterative updates |
| Decomposition | w/o static/dynamic cls | 31.2 | 0.24 | 22.4 GB | identical accuracy, 4.8× latency, 2.5× memory |
| Voxel size | no voxelization | – | – | OOM | runs out of memory without de-duplication |
| Voxel size | $v=0.005$ | 31.4 | 0.23 | 24.0 GB | finest voxels, highest compute and memory |
| Voxel size | $v=0.02$ (default) | 30.9 | 0.11 | 15.0 GB | retains peak accuracy while halving latency/memory |
| Voxel size | $v=0.10$ | 25.8 | 0.04 | 10.8 GB | coarse voxels merge distinct surfaces |
| Geometry source | TE + Pi3 / VGGT-$\Omega$ / Sensor | PStudio: 23.5 / 30.1 / 71.7 | – | – | zero-retraining gains; sensor geometry beats D4RT (49.6) |
| Acceleration | w/ early merge (full TAPVid-3D) | 31.3 | 23.1 FPS (tracker) | – | +0.1 APD-P, tracker speed jumps from 12.6 to 23.1 FPS |

### Key Findings
- **Decisive scaling over video length and query count**: On a single L40S-46GB GPU with 384 queries, Any4D hits OOM at 96 frames, SpatialTracker-v2 and DeltaV2-dense at ~200 frames, DeltaV2-sparse at ~500 frames, and CoTracker3 at ~600 frames; TrackEverything uniquely tracks every visible point across 900–1000+ frames under 30 GB of GPU memory. At 120 frames, its latency stays nearly flat with additional query points, becoming faster than DeltaV2-sparse past ~750 queries and faster than CoTracker3 past ~2,000 queries.
- **Static/dynamic decomposition yields pure efficiency gains**: The classifier achieves 93.1 F1 on Dynamic Replica and 92.5 F1 on PointOdyssey; routing all points through the trajectory decoder leaves APD-P unchanged (31.2) while multiplying latency by 4.8× and peak memory by 2.5×.
- **Modular geometry unlocks plug-and-play accuracy gains**: Without retraining, swapping Pi3 for VGGT-$\Omega$ improves APD-P by +6.6 on PStudio and +6.4 on ADT, and plugging in sensor geometry elevates PStudio to 71.7 APD-P—surpassing the 1B+ parameter closed-source D4RT (49.6) with ~20× fewer parameters.
- **Window-length trade-off**: $L=8$ and $L=16$ achieve virtually identical APD-P on TAPVid-3D (31.3 vs. 31.2), whereas $L=24$ drops to 29.8; $L=16$ is chosen as default because it trains 26% faster per step than $L=8$.

## Highlights & Insights
- **Physical exclusivity as a memory-compression principle**: Enforcing that two physical surfaces cannot occupy the same 3D voxel at the same window-boundary timestep shifts dense tracking complexity from $O(T)$ to $O(\text{unique scene geometry})$, while chained inverse unvoxelization with spatial residuals preserves per-pixel fidelity.
- **Endpoint-first decomposition aligns with real-world motion sparsity**: Predicting only boundary destinations and static/dynamic labels for all points provides everything needed for sliding-window handoff and de-duplication while focusing dense temporal decoding on the small moving subset (4.8× faster, 2.5× less memory).
- **Memory-efficient cross-window gradient flow**: Wrapping full-sequence 2D features in a detached leaf tensor, accumulating per-window gradients while freeing activations, and backpropagating once via an inner product lets the 2D visual adapter learn from long-horizon tracking without cross-window BPTT memory overhead—a clean recipe transferable to streaming 4D reconstruction and long-video spatial memory models.
- **Systematic PointOdyssey dataset cleanup**: Tracing training loss spikes back to off-by-one camera extrinsics and corrupted visibility flags across 16 PointOdyssey sequences (~25k frames) and releasing the programmatic repair pipeline provides durable value to the broader point-tracking community.

## Limitations & Future Work
- **Unbounded memory in perpetual open-world exploration**: While voxel de-duplication eliminates redundant re-observations of revisited surfaces, hour-long continuous exploration through novel environments will still accumulate new voxels over time; adding spatial cache eviction is a clear next step.
- **Coupling to external 3D geometry quality**: Although modular pointmap inputs enable sensor integration and zero-retraining upgrades, monocular performance remains bounded by the drift and accuracy of upstream geometry predictors such as VGGT-$\Omega$ or Pi3.
- **Irreversible mean-pooling at window boundaries**: Cross-window merging relies solely on spatial proximity of predicted endpoints; if tracking error pushes two distinct surfaces into the same voxel, mean-pooling permanently collapses them into one track that cannot be split later. Incorporating appearance-similarity gating or soft/reversible associations could mitigate accidental merges.
- **Modest model scale and synthetic-only training**: With 61M parameters trained on three synthetic datasets, performance on complex real-world non-rigid motion (such as DriveTrack) still has headroom from scaling capacity and incorporating pseudo-labeled real videos.

## Related Work & Insights
- **vs SpatialTracker-v2 / TAPIP-3D (Sparse 3D Tracking)**: Both leverage 3D feature clouds yet still retain full per-frame pixel grids and costly correlation/neighborhood operations, restricting them to sparse queries and causing OOM after a few hundred frames; TrackEverything tracks all visible points over 1000+ frames via voxel de-duplication and 3D WAFT while slightly leading on full-length TAPVid-3D average APD-P (31.2 vs. 29.5 / 29.8).
- **vs DeltaV2 / Any4D (First-Frame Dense Tracking)**: Both are restricted by design to points visible in the first frame and miss newly emerging objects, with Any4D running OOM at 96 frames; TrackEverything continuously incorporates newly revealed surfaces into world space and achieves higher full-length accuracy.
- **vs VDPM / D4RT (All-Frame Dense 3D Tracking)**: Both operate in pixel-space representations confined to 48–64 frame clips; TrackEverything beats open-source VDPM by over 20% APD-P on 48-frame clips, trails closed-source 1B+ D4RT on monocular 48-frame clips due to ~20× smaller size and synthetic-only training, yet surpasses D4RT when given sensor geometry and is the only all-frame dense tracker that scales to 1000+ frames.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly breaks the long-horizon vs. all-frame dense tracking trade-off by turning physical 3D exclusivity into cross-window voxel de-duplication alongside endpoint-first decomposition and 3D WAFT.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers short and full-length TAPVid-3D, 1000+ frame PointOdyssey scaling, query-count complexity curves, geometry-source swaps, throughput analysis, and unified re-evaluations of baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, coherent architecture exposition, and thorough appendices covering inverse unvoxelization, gradient flow, and dataset fixes.
- Value: ⭐⭐⭐⭐⭐ Makes single-GPU 1000+ frame dense 3D tracking practical for the first time, laying a strong dynamic 3D representation substrate for embodied policies, 3D VLMs, and world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations](../../AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations.md)
- [\[AAAI 2027\] PRISM: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations](../../AAAI2027/localization_slam/prism_prompt-queried_rotation-equivariant_representations_for_outdoor_point_clou.md)
- [\[ICLR 2027\] UniPose9D: Universal Category-Agnostic Object Pose Estimation](unipose9d_universal_category-agnostic_object_pose_estimation.md)
- [\[ICLR 2027\] UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching](ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc.md)
- [\[ICLR 2027\] Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery](hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery.md)

</div>

<!-- RELATED:END -->
