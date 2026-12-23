---
title: >-
  [Paper Note] Learning the 4D World through Point Trajectory Forecasting
description: >-
  [ICLR 2027][Video Generation][4D World Model] VPM jointly forecasts multi-view future videos and persistent 3D point trajectories, improving video fidelity, cross-view 3D consistency, and robot manipulation success.
tags:
  - ICLR 2027
  - Video Generation
  - 4D World Model
  - Multi-View Video Forecasting
  - 3D Point Trajectory Forecasting
date: 2026-12-19
content_hash: d1397016be5a913c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# Learning the 4D World through Point Trajectory Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2610.28594](https://arxiv.org/abs/2610.28594)  
**OpenReview**: [https://openreview.net/forum?id=bzRZfhhWFl](https://openreview.net/forum?id=bzRZfhhWFl)  
**Area**: Video Generation  
**Keywords**: 4D world model, multi-view video forecasting, 3D point trajectory forecasting, robot manipulation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/](https://en.papernotes.org/ICLR2027/video_generation/learning_the_4d_world_through_point_trajectory_forecasting/)  

## TL;DR
This paper introduces Video-Point Model (VPM), a camera-conditioned multi-view world model that jointly forecasts future videos from arbitrary viewpoints and persistent 3D trajectories of scene points, accompanied by VPM-Data and VP-WorldBench; explicit 3D point-motion supervision improves video fidelity, cross-view geometric consistency, and robot manipulation success across simulated and real-world benchmarks.

## Background & Motivation
World models anticipate scene evolution from past observations, and recent video foundation models (such as HunyuanVideo-1.5, Wan2.2, and Cosmos 3) and world-action models (such as DreamZero and X-WAM) generate visually convincing future clips and robot commands. However, visual plausibility alone does not ensure that forecasts from different cameras depict the same coherent 3D physical event. Although multi-view histories reveal scene structure and ongoing dynamics occluded in individual views, single-view generators synthesize each camera independently, while prior geometric auxiliary objectives (such as per-frame depth, pointmaps, or 2D point tracking) either lack persistent point identity across time or remain restricted to observed frames and 2D image planes.

The core tension is that reliable multi-view forecasting requires a unified 3D motion anchor that preserves physical identity across both viewpoints and future timesteps, whereas standard video denoising supervises only pixel appearance and per-frame geometry objectives regress 3D coordinates at each pixel without constraining where the same surface point moves next. Moreover, the community has lacked a large-scale training corpus and a real/simulated evaluation suite pairing synchronized multi-view videos with persistent 3D point tracks, camera geometry, and language instructions.

This paper addresses the gap by supervising future multi-view video generation alongside persistent 3D trajectories of points queried from observed frames, anchoring appearance changes in every camera to a shared description of 3D motion. **Core idea: extend the Cosmos 3 Mixture-of-Transformers backbone with camera-conditioned multi-view processing, attach an iterative 3D point trajectory forecasting head and a cross-view correspondence loss to intermediate generator features, and reuse the resulting 3D-aware representation for both multi-view video forecasting and joint robot action denoising.**

## Method

### Overall Architecture
Given posed multi-view video histories, camera intrinsics and extrinsics, and a language instruction, VPM builds on the Cosmos 3 Mixture-of-Transformers backbone (a frozen reasoner for instruction tokens and a rectified-flow generator for future video tokens) to jointly forecast future videos from arbitrary output viewpoints and persistent 3D point trajectories. For robot control, future action chunks are appended as an additional token modality in the same generator and denoised jointly with future videos.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view history + camera params + instruction"] --> B["Camera-Conditioned Multi-View Processing<br/>Plucker ray embeddings + 4D RoPE"]
    B --> C["Shared Cosmos 3 Generator Denoising<br/>clean history + noisy future video tokens"]
    C -->|Layer-18 Q/K features| D["3D Trajectory Head & Correspondence Supervision<br/>4D local correlation + iterative refiner + 3D lifting"]
    C -->|optional noisy action tokens| E["Joint Action Token Denoising Extension<br/>shared backbone with independent noise level"]
    C --> F["Future multi-view videos"]
    D --> G["Persistent 3D point trajectories"]
    E --> H["Robot action chunks"]
```

### Key Designs

**1. Camera-Conditioned Multi-View Processing: decoupling camera geometry from view identity in a shared token sequence**

To integrate complementary observations across cameras and forecast arbitrary target viewpoints, VPM packs latent video tokens from all cameras into one shared sequence on a common temporal grid. Directly reusing pretrained 3D RoPE causes tokens from different cameras at identical spatiotemporal coordinates to collide, while leaving the backbone unaware of relative camera geometry.

VPM injects camera conditioning along two complementary axes. For geometry, each video token's image region is mapped to its Plucker ray $r_i = (d_i, o_i \times d_i)$ in the fixed first-frame reference camera frame and encoded into a lightweight embedding $e_i$, which both shifts the hidden state additively and rotates attention queries and keys via per-head phases in every transformer layer:

$$h_i \leftarrow h_i + W e_i, \qquad q_i \leftarrow R(\psi(e_i)) q_i, \qquad k_i \leftarrow R(\psi(e_i)) k_i$$

For view identity, VPM extends 3D RoPE to 4D RoPE by adding a learnable view-axis frequency $\omega^{\text{view}}$ initialized to zero, preserving exact pretrained 3D positional encoding at initialization while adapting to variable numbers of camera streams. Because camera poses are treated as optional conditioning during training (e.g., provided for VPM-Data views but omitted for robot wrist cameras), VPM also forecasts cleanly without future camera parameters by inferring camera motion from history.

**2. 3D Trajectory Head & Correspondence Supervision: anchoring shared video features to persistent 3D motion**

Pixel-level denoising and per-frame depth or pointmap losses still suffer from cross-view drift and identity loss under large motion or occlusion. VPM extracts query and key feature grids from the 18th self-attention layer of the generator and injects 3D motion signals through both an explicit trajectory head and an implicit attention-level correspondence objective.

For each query point sampled in the observed history, the trajectory head computes 4D local correlations between the sampled source feature and key features around the current estimate in every view and latent timestep, then refines the estimates over $M=4$ iterations using a transformer with attention factorized over space, time, and views. At each timestep, it predicts per-view 2D coordinates, depth, and confidence, and unprojects them via known camera parameters into the fixed reference frame to form persistent 3D tracks. Because future-frame features come from partially denoised tokens during training, the head learns to predict motion from the generator's predictive representation. Its loss $L_{\text{track}}$ sums truncated Huber losses on 2D positions/displacements and log-depth plus binary cross-entropy on visibility-thresholded confidence, where truncation prevents unstable gradients from heavily noised steps.

To directly shape the attention features consumed by the head, VPM also formulates cross-view, cross-time correspondence as classification over target spatial cells on head-averaged normalized attention maps:

$$L_{\text{corr}} = -\frac{1}{|\Omega|} \sum_{(n, v_2, j) \in \Omega} \log C_{t_n, j}^{v_n, v_2}\!\left[u_n, u_{j,n}^{v_2}\right]$$

where $\Omega$ denotes visible ground-truth query-target pairs. This complements the trajectory head: even without $L_{\text{corr}}$, persistent 3D tracks outperform per-frame depth and pointmaps, and adding $L_{\text{corr}}$ further improves geometric consistency and FVD on dynamic scenes.

**3. Joint Action Token Denoising Extension: grounding robot policies in point-supervised 3D representations**

Low-dimensional robot action vectors provide sparse supervision that struggles to generalize across viewpoints and occlusions. Following Cosmos 3, VPM extends its generator to robot control by adding a future action sequence (9-dimensional unified action representation) as an extra token modality sharing the point-supervised backbone with video tokens.

Clean action tokens are corrupted with Gaussian noise at a noise level $\sigma_a$ sampled independently from the video noise level, and trained jointly with the forecasting objective in the final stage via a rectified-flow action loss $L_{\text{act}}$. The authors identify three reasons why point-trajectory supervision boosts manipulation success: robot surface tracks are derived from joint states via forward kinematics and thus ground action dynamics directly in multi-view 3D visual features; hundreds of surface points per timestep constrain the full future robot configuration much more densely than a single action vector; and object trajectories encode the intended physical outcome of the task. Even without action tokens, converting predicted 3D point trajectories into commands via inverse kinematics completes unseen real-robot tasks zero-shot.

**4. VPM-Data and VP-WorldBench: aligned multi-view visual and 3D trajectory corpus and benchmark**

To enable joint training and evaluation, the authors construct VPM-Data, containing 10,000 simulated multi-view clips (8,000 3-view tabletop manipulation episodes of a Fourier GR-1 T2 robot in Unreal Engine 5 and 2,000 4-view urban traffic/crowd clips), exporting RGB and geometry at the same simulation timestep with 256 surface points per object and 512 points on robot arms and hands propagated through occlusion via rigid transforms or barycentric coordinates.

VP-WorldBench provides 1,200 evaluation clips across simulated tabletop manipulation (including unseen kitchens), simulated urban dynamics (an unseen city split), real-world tabletop manipulation (100 2-view teleoperated episodes), and real-world indoor scenes (100 48-camera synchronized recordings with triangulated, depth-consistent 3D tracks). The simulation splits also include hard subsets where individual cameras lose sight of the target for at least 30 consecutive frames while at least one camera remains unobstructed, directly testing cross-view reasoning.

### Loss & Training
VPM follows a 12,000-iteration three-stage curriculum (freezing the reasoner throughout, using AdamW on 32 NVIDIA GH200 GPUs at 256-480px resolution, 1-16 history frames, and $N=512$ query points per clip):
- **Stage 1 (5,000 iters, lr=1e-4)**: Optimize the generator, Plucker camera embeddings, and 4D RoPE view frequencies using $L_{\text{FM}}$ across all multi-view video sources, including clips without trajectory labels.
- **Stage 2 (2,000 iters, lr=1e-4)**: Freeze the generator backbone and warm up only the trajectory head and view frequencies with $L_{\text{track}} = L_{\text{seq}} + L_{\text{depth}} + L_{\text{conf}}$ so random head gradients do not corrupt pretrained video features.
- **Stage 3 (5,000 iters, lr=2e-5)**: Jointly fine-tune the generator and trajectory head with $L_{\text{forecast}} = L_{\text{FM}} + 0.01 L_{\text{track}} + 0.01 L_{\text{corr}}$, adding $0.1 L_{\text{act}}$ on action-annotated interactions for the action-enabled variant.

## Key Experimental Results

### Main Results
For fair comparison, the primary evaluation withholds future camera parameters from all models (requiring camera motion inference from history) and measures video fidelity (FVD, PSNR) and cross-view geometric consistency (MEt3R and MVTracker-extracted $\delta^{\text{3D}}_{\text{avg}}$) over 64 predicted frames at 480p:

| Dataset / Split | Metric | VPM (V+T) | VPM (V) | Cosmos3-Nano | HV-1.5 | Gain vs. VPM (V) |
|---|---|---|---|---|---|---|
| VP-WorldBench Sim Robot (500) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **67.35** / **50.05** | 78.52 / 43.62 | 104.74 / 39.03 | 98.34 / 41.62 | -11.17 / +6.43 |
| VP-WorldBench Sim General (500) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **81.92** / **36.80** | 101.37 / 28.71 | 167.02 / 22.12 | 115.63 / 23.10 | -19.45 / +8.09 |
| VP-WorldBench Real Robot (100) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **255.19** / **64.75** | 296.83 / 50.83 | 326.11 / 41.50 | 426.76 / 36.17 | -41.64 / +13.92 |
| VP-WorldBench Real General (100) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **56.48** / **33.92** | 62.85 / 26.54 | 66.24 / 20.47 | 105.83 / 21.35 | -6.37 / +7.38 |
| ReCamMaster (100, Zero-shot) | FVD ↓ / PSNR ↑ | **79.63** / **17.06** | 103.12 / 15.09 | 125.70 / 13.99 | 183.48 / 14.03 | -23.49 / +1.97 |
| CMU Panoptic (100, Zero-shot) | FVD ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **128.64** / **42.03** | 150.63 / 34.72 | 162.36 / 30.12 | 352.15 / 31.67 | -21.99 / +7.31 |
| RoboCasa Kitchen (Zero-shot) | MEt3R ↓ / $\delta^{\text{3D}}_{\text{avg}}$ ↑ | **0.020** / **53.70** | 0.033 / 46.94 | - | - | -0.013 / +6.76 |

Robot manipulation task success rates (%, 3-view simulation benchmarks + real-world Franka Research 3 trained on an 89K DROID subset, 24 trials per task):

| Method | LIBERO | LIBERO-Plus | RoboCasa | Real PnP Banana | Real PnP Cup | Real PnP Cube |
|---|---|---|---|---|---|---|
| $\pi_{0.5}$ (VLA) | 96.8 | 68.0 | 62.1 | 41.7 | 47.9 | 12.5 |
| Cosmos3-Nano (WAM) | 96.8 | 81.6 | 72.0 | 50.0 | 54.2 | 41.7 |
| DreamZero (Wan2.1-14B) | - | - | - | 54.2 | 68.8 | 45.8 |
| VPM (V+A) | 96.8 | 82.0 | 73.4 | 58.3 | 64.6 | 43.8 |
| **VPM (V+T+A)** | **97.2** | **84.6** | **76.2** | **79.2** | **70.8** | **54.2** |

### Ablation Study
Controlled ablations on VP-WorldBench under the same training budget compare modality combinations, per-frame geometry versus persistent 3D trajectories, and curriculum stages:

| Config | Sim Robot FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | Sim General FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | Real Robot FVD↓ / $\delta^{\text{3D}}_{\text{avg}}$↑ | Note |
|---|---|---|---|---|
| Video-only VPM (V) | 78.52 / 43.62 | 101.37 / 28.71 | 296.83 / 50.83 | multi-view baseline without track/action loss |
| + Per-frame depth (no temporal ID) | 77.07 / 45.21 | 100.02 / 29.88 | 285.13 / 53.73 | recovers only 19% of full FVD gain |
| + Per-frame pointmap (no temporal ID) | 75.48 / 44.90 | 99.35 / 29.69 | 281.67 / 54.50 | recovers only 28% of full FVD gain |
| + Action loss VPM (V+A) | 74.29 / 44.27 | 98.08 / 30.20 | 291.05 / 53.21 | modest improvement from actions alone |
| + 3D track w/o $L_{\text{corr}}$ | 69.88 / 48.54 | 85.73 / 31.54 | 271.01 / 59.94 | temporal point identity drives major jump |
| Full VPM (V+T) | 67.35 / 50.05 | 81.92 / 36.80 | 255.19 / 64.75 | $L_{\text{corr}}$ adds further 3D consistency |
| Full 3-modality VPM (V+T+A) | **58.97** / **53.14** | **71.23** / **38.57** | **234.59** / **66.94** | tracks and actions are complementary |
| w/o Stage 2 warm-up (12K iters) | 77.50 / 39.51 | 99.81 / 29.38 | 292.53 / 49.77 | sharpest drop; uninitialized head harms backbone |

### Key Findings
- **Persistent temporal identity drives the geometric gain**: Per-frame depth and pointmaps recover only 19% and 28% of VPM (V+T)'s FVD improvement, whereas linking points across frames yields large jumps even without $L_{\text{corr}}$, especially on dynamic and occluded splits.
- **Complementary camera conditioning components**: Removing all camera conditioning spikes Sim General FVD from 81.92 to 140.06; additive Plucker embeddings account for the largest FVD reduction, while per-head Q/K camera rotations notably boost Real Robot $\delta^{\text{3D}}_{\text{avg}}$ (59.00 to 64.75).
- **Layer depth and warm-up sensitivity**: Reading features from generator layer 18 outperforms shallower (layer 6) and deeper (layer 24) layers, and skipping Stage 2 trajectory-head warm-up causes the largest drop across all splits (Real Robot $\delta^{\text{3D}}_{\text{avg}}$ falls from 64.75 to 49.77).
- **Refiner iterations and cross-view attention**: Performance saturates at $M=4$ refinement iterations ($M=8$ changes metrics by <1 at double the head cost), and removing cross-view attention from the refiner hurts more than removing spatial or temporal attention.

## Highlights & Insights
- **Supervision shift from per-frame geometry to persistent 3D tracks**: Controlled comparisons cleanly show that supervising where each identifiable surface point moves over time constrains multi-view video synthesis far more effectively than static per-frame depth or pointmaps.
- **Dual-path geometric backpropagation**: Combining an iterative 3D trajectory head with direct correspondence cross-entropy on native generator attention maps internalizes cross-view 3D matching into the diffusion backbone with minimal architectural overhead.
- **3D trajectories as a bridge between vision and control**: Dense 3D tracks align multi-view appearance with robot kinematics and object goals, raising real-robot PnP Banana success from 58.3% to 79.2% and even enabling zero-shot inverse-kinematics rollouts without action tokens—an approach readily transferable to other VLA and world-action architectures.

## Limitations & Future Work
- **Sparse scene coverage and rigid/skeletal assumptions**: Current trajectory labels cover only the robot and annotated objects rather than the full background, and skeletal annotations omit independent non-rigid motion such as cloth and hair.
- **Calibration requirement and multi-view scaling cost**: Inference assumes known camera intrinsics and observed poses, and packing all camera streams into one shared token sequence causes compute to scale poorly with large camera counts.
- **Future directions**: Scaling trajectory supervision from unlabeled real-world multi-view videos, extending tracks to dense non-rigid content, relaxing camera calibration assumptions via pose-free geometry, and introducing sparse cross-view attention to lower multi-view compute.

## Related Work & Insights
- **vs MVTrack4Gen / Track4Gen**: Those methods use 2D or multi-view tracking to supervise observed-frame novel-view or single-view generation; VPM forecasts beyond observed frames, lifts supervision to metric 3D, and extends the same representation to robot action learning.
- **vs Robot4DGen / X-WAM**: Both pair multi-view RGB forecasting with per-frame pointmaps or depth; VPM preserves persistent point identity across views and time, surpassing them on RoboCasa Kitchen in both multi-view consistency (MEt3R 0.020 vs. 0.025/0.042) and 3D motion accuracy.
- **vs Cosmos 3 / DreamZero**: Compared with single-view or unconditioned multi-view world-action models, VPM adds camera-conditioned multi-view fusion and 3D point-motion supervision on the same Cosmos3-Nano backbone, outperforming them across simulated and real-world manipulation tasks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies persistent 3D point trajectory forecasting with camera-conditioned multi-view video generation and robot action denoising.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across custom sim/real benchmarks, three zero-shot 4D datasets, simulated/real robot manipulation, and rigorous per-frame geometry and component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clear mathematical exposition, and transparent reporting of implementation details and limitations.
- Value: ⭐⭐⭐⭐⭐ Contributes both a generalizable geometric supervision paradigm and paired multi-view 4D datasets/benchmarks (VPM-Data and VP-WorldBench) valuable for 4D world modeling and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] FlexTraj: Image-to-Video Generation with Flexible Point Trajectory Control](../../CVPR2026/video_generation/flextraj_image-to-video_generation_with_flexible_point_trajectory_control.md)
- [\[NeurIPS 2026\] OpenCoF: Learning to Reason Through Video Generation](../../NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation.md)
- [\[AAAI 2027\] VibeFlow: Versatile Video Chroma-Lux Editing through Self-Supervised Learning](../../AAAI2027/video_generation/vibeflow_versatile_video_chroma-lux_editing_through_self-supervised_learning.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)
- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)

</div>

<!-- RELATED:END -->
