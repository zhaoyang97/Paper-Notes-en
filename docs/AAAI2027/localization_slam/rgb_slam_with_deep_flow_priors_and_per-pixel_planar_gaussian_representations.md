---
title: >-
  [Paper Note] RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations
description: >-
  [AAAI 2027][3D Vision][Monocular SLAM] A pretrained flow prior guides camera tracking, while per-pixel planar Gaussians improve rendering PSNR across the five reported benchmarks.
tags:
  - AAAI 2027
  - 3D Vision
  - Monocular SLAM
  - Optical Flow Prior
  - Planar Gaussians
content_hash: 2990ed026edeff8f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations/) for clean math rendering, diagrams, and cross-venue search.

# RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.11255](https://arxiv.org/abs/2612.11255)  
**Code**: [https://machineperceptionlab.github.io/FlowPlanar-SLAM-Project](https://machineperceptionlab.github.io/FlowPlanar-SLAM-Project)  
**Area**: Geometric Matching & Localization  
**Keywords**: monocular SLAM, optical flow prior, bundle adjustment, planar Gaussians, view synthesis  
**Web**: [https://en.papernotes.org/AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations/](https://en.papernotes.org/AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations/)  

## TL;DR

The method uses an optical flow prior to track cameras from monocular RGB video and per-pixel planar Gaussians to build the map; it beats the tabulated RGB baselines in rendering PSNR across all five benchmarks, but not consistently in trajectory accuracy.

## Background & Motivation

Monocular simultaneous localization and mapping (SLAM) dispenses with the depth sensor, but must recover geometry from camera motion and cross-frame correspondences. Feeding a single-image depth prior into the mapper does not guarantee shared geometry: adjacent views can have different scale and shift errors, so plausible depth predictions may disagree when placed in the same coordinate system. For methods such as NICER-SLAM and GlORIE-SLAM, maintaining cross-view consistency while using these predictions is a central difficulty.

Map organization creates a separate bottleneck. Gaussian SLAM systems such as MonoGS and DROID-Splat maintain a global Gaussian map. Under fixed GPU memory and a limited iteration budget per frame, scene extent and local detail compete for the same resources. In a continuous video, a few nearby views can often constrain a local surface. If local map blocks are fit independently, those views can still constrain geometry without bringing the entire scene's primitives into the optimizer.

The paper separates the two jobs: tracking makes poses and depths consistent across frames, while mapping fits appearance near that estimated geometry. **Core idea: use pretrained optical flow to supply cross-frame correspondences for bundle adjustment, then anchor per-pixel planar Gaussians to rays using the tracked depth, so continuous localization and local mapping share geometry without requiring global Gaussian optimization.**

## Method

### Overall Architecture

The system estimates per-frame camera poses, depth maps, and a frame-indexed Gaussian map from a monocular RGB sequence. Flow-Guided Bundle Adjustment supplies correspondence constraints, and Two-Thread Tracking divides the optimization between keyframes and regular frames; Per-Pixel Planar Gaussians take the tracking outputs, and Local Multi-View Mapping fits each frame's primitives. Query views are rendered from the resulting local maps. Dashed arrows denote reference signals from the sequence used during mapping, not additional depth-sensor inputs or offline training labels.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Monocular RGB sequence"] --> B["Flow-Guided<br/>Bundle Adjustment"]
    B --> C["Two-Thread Tracking"]
    C --> O["Pose trajectory and depth maps"]
    C -->|Pose and initial depth| D["Per-Pixel Planar Gaussians"]
    D --> E["Local Multi-View Mapping"]
    C -. Neighboring poses and depth .-> E
    A -. Current and neighboring RGB .-> E
    E --> F["Frame-specific map and query views"]
```

### Key Designs

**1. Flow-Guided Bundle Adjustment: constrain geometry with correspondence corrections**

The network does not directly regress the final pose or depth. For a directed edge in the frame graph, the tracker back-projects a source pixel using the current source depth, then uses both camera poses to project the 3D point into the target frame. The pretrained DROID-SLAM feature encoder provides features for RAFT-style correlations. The pretrained DROID-SLAM update network reads correlation features around the coarse correspondence and predicts a pixel displacement and a confidence weight. Bundle adjustment (BA) jointly updates depth and pose to move the reprojection toward the corrected correspondence, downweighting low-confidence observations.

Because source depth changes where a pixel projects, corrections in several nearby views can constrain the same depth estimate. The network supplies correspondences rather than assigning each image its own depth coordinates. Correspondence targets and geometric estimates are updated alternately: as the coarse projection improves, subsequent corrections can change. Multi-view constraints do not remove the monocular system's global scale ambiguity.

**2. Two-Thread Tracking: reserve global optimization for keyframes**

The keyframe thread connects views with overlapping fields of view within a temporal radius of 5 and applies local BA to their poses and depths. The supplement specifies that periodic global BA refines up to 150 recent keyframes every 8 front-end steps and runs once over all keyframes after tracking. Keyframe selection uses an inter-frame flow distance with a default threshold of 4.0.

The regular-frame thread starts slightly later. It uses the same objective on a local graph of consecutive regular frames and neighboring keyframes, but holds keyframe poses and depths fixed. The default window contains 8 regular frames. This recovers a pose for each frame without including all frames in global BA; regular-frame tracking buffers can be discarded after the handoff to mapping. The trade-off is that later global keyframe corrections do not reach regular frames or Gaussians that have already been output.

**3. Per-Pixel Planar Gaussians: move each center only along its anchor ray**

Each mapping pixel is assigned a thin planar Gaussian. With tracked depth $D_i$, its center is determined by the camera pose and depth $D_i + \beta_i$ along the pixel ray, where $\beta_i$ is a learnable per-pixel offset. A primitive can thus correct its initial depth along the line of sight but cannot leave the ray to fit a different pixel. Instead of learning a free 3D center and an out-of-plane scale, the representation uses a scalar for the center's degree of freedom and retains two nonzero in-plane scales.

Missing depth is inpainted from neighboring pixels. The supplement initializes both in-plane scales to $r = D/f$, where $f$ is the focal length, and optimizes them independently thereafter. Rotation is represented by a unit quaternion, the degree-zero spherical-harmonic color is initialized from the RGB pixel, and initial opacity is 0.5. Grouping primitives by frame lets a scene store many of them without requiring all of them to reside on the GPU during a local optimization.

**4. Local Multi-View Mapping: constrain each local map using neighboring frames**

To optimize one set of primitives, the mapper fixes the poses delivered by tracking and splats the current frame's Gaussians into that frame and the previous two frames. Each target view provides RGB and depth comparisons; depth error is evaluated only where the Gaussian set covers the view. Parallax in the neighboring frames makes it harder for incorrectly placed primitives to match the targets merely by reproducing the current frame's colors. The learnable primitives differ by frame, so the sets can be optimized in parallel even when their reference views overlap.

Query rendering does not merge all primitives into a single global set for further optimization. The supplement first selects mapping frames whose frustums overlap the query frustum, then renders color and depth independently from each Gaussian set. At each pixel, the color comes from the nearest rendering that covers it. This handles occlusion between local maps without explicitly resolving disagreements in their geometry.

### A Worked Example

Consider an indoor video moving from a doorway into an office. The keyframe thread first corrects reprojections of the doorframe in nearby keyframes. The regular-frame thread then uses tracked keyframes on either side as anchors for the intervening frames. The mapper places a Gaussian on each mapping pixel ray: if the doorframe looks correct in the current view but its edges shift when splatted into the previous two frames, the ray offset can adjust its depth using those neighboring views.

When a query camera sees both the doorway and the office, two local sets can cover the same pixel. Compositing takes the nearer candidate's color instead of globally refitting the two sets. This example illustrates the data flow, not a separate empirical result.

### Loss & Training

The paper reuses a pretrained optical flow network; the following is the runtime objective for a set of primitives, not a recipe for training a new flow model. Following Eq. (3), $V_i$ is the mapping frame and $N(V_i)$ contains its two preceding neighbors.

$$
\min_{G_i,\beta_i}\sum_{V_m\in\{V_i\}\cup N(V_i)}\left(0.8 L_V^m + 0.2 L_S^m + L_D^m\right).
$$

$L_V^m$ is RGB L1, $L_S^m$ is the SSIM loss, and $L_D^m$ is depth L1 masked by primitive coverage. The reference depth comes from tracking. The default is 100 iterations per mapping frame, with at least 40% allocated to the current view. The main configuration does not feed rendered depth back into tracking; Table 7 tests that feedback separately.

## Key Experimental Results

### Main Results

The numbers come from main-text Tables 1–3. The best RGB-input baseline is selected separately for each metric from the corresponding table, so the rendering and tracking baselines need not be the same. The paper reports averages over five runs; tracking is evaluated on every frame and rendering on every fifth frame. ATE RMSE is the root mean square absolute trajectory error, measured in meters for KITTI and centimeters elsewhere. The supplement uses only the first 250 frames of each ScanNet++ sequence.

| Dataset | Ours PSNR ↑ (dB) | Best tabulated RGB baseline PSNR ↑ (dB) | Ours ATE RMSE ↓ | Best tabulated RGB baseline ATE RMSE ↓ |
|---|---:|---|---:|---|
| Replica | 43.85 | 39.47 (DROID-Splat) | 0.28 cm | 0.28 cm (DROID-Splat) |
| TUM-RGBD | 35.67 | 28.00 (DROID-Splat) | 1.1 cm | 1.1 cm (tie, including DROID-Splat) |
| ScanNet | 36.69 | 29.48 (Splat-SLAM) | 7.0 cm | 7.3 cm (DROID-Splat) |
| ScanNet++ | 35.86 | 28.10 (DROID-Splat) | 1.3 cm | 1.3 cm (DROID-Splat) |
| KITTI | 29.30 | 20.24 (DROID-Splat) | 18.05 m | 19.74 m (DROID-Splat) |

On ScanNet, the method achieves an ATE RMSE of 7.0 cm versus 7.3 cm for DROID-Splat; on three other benchmarks it only ties the best RGB baseline at the reported precision. On TUM-RGBD, rendering PSNR is 7.67 dB higher than the best RGB baseline in the same table. Not every rendering metric improves: on ScanNet, for example, SSIM is 0.988 versus DROID-Splat's 0.999.

### Ablation Study

The table summarizes the TUM-RGBD ablations in main-text Tables 4 and 7. The first five rows vary the map representation; the last three vary tracking. The metrics differ, so effect sizes are not comparable across the two groups.

| Config | Metric | Note |
|---|---|---|
| Unconstrained ellipsoid Gaussians | PSNR 22.63 dB | No per-pixel ray constraint |
| Per-pixel ellipsoid Gaussians, no offset | PSNR 28.19 dB | Fixed depth on the ray |
| Per-pixel ellipsoid Gaussians, with offset | PSNR 31.16 dB | Can move along the ray |
| Per-pixel planar Gaussians, no offset | PSNR 33.59 dB | Planar primitives at the initial depth |
| Per-pixel planar Gaussians, with offset | PSNR 35.67 dB | Full mapping configuration |
| No flow correction | ATE RMSE 92.9 cm | Omits the prior's correspondence correction |
| Rendered depth feedback | ATE RMSE 1.2 cm | Initializes tracking from rendered map depth |
| Full tracking | ATE RMSE 1.1 cm | Keeps flow correction without rendered depth feedback |

### Key Findings

- With planar primitives, allowing a ray offset raises PSNR by 2.08 dB. At fixed depth, replacing ellipsoids with planar primitives raises PSNR by 5.40 dB. These are pairwise differences, not evidence that the gains are additive.
- When main-text Table 6 reduces pixel coverage from 100% to 25%, PSNR falls from 35.67 to 26.39 dB and LPIPS rises from 0.019 to 0.235. Peak GPU memory for optimization and final map size are therefore separate budgets.
- On Replica, main-text Table 5 reports tracking, mapping, and end-to-end rates of 20.52, 2.90, and 2.72 FPS on one GPU versus 22.41, 19.50, and 7.23 FPS on 8 GPUs. Both configurations learn 92.2M primitives; the learnable subsets are 0.23M and 1.84M, and the reported peak GPU memory values are 13.7 and 17.5 GiB. Mapping FPS is not end-to-end throughput.
- The supplement's Table 8 gives a rendered depth L1 of 6.89 cm on Replica, worse than Splat-SLAM's 2.41 cm and DROID-Splat's 3.33 cm. This metric uses a per-frame fitted scale and shift. Better appearance does not establish better depth or recovery of metric scale.

## Highlights & Insights

- Optical flow updates target correspondences, while BA updates the 3D state. These are distinct, inspectable quantities. Table 7 shows that correspondence correction is central to this tracker, but does not support additional gains from rendered depth feedback.
- Ray anchoring reduces both center storage and freedom of movement; the main text reports 21.4% less parameter storage per primitive than vanilla 3DGS. More importantly, grouping by frame controls which primitives need to reside on the GPU during optimization rather than limiting the whole scene to a small map.
- The two frame graphs reserve long-range refinement for keyframes and use local solves for frame-by-frame coverage. For another dense mapper, the useful extension would be to design a way to propagate late pose corrections to local maps, not simply copy the threading structure.

## Limitations & Future Work

- The supplement explicitly states that there is no place recognition or explicit loop closure. Windowed global BA can correct some small loops, but drift can accumulate on long trajectories. Applying pose corrections to existing local maps is proposed future work, not a validated component.
- The method targets static scenes. Many moving objects, low light, or adverse weather can make most flow correspondences unreliable. A single planar primitive per ray can also yield novel-view artifacts around thin structures or pixels mixing foreground and background.
- Reduced GPU memory does not stop disk use from growing with sequence length. Future comparisons could test longer-range cross-frame constraints and merging local maps, reporting their effects on depth, disk storage, and end-to-end latency together.

## Related Work & Insights

- **vs DROID-SLAM**: The method reuses its pretrained features and update network. The change is to solve regular frames separately with keyframe anchors and pass tracked depth to Gaussian mapping, not to propose a new optical flow network.
- **vs DROID-Splat**: It also combines SLAM and Gaussian Splatting, but uses a global Gaussian map. Frame-specific fitting improves this paper's rendering PSNR, while the aligned depth L1 on Replica illustrates the value of retaining broader cross-view constraints.
- **vs VTGS-SLAM**: Both organize primitives by view. This method does not take sensor depth as input and ties each planar primitive to a pixel ray, directly linking depth initialization to position optimization.

## Rating

- Novelty: 4/5. The optical flow prior is reused, but the combination of two-thread tracking and per-pixel ray constraints is distinctive.
- Experimental Thoroughness: 4/5. Five benchmarks and separate tracking and mapping ablations are provided; comparisons for long loops and cross-frame map correction are missing.
- Writing Quality: 4/5. The method and tables are clear, but details on query-view compositing and drift are in the supplement.
- Value: 4/5. The paper shows how to scale map capacity in dense monocular SLAM and where appearance and depth metrics diverge.
