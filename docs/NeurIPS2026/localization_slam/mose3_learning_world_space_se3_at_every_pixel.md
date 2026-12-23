---
title: >-
  [Paper Note] MoSE3: Learning World-Space SE(3) at Every Pixel
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][3D Vision][SE(3) Motion Estimation] MoSE3 decomposes monocular per-pixel world-space SE(3) motion estimation into 3D point tracking and continuous rigidity embeddings solved via differentiable closed-form weighted Horn fitting.
tags:
  - NeurIPS 2026
  - 3D Vision
  - SE(3) Motion Estimation
  - 3D Point Tracking
  - Articulated Objects
date: 2026-10-30
content_hash: 763b60429279f9f4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/localization_slam/mose3_learning_world_space_se3_at_every_pixel/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/localization_slam/mose3_learning_world_space_se3_at_every_pixel/) for clean math rendering, diagrams, and cross-venue search.

# MoSE3: Learning World-Space SE(3) at Every Pixel

**Conference**: NeurIPS 2026  
**arXiv**: [2610.03716](https://arxiv.org/abs/2610.03716)  
**Code**: [https://mose3-tracker.github.io](https://mose3-tracker.github.io)  
**Area**: Geometric Matching & Localization  
**Keywords**: SE(3) motion estimation, 3D point tracking, rigidity embeddings, world coordinates, articulated objects  
**Web**: [https://en.papernotes.org/NeurIPS2026/localization_slam/mose3_learning_world_space_se3_at_every_pixel/](https://en.papernotes.org/NeurIPS2026/localization_slam/mose3_learning_world_space_se3_at_every_pixel/)  

## TL;DR
MoSE3 is the first feed-forward model predicting per-pixel world-space 6-DoF rigid transforms from monocular RGB video by decomposing SE(3) motion into 3D point tracks and rigidity embeddings linked via differentiable weighted Horn fitting, trained on the new articulated benchmark Art-Kubric to achieve SOTA motion and tracking accuracy.

## Background & Motivation
Understanding dynamic 3D motion from monocular video is fundamental for computer vision, robotics manipulation, and embodied physical reasoning. In recent years, dynamic scene motion estimation has progressed from 2D optical flow and long-range 2D point tracking to long-range 3D point tracking powered by geometric foundation models. However, contemporary dense 3D point trackers remain fundamentally low-level: each trajectory is merely a 3-DoF translation curve per pixel. They capture where points translate over time, but completely discard the underlying 3D rotations of moving parts and cannot identify which pixels move together as a single rigid body. Downstream systems such as a robot attempting to open an articulated cabinet door require joint rotation axes and hinge angles rather than an unstructured cloud of millions of point trajectories.

Directly regressing dense world-space SE(3) motion from in-the-wild monocular video faces formidable technical barriers. First, 3D rotations reside on a non-Euclidean curved manifold that causes severe optimization instability and poor generalization under direct neural regression. Second, scene-level ground-truth annotations for long-range 6-DoF motion are exceptionally scarce: existing synthetic tracking datasets are predominantly restricted to single rigid bodies or unsegmented skinned humans without articulated multi-body interactions. Prior SE(3) estimation approaches either require known CAD models, rely on depth/stereo sensors, assume category-specific parametric meshes, or depend on computationally expensive per-video test-time optimization.

MoSE3 tackles these challenges by decomposing SE(3) prediction into two intermediate representations that are significantly easier to supervise and generalize: dense 3D point tracks and continuous rigidity embeddings, from which SE(3) transformations are solved in closed form through differentiable weighted Procrustes alignment. **Core idea: decompose monocular per-pixel world-space SE(3) motion estimation into dense 3D point tracks and per-pixel rigidity embeddings, recovering 6-DoF transforms analytically via a differentiable weighted Horn fit so that scarce SE(3) supervision end-to-end optimizes both tracking coherence and rigid body grouping.**

## Method

### Overall Architecture
Given a monocular RGB video and query frame $q$, MoSE3 estimates the world-frame rigid transform of the scene point at each query pixel to each target frame, not the pose of the target-frame camera. Geometry-guided tracking reads features from frozen $\pi^3$, and decoupled prediction heads output point tracks, visibility, and rigidity embeddings. Once the tracks are in world coordinates, a weighted Horn fit uses the query-frame embeddings to decide which points to align together, yielding a rotation and translation for each query pixel.

Solid arrows show the forward computation and the optional object/part-level evaluation path. The dashed arrow shows pose supervision computed from the fit only during training; visibility is supervised separately and does not provide the fitting weights in Eq. (2).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Monocular RGB video"] --> B["Frozen π³ geometry branch"]
    A --> C["Geometry-guided tracking"]
    B -->|Geometry features| C
    C --> D["Decoupled prediction heads<br/>Tracks, visibility, rigidity embeddings"]
    Q["Query-frame index"] -->|Conditions the tracking head only| D
    B -->|Pointmaps and camera poses| E["Tracks in world coordinates"]
    D -->|Query-conditioned tracks| E
    E --> F["Weighted Horn fit"]
    D -->|Query-frame embeddings| F
    F --> G["Per-pixel rigid transforms"]
    D -->|Cluster embeddings| H["Object or part-level refit"]
    E -->|World-frame tracks| H
    G -.-> J["Training only: pose loss"]
```

### Key Designs

**1. Geometry-guided tracking: learning motion without changing pretrained geometry**

The model reuses the $\pi^3$ image encoder and the first few decoder layers before forking into a frozen geometry branch and a trainable tracking branch. After the fork, each tracking layer uses tracking tokens as queries and reads both tracking and geometry tokens as keys and values. This lets the tracking branch refer to target-frame surface geometry when locating a track. The frozen branch still supplies camera poses and the pointmaps used to fit focal lengths.

**2. Decoupled prediction heads: separating where points go from which points move together**

The point-tracking head alternates frame-wise and global self-attention and uses adaptive layer normalization (AdaLN) to distinguish the query frame from other frames. For each query pixel it predicts normalized image coordinates, signed depth, and visibility in each target frame. The focal length first lifts the coordinates and depth into that frame's camera coordinates; the camera-to-world pose then maps them into world coordinates. The 3D training losses use ground-truth focal lengths.

The rigidity-embedding head is not conditioned on the query and produces unit-length vectors on each frame's own image grid. Tracks and visibility are therefore indexed by query pixels, whereas embeddings are indexed by pixels of their own frame. With normalization, the embedding inner product is cosine similarity: it measures how similarly two points move, not whether they belong to the same semantic instance.

**3. Weighted Horn fit: recovering rotation and translation from multiple softly weighted points**

A single track gives the displacement of one point, not the 3D rotation of its part. For query pixel $\mathbf{u}$, the model samples reference pixels $\mathcal{G}$ on the same query frame and applies a temperature-scaled softmax to query-frame embedding cosine similarities to obtain $w(\mathbf{u},\mathbf{v})$. For each target frame it uses the tracks of those same reference pixels to form corresponding world-space point pairs and solves:

$$
\mathbf{T}_{q\to i}(\mathbf{u})=\arg\min_{\hat{\mathbf{T}}\in\mathrm{SE}(3)}\sum_{\mathbf{v}\in\mathcal{G}}w(\mathbf{u},\mathbf{v})\left\|\hat{\mathbf{T}}\cdot\mathbf{X}^{w}_{q}(\mathbf{v})-\mathbf{X}^{w}_{i}(\mathbf{v})\right\|_2^2.
$$

Horn's method solves this weighted alignment in closed form without a hard partition. The fit is differentiable, so transform errors can update both tracks and embeddings. Object/part-level evaluation takes a separate path: HDBSCAN clusters the rigidity embeddings, a single transform per frame is refit for each cluster, and mask IoU matches clusters to ground-truth parts. The dense per-pixel fit does not depend on this clustering step.

### Loss & Training
The losses are optimized jointly throughout training; only the learning-rate schedule changes across the three phases. The tracking loss covers L1 error in normalized image coordinates, inverse-depth-weighted L1 error in scale-aligned depth, query-frame surface-gradient error, and temporal displacement error. A separate binary cross-entropy loss supervises visibility on valid annotated tracks.

Two soft affinity targets supervise the rigidity embeddings and can both apply to the same clip. With pose labels, affinity decays exponentially with the maximum over the clip of the sum of squared, bandwidth-normalized rotation geodesic angle and translation distance. Translation is measured in the original metric world coordinates before normalization by its bandwidth. The track-only target uses the range of distances between two scene-normalized points across at least two jointly valid frames: a larger range means lower affinity. Cross-frame embeddings are read at visible positions, whereas track validity determines which frames contribute to the distance range. Both targets are normalized row-wise and compared with predicted similarity distributions using KL divergence, excluding self-pairs and rows with no target mass.

When pose labels are available, the fitted transforms are also supervised by a geodesic rotation error and a Huber term. The latter compares where the predicted and ground-truth transforms send the same weighted query-frame centroid, rather than directly comparing translation vectors. Losses are summed with fixed weights; terms with no valid supervision are zeroed. Clips without pose labels can still provide valid tracking affinity supervision.

Art-Kubric provides 5,000 physics-simulated multi-object scenes, about 163 million tracks, and per-frame link-level pose and per-pixel rigid-group labels. Moving parts of a cabinet can fall into separate groups, while stationary objects can share a group with the floor. Instance segmentation does not capture those motion relationships.

## Key Experimental Results

### Main Results
Table 1 compares rigid motion in the real-world hand–object interaction benchmark HO3D with articulated motion in the synthetic benchmark iTACO. Tracking baselines select their fitting support by 3D $k$-nearest neighbors in the query frame, sweeping $k$ separately for each method and clip and reporting the best result. At the object/part level, baselines cluster the recovered per-pixel transform sequences, whereas the MoSE3 embedding variant clusters the rigidity embeddings directly. RRE is relative rotation error; ADD is the average distance between corresponding transformed points and reflects both rotation and translation. The ADD AUC thresholds are 10 cm on HO3D and 20 cm on iTACO, so those AUCs are not directly comparable across datasets. The table below shows selected methods that produce dense results.

| Dataset | Granularity & Method | RRE (°) ↓ | ADD (cm) ↓ | AUC_r ($30^\circ$) ↑ | AUC_ADD ↑ | Cluster Mask IoU ↑ |
|---|---|---|---|---|---|---|
| **HO3D** | SpatialTrackerV2 (k-NN) | 36.45 | 3.73 | 0.376 | 0.633 | - |
| HO3D | Track4World-Pi3x (k-NN) | 33.21 | 3.37 | 0.371 | 0.669 | - |
| HO3D | **MoSE3 (Ours, rigid clust.)** | **18.28** | **2.16** | **0.569** | **0.785** | - |
| **HO3D (Part/Obj)** | SpatialTrackerV2 | 32.56 | 3.46 | - | 0.670 | 0.385 |
| HO3D (Part/Obj) | Track4World-Pi3x | 30.46 | 3.17 | - | 0.698 | 0.414 |
| HO3D (Part/Obj) | **MoSE3 (Ours, rigid clust.)** | **17.96** | **2.06** | - | **0.802** | **0.709** |
| **iTACO** | SpatialTrackerV2 (k-NN) | 36.71 | 28.45 | 0.408 | 0.309 | - |
| iTACO | Track4World-Pi3x (k-NN) | 28.07 | 24.82 | 0.447 | 0.312 | - |
| iTACO | **MoSE3 (Ours, rigid clust.)** | **12.30** | **11.37** | **0.741** | **0.594** | - |
| **iTACO (Part/Obj)** | SpatialTrackerV2 | 27.25 | 23.01 | - | 0.421 | 0.239 |
| iTACO (Part/Obj) | Track4World-Pi3x | 18.80 | 20.14 | - | 0.397 | 0.353 |
| iTACO (Part/Obj) | **MoSE3 (Ours, rigid clust.)** | **10.76** | **10.49** | - | **0.625** | **0.784** |

Table 1 also shows a trade-off within MoSE3: on iTACO, part-level mask IoU rises from 0.505 with $k$-nearest neighbors to 0.784 with embeddings, but RRE rises from 9.87° to 10.76° and ADD from 10.27 cm to 10.49 cm. Better grouping does not necessarily mean a more accurate fit.

In Table 2, MoSE3 achieves unweighted mean world-coordinate point-tracking accuracies of **0.5941 (L-16) and 0.5946 (L-50)** across PointOdyssey, ADT, and PStudio, versus Track4World's 0.5847 and 0.5402. ADT at L-16 is the exception: MoSE3 scores 0.5789, below Track4World's 0.6250.

### Ablation Study
Table 3 evaluates per-pixel SE(3) on iTACO. All ablations and their full-model control use a reduced training schedule, so this full-model row is not directly comparable to Table 1:

| Config | Variant Description | RRE (°) ↓ | AUC_r ($30^\circ$) ↑ | ADD (cm) ↓ | AUC_ADD ($20\text{cm}$) ↑ |
|---|---|---|---|---|---|
| **Ours (full)** | Full model (decoupled + Art-Kubric + joint losses) | **17.27** | **0.647** | **14.09** | **0.517** |
| (a) Architecture | Direct neural SE(3) regression head | 24.57 | 0.525 | 19.05 | 0.393 |
| (b) Training data | Training without Art-Kubric synthetic dataset | 22.89 | 0.566 | 17.01 | 0.462 |
| (c) Strategy | Track-only training + post-hoc k-NN clustering | 31.11 | 0.453 | 20.96 | 0.382 |
| (c) Strategy | Track-only training + fitting weights from full-model embeddings | 24.30 | 0.550 | 18.01 | 0.460 |
| (d) Loss design | Without rigidity affinity loss $\mathcal{L}_{\text{emb}}$ | 18.97 | 0.614 | 15.83 | 0.480 |
| (d) Loss design | Without SE(3) supervision of fitted transforms $\mathcal{L}_{\mathrm{SE}(3)}$ | 23.90 | 0.555 | 17.82 | 0.465 |

### Key Findings
- **Decoupled prediction outperforms direct regression**: In the reduced-schedule iTACO comparison, direct regression raises RRE from 17.27° to 24.57° and ADD from 14.09 cm to 19.05 cm.
- **Joint training helps beyond grouping**: Holding the full-model embeddings and fitting weights fixed and swapping in tracks from the track-only model still raises RRE from 17.27° to 24.30°. This control isolates the tracks used for fitting, not any one loss term. In the separate loss ablations, removing SE(3) supervision of the fitted transforms has the larger effect on per-pixel errors.
- **Art-Kubric matters more for articulation**: Removing it increases iTACO ADD from 14.09 cm to 17.01 cm. Section 5.3 reports that HO3D pose accuracy stays roughly unchanged, but cluster IoU falls.

## Highlights & Insights
- **Learning correspondences while solving rigid geometry analytically**: The model predicts the point pairs and soft weights for fitting, while the alignment solver constrains the result to be a rigid transform.
- **Local fitting and global grouping are different objectives**: Embeddings that weight a local fit well need not cleanly separate parts across an image. The iTACO trade-off between IoU and pose error shows why both are worth evaluating.

## Limitations & Future Work
- **Reliance on geometric foundation model calibration**: MoSE3 relies on $\pi^3$ for camera poses and pointmap intrinsics; severe camera tracking failures directly propagate into world-space SE(3) errors.
- **Tracking degradation under extreme motion blur**: Because SE(3) relies on point tracks and embedding supports, severe occlusions or high-speed motion blurs degrade the weighted Horn support.
- **Lack of quantitative deformable benchmarks**: While deformable motion is qualitatively demonstrated, formal quantitative evaluation on non-rigid dynamic scenes remains an open benchmark challenge.

## Related Work & Insights
- **vs SpatialTracker / SpatialTrackerV2**: SpatialTracker pioneered learned rigidity embeddings for 3D point tracking but entangles camera motion, outputs only translation tracks, and lacks SE(3) supervision; MoSE3 solves per-pixel world-space 6-DoF poses and provides end-to-end bidirectional gradients.
- **vs RAFT-3D / RigidMask**: Conventional piecewise-rigid scene flow relies on stereo/RGB-D pairs and iterative reprojection optimization; MoSE3 operates feed-forward on monocular RGB videos over long temporal horizons.
- **vs ProxyPose**: ProxyPose relies on computationally heavy video diffusion models for single-query object pose tracking; MoSE3 predicts full-resolution dense pixel-wise pose fields in a single forward pass.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First feed-forward framework predicting dense per-pixel world-space SE(3) from monocular video via differentiable closed-form alignment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across rigid, articulated, real-world manipulation, and standard 3D point tracking benchmarks with detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, well-structured arguments, and clear conceptual figures.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative structured motion foundation for robotics manipulation, 4D dynamic reconstruction, and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] World Motion Models: Flexible Sequence Modeling of SE(3) Trajectories](https://en.papernotes.org/NeurIPS2026/robotics/world_motion_models_flexible_sequence_modeling_of_se3_trajectories/)
- [\[NeurIPS 2026\] Memory Determines Learning Direction: A Theory of Gradient-Based Optimization in State Space Models](https://en.papernotes.org/NeurIPS2026/others/memory_determines_learning_direction_a_theory_of_gradient-based_optimization_in_/)
- [\[NeurIPS 2026\] World Models as Group Actions](../robotics/world_models_as_group_actions.md)
- [\[NeurIPS 2026\] Stealthy World Model Manipulation via Data Poisoning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stealthy_world_model_manipulation_via_data_poisoning/)
- [\[NeurIPS 2026\] When Does LeJEPA Learn a World Model?](../learning_theory/when_does_lejepa_learn_a_world_model.md)

</div>

<!-- RELATED:END -->
