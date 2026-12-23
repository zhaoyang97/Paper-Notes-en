---
title: >-
  [Paper Note] PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations
description: >-
  [NeurIPS 2026][Autonomous Driving][3D Gaussian Splatting] PointForward addresses multi-view inconsistency and layering artifacts in feedforward 3DGS driving reconstruction via sparse 3D point-aligned queries and scene graphs.
tags:
  - NeurIPS 2026
  - Autonomous Driving
  - 3D Gaussian Splatting
  - Feedforward Reconstruction
  - Scene Graphs
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/pointforward_feedforward_driving_reconstruction_through_point-aligned_representa/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/pointforward_feedforward_driving_reconstruction_through_point-aligned_representa/) for clean math rendering, diagrams, and cross-venue search.

# PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11594](https://arxiv.org/abs/2605.11594)  
**OpenReview**: [https://openreview.net/forum?id=yXM799qzPo](https://openreview.net/forum?id=yXM799qzPo)  
**Paper**: [Project Page](https://wm-research.github.io/PointForward)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving, Feedforward Reconstruction, 3D Gaussian Splatting, Point-Aligned Representations, Scene Graphs  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/pointforward_feedforward_driving_reconstruction_through_point-aligned_representa/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/pointforward_feedforward_driving_reconstruction_through_point-aligned_representa/)  

## TL;DR
To tackle multi-view geometric conflicts, layering artifacts, and fragmented dynamic motions in per-pixel feedforward 3D Gaussian Splatting for driving scenes, PointForward introduces sparse 3D point-aligned queries initialized in world space, incorporates 3D bounding box scene graphs for canonical dynamic modeling, and fuses multi-view spatial-temporal cues to achieve state-of-the-art single-pass reconstruction.

## Background & Motivation
High-fidelity 3D reconstruction of dynamic driving environments is vital for autonomous driving simulation, safety verification, and end-to-end perception benchmarking. While Neural Radiance Fields (NeRFs) initially achieved remarkable photorealism, their reliance on per-scene optimization and intensive ray marching resulted in hours-long optimization and prohibitive rendering latency. The emergence of 3D Gaussian Splatting (3DGS) substantially expedited rendering via anisotropic explicit point primitives and hardware-friendly differentiable rasterization; nevertheless, traditional urban 3DGS methods (such as Street Gaussians, DrivingGaussian, and OmniRe) still rely on per-scene offline fitting, which remains computationally demanding and prevents instant generalization to unseen road scenarios.

To overcome the per-scene training bottleneck, feedforward 3DGS models such as STORM and DGGT have attracted surging attention. Trained on large-scale autonomous driving sequences, these models predict 3D Gaussian primitives directly in a single forward pass, slashing reconstruction latency from hours to sub-second scales. Despite this efficiency leap, two structural shortcomings fundamentally limit their reconstruction fidelity: first, existing feedforward pipelines almost universally adopt a per-pixel Gaussian prediction paradigm, wherein Gaussians are independently decoded from each 2D camera view. Because monocular depth predictions and cross-view network inferences inevitably suffer from slight spatial inconsistencies, the same physical point in 3D space is repeatedly projected to disjoint spatial coordinates across views, generating redundant primitives that manifest as severe layering or ghosting artifacts, especially under novel extrapolated viewpoints. Second, dynamic foreground objects are typically modeled via 2D dynamic masks coupled with unconstrained pixel-level dense flow estimation. Coarse 2D masks fail to adhere to tight 3D instance contours, and unconstrained per-Gaussian 3D flow predictions lack rigid-body consistency, frequently producing motion tearing and temporal fragmentation.

Overcoming these limitations demands decoupling 3D scene representations from view-dependent 2D image coordinate grids and anchoring primitives in a unified, globally consistent 3D coordinate frame. **Core Idea: PointForward replaces per-pixel Gaussian prediction with sparse 3D queries initialized directly in world space to enforce point-aligned geometric consistency, organizes dynamic instances into canonical spaces via 3D bounding box scene graphs for rigid-body motion propagation, and fuses multi-view observations using depth residuals and temporal lifespan modeling to achieve artifact-free feedforward driving reconstruction.**

## Method

### Overall Architecture
The end-to-end pipeline of PointForward consists of four tightly integrated stages: first, sparse 3D queries are initialized in world coordinates using multi-view camera inputs and monocular/LiDAR depth priors; second, moving objects and static backgrounds are cleanly separated via 3D bounding boxes, and dynamic queries are canonicalized into an instance-centric frame within an explicit scene graph; third, a spatial-temporal fusion module projects these queries back into all camera frames, leveraging absolute depth residuals and temporal attention to aggregate cross-view features and predict Gaussian lifespan; finally, updated queries are decoded into 3D Gaussians with high-dimensional feature embeddings, rendered via differentiable rasterization, and processed by a lightweight UNet decoder to synthesize high-fidelity target RGB views.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Images and Monocular/LiDAR Depth"] --> B["Sparse 3D Query Construction and Point-Aligned Representation"]
    B --> C["Scene Graph Dynamic Modeling via 3D Bounding Boxes"]
    C --> D["Geometry-Guided and Temporally-Weighted Spatial-Temporal Fusion"]
    D --> E["Feature Gaussian Rasterization and Temporal Lifespan Decay"]
    E --> F["High-Fidelity Driving Scene Rendering and View Extrapolation"]
```

### Key Designs

**1. Sparse 3D Query Construction and Point-Aligned Representation: Anchoring Geometry in World Space**

To address the redundant primitives and multi-view layering artifacts caused by per-pixel Gaussian prediction across uncoordinated camera views, PointForward establishes a sparse 3D query formulation directly anchored in world space. Given $V$ surround-view images $\mathcal{I} = \{I_i\}_{i=1}^V$, a fine-tuned EfficientNetV2 backbone extracts image feature maps $\mathbf{F}_i \in \mathbb{R}^{H \times W \times C}$, while a frozen monocular depth model (InfiniDepth, optionally augmented with sparse LiDAR depth) predicts dense metric depth maps $\mathbf{D}_i \in \mathbb{R}^{H \times W}$.

The system unprojects image pixels into 3D space to form an initial dense query set $\mathcal{Q}_0$, where each query $\mathbf{q}$ is parameterized by its 3D world coordinate $\mathbf{p} \in \mathbb{R}^3$, RGB color, and 6-dimensional Plücker coordinates. After scene graph partitioning, sparse sampling is performed to retain $N_s$ static queries per view and $N_d$ dynamic queries per moving instance, constructing the compact point-aligned query set $\mathcal{Q} = \mathcal{Q}_s \cup \mathcal{Q}_d$. By assigning each spatial query a dedicated physical coordinate in world space rather than independently generating Gaussians per pixel, the network eliminates redundant cross-view primitives from the root.

**2. Scene Graph Dynamic Modeling via 3D Bounding Boxes: Canonicalizing Moving Instances for Rigid Motion Propagation**

To prevent the spatial tearing and boundary blurring typical of 2D dynamic masks and unconstrained dense flow field prediction, PointForward integrates an explicit 3D bounding box scene graph. For all $O$ moving instances identified in the scene, each instance $i$ possesses a sequence of temporally tracked 3D bounding boxes $\mathcal{B}_i = \{\mathbf{b}_{i,j}\}_{j=1}^{B_i}$. The bounding box at the earliest timestamp $\mathbf{b}_{i,1}$ serves as the canonical reference box that defines the instance's canonical coordinate space.

Any query whose 3D coordinate $\mathbf{p}$ falls inside bounding box $\mathbf{b}_{i,j}$ according to the box center $\mathbf{c}_{i,j}$, dimensions $\mathbf{m}_{i,j}$, and rotation $\mathbf{R}_{i,j}^\mathcal{B}$ is classified as dynamic and canonicalized via:
$$\tilde{\mathbf{p}} = (\mathbf{p} - \mathbf{c}_{i,j}) (\mathbf{R}_{i,j}^\mathcal{B})^\top \mathbf{R}_{i,1}^\mathcal{B} + \mathbf{c}_{i,1}$$
This coordinate transformation maps multi-timestep observations of the same vehicle into a unified, object-centric reference frame. During novel view rendering at an arbitrary timestamp $t'$, dynamic queries are mapped back to world coordinates using the target instance pose, naturally enforcing rigid-body motion propagation and temporal coherence without disjoint flow vectors.

**3. Geometry-Guided and Temporally-Weighted Spatial-Temporal Fusion: Fusing Depth Residuals and Cross-View Attention**

When projecting 3D queries onto multi-view image planes to sample features, occlusions, perspective distortion, and field-of-view boundaries can inject noisy or invalid image signals. PointForward introduces a spatial-temporal fusion mechanism that incorporates geometric depth discrepancies and temporal awareness. Each query is projected onto input image $I_i$ to sample feature $\mathbf{f}_i$, and the absolute difference $d_i$ between the query's projected depth and the estimated surface depth $\mathbf{D}_i$ is computed. Because reliable, unoccluded view observations yield minimal depth residuals, the module encodes spatial features via:
$$\mathbf{f}_{s,i} = \phi\left(\left[\phi(\mathbf{f}_i); \phi(d_i)\right]\right)$$
For dynamic sequences, the query's initial feature $\mathbf{f}_q$ interacts with $\mathbf{f}_{s,i}$ and timestamp matching flags to form temporal feature $\mathbf{f}_{t,i}$. Softmax weights $\omega_i = \operatorname{Softmax}(\phi(\mathbf{f}_{t,i}))$ compute the aggregated feature $\mathbf{f} = \sum_{i=1}^V \omega_i \mathbf{f}_{t,i}$, while a multi-view MLP predicts the Gaussian lifespan parameter $\sigma = \phi_v([\phi_c(\mathbf{f}_{t,1}), \dots, \phi_c(\mathbf{f}_{t,V})])$, outputting an enriched query representation $\mathbf{q}'$.

**4. Feature Gaussian Rasterization and Temporal Lifespan Decay: Neural Feature Rendering and Smooth Visibility Modeling**

To ensure smooth temporal transitions and eliminate popping artifacts when moving objects enter or exit camera frustums, PointForward decodes each updated query $\mathbf{q}'$ into 3D Gaussian attributes: center offset $\boldsymbol{\mu}$, rotation quaternion $\mathbf{r}$, 3D scale $\mathbf{s}$, base opacity $o$, and an $N_c = 128$-dimensional color feature $\mathbf{c}$. When rendering at timestamp $t'$, the Gaussian opacity is smoothly modulated according to its predicted lifespan $\sigma$:
$$o_{t'} = o \cdot \exp\left(-\frac{1}{2}\left(\frac{t' - t}{\sigma + 1}\right)^2\right)$$
Rather than directly rasterizing low-dimensional RGB colors—which are sensitive to high-frequency view-dependent illumination fluctuations—the pipeline renders a 128-channel neural feature map via differentiable rasterization. A lightweight multi-layer UNet decoder then maps this feature map into the final 3-channel RGB image, restoring complex specular reflections and environmental shadows with high fidelity.

### Loss & Training
The framework is optimized end-to-end using a joint objective of pixel-wise $\ell_1$ reconstruction loss and perceptual LPIPS loss:
$$\mathcal{L} = \mathcal{L}_{\ell_1} + \lambda \mathcal{L}_{\text{LPIPS}}$$
where $\lambda$ is set to $0.2$. PointForward is trained on 8 NVIDIA H20 GPUs for 45K iterations with a global batch size of 8 using the AdamW optimizer (base learning rate $5 \times 10^{-4}$, linear warm-up over the first 2K iterations, and cosine annealing decay). Input images are cropped to $576 \times 768$ and supervised across randomly sampled multi-resolutions ($350 \times 518$, $576 \times 768$, and $700 \times 1036$). Query sampling parameters are set to $N_s = 100\text{K}$ static queries, $N_d = 10\text{K}$ dynamic queries per instance, and Gaussian feature dimension $N_c = 128$. The model is trained from scratch on Waymo and directly evaluated or fine-tuned on nuScenes.

## Key Experimental Results

### Main Results
On the Waymo Open Dataset, PointForward is benchmarked against per-scene optimization baselines and leading feedforward 3DGS models (STORM and DGGT), evaluating both dynamic object regions (Dynamic Only) and entire camera frames (Full Image):

| Method | Category | Dynamic PSNR↑ | Dynamic SSIM↑ | Dynamic D-RMSE↓ | Full PSNR↑ | Full SSIM↑ | Full D-RMSE↓ |
|---|---|---|---|---|---|---|---|
| EmerNeRF | Per-Scene Opt | 17.79 | 0.255 | 40.88 | 24.51 | 0.738 | 33.99 |
| 3DGS | Per-Scene Opt | 17.13 | 0.267 | 13.88 | 25.13 | 0.741 | 19.68 |
| PVG | Per-Scene Opt | 15.51 | 0.128 | 15.91 | 22.38 | 0.661 | 13.01 |
| DeformableGS | Per-Scene Opt | 17.10 | 0.266 | 12.14 | 25.29 | 0.761 | 14.79 |
| Depth Anything 3 | Feedforward General | 15.96 | 0.429 | 12.20 | 23.27 | 0.686 | 11.66 |
| AnySplat | Feedforward General | 15.99 | 0.418 | 10.45 | 23.32 | 0.687 | 10.31 |
| STORM | Feedforward Driving | 22.10 | 0.624 | 7.50 | 26.38 | 0.794 | 5.48 |
| DGGT | Feedforward Driving | 22.80 | 0.651 | 6.55 | 27.41 | 0.846 | 3.47 |
| **PointForward (Ours)** | Feedforward Driving | **25.01** | **0.768** | **6.07** | **28.48** | **0.861** | **3.35** |

To assess cross-sensor and cross-domain generalizability, PointForward is evaluated on nuScenes under both Zero-Shot transfer and Fine-Tuning settings:

| Method | Zero-Shot PSNR↑ | Zero-Shot SSIM↑ | Fine-Tuning PSNR↑ | Fine-Tuning SSIM↑ |
|---|---|---|---|---|
| STORM | 17.77 | 0.669 | 24.54 | 0.784 |
| DGGT | 25.31 | 0.794 | 26.63 | 0.813 |
| **PointForward (Ours)** | **26.54** | **0.821** | **27.50** | **0.826** |

In challenging extrapolated-view novel view synthesis (synthesizing views with lateral camera translations of up to 6 meters), PointForward demonstrates exceptional structural stability, significantly reducing FID compared to prior approaches:

| Lateral Shift | STORM | DGGT | **PointForward (Ours)** | Relative FID Improvement vs DGGT |
|---|---|---|---|---|
| 1 m | 47.31 | 49.51 | **16.95** | -32.56 |
| 2 m | 63.09 | 61.35 | **25.80** | -35.55 |
| 3 m | 81.54 | 77.51 | **33.71** | -43.80 |
| 4 m | 102.19 | 96.96 | **42.63** | -54.33 |
| 6 m | 140.17 | 139.79 | **65.99** | -73.80 |

### Ablation Study
Ablations on the Waymo dataset validate the essential contribution of each proposed component:

| Config | PSNR↑ | SSIM↑ | Note |
|---|---|---|---|
| **Full Model (Ours)** | **28.48** | **0.861** | Complete point-aligned queries, depth residual fusion, and lifespan decay |
| w/o weighted fusion | 28.01 | 0.851 | Replacing temporal attention with unweighted mean pooling drops PSNR by 0.47 dB |
| w/o depth-aware fusion | 28.28 | 0.855 | Omitting depth difference $d_i$ degrades occlusion filtering |
| w/o lifespan | 27.56 | 0.840 | Disabling Gaussian temporal opacity decay induces popping artifacts |
| w/o LiDAR depth | 28.00 | 0.847 | Using pure monocular depth from MoGe-2 still outperforms fully-supervised DGGT |

### Key Findings
- **Substantial Leap in Dynamic Object Reconstruction**: On Waymo dynamic regions, PointForward achieves 25.01 dB PSNR, outperforming DGGT (22.80 dB) by an impressive 2.21 dB, with an SSIM improvement of +0.117. This confirms that canonicalizing dynamic instances via 3D bounding box scene graphs preserves vehicle integrity and eliminates flow-induced object tearing.
- **Superior Robustness in View Extrapolation**: Under lateral camera shifts of 3 m and 6 m, PointForward records FID scores of 33.71 and 65.99—less than half those of DGGT (77.51 and 139.79). Point-aligned queries maintain correct 3D geometric connectivity, whereas per-pixel methods reveal floating multi-layer artifacts.
- **Robustness to Sensor Modality (LiDAR-Free)**: Even without ground-truth LiDAR depth inputs, relying solely on monocular depth priors from MoGe-2, PointForward achieves 28.00 dB PSNR, remaining superior to DGGT (27.41 dB), which demonstrates strong resilience to depth sensor absences.

## Highlights & Insights
- **From 2D Image Lifts to 3D World Queries**: While earlier feedforward 3DGS methods inherited multi-view inconsistencies from per-pixel projection grids, PointForward borrows insights from query-based 3D perception (e.g., Sparse4D), establishing globally unique 3D queries that inherently guarantee cross-view coherence.
- **Structured Scene Graph Over Unconstrained 4D Flows**: Instead of attempting to solve unconstrained, ill-posed per-pixel motion fields across entire urban scenes, PointForward leverages 3D bounding boxes to canonicalize dynamic objects, replacing noisy dense flow optimization with structured rigid body transformations.
- **Depth-Residual-Aware Cross-View Aggregation**: By comparing projected query depth against estimated monocular surface depth, the spatial-temporal fusion module inherently acquires occlusion awareness, suppressing contradictory observations from occluded camera views.

## Limitations & Future Work
- **Non-Rigid Dynamic Object Handling**: The scene graph formulation presumes rigid bounding box transformations, making it less effective for highly deformable non-rigid agents such as pedestrians or cyclists with articulated limb motions.
- **Sensitivity to 3D Detection Bounding Boxes**: The quality of dynamic decomposition hinges upon the reliability of input 3D bounding boxes; false negatives or bounding box pose drift can lead to residual motion artifacts in the static reconstruction.
- **Future Directions**: Integrating articulated parametric priors (e.g., SMPL) or deformable fields for non-rigid agents, and investigating end-to-end multi-task frameworks that jointly perform 3D object tracking and point-aligned reconstruction.

## Related Work & Insights
- **vs DGGT (Chen et al., 2025)**: DGGT utilizes unposed images and per-pixel Gaussian prediction with dense motion flow fields, which causes layering artifacts and severe degradation under large viewpoint shifts; PointForward employs sparse 3D point-aligned queries and canonical scene graphs, achieving +1.07 dB full-image PSNR, +2.21 dB dynamic PSNR, and over 50% lower FID on extrapolated views.
- **vs STORM (36)**: STORM relies on self-supervised pixel-aligned Gaussians that produce over-smoothed structures under limited training resolutions; PointForward incorporates depth-residual-guided spatial-temporal fusion and neural feature rendering, preserving sharp vehicle boundaries, lane markings, and roadside structures.
- **vs Per-Scene Optimization (Street Gaussians / OmniRe)**: Offline methods require dozens of minutes per driving segment and fail to generalize; PointForward synthesizes dynamic driving scenes in a single feedforward pass at sub-second speeds while rivaling or exceeding offline baselines in dynamic fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering point-aligned query representations and canonical scene graph modeling for feedforward 3DGS driving scene reconstruction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across Waymo and nuScenes encompassing dynamic regions, view extrapolations, and thorough ablation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous motivation, and well-structured comparative narrative.
- Value: ⭐⭐⭐⭐⭐ Highly valuable for real-time autonomous driving simulation, neural world modeling, and closed-loop end-to-end driving validation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] One World, Dual Timeline: Decoupled Spatio-Temporal Gaussian Scene Graph for 4D Cooperative Driving Reconstruction](https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_world_dual_timeline_decoupled_spatio-temporal_gaussian_scene_graph_for_4d_co/)
- [\[NeurIPS 2026\] ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving](reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio.md)
- [\[CVPR 2026\] DGGT: Feedforward 4D Reconstruction of Dynamic Driving Scenes using Unposed Images](../../CVPR2026/autonomous_driving/dggt_feedforward_4d_reconstruction_of_dynamic_driving_scenes_using_unposed_image.md)
- [\[CVPR 2026\] DynamicVGGT: Learning Dynamic Point Maps for 4D Scene Reconstruction in Autonomous Driving](https://en.papernotes.org/CVPR2026/autonomous_driving/dynamicvggt_learning_dynamic_point_maps_for_4d_scene_reconstruction_in_autonomou/)
- [\[ECCV 2026\] StreetForward: Perceiving Dynamic Street with Feedforward Causal Dynamics](https://en.papernotes.org/ECCV2026/autonomous_driving/streetforward_perceiving_dynamic_street_with_feedforward_causal_dynamics/)

</div>

<!-- RELATED:END -->
