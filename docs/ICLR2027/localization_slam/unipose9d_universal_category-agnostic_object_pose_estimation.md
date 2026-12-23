---
title: >-
  [Paper Note] UniPose9D: Universal Category-Agnostic Object Pose Estimation
description: >-
  [ICLR 2027][Geometric Matching & Localization][9D Object Pose Estimation] A single category-agnostic 9D pose estimator combining point-pair Gaussian-mixture flow matching with scale-decoupled N-hop Kabsch-Umeyama alignment across eight benchmarks.
tags:
  - ICLR 2027
  - Geometric Matching & Localization
  - 9D Object Pose Estimation
  - Category-Agnostic Pose
  - Flow Matching
date: 2026-12-19
content_hash: f8a3678ba30d25dc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/localization_slam/unipose9d_universal_category-agnostic_object_pose_estimation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/localization_slam/unipose9d_universal_category-agnostic_object_pose_estimation/) for clean math rendering, diagrams, and cross-venue search.

# UniPose9D: Universal Category-Agnostic Object Pose Estimation

**Conference**: ICLR 2027  
**arXiv**: [2607.09985](https://arxiv.org/abs/2607.09985)  
**OpenReview**: [https://openreview.net/forum?id=e7s283zt6q](https://openreview.net/forum?id=e7s283zt6q)  
**Code**: [https://github.com/qq456cvb/UniPose9D](https://github.com/qq456cvb/UniPose9D)  
**Area**: Geometric Matching & Localization  
**Keywords**: 9D Object Pose Estimation, Category-Agnostic Pose, Point-Pair NOCS Prediction, Gaussian Mixture Flow Matching, N-hop Kabsch-Umeyama  
**Web**: [https://en.papernotes.org/ICLR2027/localization_slam/unipose9d_universal_category-agnostic_object_pose_estimation/](https://en.papernotes.org/ICLR2027/localization_slam/unipose9d_universal_category-agnostic_object_pose_estimation/)  

## TL;DR
UniPose9D introduces a single category-agnostic model for 9D object pose estimation without category labels, CAD models, mean-shape priors, or reference views, combining point-pair Gaussian-mixture flow matching for joint NOCS and size prediction with a scale-decoupled adaptive N-hop Kabsch-Umeyama solver to achieve competitive in-domain accuracy and strong cross-category generalization across eight datasets.

## Background & Motivation
Estimating an object's 9D pose—rotation $\mathbf{R}\in SO(3)$, translation $\mathbf{t}\in\mathbb{R}^3$, and metric bounding box size $\mathbf{s}\in\mathbb{R}^3$—is foundational for robotic manipulation and augmented reality. Traditional instance-level approaches (such as PoseCNN, SurfEmb, and GDR-Net) depend on textured CAD models for every target object and fail to generalize to unseen instances. Category-level approaches (such as NOCS, SGPA, SAR-Net, HS-Pose, SecondPose, and CleanPose) remove instance meshes, yet remain confined to fixed taxonomies and often require category labels, category-specific heads, or mean-shape priors. Reference-based methods (such as OnePose++, FoundationPose, GigaPose, and Any6D) generalize to novel objects by conditioning on multi-view or single-view references, but scanning objects beforehand or selecting clean anchor views is impractical under occlusion or restricted robot camera motion.

This exposes a central tension: universal deployment requires inferring full 9D pose from a single localized observation without external category prompts, CAD meshes, or reference images, yet removing those priors forces one network to recover human-aligned canonical orientation and metric dimensions from a partial view while handling severe occlusions and symmetry-induced multimodal ambiguities. Recent work such as Orient Anything shows that canonical orientation can be learned across categories, but it predicts rotation alone and lacks translation and metric scale. Meanwhile, per-pixel NOCS regression remains brittle under occlusion and tightly couples scalar scale estimation with rigid alignment inside RANSAC.

Drawing inspiration from point-pair voting (such as CPPF), UniPose9D replaces per-point regression with context-augmented point-pair prediction and uses generative flow matching to model multimodal symmetry distributions without enumerating symmetry axes. **Core idea: build a single category-agnostic 9D pose estimator that fuses DINOv2 and multi-radius PointNet features to jointly predict point-pair NOCS coordinates and metric box sizes via Gaussian-mixture flow matching, decouples scalar scale analytically from pair distance ratios, and refines rigid pose via an adaptive-threshold N-hop Kabsch-Umeyama solver.**

## Method

### Overall Architecture
Given a masked RGB-D observation (or a monocular RGB image paired with predicted metric depth from MoGe-2) and camera intrinsics, UniPose9D back-projects the masked depth into an object point cloud and recovers $(\mathbf{R}, \mathbf{t}, \mathbf{s})$ in three stages. First, a dual-branch encoder extracts fused visual and local geometric descriptors for each point. Second, target point pairs augmented with context points are encoded by residual MLPs and a Transformer, feeding a joint Gaussian-mixture flow head that samples both NOCS coordinates and metric box dimensions. Third, pairwise distance ratios calibrate the scalar NOCS normalization factor before an adaptive-threshold N-hop Kabsch-Umeyama loop estimates the final rigid pose and box size.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Masked RGB-D / RGB + Predicted Depth<br/>Back-project to Object Point Cloud (N=1,024)"] --> B["Visual-Geometric Dual-Branch Fusion<br/>DINOv2-S/14 + Multi-Radius PointNet"]
    B --> C["Context-Augmented Point-Pair Encoding<br/>5-Point Tuples + 10 Pairwise Offsets + Transformer"]
    C --> D["Joint Gaussian-Mixture Flow Head<br/>ODE Sampling for Pair NOCS & Log Box Size"]
    D --> E["Pairwise Scale Calibration & Adaptive N-Hop Solver<br/>Scale Decoupling + 3-Hop RANSAC-Umeyama"]
    E --> F["Output 9D Pose (R, t, s)"]
```

### Key Designs

**1. Visual-Geometric Dual-Branch Fusion: combining cross-category semantics with cross-sensor geometry**

Visual features alone miss fine 3D surface geometry, whereas purely geometric features struggle to disambiguate semantic orientation (such as the front face or handle side of an object) in a category-agnostic setting. For the visual branch, UniPose9D adopts DINOv2-S/14 enhanced with 3DCorrEnhance (rank-4 LoRA adapters on the query and value projections of the last four Transformer blocks), refines the 384-channel patch-token map with a $3\times 3$ convolution, bilinearly samples descriptors at each point's 2D projection, applies $\ell_2$ normalization, and linearly projects to 512 dimensions. In parallel, a lightweight multi-radius PointNet trained from scratch aggregates local neighborhoods at radii $\{0.02, 0.04, 0.08\}$ m (capacities 32, 64, and 96 points) via three residual MLP layers and max pooling per scale, fuses them to 512 dimensions, and concatenates the result with the visual embedding to yield a 1,024-dimensional per-point descriptor. Keeping the geometric encoder trainable allows the model to adapt to diverse sensor noise profiles across datasets while preserving DINOv2's cross-category correspondence priors.

**2. Context-Augmented Point-Pair Encoding: expanding sparse points into an occlusion-robust hypothesis space**

Direct per-pixel or per-point NOCS regression lacks pairwise geometric constraints and degrades quickly under partial visibility. Instead, UniPose9D uniformly samples $T$ target pairs (default $T=10{,}000$) from $N=1{,}024$ observed points and augments each target pair with three additional context points to form a five-point tuple $\mathcal{Q}_{\mathcal{T}}$. All ten pairwise 3D metric coordinate differences (30 dimensions) are concatenated with a 512-dimensional linear projection of the five point descriptors, then passed through five residual MLP blocks and a four-layer pre-normalized Transformer encoder (8 attention heads) that exchanges global context across sampled tuples to output a 512-dimensional contextual feature per pair.

Operating on point pairs provides three concrete benefits: $N$ sparse samples induce an $O(N^2)$ candidate pair space that supplies rich, context-diverse correspondence hypotheses for RANSAC; relative coordinate differences naturally cancel shared translation offsets and support analytical scale calibration; and under heavy occlusion, RANSAC can isolate geometrically consistent local pairs while rejecting corrupted ones.

**3. Joint Gaussian-Mixture Flow Head: modeling multimodal symmetry distributions without symmetry enumeration**

Without category labels at inference, one cannot rely on category-specific symmetry lookup tables, and naive $\ell_2$ regression collapses onto an invalid average across equivalent orientations for symmetric objects such as bottles or bowls. UniPose9D concatenates the two target NOCS coordinates and the log metric box size into a 9-dimensional joint target $\mathbf{z}_0 = [2\mathbf{x}_{i_1}^* \oplus 2\mathbf{x}_{i_2}^* \oplus \log \mathbf{s}^*]\in\mathbb{R}^9$, and models its multimodal distribution with a time-conditioned Gaussian-mixture flow (GMFlow) head. Conditioned on the pair's contextual feature, noisy state $\mathbf{z}_t$, and sinusoidal time embedding, three residual MLP blocks predict $G=32$ Gaussian components (9D flow means $\mathbf{u}_g$ and mixture weights $\pi_g$), while a separate time-only MLP outputs a shared standard deviation $\sigma_u$.

Using the analytical reverse-bridge formulation, these predictions map directly to a Gaussian-mixture reverse transition distribution (means $\mathbf{m}_g$, variance $v$) from $\mathbf{z}_t$ to a lower-noise state $\mathbf{z}_{t_{\mathrm{low}}}$, enabling simulation-free negative log-likelihood training. At inference, an ODE sampler (16 steps with 2 substeps each) draws the 9D state: dividing the first six entries by two recovers the pair's NOCS coordinates, and exponentiating the last three entries produces the anisotropic metric box size $\hat{\mathbf{s}}\in\mathbb{R}^3$.

**4. Pairwise Scale Calibration & Adaptive N-Hop Solver: decoupling similarity transforms with size-aware refinement**

Standard Kabsch-Umeyama alignment jointly solves for rotation, translation, and scalar scale $\gamma$, making pose estimation sensitive to outlier correspondences that distort scale. Because UniPose9D predicts NOCS coordinates in pairs, it calibrates the scalar normalization factor geometrically for each pair before alignment:

$$\gamma_{\mathcal{T}} = \frac{\|\mathbf{p}_{i_2} - \mathbf{p}_{i_1}\|_2}{\|\hat{\mathbf{x}}_{i_2} - \hat{\mathbf{x}}_{i_1}\|_2}$$

Rescaling the predicted coordinates to $\hat{\mathbf{x}}^s = \gamma_{\mathcal{T}}\hat{\mathbf{x}}$ reduces the alignment problem from a similarity transform to a pure rigid $SE(3)$ fit ($\mathbf{p}_i = \mathbf{R}\hat{\mathbf{x}}_i^s + \mathbf{t}$). All scaled pair endpoints are flattened into a correspondence list and solved via $H=3$ hops of RANSAC-Umeyama. The initial threshold $\tau_0$ is derived from the observed point cloud's median absolute deviation $d_{\mathrm{MAD}}$ and clamped to $[0.01, 0.05]$ m. At each hop, if more than 10% of correspondences are inliers, the threshold is updated to 5% of the largest dimension of the mean predicted box size across inlier-supported pairs:

$$\tau_{h+1} = 0.05 \cdot \left\| \frac{1}{|\mathcal{I}|}\sum_{\mathcal{T}_i \in \mathcal{I}} \hat{\mathbf{s}}_{\mathcal{T}_i} \right\|_\infty$$

Otherwise, the threshold is relaxed by $1.5\tau_h$ to avoid collapsing support. After three hops, rigid Umeyama refitting on the best inlier set produces $(\mathbf{R}, \mathbf{t})$, and averaging $\hat{\mathbf{s}}$ over the retained pairs (counting each pair once) yields the final metric box size $\mathbf{s}$.

### Loss & Training
Training uses a linear forward noise bridge $\mathbf{z}_t = (1-t)\mathbf{z}_0 + t\bm{\epsilon}$ with coupled time steps $(t_{\mathrm{low}}, t)$ sampled per image, minimizing the analytical 9D Gaussian-mixture negative log-likelihood:

$$\mathcal{L}_{\mathrm{joint}} = -\log \sum_{g=1}^{G} \pi_g \, \mathcal{N}(\mathbf{z}_{t_{\mathrm{low}}} \mid \mathbf{m}_g, v\mathbf{I}_9)$$

A single model is trained with balanced sampling across the training splits of PACE-Sim, Omni6DPose (SOPE), NOCS REAL275, and HouseCat6D using 1,000 point pairs per training image. Optimization uses AdamW (base learning rate $10^{-4}$, first-epoch linear warmup with cosine annealing, gradient clipping at norm 1.0) for 30 epochs on a single NVIDIA A6000 GPU with batch size 16. Augmentations include RGB color jitter, Gaussian noise, point jittering, and Dynamic Zoom-In (DZI) to simulate varied scales and camera distances.

## Key Experimental Results

### Main Results
All in-domain benchmarks are evaluated with the same shared UniPose9D weights without per-dataset fine-tuning, category labels, or shape priors.

**Table 1: In-domain benchmark comparison (%). Cat = category-level specialist; Gen = generalizable.**

| Dataset | Metric | UniPose9D (Gen) | Best Prior Gen | Best Prior Cat | Note |
|---------|--------|-----------------|----------------|----------------|------|
| PACE | IoU50 / AP@0:20°,0:5cm | **40.1 / 36.4** | 18.6 / 15.7 (GenPose++) | 4.4 / 9.9 (CPPF++) | +21.5 IoU50 and +20.7 joint AP over GenPose++ |
| Omni6DPose (ROPE) | AUC@IoU50 / VUS@5°5cm | **23.0 / 15.8** | 19.1 / 15.1 (GenPose++) | 13.6 / 5.3 (HS-Pose) | Ranks 1st or tied 1st across all AUC and VUS metrics |
| NOCS REAL275 | IoU75 / mAP@5°5cm | 48.1 / 60.2 | – | **62.7 / 67.6** (CleanPose) | Close to SecondPose (49.7 / 63.6) without category priors |
| HouseCat6D | IoU50 / mAP@5°5cm | 70.6 / 19.0 | – | **79.8 / 24.1** (CleanPose) | Outperforms SecondPose (66.1 / 13.4) by +5.6 mAP |

When baselines are retrained on the identical four-dataset mixture (Appendix Table S1), UniPose9D leads all four benchmarks: 40.4 PACE AP@0:20° (vs. 31.2 GenPose++, 24.5 SecondPose, 13.4 CleanPose), 45.4 REAL275 5°2cm mAP (vs. 36.2 SecondPose, 28.5 GenPose++), and 16.9 HouseCat6D 5°2cm mAP (vs. 9.8 GenPose++, 7.9 SecondPose).

**Table 2: Cross-domain unseen-instance and unseen-category generalization (%).**

| Benchmark & Setting | Metric | UniPose9D (Gen) | GenPose++ (Gen) | Other Baselines | Gain |
|---------------------|--------|-----------------|-----------------|-----------------|------|
| YCB-Video (RGB-D, unseen instances) | Med°↓ / Acc@5°↑ / Acc@2cm↑ | **4.0° / 61.9 / 91.9** | 10.3° / 33.9 / 46.5 | – | +28.0 (5°) / +45.4 (2cm) |
| HOPE (RGB-D, unseen instances) | Med°↓ / Acc@5°↑ / Acc@2cm↑ | **4.2° / 57.0 / 91.5** | 53.4° / 25.7 / 55.7 | – | +31.3 (5°) / +35.8 (2cm) |
| YCB-Video (RGB + MoGe-2) | Med°↓ / Acc@5°↑ / Acc@2cm↑ | **8.9° / 27.9 / 3.4** | 15.5° / 14.4 / 1.5 | 91.4° / 1.4 / – (OriAny) | Strong rotation; monocular translation limited by depth scale |
| Omni6D (13 unseen categories, zero-shot) | IoU50 / 5°5cm / 10°5cm | **50.71 / 26.42 / 32.26** | – | 36.85 / 3.37 / 8.51 (DualPoseNet*) | Zero-shot far exceeds Omni6D-trained baselines |
| HANDAL (5 unseen categories, 25 samples) | 5°5cm / 10°5cm / Med°↓ | **64.0 / 76.0 / 3.3°** | 4.0 / 28.0 / 33.9° | 0.0 / 8.0 / 68.1° (OriAny†) | +60.0 at 5°5cm; 3.3° median rotation error |

Note: In Omni6D, DualPoseNet* is trained on Omni6D_train and tested on held-out categories, whereas UniPose9D is evaluated zero-shot. In HANDAL, OriAny† predicts rotation only and receives ground-truth translation.

### Ablation Study
**Table 3: Component ablation on NOCS REAL275 (%).**

| Config | IoU75 | 5°2cm | 5°5cm | 10°2cm | 10°5cm | Note |
|--------|-------|-------|-------|--------|--------|------|
| Full model (Ours) | **48.1** | **45.4** | **60.2** | **63.6** | **82.9** | full model |
| w/o PointNet features | 22.9 | 24.5 | 34.2 | 40.0 | 70.3 | Largest IoU75 collapse (-25.2) and -26.0 at 5°5cm |
| w/o flow matching | 41.5 | 25.9 | 33.2 | 50.1 | 65.1 | Direct $\ell_2$ regression drops 5°5cm by 27.0 points |
| w/o point-pair sampling | 44.7 | 36.9 | 51.6 | 55.1 | 77.5 | Per-point prediction drops 5°5cm by 8.6 points |
| w/o scale decoupling | 44.5 | 44.0 | 57.5 | 61.2 | 80.5 | Removing pairwise scale calibration drops IoU75 by 3.6 |
| Plain RANSAC | 43.4 | 43.7 | 58.2 | 59.7 | 78.9 | Standard similarity-transform RANSAC drops IoU75 by 4.7 |

### Key Findings
- **Flow matching and local 3D geometry are the primary drivers**: Replacing Gaussian-mixture flow matching with direct $\ell_2$ regression causes a 27.0-point drop in REAL275 5°5cm mAP (60.2 to 33.2), underscoring the necessity of multimodal modeling for symmetric objects. Dropping PointNet features halves IoU75 (48.1 to 22.9), confirming that DINOv2 semantics alone cannot anchor accurate 3D geometry and box bounds.
- **Clear accuracy-latency sweet spot at $T=3{,}000$ pairs**: On one RTX A6000, the default $T=10{,}000$ pairs incur 2.784 s pose-stage latency, of which ODE flow sampling consumes 2.360 s (84.8%). Reducing the budget to $T=3{,}000$ pairs cuts latency to 0.979 s (1.17 GiB GPU memory) while slightly improving REAL275 5°5cm mAP to 60.3.
- **Robust solver settings, but monocular depth scale remains a bottleneck**: The adaptive threshold ($0.05\bar{s}_\infty$) outperforms fixed 1 cm, 2 cm, and 5 cm thresholds, and 1 to 3 hops stay within 0.3 points at 5°5cm. Under REAL275 perturbations, 10% depth outliers reduce 5°5cm mAP by 3.6 points and 10% mask erosion reduces it by 2.4 points. In RGB-only mode with MoGe-2 depth, median rotation error stays reasonable (7.6°–8.9°), but Acc@2cm plummets from >91% to 1.5%–3.4% due to monocular metric-scale errors.

## Highlights & Insights
- **Explicit scale decoupling via pairwise distance ratios**: Instead of estimating scalar scale jointly with rotation and translation inside RANSAC—where outliers easily skew scale—UniPose9D exploits the metric distance between each sampled pair to compute $\gamma_{\mathcal{T}}$ upfront and reduce alignment to rigid $SE(3)$ fitting.
- **Symmetry handling without explicit symmetry annotation**: Category-level pipelines typically require manually annotated symmetry groups per class, which breaks down in category-agnostic settings. Joint 9D Gaussian-mixture flow matching handles arbitrary rotational symmetries implicitly while keeping training simulation-free.
- **Category-agnostic scaling beats category specialists under unified training**: Appendix Table S1 reveals that strong category specialists degrade severely when trained jointly across a 190-category four-dataset mixture (CleanPose drops from 61.6 to 4.0 on REAL275 5°2cm), whereas UniPose9D scales cleanly across heterogeneous datasets without category heads.
- **Transferable architecture pattern**: Combining foundation visual semantics (DINOv2), lightweight multi-radius local geometry (PointNet), context-aware pairwise multimodal generation, and an analytical geometric solver transfers naturally to robotic grasp pose prediction, articulated part pose estimation, and cross-scene 3D object registration.

## Limitations & Future Work
- **High inference latency from ODE flow sampling**: At $T=10{,}000$ pairs with 16 ODE steps, pose estimation takes 2.784 s per object (2.360 s in flow sampling) excluding upstream mask and depth prediction; even at 3,000 pairs it takes ~1 s, which is too slow for high-frequency closed-loop robotic control. Few-step flow distillation or smarter pair selection is a clear next step.
- **Dependence on mask and metric depth quality**: The pipeline assumes an upstream instance mask/ROI and degrades sharply in metric translation under monocular predicted depth (1.5%–3.4% Acc@2cm). Severe occlusions (leaving too few reliable pairs) and very thin structures (creating box-size and orientation ambiguity) also trigger failure modes.
- **Scope limited to indoor rigid objects**: Training and evaluation focus on rigid indoor objects of moderate size, leaving outdoor large-scale objects, articulated bodies, and deformable items unaddressed. Moreover, while unseen-category splits are excluded from pose training, pretrained backbones (DINOv2 and MoGe-2) may have encountered related visual categories during pretraining.

## Related Work & Insights
- **vs CPPF / CPPF++**: Both exploit point-pair geometry for occlusion robustness, but CPPF/CPPF++ rely on point-pair voting trained per category. UniPose9D upgrades point-pair reasoning with DINOv2-PointNet fusion, cross-tuple Transformer context, and GMFlow, outperforming CPPF++ by a large margin on PACE IoU50 (40.1 vs. 4.4) with a single category-agnostic model.
- **vs GenPose++**: Both are generalizable generative pose estimators, yet GenPose++ diffuses directly in pose space and trails UniPose9D on both in-domain and cross-domain transfer (e.g., PACE IoU50 18.6 vs. 40.1; YCB-Video Acc@5° 33.9% vs. 61.9%), showing that multimodal correspondence generation paired with geometric alignment generalizes better than direct pose generation.
- **vs CleanPose / SecondPose**: These category-level specialists achieve higher scores on single-dataset fixed-taxonomy benchmarks (e.g., CleanPose 67.6 vs. 60.2 on REAL275 5°5cm), but collapse when trained jointly across multi-dataset taxonomies. UniPose9D trades a modest gap against single-domain specialists for zero category priors and unified generalization across eight datasets.
- **vs Orient Anything / FoundationPose**: Orient Anything predicts single-image rotation without translation or metric scale, while FoundationPose requires a target CAD mesh or multi-view reference images. UniPose9D fills the complementary niche of full 9D pose estimation from a single localized observation without target references.

## Rating
- Novelty: ⭐⭐⭐⭐ Thoughtfully combines point-pair NOCS, Gaussian-mixture flow matching, and scale-decoupled N-hop Umeyama into a clean category-agnostic 9D pose framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across eight datasets (four in-domain, two cross-domain, two unseen-category benchmarks) plus unified-training baselines, ablations, latency profiling, and input perturbations.
- Writing Quality: ⭐⭐⭐⭐ Clear motivation, transparent architectural and algorithmic details in the appendix, and candid discussion of monocular translation bottlenecks and protocol differences.
- Value: ⭐⭐⭐⭐⭐ Open-source single-checkpoint unified model with strong reuse potential as a practical baseline for reference-free, category-agnostic 3D object perception.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching](ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc.md)
- [\[ICLR 2027\] TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations](trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen.md)
- [\[ICLR 2027\] Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery](hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery.md)
- [\[AAAI 2027\] PRISM: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations](../../AAAI2027/localization_slam/prism_prompt-queried_rotation-equivariant_representations_for_outdoor_point_clou.md)
- [\[AAAI 2027\] RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations](../../AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations.md)

</div>

<!-- RELATED:END -->
