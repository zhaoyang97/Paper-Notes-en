---
title: >-
  [Paper Note] RGB-Only Supervised Camera Parameter Optimization in Dynamic Scenes
description: >-
  [NeurIPS 2025 Spotlight][3D Vision][camera parameter estimation] ROS-Cam proposes a camera parameter (focal length + pose) optimization method for dynamic scenes supervised solely by a single RGB video. It achieves state-of-the-art accuracy and fastest runtime across 5 datasets via three key contributions: a patch-wise tracking filter for sparse, robust correspondences; a Cauchy distribution-based outlier-aware joint optimization that adaptively down-weights moving objects…
tags:
  - "NeurIPS 2025 Spotlight"
  - "Geometric Matching & Localization"
  - "camera parameter estimation"
  - "dynamic scene"
  - "RGB-only supervision"
  - "outlier-aware optimization"
  - "visual odometry"
date: 2026-05-08
content_hash: 6c864166026e8372
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/localization_slam/rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/localization_slam/rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes/) for clean math rendering, diagrams, and cross-venue search.

# RGB-Only Supervised Camera Parameter Optimization in Dynamic Scenes

**Conference**: NeurIPS 2025 Spotlight  
**arXiv**: [2509.15123](https://arxiv.org/abs/2509.15123)  
**Code**: None  
**Area**: Geometric Matching & Localization  
**Keywords**: camera parameter estimation, dynamic scene, RGB-only supervision, outlier-aware optimization, visual odometry  
**Web**: [https://en.papernotes.org/NeurIPS2025/localization_slam/rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes/](https://en.papernotes.org/NeurIPS2025/localization_slam/rgb-only_supervised_camera_parameter_optimization_in_dynamic_scenes/)  

## TL;DR
ROS-Cam proposes a camera parameter (focal length + pose) optimization method for dynamic scenes supervised solely by a single RGB video. It achieves state-of-the-art accuracy and fastest runtime across 5 datasets via three key contributions: a patch-wise tracking filter for sparse, robust correspondences; a Cauchy distribution-based outlier-aware joint optimization that adaptively down-weights moving objects; and a two-stage optimization strategy grounded in Softplus/convex minimax analysis.

## Background & Motivation

**Background**: COLMAP is the de facto standard for camera parameter estimation in static scenes, but handling dynamic scenes requires ground-truth motion masks to exclude moving objects. Numerous improved methods have emerged (categorized in Table 1), yet the vast majority rely on additional priors: GT focal length (CF-3DGS, Nope-NeRF), GT motion masks (GFlow, LEAP-VO), metric depth (DROID-SLAM), or GT 3D point clouds and poses (DUSt3R, Monst3R, Cut3R). Such priors are generally unavailable in casually captured videos.

**Limitations of Prior Work**: (a) The few existing RGB-only methods (VGGSfM, FlowMap, casualSAM) either cannot handle dynamic scenes or rely on multiple pretrained dense prediction models (RAFT/CoTracker/MiDAS) for pseudo-supervision — failure of any single model degrades overall performance; (b) none can adaptively exclude moving outliers without GT motion priors; (c) computational latency is high.

**Key Challenge**: Can camera focal length and pose be estimated accurately and efficiently in dynamic scenes using only RGB video — the most minimal form of supervision? This simultaneously requires resolving three challenges: sparse and robust tracking correspondences, adaptive exclusion of moving objects, and efficient stable optimization convergence.

**Key Insight**: The method establishes maximally sparse hinge-based tracking correspondences (relying only on a point-tracking model rather than dense predictors), models uncertainty via a Cauchy distribution to down-weight moving outlier point pairs (rather than segmenting or detecting them), and employs a two-stage optimization strategy to balance fast and precise convergence. **Core Idea**: Extract the most robust information (sparse high-gradient tracking points) with minimal dependencies (PT model only), and jointly optimize camera parameters and 3D calibration points using the most robust uncertainty model (heavy-tailed Cauchy distribution).

## Method

### Overall Architecture
Given an $N$-frame RGB video, ROS-Cam first extracts $H$ sparse, robust tracking trajectories from the output of a PT model via Patch-wise Tracking Filters, which serve as pseudo-supervision. Each trajectory corresponds to a learnable 3D calibration point $P^{cali}$. The method then jointly optimizes the calibration points, focal length $f$, rotation quaternions $Q$, translations $t$, and uncertainty parameters $\Gamma$. The estimated camera parameters are finally fed into 4DGS for 4D scene reconstruction.

### Key Designs

1. **Patch-wise Tracking Filters**:

    - **Function**: Extract the sparsest and most robust tracking trajectories from a pretrained point-tracking model's output as pseudo-supervision for optimization.
    - **Mechanism**: A cascade of four filters — (a) *Patch-wise Texture Filter*: divides the image into $w \times w$ patches, computes intensity variance per patch, and retains only texture-rich patches (high variance = easier to track); (b) *Patch-wise Gradient Filter*: selects the pixel with the maximum gradient magnitude within each selected patch as the tracking point; (c) *Visibility Filter*: discards trajectories that become invisible at any frame (avoiding re-appearance tracking errors due to occlusion); (d) *Patch-wise Distribution Filter*: when multiple trajectories fall within the same patch, retains only the one with the highest gradient to ensure spatially uniform coverage.
    - **Design Motivation**: The attention mechanism of PT models tracks texture-rich/high-gradient points more accurately (exploiting rather than fighting the PT model's characteristics). Maximal sparsity significantly reduces the number of learnable parameters and computational cost while improving robustness.

2. **Outlier-aware Joint Optimization**:

    - **Function**: Adaptively reduce the influence of moving object correspondences on optimization without relying on any motion prior or mask.
    - **Mechanism**: Each 3D calibration point $P^{cali}_h$ is associated with an uncertainty parameter $\Gamma_h$ (kept positive via Softplus). An Average Cumulative Projection (ACP) Error is proposed, accumulating and averaging the projection error of each calibration point across all frames. The Cauchy Loss is formulated as $\mathcal{L} = \frac{1}{H}\sum \log\!\left(\Gamma + E^2_{ACP}/\Gamma\right)$, where calibration points on moving objects incur high ACP error due to triangulation inconsistency, yielding large learned $\Gamma$ and thus being down-weighted. Rotation is parameterized via quaternions (avoiding orthogonality constraints).
    - **Design Motivation**: The Cauchy distribution handles heavy tails (large errors from moving outliers) more effectively than the Gaussian distribution, and its log-likelihood form naturally yields a Cauchy Loss that is inherently robust to large errors. Associating uncertainty with sparse 3D points (rather than 2D pixels) drastically reduces parameter count — casualSAM has $424 \times 270 \times 480$ uncertainty parameters on NeRF-DS scenes, whereas ROS-Cam has only 440.

3. **Two-stage Optimization Strategy**:

    - **Function**: Accelerate convergence and avoid local minima.
    - **Mechanism**: *Stage 1* — fixes $\Gamma^{raw}=1$ (no uncertainty learning) and optimizes only $P^{cali}/f/Q/t$, leveraging the approximation $\text{Softplus}(1)\approx\ln 2$ for rapid convergence to a coarse solution. *Stage 2* — initializes $\Gamma^{raw}$ from Stage 1 ACP errors (based on the optimal solution $x^*=\sqrt{O}$ of the convex sub-term $\Phi = x + O/x$ in the Cauchy Loss), then jointly optimizes all parameters, enabling correct down-weighting of moving objects for further refinement.
    - **Design Motivation**: Joint optimization of $\Gamma$ from scratch is prone to unstable convergence due to the non-convexity of the Cauchy Loss. The two-stage strategy is derived from analytical examination of the asymptotic behavior of Softplus and the convex sub-term of the Cauchy Loss — a theoretically grounded engineering design rather than a heuristic trick.

### Loss & Training
Total loss: $\mathcal{L}_{total} = \mathcal{L}_{cauchy} + R_{depth}$. $\mathcal{L}_{cauchy}$ is the Cauchy Loss (primary term); $R_{depth} = \frac{1}{N}\sum -\text{ReLU}(P^{proj\text{-}homo}[:,3])$ is a depth regularization term encouraging positive depth. Stage 1 runs for 200 iterations; Stage 2 runs for 50 iterations.

## Key Experimental Results

### Main Results

| Method | Supervision | NeRF-DS PSNR↑ | DAVIS PSNR↑ | TUM ATE↓ | TUM RPE_t↓ | Runtime |
|--------|-------------|---------------|-------------|----------|-----------|---------|
| COLMAP (w/ mask) | GT motion mask | 32.17 | — | — | — | 1.5 h |
| casualSAM | RGB-only | 21.23 | 19.03 | 0.071 | 0.010 | 10.5 h |
| Robust-CVD | RGB-only | — | — | 0.153 | 0.026 | — |
| **ROS-Cam** | **RGB-only** | **33.55** | **22.29** | **0.065** | **0.010** | **0.83 h** |

| Method | iPhone Avg. PSNR↑ | Type |
|--------|------------------|------|
| Record3D | ~25.5 | LiDAR sensor |
| COLMAP (w/o mask) | ~21.0 | RGB-only (static) |
| **ROS-Cam** | **~25.2** | RGB-only |

### Ablation Study

| Configuration | NeRF-DS PSNR↑ | Notes |
|---------------|---------------|-------|
| Full (ROS-Cam) | 33.55 | Complete method |
| w/o two-stage | 25.95 | Removed two-stage → unstable convergence |
| w/o $\Gamma$ | 26.44 | Removed uncertainty → cannot exclude moving outliers |
| w/o $E_{ACP}$ | 23.56 | Removed ACP error → worst performance |
| w/o texture filter | 25.99 | Degraded tracking point quality |
| w/o gradient filter | 26.04 | Degraded tracking point quality |
| w/o distribution filter | 26.02 | Non-uniform clustering of tracking points |

### Key Findings
- ROS-Cam achieves PSNR 33.55 on NeRF-DS, surpassing COLMAP with GT motion masks (32.17) — pure RGB supervision outperforms GT mask supervision.
- Runtime scales approximately linearly (~1/800 hours per frame), whereas COLMAP scales near-exponentially — the advantage grows for longer videos.
- Pose accuracy on TUM-dynamics (ATE = 0.065) is competitive with or superior to methods using stronger supervision, such as DROID-SLAM (0.043, requires GT focal length + metric depth) and Monst3R (0.098, requires GT 3D point clouds).
- Ablation results confirm that every component contributes significantly; the ACP error and uncertainty parameters are the two most critical designs.

## Highlights & Insights
- **"Minimal supervision = maximal generalization" philosophy**: By minimizing reliance on pretrained models and external priors, the method avoids the cascading risk of any single prior source failing.
- The sparse association of uncertainty parameters with 3D points (rather than 2D pixels) is an elegant engineering decision — reducing parameter count by orders of magnitude while maintaining performance.
- The choice of Cauchy Loss is theoretically motivated (heavy-tail robustness) and naturally complements the ACP error, forming a self-consistent robust estimation framework.
- The two-stage optimization is not a simple coarse-to-fine scheme, but a theoretically guided design derived from analytical examination of Softplus asymptotic behavior and the convex sub-term of the Cauchy Loss.

## Limitations & Future Work
- Assumes a pinhole camera model with constant focal length; not applicable to fisheye or zoom lenses.
- Extreme dynamic scenes (where nearly all objects are in motion with very few static points) may cause triangulation degeneracy.
- The accuracy ceiling of RGB-only methods remains below that of direct measurement approaches such as LiDAR.
- Performance on some high-speed motion sequences in MPI-Sintel (e.g., ambush_4/5) falls below casualSAM.

## Related Work & Insights
- **Sparse vs. dense trade-off**: This work demonstrates that for camera estimation, "sparse but high-quality" correspondences significantly outperform "dense but noisy" pseudo-supervision.
- **Cauchy distribution in robust estimation**: The framework is generalizable to other optimization problems requiring outlier resistance.
- **Impact on 4D reconstruction pipelines**: ROS-Cam can serve as a front-end replacement for COLMAP in any 4D reconstruction method, with particular value in dynamic scenes.

## Rating
- Novelty: ⭐⭐⭐⭐ — The combination of minimal supervision and Cauchy robust estimation constitutes a distinctive design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ — Five datasets (3 real + 1 synthetic + 1 iPhone), multi-dimensional evaluation (NVS + pose + runtime), and comprehensive ablation studies.
- Writing Quality: ⭐⭐⭐⭐ — Method motivation is clearly articulated with solid theoretical analysis.
- Value: ⭐⭐⭐⭐ — Directly applicable to 3D/4D reconstruction of casually captured dynamic videos.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] D$^2$USt3R: Enhancing 3D Reconstruction for Dynamic Scenes](../3d_reconstruction/d2ust3r_enhancing_3d_reconstruction_for_dynamic_scenes.md)
- [\[CVPR 2026\] Coverage Optimization for Camera View Selection](../../CVPR2026/3d_reconstruction/coverage_optimization_for_camera_view_selection.md)
- [\[CVPR 2026\] FastEventDGS: Deformable Gaussian Splatting for Fast Dynamic Scenes from a Single Event Camera](../../CVPR2026/3d_reconstruction/fasteventdgs_deformable_gaussian_splatting_for_fast_dynamic_scenes_from_a_single.md)
- [\[CVPR 2025\] Dyn-HaMR: Recovering 4D Interacting Hand Motion from a Dynamic Camera](../../CVPR2025/human_understanding/dyn-hamr_recovering_4d_interacting_hand_motion_from_a_dynamic_camera.md)
- [\[CVPR 2025\] Joint Optimization of Neural Radiance Fields and Continuous Camera Motion from a Monocular Video](../../CVPR2025/3d_reconstruction/joint_optimization_of_neural_radiance_fields_and_continuous_camera_motion_from_a.md)

</div>

<!-- RELATED:END -->
