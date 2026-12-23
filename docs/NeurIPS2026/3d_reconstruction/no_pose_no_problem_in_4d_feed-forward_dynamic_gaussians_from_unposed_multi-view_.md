---
title: '[Paper Note] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from
  Unposed Multi-View Videos'
description: '[NeurIPS 2026][3D Reconstruction & Rendering][4D Gaussian Splatting]
  NoPo4D presents the first feed-forward 4D Gaussian splatting system for unposed
  dynamic multi-view video by decomposing Gaussian motion into 2D optical flow and
  depth displacement.'
tags:
- NeurIPS 2026
- 3D Reconstruction & Rendering
- 4D Gaussian Splatting
- Feed-Forward Reconstruction
- Pose-Free
date: 2026-10-25
content_hash: 01f0a2c32d2d2e5b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/) for clean math rendering, diagrams, and cross-venue search.

# No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22190](https://arxiv.org/abs/2605.22190)  
**Code**: [https://github.com/bralani/nopo4d_html](https://bralani.github.io/nopo4d_html/)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: 4D Gaussian Splatting, feed-forward reconstruction, pose-free, multi-view dynamic video, motion decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/)  

## TL;DR
Addressing the unexplored quadrant of unposed multi-view dynamic video reconstruction, NoPo4D introduces the first feed-forward 4D Gaussian splatting framework that decomposes Gaussian motion into 2D image-plane shifts and depth displacements supervised directly by optical flow, enabling high-fidelity dynamic novel-view synthesis in seconds.

## Background & Motivation
Reconstructing dynamic 3D scenes from a handful of time-synchronized video streams without calibrated camera poses and per-scene optimization would make free-viewpoint video capture practical for applications ranging from augmented reality and robotics to performance capture and sports analysis. However, achieving this in unconstrained real-world settings requires a system to simultaneously solve three intertwined problems in a single feed-forward pass: modeling dynamic deformation, aggregating geometric clues across sparse viewpoints, and estimating metric scene structure without known camera poses.

Existing feed-forward neural radiance field and 3D Gaussian splatting methods address only isolated subsets of this design space. Feed-forward multi-view systems like DUSt3R, NoPoSplat, and FLARE operate exclusively on static environments. Meanwhile, recent feed-forward dynamic approaches like 4DGT and NeoVerse are largely constrained to monocular video; their motion supervision either couples tightly to differentiable rendering and accurate poses or demands dense 3D motion ground truth that is unattainable at scale. For multi-view dynamic sequences, DGGT is restricted to autonomous driving domains, while methods like MonoFusion rely on expensive per-scene test-time optimization that takes minutes to hours.

The core tension lies in supervising the motion of spatiotemporal Gaussians in the absence of ground-truth poses or 3D flow annotations: supervising 3D velocities through differentiable flow rendering amplifies camera pose errors and causes training divergence, while direct 3D supervision lacks scalable data. The authors' angle of attack is to ground 3D dynamics into unprojected camera geometry. **The core idea is to decompose 4D Gaussian motion into per-pixel image-plane shifts and depth displacements, supervising the 2D shifts directly via pseudo-ground-truth optical flow without rendering, coupled with a bidirectional motion encoder and view-dependent opacity to build the first general-purpose pose-free multi-view dynamic feed-forward reconstruction model.**

## Method

### Overall Architecture
The input to NoPo4D consists of $C$ uncalibrated, time-synchronized video streams $\mathcal{I} = \{(\mathbf{I}^c_t)_{t=1}^T\}_{c=1}^C$ recorded from a static rig. The framework predicts per-camera intrinsics $\hat{\mathbf{K}}^c$, extrinsics $(\hat{\mathbf{R}}^c, \hat{\mathbf{t}}^c)$, and a set of $G$ 4D Gaussians carrying both static and dynamic parameters in a single pass. The pipeline progresses through three key stages: a Depth Anything 3 (DA3) transformer backbone extracts multi-view tokens, and frozen geometry heads regress per-frame depth and camera parameters; each pixel is unprojected into 3D space to instantiate Gaussian centers $\boldsymbol{\mu}$, while a DPT head predicts static covariance, color, and spherical harmonic (SH) opacity; finally, a bidirectional motion encoder aggregates tokens across frames and views to predict decomposed 2D shifts and depth changes, converting them into 3D velocities for 4D differentiable splatting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Synchronized Video<br/>C cameras × T frames"] --> B["DA3 Feature Backbone & Heads<br/>Temporal tokens + alternating attention"]
    B --> C["Static Attributes & Unprojection<br/>Inverse projection to μ + DPT for R, s, c"]
    B --> D["View-Dependent Opacity<br/>Spherical harmonics degree k for α"]
    B --> E["Bidirectional Motion Encoder<br/>Joint self-attention over 2CN tokens"]
    E --> F["Decomposed Motion & 3D Velocities<br/>Predict (Δx, Δy, Δd) + optical flow loss"]
    C & D & F --> G["4D Gaussian Representation<br/>Differentiable rasterization & rendering"]
```

### Key Designs

**1. Decomposed Motion Parameterization: Bypassing 3D GT and Differentiable Rendering Coupling**

Prior feed-forward dynamic Gaussian methods predict 3D velocity vectors directly, requiring either expensive 3D ground truth or differentiable rendering of flow fields. In an unposed multi-view regime, rendering flow introduces severe sensitivity to pose inaccuracies, causing gradient noise to blow up. To resolve this, NoPo4D decomposes Gaussian motion into per-pixel 2D image-plane shifts $(\Delta x, \Delta y)$ and an axial depth displacement $\Delta d$. Because each Gaussian corresponds one-to-one with an input pixel, the predicted 2D shift directly represents the pixel's motion, allowing direct $\mathcal{L}_1$ supervision from off-the-shelf pseudo ground-truth flow (SEA-RAFT) without differentiable rendering. The camera-space displacement is then computed analytically via the predicted intrinsics:
$$\Delta \mathbf{X}_{\text{cam}} = \begin{pmatrix} \frac{(x + \Delta x - c_x)\hat{\mathbf{D}}^c_{t+1} - (x - c_x)\hat{\mathbf{D}}^c_t}{f_x} \\[4pt] \frac{(y + \Delta y - c_y)\hat{\mathbf{D}}^c_{t+1} - (y - c_y)\hat{\mathbf{D}}^c_t}{f_y} \\[4pt] \hat{\mathbf{D}}^c_{t+1} - \hat{\mathbf{D}}^c_t \end{pmatrix}$$
Rotating by the predicted extrinsics $\hat{\mathbf{R}}^c$ and scaling by $\Delta t$ yields the world-space linear velocity $\mathbf{v}_g^+ = \hat{\mathbf{R}}^c \Delta \mathbf{X}_{\text{cam}} / \Delta t$. This formulation provides clean, stable gradient signals during unposed training.

**2. Bidirectional Motion Encoder: Joint Cross-View and Cross-Timestep Feature Aggregation**

Estimating motion on individual views independently degrades physical consistency across cameras. The bidirectional motion encoder $\mathcal{M}$ takes consecutive frame pairs $(t, t+1)$, concatenates tokens across all $C$ camera views with learnable source/neighbor frame embeddings, and runs joint self-attention across the combined $2CN$ tokens. This allows the network to simultaneously leverage epipolar stereo constraints across viewpoints and temporal correspondence across frames. The processed tokens are split into forward and backward sequences and decoded by a shared DPT head, which outputs the 2D shifts, depth displacements, angular velocities $\boldsymbol{\omega}_g^\pm$, a per-pixel motion gate $\rho_g \in (0, 1)$ that suppresses motion in static regions, and temporal covariance $\sigma_g$.

**3. View-Dependent Opacity: Mitigating Cross-View and Cross-Timestep Misalignments**

In pose-free multi-view reconstruction, imperfect predicted depth maps and minor pose calibration discrepancies inevitably lead to spatial misalignments among Gaussians generated from different cameras. With standard isotropic scalar opacity, misaligned Gaussians create severe ghosting and cloud-like artifacts when viewed from neighboring cameras. NoPo4D parameterizes opacity using degree-$k$ spherical harmonics (SH) coefficients $\alpha_g \in \mathbb{R}^{(k+1)^2}$. This turns opacity into a learned, view-conditioned confidence mask: a Gaussian remains opaque when viewed from its originating camera angle, but fades to transparent when seen from viewing angles where geometric disagreement occurs, effectively suppressing misalignment artifacts.

### Loss & Training
The overall training objective combines photometric reconstruction, flow motion supervision, depth consistency, and teacher distillation:
$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \lambda_{\text{motion}}\mathcal{L}_{\text{motion}} + \lambda_{\text{consis}}\mathcal{L}_{\text{consis}} + \mathcal{L}_{\text{distill}}$$
The reconstruction loss $\mathcal{L}_{\text{recon}} = \lambda_{\text{MSE}}\mathcal{L}_{\text{MSE}} + \lambda_{\text{SSIM}}\mathcal{L}_{\text{SSIM}} + \lambda_{\text{LPIPS}}\mathcal{L}_{\text{LPIPS}}$ evaluates target frames aligned via a two-pass Umeyama Sim(3) algorithm. The motion loss applies only to pixels with flow magnitude $>2$ pixels ($\Omega'$):
$$\mathcal{L}_{\text{motion}} = \frac{\lambda_{\text{flow}}}{|\Omega'|} \sum_{p \in \Omega'} \|(\Delta x, \Delta y)(p) - \mathbf{f}^*(p)\|_1$$
The distillation loss $\mathcal{L}_{\text{distill}}$ penalizes Huber pose error, depth error, and surface normal error against a frozen DA3 Giant teacher. Training follows a two-stage curriculum: Stage 1 trains on single-view videos for static geometry and head initialization (20k steps); Stage 2 extends to multi-camera batches (1–4 cameras, 20k steps) with temporal strides warmed up from 4 to 8. An optional 100-step photometric post-optimization refines predictions at test time in under 5 seconds.

## Key Experimental Results

### Main Results
NoPo4D was evaluated on the in-distribution ExoRecon benchmark and three out-of-distribution (OOD) datasets (Immersive Light Field, Kubric, and N3DV). On ExoRecon, NoPo4D outperforms the retrained feed-forward baseline DGGT by nearly 9 dB in PSNR, and with 5-second post-optimization it surpasses the per-scene optimization state-of-the-art MonoFusion.

| Dataset | Type | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ExoRecon** | Per-scene Opt. (Posed) | MonoFusion | 30.43 | **0.930** | **0.060** |
| ExoRecon | Feed-Forward (Unposed) | DGGT (EgoExo4D) | 20.44 | 0.704 | 0.418 |
| ExoRecon | Feed-Forward (Unposed) | NeoVerse | 20.03 | 0.714 | 0.354 |
| ExoRecon | Feed-Forward (Unposed) | **NoPo4D (Ours)** | **29.15** | 0.886 | 0.125 |
| ExoRecon | 100-step Post-Opt. | **NoPo4D (post-opt.)** | **31.95** | 0.928 | 0.075 |
| **Kubric** | Feed-Forward (Unposed) | DGGT | 20.14 | 0.530 | 0.430 |
| Kubric | Feed-Forward (Unposed) | NeoVerse (in-dist.) | 16.86 | 0.500 | 0.520 |
| Kubric | Feed-Forward (Unposed) | **NoPo4D (Ours)** | **23.61** | **0.739** | **0.256** |
| Kubric | 100-step Post-Opt. | **NoPo4D (post-opt.)** | **28.17** | **0.838** | **0.159** |
| **N3DV (Input Views)** | Feed-Forward (Unposed) | DGGT | 23.08 | 0.749 | 0.268 |
| N3DV (Input Views) | Feed-Forward (Unposed) | NeoVerse | 24.50 | 0.789 | 0.313 |
| N3DV (Input Views) | Feed-Forward (Unposed) | **NoPo4D (Ours)** | **28.43** | **0.905** | **0.144** |
| N3DV (Input Views) | 100-step Post-Opt. | **NoPo4D (post-opt.)** | **31.79** | **0.956** | **0.089** |

### Ablation Study
Ablations on ExoRecon evaluate the architectural components and auxiliary loss formulations.

| Config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Note |
| :--- | :--- | :--- | :--- | :--- |
| **Full NoPo4D** | **29.15** | **0.886** | **0.125** | Complete model with all modules and losses |
| No opacity SH | 21.61 | 0.758 | 0.247 | Drops 7.54 dB; cannot mask misaligned geometry |
| No motion branch | 22.97 | 0.856 | 0.161 | Drops 6.18 dB; loses joint cross-view temporal attention |
| No decomposition | 27.67 | 0.865 | 0.129 | Predicts 3D velocity via rendered flow; drops 1.48 dB |
| No temporal encoding | 27.69 | 0.861 | 0.125 | Drops 1.46 dB; lacks explicit temporal tokens |
| w/o Distillation loss | 25.91 | 0.815 | 0.159 | Drops 3.24 dB; drifts from pretrained geometry |
| w/o Consistency loss | 28.02 | 0.867 | 0.122 | Drops 1.13 dB; weakens cross-view depth coherence |
| w/o Flow loss | 28.19 | 0.869 | 0.125 | Drops 0.96 dB; dynamic velocities collapse toward zero |
| Recon + Consis only | 3.51 | 0.238 | 0.803 | Degenerate collapse without geometric anchoring |

### Key Findings
- **SH Opacity and Motion Branch are Vital**: Removing view-dependent SH opacity causes the largest drop (−7.54 dB PSNR), and removing the motion branch drops performance by −6.18 dB PSNR, demonstrating that angular masking and cross-view temporal aggregation are essential for unposed 4D splatting.
- **Decomposition Avoids Divergence**: Discarding both motion decomposition and flow supervision causes training loss to diverge within several thousand steps as predicted velocity magnitudes blow up.
- **Linear Multi-View Scaling**: At inference, scaling from 2 to 12 cameras incurs only a graceful drop of ~4.7 dB PSNR while memory grows linearly under 27 GB (in contrast to DGGT exploding to 50 GB and 15 seconds).

## Highlights & Insights
- **Decoupling 3D Velocity into 2D Flow and 1D Depth**: Splitting complex 3D trajectory prediction into 2D pixel displacement and axial depth change unlocks direct optical flow supervision without rendering overhead, stabilizing training in unposed settings.
- **Spherical Harmonics for Opacity Confidence**: Repurposing spherical harmonics from color representation to opacity modeling creates a directional confidence filter, effectively pruning misaligned geometry across viewpoints.
- **Selective Fine-Tuning Strategy**: Keeping the depth and camera heads frozen while fine-tuning all 16 alternating attention layers preserves foundational geometric priors while adapting cross-view representations, outperforming full fine-tuning by over 4 dB PSNR.

## Limitations & Future Work
- **Static Rig Assumption**: NoPo4D assumes cameras are mounted on a rigid static array, averaging pose predictions across frames; moving cameras cause pose collapse.
- **Teacher Quality Bottleneck**: Performance relies on pseudo ground-truth from SEA-RAFT and DA3 Giant, meaning teacher errors in rapid motion or specular regions propagate to the model.
- **First-Order Motion Dynamics**: The velocity decomposition is first-order in time, making it challenging to represent complex non-linear accelerations over longer intervals.

## Related Work & Insights
- **vs NoPoSplat / FLARE / AnySplat**: These approaches pioneeringly solve unposed feed-forward Gaussian splatting, but are restricted to static scenes. NoPo4D introduces dynamic decomposed parameterization to lift pose-free reconstruction to 4D.
- **vs 4DGT / NeoVerse**: 4DGT assumes known poses and monocular video, while NeoVerse requires 3D motion supervision. NoPo4D processes multi-view uncalibrated video using purely 2D flow supervision.
- **vs DGGT**: DGGT handles unposed multi-view dynamic sequences but is tailored to automotive driving scenes. NoPo4D operates on general open-world environments and demonstrates superior scaling efficiency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Fills the empty quadrant of unposed, feed-forward, multi-view dynamic 4D Gaussian reconstruction with an elegant motion decomposition.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across four diverse benchmarks, comprehensive ablations of architecture and losses, plus backbone fine-tuning analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear logical progression, crisp quadrant categorization, and well-motivated mathematical derivations.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital stepping stone toward real-time, in-the-wild free-viewpoint video capture without calibration hardware.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MvFFN: Multi-view Floor-Plan Feed-Forward Network for Unposed Wide-Baseline Panorama Layout Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/mvffn_multi-view_floor-plan_feed-forward_network_for_unposed_wide-baseline_panor/)
- [\[CVPR 2026\] TokenSplat: Token-aligned 3D Gaussian Splatting for Feed-forward Pose-free Reconstruction](https://en.papernotes.org/CVPR2026/3d_reconstruction/tokensplat_token-aligned_3d_gaussian_splatting_for_feed-forward_pose-free_recons/)
- [\[ECCV 2026\] Raymap-Guided Coupling for Drift-Robust Unposed Feed-Forward 3D Reconstruction](https://en.papernotes.org/ECCV2026/3d_reconstruction/raymap-guided_coupling_for_drift-robust_unposed_feed-forward_3d_reconstruction/)
- [\[ICCV 2025\] No Pose at All: Self-Supervised Pose-Free 3D Gaussian Splatting from Sparse Views](https://en.papernotes.org/ICCV2025/3d_reconstruction/no_pose_at_all_self-supervised_pose-free_3d_gaussian_splatting_from_sparse_views/)
- [\[NeurIPS 2026\] MvFFN: Multi-View Floor-Plan Feed-Forward Network for Unposed Wide-Baseline Indoor Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/mvffn_multi_view_floor_plan_feed_forward_network_for_unposed_wide_baseline_/)

</div>

<!-- RELATED:END -->
