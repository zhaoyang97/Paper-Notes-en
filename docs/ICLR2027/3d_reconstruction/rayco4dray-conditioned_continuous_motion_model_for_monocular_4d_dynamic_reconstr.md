---
title: >-
  [Paper Note] RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][4D Dynamic Reconstruction] RayCo4D decouples ray-conditioned track measurements from sparse SE(3) pose-velocity motion nodes coupled by a WNOA prior and anchored local residuals, improving monocular 4D novel-view synthesis and continuous-time rendering.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - 4D Dynamic Reconstruction
  - 3D Gaussian Splatting
  - Continuous-Time State Estimation
date: 2026-12-19
content_hash: 8e39b985da06489a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/) for clean math rendering, diagrams, and cross-venue search.

# RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction

**Conference**: ICLR 2027  
**arXiv**: [2610.28351](https://arxiv.org/abs/2610.28351)  
**OpenReview**: [https://openreview.net/forum?id=4GHQGXqnsa](https://openreview.net/forum?id=4GHQGXqnsa)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: 4D Dynamic Reconstruction, 3D Gaussian Splatting, Continuous-Time State Estimation, WNOA Prior, Ray-Conditioned Measurements  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/](https://en.papernotes.org/ICLR2027/3d_reconstruction/rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/)  

## TL;DR
RayCo4D treats 2D long-range tracks as ray-conditioned visual measurements rather than motion states themselves, aggregating them via many-to-many local associations onto sparse continuous-time $\mathrm{SE}(3)$ pose-velocity nodes coupled by a WNOA process prior and complemented by reference-anchored per-Gaussian local residuals, advancing monocular 4D novel-view synthesis, motion correspondence, and intermediate-time rendering on DyCheck and NVIDIA.

## Background & Motivation
Monocular dynamic 3D reconstruction observes only a single viewpoint at each instant, leaving scene geometry, camera motion, and non-rigid deformation severely under-constrained while occlusions, motion blur, and tracking failures fragment cross-frame evidence. Recent 3D Gaussian Splatting (3DGS) approaches leverage long-range 2D tracks and monocular depth priors to stabilize motion recovery: MoSca initializes sparse motion-scaffold nodes directly from lifted 3D tracks, SE(3) B-splineGS initializes continuous spline control poses from lifted tracklets, and Shape of Motion supervises shared $\mathrm{SE}(3)$ motion bases with track cues.

The core tension in existing track-driven methods lies in tightly binding track identity to motion-state identity, alongside weak temporal coupling across visibility gaps. When each lifted track is tied one-to-one to a dedicated node or spline control trajectory, intermittent visibility, missing depth, or tracking breaks leave individual states poorly constrained; meanwhile, purely geometric splines without an explicit dynamical prior tend to drift or tear across unobserved intervals, causing structural distortion and temporal flicker under rapid motion and incomplete tracks.

RayCo4D approaches this problem from the perspective of continuous-time state estimation in robotics: image tracks are noisy visual measurements of an underlying 3D motion field, not the motion states themselves. **Core idea: constrain each track to a reference-time 3D query along its camera ray, pool fragmented observations across visibility intervals onto shared sparse $\mathrm{SE}(3)$ pose-velocity latent nodes through local many-to-many associations, couple neighboring states with a white-noise-on-acceleration (WNOA) process prior that also defines continuous-time interpolation, and transfer the inferred motion to Gaussians via dual-quaternion blending augmented with reference-anchored local $\mathrm{SE}(3)$ residuals.**

## Method

### Overall Architecture
Given a monocular video, RayCo4D first extracts camera poses and monocular depth with Depth Anything 3 (DA3), long-range 2D tracks with visibility and confidence via BootsTAPIR, and optical-flow epipolar cues via RAFT. The model explicitly separates visual measurements from latent motion states: each track defines a 3D query constrained along its reference camera ray and associated with $K$ nearby shared motion nodes; each node maintains an $\mathrm{SE}(3)$ pose and body-frame velocity at sparse support times coupled by a WNOA prior that analytically interpolates to any continuous timestamp; finally, shared node transforms are propagated to dynamic Gaussians through dual-quaternion blending and refined by per-Gaussian reference-anchored local $\mathrm{SE}(3)$ residuals before joint differentiable rasterization with static Gaussians.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Monocular Video Input<br/>DA3 camera/depth + BootsTAPIR tracks + RAFT flow"] --> B["Ray-Constrained Queries & Measurement-State Decoupling<br/>Optimize 3D query along reference camera ray<br/>K-NN many-to-many node blending for 2D/depth loss"]
    B --> C["Sparse SE(3) Pose-Velocity Nodes with WNOA Prior<br/>Support states every 2 frames coupled by covariance<br/>Conditional mean gives tangent-space cubic Hermite"]
    C --> D["Dual-Quaternion Shared Motion Propagation<br/>Geometric weights + learnable offsets blend node transforms"]
    D --> E["Anchored Residual Motion (ARM)<br/>Per-Gaussian 6D Hermite curve equals identity at ref time"]
    E --> F["Joint Dynamic + Static 3DGS Rendering<br/>Continuous-time novel-view synthesis & staged fitting"]
```

### Key Designs

**1. Ray-Constrained Queries & Measurement-State Decoupling: turning fragmented 2D tracks into shared geometric constraints**

Lifting each 2D track directly into a dedicated 3D motion node lets monocular depth errors and occlusions corrupt the motion scaffold. RayCo4D instead assigns each track $i$ a reliable visible reference frame $r_i$ and constrains its reference-time 3D query $\mathbf{q}_i$ strictly along the corresponding camera ray, optimizing only a single scalar depth offset $\eta_i$ rather than letting it drift freely in $\mathbb{R}^3$:

$$z_i = z_{\min} + (d_i^0 - z_{\min})\exp(\eta_i), \qquad \mathbf{q}_i = \mathbf{c}_{r_i} + z_i \mathbf{R}_{r_i}^c \mathbf{K}_{r_i}^{-1}\widetilde{\mathbf{u}}_{i, r_i}$$

Here $d_i^0$ comes from a valid depth observation (or a nearby front-facing motion node when depth is missing), and $\eta_i$ adjusts only reference geometry rather than time-varying motion. Under measurement-state decoupling (MSD), each query binds to its $K=16$ nearest latent nodes at $r_i$ via normalized Gaussian radial weights, predicts its world-space position at any time $t$ by dual-quaternion blending (DQB) of relative node transforms $\mathbf{T}_j(t)\mathbf{T}_j(r_i)^{-1}$, and evaluates confidence-weighted smooth-$\ell_1$ reprojection loss $\mathcal{L}_{\mathrm{2D}}$ and relative camera-axis depth loss $\mathcal{L}_{\mathrm{depth}}$. Because queries in the same moving region share overlapping node neighborhoods, tracks with disjoint visibility intervals or missing depth still jointly constrain the same latent motion field.

**2. Sparse $\mathrm{SE}(3)$ Pose-Velocity Nodes with WNOA Prior: unifying temporal regularization and continuous-time queries**

Visual observations occur only at discrete visible frames, whereas occlusion gaps and subframe rendering require physically coherent continuous trajectories. RayCo4D places support times $\tau_k$ at a fixed two-frame stride (including both sequence endpoints), storing an $\mathrm{SE}(3)$ pose $\mathbf{T}_{jk}$ and a 6D body-frame velocity $\bm{\nu}_{jk}$ for each shared node $j$, and couples consecutive supports with a locally linear white-noise-on-acceleration (WNOA) prior on $\mathrm{SE}(3)$. Over interval $\Delta_k=\tau_{k+1}-\tau_k$, mapping the right-endpoint pose and velocity into the left-endpoint tangent space yields $\bm{\xi}_{jk}^+=\operatorname{Log}(\mathbf{T}_{jk}^{-1}\mathbf{T}_{j,k+1})^\vee$ and $\widetilde{\bm{\nu}}_{j,k+1}=\mathbf{J}_r(\bm{\xi}_{jk}^+)^{-1}\bm{\nu}_{j,k+1}$, giving the neighboring-state residual and process objective:

$$\mathbf{e}_{jk} = \begin{bmatrix}\bm{\xi}_{jk}^+ - \Delta_k \bm{\nu}_{jk} \\ \widetilde{\bm{\nu}}_{j,k+1} - \bm{\nu}_{jk}\end{bmatrix}, \qquad \mathcal{L}_{\mathrm{WNOA}} = \frac{1}{3M(S-1)}\sum_{j=1}^M \sum_{k=0}^{S-2} \mathbf{e}_{jk}^\top \mathbf{Q}_k^{-1} \mathbf{e}_{jk}$$

The analytic covariance $\mathbf{Q}_k$ scales its position, velocity, and cross-covariance blocks with $\Delta_k^3/3$, $\Delta_k$, and $\Delta_k^2/2$, using separate translational and rotational spectral densities (with translation normalized by scaffold scale $\ell=0.02$). Crucially, the conditional mean of this WNOA process over $t\in[\tau_k,\tau_{k+1}]$ with $s=(t-\tau_k)/\Delta_k$ reduces directly to cubic Hermite interpolation in the local tangent space:

$$\overline{\bm{\xi}}_{jk}(t) = h_{10}(s)\Delta_k \bm{\nu}_{jk} + h_{01}(s)\bm{\xi}_{jk}^+ + h_{11}(s)\Delta_k \widetilde{\bm{\nu}}_{j,k+1}, \qquad \mathbf{T}_j(t) = \mathbf{T}_{jk}\operatorname{Exp}(\overline{\bm{\xi}}_{jk}(t)^\wedge)$$

A single pose-velocity state model thus governs temporal coupling, measurement evaluation, and arbitrary-time rendering, allowing observations across separate visibility intervals to refine one coherent continuous trajectory.

**3. Dual-Quaternion Shared Motion Propagation: spatially coherent Gaussian binding with learnable offsets**

To transfer sparse continuous node trajectories to dense dynamic primitives, each Gaussian $g$ stores its reference pose $\mathbf{P}_g^{\mathrm{ref}}$ at reference time $r_g$ and binds to its $K$ nearest nodes via geometric radial weights $a_{gj}^{\mathrm{geo}}$. Once the shared scaffold stabilizes during photometric fitting, per-Gaussian logit offsets $b_{gj}$ (initialized to zero) refine the weights as $\overline{a}_{gj}=\operatorname{softmax}_j(\log a_{gj}^{\mathrm{geo}} + b_{gj})$, and DQB blends the relative node transforms $\mathbf{T}_j(t)\mathbf{T}_j(r_g)^{-1}$ into the shared Gaussian transform $\mathbf{A}_g(t)$. Anchoring candidate lookup to reference geometry keeps nearby Gaussians on overlapping node support while allowing sharp adaptation near motion boundaries.

**4. Anchored Residual Motion (ARM): capturing fine-scale non-rigid deformation without drifting the reference pose**

A sparse shared scaffold captures coherent structural dynamics but cannot represent every localized non-rigid detail such as limb contours or cloth folds, whereas unconstrained per-Gaussian deformation easily overfits monocular views and competes with the shared scaffold. RayCo4D equips each dynamic Gaussian with a lightweight 6D cubic Hermite curve $\mathbf{h}_g(\bar{t})$ parameterized by $L=8$ controls (with the first control fixed to zero) and anchors it at the Gaussian's own reference time $r_g$ via $\bm{\delta}_g(t)=\mathbf{h}_g(\bar{t})-\mathbf{h}_g(\bar{r}_g)$ and $\mathbf{E}_g(t)=\operatorname{Exp}([\operatorname{diag}(\ell\mathbf{I}_3, \mathbf{I}_3)\bm{\delta}_g(t)]^\wedge)$. The composed pose applies the local residual in the Gaussian's reference frame before shared motion transport:

$$\mathbf{P}_g(t) = \mathbf{A}_g(t)\,\mathbf{P}_g^{\mathrm{ref}}\,\mathbf{E}_g(t)$$

Because $\mathbf{E}_g(r_g)=\mathbf{I}$ and $\mathbf{A}_g(r_g)=\mathbf{I}$ by construction, $\mathbf{P}_g(r_g)=\mathbf{P}_g^{\mathrm{ref}}$ holds identically for any control values. Regularizing control magnitude $\mathcal{L}_{\mathrm{mag}}$, second-difference curvature $\mathcal{L}_{\mathrm{curv}}$, and neighborhood consistency $\mathcal{L}_{\mathrm{nbr}}$ in a common mid-sequence configuration ($t_\star=\lfloor F/2 \rfloor$) ensures ARM complements rather than replaces the shared motion scaffold.

### Loss & Training
The full training objective combines scene rendering, track measurements, dynamics, local residuals, calibration, and adjacent-frame transport:

$$\mathcal{L} = \mathcal{L}_{\mathrm{scene}} + \lambda_u\mathcal{L}_{\mathrm{2D}} + \lambda_d\mathcal{L}_{\mathrm{depth}} + \lambda_W\mathcal{L}_{\mathrm{WNOA}} + \lambda_A\mathcal{L}_{\mathrm{ARAP}} + \mathcal{L}_{\mathrm{local}} + \mathcal{L}_{\mathrm{cal}} + \lambda_{\mathrm{warp}}\mathcal{L}_{\mathrm{warp}}$$

Here $\mathcal{L}_{\mathrm{scene}}$ aggregates RGB loss ($\ell_1 + 0.1(1-\mathrm{SSIM})$), rendered depth, surface correspondence, coverage, static/dynamic ownership, and binding-offset regularization; $\mathcal{L}_{\mathrm{ARAP}}$ preserves spatial rigidity of the node scaffold; $\mathcal{L}_{\mathrm{cal}}$ regularizes optional camera pose and per-frame log-depth corrections alongside static-landmark reprojection; and $\mathcal{L}_{\mathrm{warp}}$ enforces adjacent-frame appearance consistency under predicted Gaussian transport. Loss weights are set to $(\lambda_u,\lambda_d,\lambda_W,\lambda_A)=(1,1,0.1,0.1)$, $(\lambda_m,\lambda_c,\lambda_n)=(0.001,0.01,0.01)$, and $\lambda_{\mathrm{warp}}=0.05$.

Optimization follows a four-stage schedule using Adam on a single RTX PRO 6000 Blackwell: 4,000 iterations of motion warm-up (node states and query depths only), followed by 8,000 iterations of scene fitting comprising 1,000 steps of Gaussian warm-up (fixed scaffold), 6,000 steps of joint fitting (activating binding offsets, camera-depth calibration, ARM controls, and appearance transport at steps 1,000, 2,000, 2,500, and 3,000, respectively), and 1,000 steps of structure-frozen final refinement. Average runtime on 200-frame DyCheck sequences is 86 minutes (36 min preprocessing + 50 min training).

## Key Experimental Results

### Main Results
Across both DyCheck (co-visible mPSNR / mSSIM / mLPIPS) and NVIDIA (standard held-out-view PSNR / SSIM / LPIPS), RayCo4D outperforms all six compared baselines on every metric:

| Method | DyCheck mPSNR↑ | DyCheck mSSIM↑ | DyCheck mLPIPS↓ | NVIDIA PSNR↑ | NVIDIA SSIM↑ | NVIDIA LPIPS↓ |
|--------|----------------|----------------|-----------------|--------------|--------------|---------------|
| MoSca | 19.86 | 0.702 | 0.298 | 25.89 | 0.839 | 0.079 |
| Shape of Motion | 18.63 | 0.674 | 0.321 | 24.89 | 0.732 | 0.113 |
| OriGS | 19.97 | 0.707 | 0.307 | 26.53 | 0.850 | 0.068 |
| RiGS | 18.89 | 0.689 | 0.354 | 25.24 | 0.793 | 0.098 |
| SE(3) B-splineGS | 20.53 | 0.713 | 0.276 | 26.78 | 0.848 | 0.063 |
| USPLAT4D | 20.64 | 0.721 | 0.263 | 26.99 | 0.853 | 0.059 |
| **RayCo4D (Full)** | **20.97** | **0.743** | **0.241** | **27.94** | **0.872** | **0.045** |

Motion correspondence on DyCheck (PCK-T↑) and intermediate-time reconstruction on withheld NVIDIA timestamps further verify motion accuracy and continuous-time interpolation:

| Task / Benchmark | Compared Baselines | Baseline Result | RayCo4D | Gain |
|------------------|--------------------|-----------------|---------|------|
| DyCheck Motion Correspondence (PCK-T↑) | MoSca / OriGS / SE(3) B-splineGS | 0.822 / 0.826 / 0.832 | **0.840** | +1.0% vs best baseline |
| NVIDIA Intermediate-Time PSNR↑ | SE(3) B-splineGS | 25.76 | **26.87** | +1.11 dB |
| NVIDIA Intermediate-Time SSIM↑ | SE(3) B-splineGS | 0.835 | **0.851** | +0.016 (+1.9%) |
| NVIDIA Intermediate-Time LPIPS↓ | SE(3) B-splineGS | 0.081 | **0.060** | -0.021 (-25.9%) |

### Ablation Study
Component ablations under identical inputs, initialization, and training budgets isolate each design choice:

| Config | DyCheck mPSNR↑ | DyCheck mSSIM↑ | DyCheck mLPIPS↓ | NVIDIA PSNR↑ | NVIDIA SSIM↑ | NVIDIA LPIPS↓ | Note |
|--------|----------------|----------------|-----------------|--------------|--------------|---------------|------|
| **RayCo4D (Full)** | **20.97** | **0.743** | **0.241** | **27.94** | **0.872** | **0.045** | full model |
| w/o MSD | 19.62 | 0.691 | 0.313 | 26.61 | 0.845 | 0.062 | track-specific support; largest drop (-1.35/-1.33 dB, NVIDIA LPIPS +37.8%) |
| w/o RCQ | 19.78 | 0.699 | 0.299 | 26.72 | 0.851 | 0.057 | unconstrained $\mathbb{R}^3$ queries; -1.19/-1.22 dB, NVIDIA LPIPS +26.7% |
| w/o WNOA factor | 19.94 | 0.703 | 0.283 | 26.77 | 0.854 | 0.055 | removes process coupling; -1.03/-1.17 dB, NVIDIA LPIPS +22.2% |
| w/o ARM | 20.79 | 0.738 | 0.247 | 27.77 | 0.868 | 0.049 | disables local residuals; modest PSNR drop (-0.18/-0.17 dB) but NVIDIA LPIPS +8.9% |

### Key Findings
- **Measurement-state decoupling (MSD) drives the largest gain**: removing MSD drops PSNR by more than 1.3 dB on both datasets and worsens NVIDIA LPIPS by 37.8%, visibly blurring fast-moving horse limbs and confirming that pooling fragmented tracks into shared nodes outperforms one-to-one track-node binding.
- **Ray constraints (RCQ) and WNOA coupling play complementary spatial and temporal roles**: dropping either lowers PSNR by over 1 dB on both benchmarks; qualitatively, removing RCQ blurs extended dancer limbs due to lateral reference-geometry drift, whereas removing the WNOA factor blurs umbrella panel edges due to weakened temporal coherence.
- **Anchored residual motion (ARM) targets fine perceptual sharpness**: disabling ARM costs only 0.17–0.18 dB in PSNR yet increases NVIDIA LPIPS by 8.9%, with noticeably softer silhouettes on jumping limbs.
- **Competitive computational cost**: at 86 min total (50 min training) for 200-frame DyCheck videos, RayCo4D is faster than Shape of Motion (98 min), OriGS (107 min), RiGS (93 min), and SE(3) B-splineGS (88 min), and close to USPLAT4D (80 min) and MoSca (60 min).

## Highlights & Insights
- **Continuous-time robotics state estimation (WNOA on $\mathrm{SE}(3)$) for dynamic 3DGS**: instead of relying on purely geometric splines without an explicit covariance structure, RayCo4D derives both temporal regularization and cubic Hermite interpolation from one pose-velocity process model whose uncertainty scales naturally with interval length.
- **1-DoF ray-constrained reference parameterization**: restricting each track's 3D reference query to its camera ray eliminates lateral geometry-motion ambiguity in monocular reprojection, dedicating the scalar parameter $\eta_i$ solely to monocular depth correction while leaving time-varying dynamics to shared nodes.
- **Identity-anchored hierarchical residual formulation**: subtracting $\mathbf{h}_g(\bar{r}_g)$ guarantees exact identity at each primitive's reference time and prevents local deformation from eroding the canonical geometry, a clean pattern transferable to other coarse-scaffold plus fine-surface deformation tasks in human or robotic modeling.

## Limitations & Future Work
- **Abrupt motion during long observation gaps**: as acknowledged in Appendix E.2, when an object undergoes sudden acceleration or direction changes while unobserved over long intervals, the locally smooth WNOA prior can produce inaccurate intermediate motion and rendering artifacts.
- **Sensitivity to severe upstream geometry or tracking errors**: although MSD mitigates fragmented tracks, systematic errors in DA3 camera poses, monocular depths, or BootsTAPIR tracks still bias latent node states because measurement uncertainty is not yet explicitly modeled.
- **Uniform support spacing and offline optimization cost**: supports are currently placed uniformly every two frames and per-scene reconstruction takes 86 minutes; adaptive support placement driven by motion complexity, explicit measurement-uncertainty modeling, and stronger scene-level priors for long occlusions are promising next steps.

## Related Work & Insights
- **vs MoSca**: MoSca initializes motion-scaffold nodes directly from lifted tracks with tight track-node coupling; RayCo4D demotes tracks to ray-conditioned measurements pooled via many-to-many associations, gaining +1.11 dB mPSNR on DyCheck and +2.05 dB PSNR on NVIDIA at a modestly higher total runtime (86 vs 60 min).
- **vs SE(3) B-splineGS**: both enable continuous-time rendering, but SE(3) B-splineGS fits cumulative $\mathrm{SE}(3)$ B-spline control poses initialized from lifted tracklets, whereas RayCo4D jointly estimates sparse pose-velocity states coupled by a WNOA covariance prior; on withheld intermediate timestamps, RayCo4D leads by +1.11 dB PSNR and cuts LPIPS by 25.9%.
- **vs USPLAT4D**: USPLAT4D is the strongest baseline, building an uncertainty-guided spatio-temporal motion graph atop MoSca-generated Gaussian priors; RayCo4D removes the dependency on MoSca priors and surpasses USPLAT4D by +0.33 dB mPSNR on DyCheck and +0.95 dB PSNR (-23.7% LPIPS) on NVIDIA.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean, mathematically unified integration of continuous-time WNOA state estimation and ray-conditioned measurement-state decoupling for monocular 4DGS.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong evaluation across DyCheck, NVIDIA, and DAVIS covering NVS, four core ablations, motion correspondence, intermediate-time rendering, and runtime, though quantitative sensitivity to support stride and long occlusion gaps is not reported.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative from motivation through derivations to appendix implementation details, with consistent notation throughout.
- Value: ⭐⭐⭐⭐☆ Provides a principled measurement-vs-state paradigm and continuous-time dynamics formulation directly reusable in dynamic 3DGS and 4D scene reconstruction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[NeurIPS 2026\] Point4D: Long-Range 4D Motion Reconstruction](../../NeurIPS2026/3d_reconstruction/point4d_long-range_4d_motion_reconstruction.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](../../NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)

</div>

<!-- RELATED:END -->
