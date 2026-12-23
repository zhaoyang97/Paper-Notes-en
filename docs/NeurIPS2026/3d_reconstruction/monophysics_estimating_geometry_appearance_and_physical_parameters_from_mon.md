---
title: >-
  [Paper Note] MonoPhysics: Estimating Geometry, Appearance, and Physical Parameters from Monocular Videos
description: >-
  English edition of MonoPhysics note. [NeurIPS2026][3D Vision] MonoPhysics couples differentiable MPM simulation with 3D Gaussian Splatting via three visual-physical bridges—scene scale reparameterization, physics-aware geometry refinement, and a differentiable position map—to jointly optimize geometry, appearance, and physical parameters from a single video, matching multi-view physical identification accuracy.
tags:
  - "NeurIPS2026"
  - "3D Vision"
  - "Inverse Physics"
  - "Differentiable Simulation"
  - "3D Gaussian Splatting"
  - "Material Point Method"
content_hash: 6ba70058cb260d02
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon/) for clean math rendering, diagrams, and cross-venue search.

# MonoPhysics: Estimating Geometry, Appearance, and Physical Parameters from Monocular Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30320](https://arxiv.org/abs/2605.30320)  
**Code**: [https://daniel03c1.github.io/MonoPhysics/](https://daniel03c1.github.io/MonoPhysics/)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: monocular inverse physics, differentiable MPM simulation, 3D Gaussian Splatting, scale reparameterization, differentiable position map  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon/)  

## TL;DR

Addressing the scale ambiguity, inaccurate geometry, and decoupled physical optimization caused by the absence of multi-view constraints in monocular video, MonoPhysics couples differentiable MPM simulation with 3D Gaussian Splatting via three visual-physical bridges—scene scale reparameterization, physics-aware geometry refinement, and a differentiable position map—to achieve end-to-end joint estimation of geometry, appearance, and physical parameters as well as accurate future prediction.

## Background & Motivation

Inferring the physical parameters of deformable objects (such as Young's modulus, Poisson's ratio, and yield stress) directly from video observations is a core capability for dexterous robotic manipulation, interactive digital twins, and physically grounded world modeling. Recent breakthroughs in differentiable physical simulation (e.g., DiffTaichi) and neural 3D representations (e.g., NeRF and 3D Gaussian Splatting) have made it feasible to recover system parameters via gradient backpropagation through time. However, state-of-the-art inverse physics frameworks (such as PAC-NeRF, SpringGaus, and GIC) fundamentally depend on synchronized multi-view video inputs. By exploiting multi-view geometric triangulation and visual disparity, these methods resolve the 3D structure and absolute metric scale of the object beforehand, thereby reducing the inverse physics task to parameter identification on a pre-resolved, reliable geometric scaffold.

In everyday open-world environments, dynamic video is predominantly recorded by a single camera, making multi-view capture rigs impractical. When multi-view geometric constraints are removed, monocular inverse physics encounters three fundamental barriers: first, the projection invariance along line-of-sight rays creates severe scale ambiguity, whereas real physical dynamics (governed by gravity, impact timing, contact mechanics, and constitutive stress) strictly depend on absolute metric scale, causing scale errors to cascade into every physical parameter; second, single-frame 3D foundation models yield incomplete or noisy geometry in occluded and back-facing regions, and discrete particle representations lack the continuous density smoothness of neural fields; third, standard 3DGS rendering losses rely on color and opacity overlap between predicted and observed pixels, failing to provide meaningful directional gradients to guide spatially misaligned particles toward target silhouettes under large deformations.

If prior paradigms that decouple geometry reconstruction from physical parameter identification are applied here, the estimation diverges rapidly. **The core idea of this paper is to reformulate monocular inverse physics as an end-to-end joint optimization over geometry, appearance, and physical parameters, utilizing differentiable MPM dynamics to regularize unobserved geometry and introducing three visual-physical bridges—a global scale scalar, physics-aware particle redistribution, and a differentiable position map—to establish reliable gradient pathways from monocular visual observations to underlying physical laws.**

## Method

### Overall Architecture

The input is a monocular RGB video of a deformable object interacting with its environment (e.g., an elastic or plasticine body falling onto a flat rigid ground), given known camera intrinsics and extrinsics, a calibrated ground plane, a chosen constitutive model (such as Neo-Hookean elasticity or von Mises plasticity), and per-frame foreground alpha masks. The outputs are the recovered 3D geometry (a field of 3D Gaussian particles), the initial linear velocity $\mathbf{v}_0$, the physical material properties (Young's modulus $E$, Poisson's ratio $\nu$, and yield stress $\sigma_y$), as well as future dynamic trajectories and appearance.

The optimization operates in two stages. The primary stage is a joint physics-geometry optimization: an off-the-shelf single-image 3D foundation model (SAM 3D) initializes the 3D Gaussians from the first frame, which are subsequently sampled into Material Point Method (MPM) simulation particles. The particles are parameterized in camera space and mapped to world space via a learnable global scale scalar. Differentiable MPM simulation rolls out the dynamics forward in time, generating deformed Gaussians at each timestep. A differentiable Gaussian rasterizer produces rendered silhouettes, dual-interval optical flows, and differentiable position maps. Composite objectives—including opacity loss, optimal transport Sinkhorn silhouette divergence, probabilistic bidirectional flow loss, and an initial-frame nearest-neighbor distribution regularizer—are backpropagated through simulation to update physical properties, Gaussian positions, and covariances. The second stage is an appearance refinement phase: physical and geometric trajectories are frozen, and Gaussian spherical harmonics colors are tuned using photometric L1 and SSIM losses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Monocular RGB Video<br/>+ Alpha Foreground Masks"] --> Init["Single-View 3D Initialization<br/>SAM 3D Generates Initial 3DGS"]
    Init --> Scale["Scene Reparameterization<br/>Camera-Space + Learnable Scale s"]
    Scale --> MPM["Differentiable MPM Simulation<br/>Rolls Out Dynamic Trajectory"]
    
    subgraph S1["Joint Visual-Physical Optimization Stage"]
        direction TB
        MPM --> Render["Multimodal Differentiable Rendering<br/>Opacity / Flow / Position Map"]
        Render --> PosMap["Differentiable Position Map<br/>2D Center-Anchored Stop-Gradient"]
        PosMap --> Losses["Composite Physical Objective<br/>Sinkhorn Divergence + Flow + Regularizer"]
        Losses --> Backprop["End-to-End Gradient Backpropagation<br/>Material / Velocity / Geometry / Scale s"]
        Backprop --> GeoRefine["Physics-Aware Geometry Refinement<br/>Partition of Unity + Dual-Importance Resampling"]
        GeoRefine --> MPM
    end
    
    S1 --> S2["Appearance Refinement Stage<br/>Freeze Dynamics, Optimize Colors via L1 + SSIM"]
    S2 --> Out["Output: Metric 3D Geometry,<br/>Physical Parameters (E, v, σ_y) & Future Trajectory"]
```

### Key Designs

**1. Scene scale reparameterization: aggregating global dynamic gradients to resolve monocular scale ambiguity**

In monocular vision, scaling geometry along projection rays leaves 2D image-space silhouettes unaltered, but in physics, metric scale dictates inertial mass, gravitational free-fall timing, contact collision instants, and internal stress magnitudes. When particles are parameterized directly in world coordinates, per-particle coordinate updates produce isolated local adjustments where individual gradients cancel out, failing to produce a coherent shift in object distance. MonoPhysics resolves this by retaining particle base coordinates $\mathbf{x}_i$ in camera space and introducing a single learnable global scalar $s$. When entering the physical simulation, particles are mapped into world coordinates $\mathbf{x}_i^w$ via known camera rotation $\mathbf{R}$ and translation $\mathbf{t}$:
$$\mathbf{x}_{i}^{w} = \mathbf{R}\,(s\cdot\mathbf{x}_{i}) + \mathbf{t}$$
Scaling in camera space preserves the 2D projection rays while altering world-space drop heights and contact timing. Discrepancies between observed visual motion and simulated physical dynamics backpropagate into this single scalar $s$ across all particles and temporal frames, creating a clean, coherent global gradient channel that recovers true metric scale even from large initial scale perturbations.

**2. Physics-aware geometry refinement: enforcing dynamic partition of unity and dual-importance particle management**

Single-frame 3D reconstructions inherently suffer from incomplete occluded geometry and internal voids. In particle-based mechanics, per-particle volumes directly control mass conservation and elastic restitution. Prior methods freeze particle volumes computed once at initialization, preventing geometry from adjusting during training. MonoPhysics introduces an adaptive volume mechanism that enforces the MPM grid partition-of-unity throughout optimization:
$$\sum_{i} V_{i} w_{i\ell} = \Delta x^{3}$$
where $\Delta x$ is the MPM grid cell size and $w_{i\ell}$ is the interpolation weight of particle $i$ to grid node $\ell$. The per-particle volumes $V_i$ are iteratively relaxed at each step to reflect evolving local density. Furthermore, Gaussian splitting and pruning are governed by a joint metric combining visual importance $p_i^{vis}$ and physical importance $p_i^{phys}$:
$$p_i \propto \frac{1}{2} p_i^{vis} + \frac{1}{2} p_i^{phys}, \quad p_i^{vis} \propto \det(\boldsymbol{\Sigma}_i)^{1/2} \cdot o_i, \quad p_i^{phys} \propto V_i$$
where $\boldsymbol{\Sigma}_i$ is the 3D covariance and $o_i$ is opacity. By periodically pruning particles with negligible dual importance and splitting those carrying high joint weight, the method actively redistributes Gaussian particles into unobserved regions governed by physical contact and stress constraints.

**3. Differentiable position map: establishing long-range directional gradients for non-overlapping silhouette alignment**

Standard 3DGS rasterization blends color and opacity via alpha compositing, meaning image and mask losses only supply gradients where rendered shapes overlap target pixels. Under significant parameter errors or severe deformations, non-overlapping particles receive zero directional pulling force. MonoPhysics constructs a differentiable position map by reparameterizing pixel coordinates relative to the 2D projected Gaussian mean $\mathbf{x}_i^{2D}$ and covariance $\boldsymbol{\Sigma}_i^{2D}$:
$$\tilde{\mathbf{p}}_i = \mathbf{x}_i^{2D} + (\boldsymbol{\Sigma}_i^{2D})^{1/2}\mathbf{z}, \quad \mathbf{z} = \text{sg}\left((\boldsymbol{\Sigma}_i^{2D})^{-1/2}(\mathbf{p} - \mathbf{x}_i^{2D})\right)$$
where $\text{sg}(\cdot)$ is the stop-gradient operator. The rendered pixel position map is composited identically to color:
$$\tilde{\mathbf{p}} = \mathbf{p}\prod_i (1-\alpha_i) + \sum_i \alpha_i \tilde{\mathbf{p}}_i \prod_{j<i}(1-\alpha_j)$$
While numerically identical to the true pixel grid $\mathbf{p}$, this formulation enables pixel positions to pass gradients directly back to Gaussian centers $\mathbf{x}_i^{2D}$. Treating active rendered pixels and target foreground masks as weighted point distributions, the method computes the unbalanced debiased Sinkhorn divergence:
$$\mathcal{L}_{sil}^t = \text{SD}\left(\{\tilde{\mathbf{p}}_k, \tilde{a}_k\}_{k \in \hat{\Omega}_t}, \{\mathbf{p}_j, a_j\}_{j \in \Omega_t}\right)$$
This optimal transport formulation measures spatial distribution discrepancies, generating consistent directional vectors that pull misplaced particles across empty image space toward the ground-truth silhouette.

### Loss & Training

The joint optimization loss in Stage 1 combines four complementary terms:
$$\mathcal{L} = \sum_{t=0}^T \left[\mathcal{L}_\alpha^t + \mathcal{L}_{sil}^t\right] + \sum_{t=1}^T \mathcal{L}_{flow}^t + \mathcal{L}_{distr}$$
where $\mathcal{L}_\alpha^t$ is the L1 opacity mask loss; $\mathcal{L}_{sil}^t$ is the Sinkhorn divergence on differentiable position maps; $\mathcal{L}_{flow}^t$ is a robust probabilistic optical flow loss supervising both reference-frame displacement $\mathbf{f}_{0 \to t}$ and consecutive-frame velocity $\mathbf{f}_{t-1 \to t}$:
$$\mathcal{L}_{flow} = -\frac{1}{|\Omega_t|} \sum_{j \in \Omega_t} \left[ \log p(\mathbf{f}_{0\to t}(\mathbf{p}_j) \mid \hat{\mathbf{f}}_{0\to t}(\mathbf{p}_j)) + \log p(\mathbf{f}_{t-1\to t}(\mathbf{p}_j) \mid \hat{\mathbf{f}}_{t-1\to t}(\mathbf{p}_j)) \right]$$
$\mathcal{L}_{distr}$ enforces spatial regularity on initial particle coordinates to avoid excessive clustering or spurious detachment:
$$\mathcal{L}_{distr} = \sum_{i=1}^N \sum_{j \in \mathcal{N}_K(i)} \max\left(0, \|\mathbf{x}_i - \mathbf{x}_j\| - \tau_{max}\Delta x\right) + \max\left(0, \tau_{min}\Delta x - \|\mathbf{x}_i - \mathbf{x}_j\|\right)$$
Optimization runs for 250 iterations in Taichi; simulated frames expand from 4 to the full trajectory over the first 150 steps in a curriculum schedule, complemented by 100 opacity update steps per iteration. Stage 2 refines appearance parameters for 1000 steps using RGB L1 and SSIM objectives while freezing physical parameters.

## Key Experimental Results

### Main Results

Evaluations are conducted on Vid2Sim (12 elastic objects across 5 independent monocular cameras, total 60 runs), a newly constructed synthetic GSO dataset (5 Neo-Hookean elastic and 5 plasticine objects, 5 cameras each, 25 runs per material), and real-world captures from SpringGaus. Metrics assess future-frame rendering quality (PSNR, SSIM, LPIPS), 3D point trajectory error (Chamfer Distance CD, Earth Mover's Distance EMD), and physical parameter estimation error (MAE on $\log E$, $\nu$, $\log \sigma_y$, and $\mathbf{v}_0$).

Comparison of future frame rendering and material parameter estimation on Vid2Sim (monocular methods report median [Q1, Q3]; Vid2Sim is the 12-view baseline):

| Method | Views | PSNR ↑ | LPIPS ↓ | SSIM ↑ | MAE $\log E$ ↓ | MAE $\nu$ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Vid2Sim* (Multi-view Upper Bound) | 12 | 25.07 | - | 0.95 | 0.51 | 0.06 |
| Oracle Midpoint (Sampling Center) | - | - | - | - | 0.57 [0.25, 0.77] | 0.03 [0.02, 0.07] |
| PAC-NeRF | 1 | 17.9 [16.6, 18.8] | 0.15 [0.14, 0.19] | 0.91 [0.89, 0.93] | 2.07 [0.97, 2.83] | 0.14 [0.08, 0.36] |
| SpringGaus | 1 | 18.9 [16.4, 20.6] | 0.16 [0.10, 0.20] | 0.91 [0.89, 0.94] | - | - |
| GIC | 1 | 18.7 [17.5, 20.3] | 0.16 [0.14, 0.18] | 0.92 [0.90, 0.93] | 0.48 [0.25, 0.77] | 0.07 [0.03, 0.10] |
| **MonoPhysics (Ours)** | **1** | **22.4 [20.5, 23.6]** | **0.09 [0.07, 0.13]** | **0.94 [0.92, 0.95]** | **0.45 [0.21, 0.80]** | 0.10 [0.06, 0.13] |

Evaluation on the synthetic GSO benchmark across materials (medians reported):

| Material Category | Method | CD ↓ | EMD ↓ | PSNR ↑ | SSIM ↑ | MAE $\log E$ ↓ | MAE $\log \sigma_y$ ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Elastic** | PAC-NeRF | 438 | 0.74 | 17.4 | 0.92 | 1.33 | - |
| | SpringGaus | 693 | 0.97 | 16.7 | 0.91 | - | - |
| | GIC | 421 | 0.75 | 18.5 | 0.92 | 0.66 | - |
| | **MonoPhysics (Ours)** | **24** | **0.26** | **21.1** | **0.93** | **0.31** | - |
| **Plasticine** | PAC-NeRF | 247 | 0.62 | 19.8 | 0.94 | 2.55 | 0.57 |
| | SpringGaus | 450 | 0.67 | 17.3 | 0.92 | - | - |
| | GIC | 333 | 0.65 | 22.0 | 0.94 | 0.95 | 0.34 |
| | **MonoPhysics (Ours)** | **19** | **0.24** | **23.4** | **0.95** | **0.40** | **0.33** |

### Ablation Study

Systematic ablation of individual loss components on the synthetic plasticine dataset (median [Q1, Q3]):

| Config | CD ↓ | PSNR ↑ | MAE $\log E$ ↓ | MAE $\log \sigma_y$ ↓ | Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| $\mathcal{L}_\alpha$ (Baseline Mask) | 78 [33, 294] | 21.8 [20.3, 23.9] | 0.34 [0.13, 0.82] | 0.45 [0.30, 0.98] | Basic opacity mask; lacks long-range spatial guidance |
| + $\mathcal{L}_{distr}$ | 64 [14, 183] | 22.2 [19.8, 28.1] | 0.23 [0.13, 1.02] | 0.27 [0.11, 0.62] | Spatial regularizer suppresses unphysical particle drift and voids |
| + $\mathcal{L}_{distr}$ + $\mathcal{L}_{flow}$ | 71 [32, 153] | 22.9 [20.8, 24.9] | 0.50 [0.17, 1.18] | 0.21 [0.16, 0.53] | Flow anchors velocity dynamics but cannot align global boundaries |
| + $\mathcal{L}_{distr}$ + $\mathcal{L}_{sil}$ | 26 [11, 72] | 22.9 [21.4, 24.4] | 0.36 [0.17, 0.64] | 0.52 [0.28, 0.85] | Differentiable position map + Sinkhorn provides major shape pull, CD drops |
| **Full Model** | **19 [7, 72]** | **23.4 [22.4, 25.4]** | **0.40 [0.14, 0.81]** | **0.33 [0.19, 0.50]** | Combines dynamic flow anchoring with global silhouette alignment |

Independent impact of physics-aware geometry refinement on a representative scene:
- Without physics-aware refinement: Initial geometry CD is 10.79, future CD is 223, and $\log E$ MAE is 1.10.
- With physics-aware refinement: Initial geometry CD drops to 4.69, future CD drops to 78, and $\log E$ MAE drops to 0.55.

### Key Findings

- **Monocular accuracy rivals multi-view benchmarks**: On Vid2Sim, MonoPhysics achieves a Young's modulus logarithmic error of 0.45 using only a single viewpoint, surpassing the multi-view Vid2Sim baseline operating on 12 synchronized cameras (0.51).
- **Differentiable position maps are essential for shape convergence**: Ablations show that flow alone fails to significantly lower geometric error (CD 71), whereas introducing the position-map Sinkhorn loss collapses CD from 64 to 26 (a 59.4% error reduction), proving the necessity of non-local positional gradients during large deformations.
- **Strong real-world zero-shot generalization**: On real-world dynamic captures from SpringGaus, MonoPhysics improves future frame rendering PSNR to 32.33 dB (compared to SpringGaus at 28.94 dB and GIC at 25.89 dB), validating robust transfer to physical contact and friction.

## Highlights & Insights

- **Decoupled scale reparameterization**: Maintaining particles in camera space while tuning a single scalar along visual rays avoids gradient interference across individual coordinates, opening a clean trajectory for global metric scale identification.
- **Gradient injection via computational graph reform**: Reparameterizing pixel positions through 2D Gaussian centers using stop-gradient operators turns discrete image coordinates into differentiable functions of 3D Gaussian parameters without altering rasterization outputs.
- **Synergistic vision-physics coupling**: Rather than viewing physics solely as a downstream prediction task, physical partition-of-unity is leveraged to regularize unobserved 3D geometric volume, creating a bidirectional optimization loop.

## Limitations & Future Work

- **Dependence on calibrated setups**: The current framework assumes known camera intrinsic/extrinsic parameters, a planar ground surface, and a known constitutive law, which restricts applicability to unconstrained in-the-wild captures.
- **Gravity-dependent scale identifiability**: All evaluated benchmarks rely on free-falling objects under Earth gravity ($g=9.8\,\text{m/s}^2$) to establish a physical metric ruler; recovering metric scale under unknown external forces or zero gravity remains challenging.
- **Unobservable interior structures**: While dynamic volume preservation mitigates geometric distortion, interior voids that do not participate in active deformation cannot be fully resolved from surface observations alone.

## Related Work & Insights

- **vs PAC-NeRF / Vid2Sim**: PAC-NeRF and Vid2Sim rely heavily on multi-view triangulation and static mesh initializations; under monocular input, they suffer from severe scale drift. MonoPhysics eliminates multi-view dependency and achieves competitive physical parameter estimation from a single view.
- **vs GIC / SpringGaus**: GIC fixes particle volumes and lacks long-range shape alignment gradients; SpringGaus uses simplified mass-spring models unable to capture general continuum constitutive laws. MonoPhysics provides full continuum MPM identification via dynamic volume updating and differentiable position maps.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates the first comprehensive monocular inverse physics framework with three novel visual-physical bridges.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks across Vid2Sim, synthetic GSO elastic/plasticine bodies, and real captures with rigorous statistical metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Thorough mathematical formulations, clear problem decomposition, and insightful ablation discussions.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, single-camera foundation for physical parameter estimation in robotics and spatial AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PhyMo: Learning Physical Dynamics with Accurate and Continuous Motion from Multi-View Videos](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/phymo_learning_physical_dynamics_with_accurate_and_continuous_motion_from_multi-/)
- [\[ECCV 2026\] ReconPhys: Reconstruct Appearance and Physical Attributes from Single Video](https://en.papernotes.org/ECCV2026/3d_reconstruction/reconphys_reconstruct_appearance_and_physical_attributes_from_single_video/)
- [\[NeurIPS 2026\] WebSpline: Structure-Informed Splines for Real-Time 3D Gaussians from Monocular Videos](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/webspline_structure-informed_splines_for_real-time_3d_gaussians_from_monocular_v/)
- [\[NeurIPS 2026\] Real2Sim in HOI: Toward Physically Plausible HOI Reconstruction from Monocular Videos](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/real2sim_in_hoi_toward_physically_plausible_hoi_reconstruction_from_monocular_vi/)
- [\[CVPR 2026\] Intrinsic Geometry-Appearance Consistency Optimization for Sparse-View Gaussian Splatting](https://en.papernotes.org/CVPR2026/3d_reconstruction/intrinsic_geometry-appearance_consistency_optimization_for_sparse-view_gaussian_/)

</div>

<!-- RELATED:END -->
