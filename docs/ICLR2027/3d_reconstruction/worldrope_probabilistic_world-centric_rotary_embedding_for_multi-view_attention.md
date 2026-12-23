---
title: >-
  [Paper Note] WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Multi-View Attention] WorldRoPE models each image patch as a mixture of world-space volumetric Gaussian primitives and integrates RoPE in closed form over their query-view projections, boosting RE10K novel view synthesis by +0.49 dB PSNR alongside gains in depth estimation and 3D reconstruction.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Multi-View Attention
  - RoPE
  - 3D Gaussian Primitives
  - Novel View Synthesis
date: 2026-12-19
content_hash: 0ca29642b154a386
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/) for clean math rendering, diagrams, and cross-venue search.

# WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention

**Conference**: ICLR 2027  
**arXiv**: [2610.16337](https://arxiv.org/abs/2610.16337)  
**OpenReview**: [https://openreview.net/forum?id=lDfs80UfAL](https://openreview.net/forum?id=lDfs80UfAL)  
**Paper**: [Project Page](https://mjmjeong.github.io/WorldRoPE)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Multi-View Attention, RoPE, 3D Gaussian Primitives, Novel View Synthesis, Feed-Forward 3D Reconstruction  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/](https://en.papernotes.org/ICLR2027/3d_reconstruction/worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/)  

## TL;DR
WorldRoPE back-projects each patch token at every Transformer layer into a mixture of world-space volumetric Gaussian primitives and integrates RoPE in closed form over their projections into the query view, achieving consistent gains across novel view synthesis (+0.49 dB PSNR on RE10K), stereo depth estimation, and feed-forward 3D reconstruction without rasterizing or warping token features.

## Background & Motivation
Multi-view Transformers aggregate observations across viewpoints for novel view synthesis, depth estimation, and feed-forward 3D reconstruction, relying on positional encodings to inject spatial structure into cross-view attention. Standard 2D image-space RoPE encodes relative displacement using pixel coordinates defined independently within each view, so the same 3D scene point receives different coordinates across images while adjacent pixels in 2D may lie on distant surfaces in 3D. Image-plane offsets alone therefore cannot establish reliable cross-view correspondences.

Recent camera-aware encodings inject viewing geometry by appending Plücker raymaps, transforming features with camera extrinsics or projection matrices (GTA, PRoPE), or placing tokens along camera rays via predefined depth anchors or predicted depth (URoPE, RayRoPE). Yet these ray-centric formulations overlook that a finite image patch subtends a 3D viewing frustum rather than an infinitesimally thin center ray. Patches straddling depth discontinuities—such as a window frame against an outdoor background—contain multiple distinct depths, and predicted depths remain uncertain especially in early layers. Collapsing a patch to a single ray point lets depth errors and foreground-background ambiguity corrupt rotary phases and misguide cross-view attention.

This paper approaches multi-view positional encoding through probabilistic volumetric support in a shared world frame, modeling multiple plausible 3D locations together with depth uncertainty and patch extent and analytically folding that uncertainty into the rotary operator. **Core idea: predict per-layer multi-hypothesis depths and uncertainties from token features to form world-space volumetric Gaussian primitives, project them into the query view, and integrate RoPE over the resulting Gaussian mixture in closed form to yield a covariance-attenuated rotary operator that co-evolves with features across layers.**

## Method

### Overall Architecture
WorldRoPE plugs into each multi-view attention layer of a Transformer backbone. Given patch token features and camera intrinsics and extrinsics for all views, a lightweight per-layer linear head predicts a multi-hypothesis depth distribution for each key token and back-projects it into a mixture of volumetric 3D Gaussian primitives in a shared world frame. These world-space primitives are projected into each query view via local affine approximation to form a 2D Gaussian mixture over candidate key locations, over which RoPE is integrated in closed form to obtain a covariance-attenuated expected rotary operator. Applying standard deterministic RoPE to queries and the expected rotary operator to keys and values drives cross-view attention, and the updated features refine the geometry predicted at the next layer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: multi-view patch features & camera parameters"] --> B["Multi-Hypothesis World-Space Gaussian Support<br/>predict depths & variances, unproject to 3D Gaussian mixture"]
    B --> C["Query-View Projection & Closed-Form Rotary Integration<br/>affine project to query view, integrate RoPE analytically"]
    C --> D["Probabilistic Multi-View Attention & Layerwise Refinement<br/>rotate Q/K/V/O, feed updated features to next layer"]
    D --> E["Output: geometry-aware updated token features"]
```

### Key Designs

**1. Multi-Hypothesis World-Space Gaussian Support: jointly modeling multiple depths, uncertainty, and patch frustum extent**

Because a single patch can span overlapping surfaces at different depths and covers a finite spatial footprint, WorldRoPE attaches a lightweight linear head at each layer to predict $M$ Gaussian mixture components per key token—mixture weights, ray depths, and depth standard deviations—trained end-to-end purely from the task loss. Treating uniform pixel offsets across a rectangular $\Delta_u \times \Delta_v$ patch and radial depth perturbations as independent random variables, a first-order linearization of back-projection yields each primitive's mean and covariance in the key camera frame:

$$\bm{\mu}_{k,i}^{m} = \mu_{k,i}^{m}\mathbf{r}_{k,i}, \quad \bm{\Sigma}_{k,i}^{m} \approx (\mu_{k,i}^{m})^{2}\mathbf{B}_{k}\mathbf{C}\mathbf{B}_{k}^{\top} + (\sigma_{k,i}^{m})^{2}\mathbf{r}_{k,i}\mathbf{r}_{k,i}^{\top}$$

Here $\mathbf{r}_{k,i}=\mathbf{K}_k^{-1}(u_{k,i},v_{k,i},1)^{\top}$ is the patch-center ray, $\mathbf{B}_k$ holds the first two columns of $\mathbf{K}_k^{-1}$, and $\mathbf{C}=\operatorname{diag}(\Delta_u^2/12,\Delta_v^2/12)$ encodes the rectangular patch footprint. The first covariance term captures the lateral cross-section of the patch frustum at depth $\mu_{k,i}^{m}$, while the second captures radial depth uncertainty. Transforming these primitives by the key camera extrinsics places every token's multi-hypothesis support in a common 3D world coordinate system without rasterizing or warping features.

**2. Query-View Projection & Closed-Form Rotary Integration: attenuating uncertain correspondences via Gaussian expectation**

To compare keys against query tokens in the query image frame, WorldRoPE projects each world-space Gaussian primitive into the query view using the local affine Jacobian approximation from 3D Gaussian Splatting, producing a 2D Gaussian mixture $p_{k,i\to q}(\tilde{\mathbf{u}})$ of plausible key locations. Rather than evaluating RoPE at a single deterministic point, WorldRoPE takes the expectation of each $2\times 2$ rotary block at frequency $\bm{\omega}$ over this projected distribution via the Gaussian characteristic function:

$$\overline{R}_{k,i\to q} = \sum_{m=1}^{M}\alpha_{k,i}^{m}\exp\!\left(-\frac{1}{2}\bm{\omega}^{\top}\bm{\Sigma}_{k,i\to q}^{m}\bm{\omega}\right) R(\bm{\omega}^{\top}\bm{\mu}_{k,i\to q}^{m}) = \bar{a}_{k,i\to q} R(\bar{\theta}_{k,i\to q})$$

Each primitive contributes a rotation at its projected mean damped by a strictly positive covariance-dependent factor $a_{k,i\to q}^{m}$, and the weighted mixture collapses exactly into a single scaled rotation per frequency block with effective attenuation $\bar{a}_{k,i\to q}$ and phase $\bar{\theta}_{k,i\to q}$. Mathematically, $1/\bar{a}_{k,i\to q}$ acts as a frequency- and token-adaptive temperature: higher positional uncertainty shrinks $\bar{a}_{k,i\to q}$ and dampens high-frequency positional logits, while tightening the spectral-norm sensitivity bound under a center error $\bm{\delta}$ to $a|\bm{\omega}^{\top}\bm{\delta}|$. When one component dominates and its covariance vanishes, the operator reduces exactly to deterministic RoPE. Unlike uniform-interval integration in RayRoPE—which yields sign-changing $\operatorname{sinc}$ factors and inverse-sensitive gradients in Lie-group extensions—Gaussian integration gives smooth positive attenuation and naturally exploits off-diagonal covariance $\Sigma_{uv}$ when paired with mixed-frequency rotary operators.

**3. Probabilistic Multi-View Attention & Layerwise Refinement: coupling geometry prediction with feature updates across depth**

Within each attention layer, deterministic 2D RoPE is applied to query tokens while the expected operator $\overline{\mathcal{R}}_{k,i\to q}$ is applied to key tokens to compute cross-view attention scores. Following GTA, WorldRoPE also applies $\overline{\mathcal{R}}_{k,i\to q}$ to value vectors and rotates the aggregated output back by $\mathcal{R}(\mathbf{u}_{q,j})^{\top}$, which contributes an additional +0.36 dB PSNR in ablations. Because every layer predicts its own primitives from the latest hidden states, coarse early-layer supports guide initial cross-view aggregation, and the resulting richer features produce progressively sharper, lower-uncertainty 3D primitives in deeper layers.

### Loss & Training
WorldRoPE requires no auxiliary depth or geometric supervision; mixture weights (softmax-normalized), depth standard deviations (exponentially parameterized), and non-negative depth means are learned purely end-to-end through the downstream objective. Across the three evaluated tasks: for novel view synthesis, WorldRoPE is added to a 6-layer, 25M-parameter LVSM backbone ($256\times 256$ images, $8\times 8$ patches, 2 reference views + 1 target view, $M=4$), adding only 55K parameters (+0.23%), trained for 80K steps with $\mathcal{L}_{\mathrm{MSE}}+0.5\mathcal{L}_{\mathrm{VGG}}$; for stereo depth estimation, it is inserted into the global cross-attention layers of a 6-layer UniMatch model ($M=3$) and trained from scratch for 50K steps on Scenes11, SUN3D, and RGBD using $20\mathcal{L}_{\mathrm{inv}}+20\mathcal{L}_{\nabla\mathrm{inv}}$; for feed-forward 3D reconstruction, 8 geometry-attention blocks ($M=4$) are interleaved after every third global-attention block of pretrained VGGT-1B, training the new blocks and prediction heads fully alongside rank-8 LoRA on the corresponding 8 pretrained global blocks for 50K steps on 896 ScanNet++ training scenes with confidence-weighted robust log-depth and world-point regression losses.

## Key Experimental Results

### Main Results
On novel view synthesis with LVSM, WorldRoPE outperforms Plücker Ray, GTA, PRoPE, RayRoPE, and URoPE across every metric on both RE10K (real-world scenes) and Objaverse (object-centric scenes), improving PSNR on RE10K by +0.49 dB over the strongest baseline (URoPE). Replacing axial rotations with mixed rotary frequencies further raises PSNR to 26.84 dB on RE10K and 22.71 dB on Objaverse.

| Method | RE10K PSNR ↑ | RE10K SSIM ↑ | RE10K LPIPS ↓ | Objaverse PSNR ↑ | Objaverse SSIM ↑ | Objaverse LPIPS ↓ |
|--------|--------------|--------------|---------------|------------------|------------------|-------------------|
| Plücker Ray | 24.62 | 0.790 | 0.108 | 15.15 | 0.838 | 0.355 |
| GTA | 25.05 | 0.799 | 0.102 | 22.22 | 0.892 | 0.123 |
| PRoPE | 25.44 | 0.811 | 0.095 | 22.41 | 0.894 | 0.117 |
| RayRoPE | 26.17 | 0.833 | 0.081 | 22.25 | 0.892 | 0.121 |
| URoPE | 26.26 | 0.834 | 0.078 | 21.99 | 0.890 | 0.128 |
| **WorldRoPE (Axial)** | **26.75** | **0.846** | **0.073** | **22.52** | **0.896** | **0.113** |
| **WorldRoPE (Mixed)** | **26.84** | **0.848** | **0.072** | **22.71** | **0.898** | **0.108** |

WorldRoPE also transfers cleanly as a plug-and-play module to stereo depth estimation (UniMatch) and feed-forward 3D reconstruction (fine-tuned VGGT-1B), achieving the best results across all in-domain and unseen ScanNet++ benchmarks.

| Task & Backbone | Benchmark & Metric | RayRoPE | URoPE | **WorldRoPE (ours)** |
|-----------------|--------------------|---------|-------|----------------------|
| Depth Estimation (UniMatch) | Scenes11 AbsRel ↓ / RMSE ↓ | 0.101 / 0.743 | 0.093 / 0.686 | **0.079 / 0.661** |
| Depth Estimation (UniMatch) | SUN3D AbsRel ↓ / RMSE ↓ | 0.125 / 0.370 | 0.123 / 0.374 | **0.116 / 0.356** |
| Depth Estimation (UniMatch) | RGBD AbsRel ↓ / RMSE ↓ | 0.128 / 0.677 | 0.119 / 0.637 | **0.119 / 0.630** |
| Depth Estimation (UniMatch) | ScanNet++ (unseen) AbsRel ↓ / RMSE ↓ | 0.257 / 0.426 | 0.234 / 0.398 | **0.224 / 0.386** |
| 3D Reconstruction (VGGT-1B) | ScanNet++ Depth AbsRel ↓ / Norm. RMSE ↓ | 0.0579 / 0.0624 | 0.0581 / 0.0626 | **0.0567 / 0.0619** |
| 3D Reconstruction (VGGT-1B) | ScanNet++ Cam.-pts AbsRel ↓ / Rot. Err. ↓ | 0.0575 / 1.04 | 0.0576 / 1.02 | **0.0565 / 0.98** |

### Ablation Study
Component, hypothesis-count, temperature, and value/output-rotation ablations on RE10K:

| Config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Note |
|--------|--------|--------|---------|------|
| **WorldRoPE (Full, $M=4$)** | **26.75** | **0.846** | **0.073** | full model (axial operator) |
| w/o Probabilistic modeling | 26.30 | 0.835 | 0.082 | largest drop (-0.45 dB) without covariance attenuation |
| w/ Learned Temperature | 26.33 | 0.836 | 0.082 | learned scalar temperature cannot replace geometric covariance |
| w/o V/O rotation | 26.39 | 0.838 | 0.079 | omitting value/output rotations loses 0.36 dB |
| w/o Multi-hypothesis ($M=1$) | 26.50 | 0.839 | 0.077 | single depth hypothesis drops 0.25 dB |
| $M=2$ hypotheses | 26.61 | 0.842 | 0.075 | steady gain over single hypothesis |
| $M=8$ hypotheses | 26.73 | 0.846 | 0.073 | saturates beyond $M=4$ |
| w/o Patch footprint | 26.68 | 0.845 | 0.074 | consistent -0.07 dB drop without frustum extent |

### Key Findings
- **Probabilistic uncertainty attenuation is the primary driver**: Removing covariance-based attenuation drops RE10K PSNR by 0.45 dB, and replacing it with a learned scalar temperature shared across frequencies recovers only 0.03 dB, confirming that frequency-specific geometric damping is essential.
- **Multi-modal depth hypotheses emerge at occlusion boundaries**: Visualizations reveal that tokens predicting multiple distinct depth peaks cluster along object boundaries and depth discontinuities (e.g., patches spanning vegetation and sky yield two clear peaks, whereas interior patches collapse to one), explaining why thin structures like stair railings and bicycle wheels remain crisp; performance climbs from $M=1$ to $M=4$ and plateaus at $M=8$.
- **Mixed rotary frequencies unlock off-diagonal covariance**: Switching from axial to mixed rotary operators boosts WorldRoPE by +0.19 dB on Objaverse (versus +0.08 dB for RayRoPE and +0.04 dB for URoPE) and +0.09 dB on RE10K, showing that capturing orientation correlations in projected 2D Gaussians provides tangible gains.
- **Strong robustness to camera perturbations and initialization**: Even when trained on only two reference views, WorldRoPE degrades far less than PRoPE, RayRoPE, and URoPE under additional inference views, zoom-in scaling, reference-camera rotation noise, and $0.1\times$ to $10\times$ rescaling of initial depth biases.

## Highlights & Insights
- **Closed-form probabilistic RoPE without feature warping**: Integrating the rotary operator over projected 2D Gaussians via the characteristic function embeds 3D volumetric uncertainty directly into attention logits, avoiding the discretization artifacts and memory cost of explicit feature rasterization or splatting.
- **Exact mixture collapse with a temperature interpretation**: Every Gaussian mixture per frequency block simplifies to a single scaled rotation whose inverse attenuation acts as a token- and frequency-adaptive temperature, elegantly linking geometric uncertainty to attention sharpness.
- **Zero-supervision layerwise 3D refinement**: Adding just 0.23% parameters via per-layer linear heads lets multi-view Transformers spontaneously discover coherent 3D scene geometry from task losses alone, making the module readily transferable to multi-view video generation, world models, and embodied spatial reasoning.

## Limitations & Future Work
- **$\mathcal{O}(N^2)$ view-pair projection overhead**: Projecting world-space primitives into every query view at each layer causes runtime to scale faster with view count $N$ than 2D-Axial RoPE or PRoPE; as noted in Appendix A.8, operating directly with 3D Gaussian rotary expectations in shared 3D space could eliminate pairwise projections.
- **Reliance on known camera intrinsics and extrinsics**: Back-projection and query-view projection assume known camera poses and calibration, so unposed multi-view settings require pairing WorldRoPE with online pose estimation or jointly learned camera predictors.
- **First-order linearization and no explicit visibility modeling**: Both unprojection and perspective projection rely on local linear approximations, and the mixture does not explicitly model cross-view occlusion, leaving room for occlusion-aware weighting under wide-baseline or heavily self-occluded scenes.

## Related Work & Insights
- **vs GTA / PRoPE**: GTA and PRoPE transform token features using camera extrinsics or projection matrices without modeling scene depth or spatial uncertainty; WorldRoPE predicts multi-hypothesis world-space Gaussians, yielding large gains on real scenes with complex depth layering (+1.31 dB PSNR over PRoPE on RE10K).
- **vs RayRoPE / URoPE**: RayRoPE integrates uniformly along predicted 1D ray segments and URoPE assigns fixed depth anchors across heads, confining tokens to zero-width rays and leaving them sensitive to depth-scale initialization or multi-depth patches; WorldRoPE captures volumetric patch footprints and multiple learned depth hypotheses with strictly positive exponential attenuation.
- **vs 3D Gaussian Splatting / Mip-NeRF**: WorldRoPE borrows Mip-NeRF's Gaussian frustum approximation and 3DGS's local affine projection, but uses volumetric primitives to analytically modulate Transformer positional encodings rather than to render radiance fields.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combining world-space volumetric Gaussian mixtures with closed-form rotary expectation is conceptually clean and mathematically grounded.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers novel view synthesis, stereo depth estimation, and 3D reconstruction with thorough ablations, robustness sweeps, operator compatibility, and runtime analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition with well-aligned intuition, derivations, visualizations, and transparent implementation details.
- Value: ⭐⭐⭐⭐⭐ A lightweight, plug-and-play multi-view positional encoding with immediate relevance to 3D reconstruction, neural rendering, and world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Light Field Primitive for Novel View Synthesis](light_field_primitive_for_novel_view_synthesis.md)
- [\[NeurIPS 2026\] Déjà View: Looping Transformers for Multi-View 3D Reconstruction](../../NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction.md)
- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](../../NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](../../NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)

</div>

<!-- RELATED:END -->
