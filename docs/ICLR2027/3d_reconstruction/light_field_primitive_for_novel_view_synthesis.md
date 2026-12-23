---
title: >-
  [Paper Note] Light Field Primitive for Novel View Synthesis
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Light Field Primitives] Replaces dense 4D light-field tables with sparse differentiable two-plane ray-space primitives, delivering real-time NVS and unified anti-aliasing, defocus deblurring, fisheye, and refractive rendering in one shared rasterizer.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Light Field Primitives
  - Novel View Synthesis
  - 4D Ray Space
date: 2026-12-19
content_hash: 458f2ccfcb557116
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/light_field_primitive_for_novel_view_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/light_field_primitive_for_novel_view_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# Light Field Primitive for Novel View Synthesis

**Conference**: ICLR 2027  
**arXiv**: [2609.31198](https://arxiv.org/abs/2609.31198)  
**OpenReview**: [https://openreview.net/forum?id=86vBQaO1Gs](https://openreview.net/forum?id=86vBQaO1Gs)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Light Field Primitives, Novel View Synthesis, 4D Ray Space, Real-Time Rasterization, Unified Optical Rendering  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/light_field_primitive_for_novel_view_synthesis/](https://en.papernotes.org/ICLR2027/3d_reconstruction/light_field_primitive_for_novel_view_synthesis/)  

## TL;DR
This paper introduces Light Field Primitives (LFP), a compact set of differentiable primitives natively defined in 4D two-plane ray space that achieves real-time rendering and state-of-the-art standard NVS quality while unifying multi-scale anti-aliasing, defocus deblurring/refocusing, fisheye rendering, and transparent-object reconstruction within a single shared renderer.

## Background & Motivation
Modern novel view synthesis (NVS) is largely split between neural radiance fields (NeRF) and 3D Gaussian Splatting (3DGS). Although these two families differ sharply in representation and speed, both anchor the scene in 3D Euclidean space whereas a physical camera measures radiance arriving along rays. Every renderer in either paradigm therefore has to mediate between 3D space and 2D ray measurements: NeRF turns a camera ray into point samples via ray marching, while 3DGS projects each 3D Gaussian into a linearized 2D screen-space footprint, and later variants such as 2DGS and 3DGRT transform each ray into a primitive's local frame to solve for intersections.

Under an idealized pinhole model where each pixel maps to a single ray, this mediation works cleanly. Once imaging departs from the ideal model, however, every departure is intrinsically a statement about rays: coarser resolutions widen the ray bundle a pixel integrates and cause aliasing, finite apertures spread rays across a circle of confusion and cause defocus blur, fisheye lenses bend the pixel-to-ray mapping, and refractive media bend ray paths. Because 3D-anchored primitives do not natively live in ray coordinates, none of these effects can be settled directly in the representation; instead, specialized frameworks must rebuild the renderer with heavy extra machinery—dual world/screen-space filters in Mip-Splatting, per-primitive blur operators in DOF-GS, or lens-specific projection overrides in FisheyeGS and 3DGUT.

Classical light field rendering (LFR) sidesteps these complications by indexing radiance directly via ray intersections on two parallel planes, making prefiltering for anti-aliasing and synthetic-aperture integration for refocusing native coordinate operations. Yet classical light fields require dense ray grids with prohibitive storage, restrict viewpoints to a fixed capture volume, and act as static lookup tables that cannot be optimized from sparse posed images. **Core idea: bring differentiable point-based optimization natively into 4D two-plane ray space by modeling a scene as sparse Light Field Primitives, where each primitive uses epipolar affine coupling to condense a coherent group of rays into one learnable record, enabling projection-free real-time rasterization and unifying diverse optical effects in one shared renderer.**

## Method

### Overall Architecture
LFP converts posed training images and a sparse initial point cloud (such as COLMAP points) into a compact set of differentiable primitives distributed across 16 fixed two-plane light-field atlases. To render any target camera view, each pixel is first mapped by the camera model into 4D ray coordinates, after which a projection-free tile-based CUDA rasterizer evaluates ray-space residual responses directly against nearby primitives, computes view-dependent color via anchor-reflected anisotropic spherical Gaussians (ASG), and performs depth-sorted front-to-back alpha compositing. The exact same compiled renderer serves standard NVS as well as multi-scale anti-aliasing, defocus deblurring/refocusing, fisheye cameras, and refractive transparent objects.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Posed Images + Sparse Point Cloud"] --> B["Multi-Atlas Two-Plane Ray-Group Primitives<br/>16 fixed plane-pair atlases + epipolar coupling"]
    B --> C["Ray-Space Residual & Projection-Free Tile Rasterizer<br/>Gaussian kernel + Jacobian/Newton tile bounds"]
    C --> D["Anchor-Reflected ASG Appearance<br/>3 ASG lobes + depth-sorted alpha compositing"]
    D --> E["Unified Ray-Space Optical Extensions<br/>covariance edits / ray-map swap / zero-change refraction"]
    E --> F["Output: Real-Time Novel View"]
```

### Key Designs

**1. Multi-Atlas Two-Plane Ray-Group Primitives: compressing dense light-field tables via epipolar affine coupling**

Storing radiance per individual ray explodes memory and prevents optimization, while a single pair of parallel planes cannot index rays running nearly parallel to those planes because intersection coordinates diverge. Before optimization, LFP clusters the forward directions of training cameras via $k$-means into 16 fixed atlases sharing the scene center but oriented along distinct unit normals $\mathbf{n}$. Each atlas defines two parallel planes ($uv$ at $\mathbf{n}^\top \mathbf{y} = 0$ and $st$ at $\mathbf{n}^\top \mathbf{y} = 1$), ensuring full directional coverage while allowing per-camera plane projections to be precomputed once per frame and amortized in tile shared memory.

Within an atlas, any ray is indexed by its tangential plane intersections $\mathbf{x} = (u, v, s, t) \in \mathbb{R}^4$. By epipolar geometry, all rays observing coherent content at disparity $p_i$ (on plane $z = 1/p_i$) obey an exact affine coupling $(s, t)^\top = (1 - p_i)(u, v)^\top + p_i(\xi_i, \eta_i)^\top$. LFP defines each such coherent family as a ray group and assigns it a single learnable primitive $\mathcal{P}_i = \{\bm{\mu}_i, p_i, \Sigma_i, o_i, \mathbf{c}_i\}$ holding an anchor ray $\bm{\mu}_i = (\mu_i^u, \mu_i^v, \mu_i^s, \mu_i^t)$, disparity $p_i > 0$, anisotropic covariance $\Sigma_i \in \mathbb{R}^{2 \times 2}$, opacity $o_i$, and base radiance $\mathbf{c}_i$. Because optimizing $(\mu_i^s, \mu_i^t)$ together with $p_i$ already spans the full group offset, $(\mu_i^u, \mu_i^v)$ is frozen after initialization, eliminating two redundant degrees of freedom and their backward atomic accumulations without any loss in quality.

**2. Ray-Space Residual & Projection-Free Tile Rasterizer: real-time rendering without 3D projection or ray marching**

Since primitives carry no explicit 3D geometry, 3DGS screen-space ellipse projection cannot be used. Instead, LFP evaluates how far a query ray $\mathbf{x}$ departs from primitive $i$'s ray group directly in 4D ray coordinates through a linear residual and an unnormalized Gaussian kernel:

$$\mathbf{r}_i(\mathbf{x}) = (s - \mu_i^s, t - \mu_i^t)^\top - (1 - p_i)(u - \mu_i^u, v - \mu_i^v)^\top, \quad G_i(\mathbf{x}) = \exp\!\Bigl(-\tfrac{1}{2}\mathbf{r}_i(\mathbf{x})^\top (\Sigma_i + \rho_i^2 \mathbf{I})^{-1} \mathbf{r}_i(\mathbf{x})\Bigr)$$

Here $\rho_i = Z_{ij}^{\mathrm{cam}} p_i / (2f)$ converts half a pixel width into residual space, preventing overly narrow primitives from being missed between views and flickering. Each primitive contributes $\alpha_i(\mathbf{x}) = o_i G_i(\mathbf{x})$ to front-to-back alpha compositing. Within a single atlas, disparities $p_i$ alone determine ordering; across multiple atlases, primitives are sorted once per view by the camera-frame depth of their peak crossing point $\mathbf{P}_i = \xi_i \mathbf{e}_1 + \eta_i \mathbf{e}_2 + \mathbf{n}/p_i$.

To enable tile-based rasterization without 3D projection, LFP inverts the pixel-to-ray map at $\mathbf{r}_i = \mathbf{0}$ to find the peak reference pixel $\mathbf{x}^{\mathrm{ref}}$, clamping off-image peaks to a 64-pixel margin. Three finite-difference evaluations of the pixel-to-ray map (at the clamped point and one-pixel shifts along $x$ and $y$) yield the pixel-space Jacobian $\mathbf{J}_i = \partial \mathbf{r}_i / \partial (x, y)$. A single Newton step re-centers clamped off-screen primitives at the linear zero, and the pixel-space quadratic form $\mathbf{M}_i = \mathbf{J}_i^\top (\Sigma_i + \rho_i^2 \mathbf{I})^{-1} \mathbf{J}_i$ gives a closed-form axis-aligned bounding rectangle at the $5\sigma$ cutoff. Crucially, this linearization only governs tile assignment; actual pixel shading evaluates the exact 4D ray residual, avoiding projection-approximation artifacts.

**3. Anchor-Reflected ASG Appearance: capturing sharp anisotropic highlights with fewer parameters**

While base radiance $\mathbf{c}_i$ captures the coherent view-independent color of a ray group, degree-3 spherical harmonics (SH) used in 3DGS spend 48 floats spreading capacity isotropically over the sphere and still smear tight highlights. LFP equips each primitive with $K = 3$ anisotropic spherical Gaussian (ASG) lobes, requiring only 30 appearance floats (3 base RGB + 27 lobe parameters, for 40 floats per primitive in total).

Notably, because every light-field primitive already stores an anchor ray direction $\mathbf{m}_i$, LFP mirrors the unit query direction $\hat{\mathbf{d}}$ about $\mathbf{m}_i$ into a reflected direction $\mathbf{h}_i = 2(\mathbf{m}_i \cdot \hat{\mathbf{d}})\mathbf{m}_i - \hat{\mathbf{d}}$ and evaluates the ASG lobes in that reflected frame. Rather than being tied to a physical surface normal, $\mathbf{m}_i$ behaves as a learned shading normal driven purely by photometric supervision, allowing the lobes to absorb sharp specular variations cleanly.

**4. Unified Ray-Space Optical Extensions: settling four specialized imaging setups with minimal or zero renderer changes**

Because ray-bundle spread, lens distortion, and refraction act natively on rays or their covariance tolerance $\Sigma_i$, LFP handles four challenging setups without touching its CUDA kernel. For multi-scale anti-aliasing, convolving the Gaussian ray response with a pixel's ray bundle stays Gaussian: rendering at $1/s$ downsampled resolution simply replaces $\rho_i^2 \mathbf{I}$ with $t_i \mathbf{I} = \rho_i^2(1 + \frac{s^2 - 1}{3})\mathbf{I}$ (keeping $\rho_i^2$ when zooming in) and rescales opacity by the determinant ratio $\sqrt{\det(\Sigma_i + \rho_i^2 \mathbf{I}) / \det(\Sigma_i + t_i \mathbf{I})}$ at inference time with no retraining.

For defocus deblurring and post-capture refocusing, LFP adds only two learnable scalars per training image—aperture $K_j$ and focal distance $F_j$. Using the thin-lens circle-of-confusion radius $\sigma_{ij} = \frac{K_j}{2}\lvert \frac{1}{F_j} - \frac{1}{Z_{ij}} \rvert$ and the closed-form directional Jacobian $\mathbf{Q}_{ij} = \partial \mathbf{r}_i / \partial \mathbf{q}$, training renders with widened covariance $\Sigma_i + \sigma_{ij}^2 \mathbf{Q}_{ij}\mathbf{Q}_{ij}^\top$; dropping this term at test time produces sharp deblurred views, while sweeping $(F_j, K_j)$ yields instant post-hoc refocusing. For fisheye NVS, only the pixel-to-ray equation is swapped to the calibrated fisheye lens model while the rest of the pipeline stays identical. For transparent refractive objects, zero changes are needed: bent rays exiting glass or liquid still form coherent ray groups and are represented identically to unrefracted rays.

### Loss & Training
Every experiment shares the same objective and weights:

$$\mathcal{L} = (1 - \lambda_{\mathrm{d}})\mathcal{L}_1 + \lambda_{\mathrm{d}}\mathcal{L}_{\text{D-SSIM}} + \lambda_{\mathrm{g}}\|\mathbf{g}\|^2$$

with $\lambda_{\mathrm{d}} = 0.05$ and $\lambda_{\mathrm{g}} = 0.005$, where the final penalty budgets the ASG lobe amplitudes $\mathbf{g}$ so directional highlights do not hijack low-frequency color belonging to $\mathbf{c}_i$. Primitives are initialized from COLMAP sparse points (assigned to the atlas whose normal best aligns with a 10-nearest-neighbor local PCA normal, with isotropic covariance scaled to local point spacing) and trained on a single H100 GPU for 30k iterations (20k for defocus). Adaptive density control clones and splits every 100 iterations from 500 to 10,000 and resets opacity to 0.06 every 3,000 iterations. Because no projected 2D mean exists, LFP accumulates gradients on the ray-group placement parameters $\bm{\mu}_i$ and $p_i$ (threshold $2 \times 10^{-5}$), uses area-conserving de-elongating splits that halve the longer half-axis, and prunes primitives with opacity below 0.005 or major radius exceeding 0.1 of the scene extent.

## Key Experimental Results

### Main Results
Standard NVS evaluation follows the NerfBaselines protocol on Mip-NeRF 360 (9 scenes) and Tanks and Temples (21 scenes):

| Method | Space | Mediation | Mip-NeRF 360 PSNR ↑ | Mip-NeRF 360 SSIM ↑ | Mip-NeRF 360 LPIPS ↓ | Mip-NeRF 360 FPS / Mem | T&T PSNR ↑ | T&T SSIM ↑ | T&T LPIPS ↓ | T&T FPS / Mem |
|--------|-------|-----------|---------------------|---------------------|----------------------|------------------------|------------|------------|-------------|---------------|
| Instant NGP | 3D field | ray-marching | 25.51 | 0.684 | 0.398 | 1.33 / 38.1MB | 21.62 | 0.712 | 0.340 | 1.62 / 39.3MB |
| Mip-NeRF 360 | 3D field | ray-marching | 27.68 | 0.792 | 0.272 | 0.12 / 34.4MB | 23.43 | 0.784 | 0.215 | 0.27 / 34.4MB |
| 3DGS | 3D point | projection | 27.45 | 0.814 | 0.257 | 166 / 789MB | 23.84 | 0.831 | 0.165 | 229 / 418MB |
| Mip-Splatting | 3D point | projection | 27.49 | 0.815 | 0.258 | 149 / 782MB | 23.93 | 0.833 | 0.166 | 203 / 452MB |
| 3DCS | 3D point | projection | 27.22 | 0.800 | **0.244** | 39.1 / 670MB | 24.26 | 0.828 | **0.137** | 36.6 / 515MB |
| **LFP (Ours)** | **4D ray** | **unnecessary** | **28.02** | **0.820** | 0.247 | 101 / 313MB | **24.38** | **0.835** | 0.151 | 173 / 150MB |

Across four extended optical setups, the same LFP renderer matches or outperforms dedicated state-of-the-art frameworks:

| Task & Benchmark | Metrics | 3DGS Baseline | Specialized SOTA | LFP (Ours) | Delta over Base LFP |
|------------------|---------|---------------|------------------|------------|---------------------|
| Multi-scale AA Zoom-in (Mip-NeRF 360, $1\times$–$8\times$ Avg) | PSNR / SSIM / LPIPS | 23.25 / 0.715 / 0.305 | Mip-Splatting: 27.37 / **0.803** / **0.252** | **27.47** / 0.791 / 0.261 | Inference covariance + opacity scale |
| Multi-scale AA Zoom-out (Blender, $1\times$–$1/8\times$ Avg) | PSNR / SSIM / LPIPS | 24.84 / 0.890 / 0.063 | Mip-Splatting: **31.97** / **0.974** / **0.024** | 31.92 / 0.972 / 0.028 | Same (+0.62 dB at $1/8\times$) |
| Defocus Deblurring (Deblur-NeRF, 10 real scenes) | PSNR / SSIM | 20.00 / 0.593 | DOF-GS: **23.48** / **0.742**; Deblur-NeRF: 23.40 / 0.716 | 23.33 / 0.728 | 2 scalars $(K_j, F_j)$ per training view |
| Fisheye NVS (ScanNet++, 6 scenes) | PSNR / SSIM / LPIPS | 23.70 / 0.805 / 0.178 | 3DGUT: 28.47 / 0.892 / 0.169; FisheyeGS: 28.14 / **0.894** / **0.152** | **28.52** / 0.889 / 0.167 | Swap pixel-to-ray formula only |
| Transparent Objects (Bemana et al., 4 scenes) | PSNR / SSIM / LPIPS | 23.26 / 0.830 / 0.090 | RT-Splatting: 23.37 / 0.827 / 0.091; Eikonal Fields: 21.54 / 0.700 / 0.258 | **23.66** / **0.831** / **0.084** | Zero modifications |

### Ablation Study
All ablations are conducted on the 9 Mip-NeRF 360 scenes:

| Config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Note |
|--------|--------|--------|---------|------|
| Full model (16 fixed atlases + 3 ASG + highlight reg.) | **28.02** | **0.820** | **0.247** | 101 FPS, 2.00M primitives, 40 floats/prim. |
| 1 atlas only | 21.10 | 0.657 | 0.393 | -6.92 dB; single plane pair misses oblique rays |
| 4 / 8 / 32 fixed atlases | 27.72 / 27.90 / 28.03 | 0.811 / 0.817 / 0.819 | 0.257 / 0.251 / 0.247 | 16 atlases sits at the saturation knee |
| 16 atlases, learnable normals (lr=$10^{-3}$) | 27.84 | 0.815 | 0.254 | Shared normal drift hurts indoor scenes by -0.36 dB |
| Appearance: RGB only / Degree-3 SH | 26.76 / 27.57 | 0.798 / 0.808 | 0.264 / 0.256 | ASG (30 floats) clearly beats SH (48 floats) |
| ASG lobe count $K=1$ / $K=5$ | 27.87 / 27.97 | - / - | - / - | 120.6 FPS at $K=1$; 84.4 FPS at $K=5$ with no gain |
| w/o highlight regularization $\lambda_{\mathrm{g}}\|\mathbf{g}\|^2$ | 27.85 | 0.815 | 0.255 | Mean lobe norm jumps $6.57\times$, primitive count drops 12% (1.75M) |
| Optimizing $(\mu^u, \mu^v)$ jointly | 28.01 | 0.820 | 0.247 | Matches frozen baseline; confirms redundant DOF |

### Key Findings
- **Multi-atlas coverage is essential and normals should stay fixed**: Dropping to a single atlas loses 6.92 dB uniformly across indoor and outdoor scenes, while 4 atlases recover 6.62 dB and 16 atlases reach saturation. Making atlas normals learnable degrades results because gradients from all primitives in an atlas average out and shift residuals globally.
- **Reflected ASG yields roughly double the gain on LFP compared to 3DGS**: Under view-independent RGB, LFP (26.76 dB) and 3DGS (26.82 dB) are essentially tied; switching from SH to ASG adds +0.23 dB on 3DGS (27.46 → 27.69) but +0.45 dB on LFP (27.57 → 28.02) using 30 floats instead of 48, because LFP primitives supply a native anchor direction for reflection.
- **Highlight regularization preserves diffuse-specular separation**: Removing $\lambda_{\mathrm{g}}\|\mathbf{g}\|^2$ causes lobe amplitudes to grow $6.57\times$ as lobes absorb base color and mask photometric error that would otherwise trigger densification, reducing primitive count by 12% and PSNR by 0.17 dB.
- **Strong quality-memory-speed balance**: LFP achieves the highest PSNR and SSIM on both standard NVS benchmarks while cutting memory to under half of 3DGS (313MB vs. 789MB on Mip-NeRF 360; 150MB vs. 418MB on T&T) and running in real time at roughly two-thirds of 3DGS's frame rate (101 and 173 FPS).

## Highlights & Insights
- **Reframing renderer complexity as a coordinate-system choice**: The paper makes a compelling structural argument that the engineering overhead of anti-aliasing, depth of field, non-pinhole lenses, and refraction in NeRF/3DGS stems from mediating between 3D space and 2D rays; moving differentiable primitives directly into 4D ray space collapses all four into minimal covariance edits or zero-change behaviors.
- **Projection-free tile rasterization via finite-difference Jacobians and Newton re-centering**: Without an explicit 3D ellipsoid to project, LFP derives tight tile bounds from three pixel-to-ray evaluations and a one-step Newton correction for off-screen peaks, preserving 3DGS-class real-time speed while keeping per-pixel shading exact in 4D ray space.
- **Clean geometric economy in freezing $(\mu^u, \mu^v)$ and reflecting ASG**: Separating group identity from anchor choice eliminates two parameters and two atomic writes per primitive for free, while reusing the anchor ray as a shading reflection axis enables 3 ASG lobes to beat degree-3 SH—an appearance upgrade the authors show also transfers directly to 3DGS.

## Limitations & Future Work
- **No explicit 3D surface geometry**: Because LFP stores rays rather than matter, it provides no surface mesh or geometric normal out of the box, making it unsuitable as-is for geometry extraction, collision, or physics-based downstream tasks.
- **Capture-dependent fixed atlases**: The 16 atlas normals are clustered from training camera directions and held fixed, so scene coverage follows the capture distribution rather than content, and cross-atlas primitives still fall back to camera-frame depth sorting.
- **Brightness bias in post-hoc refocusing**: Approximating a circular aperture disc with a Gaussian inside alpha compositing slightly darkens refocused frames and dims thin bright structures on dark backgrounds by roughly one-third; training wall-clock time comparisons against 3DGS are also omitted.
- **Future directions**: Designing a partition-free, omnidirectional 4D ray parameterization (e.g., spherical or Plücker ray primitives) would eliminate multi-atlas partitioning and depth-sorting fallbacks, while coupling ray-group disparities with geometric priors could unlock surface extraction.

## Related Work & Insights
- **vs 3DGS / Mip-Splatting / 3DGUT**: These 3D-anchored methods must project or propagate 3D Gaussians onto the image plane and build dedicated modules for anti-aliasing, aperture blur, and fisheye distortion; LFP brings sparse differentiable optimization and tile rasterization to 4D ray space to unify those capabilities at less than half the memory, trading away explicit 3D geometry and roughly a third of raw FPS.
- **vs Classical LFR & Neural Light Fields (LFN / R2L)**: Classical LFR enjoys native optical operations but requires static, dense ray grids; neural light fields compress the table into MLPs but lose explicit ray structure for analytical prefiltering or aperture integration. LFP restores explicit manipulability in a sparse, optimizable primitive representation.
- **vs Explicit Refractive NVS (Eikonal Fields / 3DGRT / RT-Splatting)**: Rather than estimating refractive-index fields or tracing bent secondary rays against 3D primitives—which can suffer from geometric or index estimation errors—LFP shows that indexing coherent rays directly in 4D space outperforms specialized refractive pipelines with zero modifications.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces sparse differentiable primitives and projection-free tile rasterization natively in 4D two-plane ray space, establishing a compelling third paradigm alongside NeRF and 3DGS.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates five distinct optical setups against specialized baselines and supports every design choice with targeted ablations and mechanism diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative that connects optical first principles to practical CUDA rasterizer engineering while candidly documenting limitations and approximation errors.
- Value: ⭐⭐⭐⭐⭐ Provides a clean, unified foundation for non-ideal imaging and complex light transport, with immediately reusable ideas in projection-free rasterization and anchor-reflected ASG appearance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention](worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention.md)
- [\[NeurIPS 2026\] Déjà View: Looping Transformers for Multi-View 3D Reconstruction](../../NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](../../NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](../../NeurIPS2026/3d_reconstruction/no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)

</div>

<!-- RELATED:END -->
