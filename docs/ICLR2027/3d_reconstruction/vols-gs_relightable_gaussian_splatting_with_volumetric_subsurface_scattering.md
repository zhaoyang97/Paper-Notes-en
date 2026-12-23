---
title: >-
  [Paper Note] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Gaussian Splatting] VolS-GS embeds a differentiable finite-volume diffusion solver directly on a 3D Gaussian occupancy field for volumetric subsurface scattering, setting new SOTA across three OLAT relighting benchmarks at 64.5 FPS.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Gaussian Splatting
  - Relighting
  - Subsurface Scattering
  - Inverse Rendering
date: 2026-12-19
content_hash: e9e78eb01ddb390d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/) for clean math rendering, diagrams, and cross-venue search.

# VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering

**Conference**: ICLR 2027  
**arXiv**: [2610.04007](https://arxiv.org/abs/2610.04007)  
**OpenReview**: [https://openreview.net/forum?id=RWcRiQ45vV](https://openreview.net/forum?id=RWcRiQ45vV)  
**Paper**: [Project Page](https://justin4ai.github.io/VolS-GS)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Gaussian Splatting, Relighting, Subsurface Scattering, Finite-Volume Solver, Inverse Rendering  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/](https://en.papernotes.org/ICLR2027/3d_reconstruction/vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/)  

## TL;DR
VolS-GS turns the spatial support of a 3D Gaussian cloud into a fractional occupancy domain for a differentiable finite-volume diffusion solver, explicitly routing subsurface light transport through the object interior to achieve state-of-the-art relighting across three OLAT benchmarks at 64.5 FPS.

## Background & Motivation
Relighting captured objects from one-light-at-a-time (OLAT) images requires synthesizing physically plausible appearance under unseen viewpoints and point-light positions. 3D Gaussian Splatting (3DGS) has dramatically accelerated relightable rendering compared to implicit radiance fields, enabling systems such as GS3, SSS-GS, and SSD-GS. However, existing relightable Gaussian frameworks evaluate appearance independently at each primitive using only local attributes. Even methods designed for subsurface scattering (SSS) stay local: SSS-GS conditions a neural residual on light direction, while SSD-GS evaluates a closed-form dipole kernel per primitive. Because analytic dipoles assume a homogeneous, semi-infinite medium and rely on Euclidean distance, they lack any actual interior transport path and can even bleed across air gaps in concave shapes.

Recent Gaussian works such as Radiosity-GS and Ref-Gaussian have introduced non-local light transport, yet they route light through exterior free space between surfaces rather than through the object's interior volume. Modeling true volumetric subsurface scattering within 3DGS presents a two-fold dilemma: extracting a watertight mesh to run a volumetric PDE solver breaks the lightweight Gaussian representation and hinders end-to-end differentiability, whereas delegating subsurface appearance to unconstrained neural networks causes severe ambiguity with learned shadows and specular lobes, letting one branch absorb light that belongs to another.

This paper observes that the Gaussian cloud itself already defines the spatial support needed for volumetric transport without adding voxel parameters or mesh extraction. **Core idea: rasterize the Gaussians into a coarse fractional occupancy grid with winding-number interior filling, run a differentiable finite-volume diffusion solve paired with near-surface single scattering to propagate subsurface light across primitives, and couple it with a transport-aware shadow branch and a specular leakage regularizer for clean end-to-end material decomposition.**

## Method

### Overall Architecture
VolS-GS keeps the standard 3DGS alpha-compositing rasterizer untouched and modifies only per-Gaussian radiance evaluation, decomposing outgoing color into shadowed diffuse reflection, an anisotropic spherical Gaussian specular lobe, and an unshadowed volumetric subsurface scattering term. Before rasterization, the Gaussians are mapped onto a 64³ occupancy grid where an MLP predicts per-primitive scattering and absorption coefficients, a finite-volume linear solve propagates multiply scattered fluence through the interior, and a view-chord quadrature adds single scattering; the resulting subsurface radiance is pulled back to each primitive and combined with transport-cued shadow attenuation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D Gaussians + Light & View"] --> B["Gaussian-Supported Transport Domain<br/>64³ fractional occupancy + interior fill + light march"]
    B --> C["Differentiable Finite-Volume Diffusion & Adjoint<br/>SPD solve Fφ=b + single-solve adjoint backprop"]
    C --> D["Dual-Path Exit Radiance<br/>inward fluence sample + 32-step single scattering"]
    B --> E["Transport-Aware Shadow & Leakage Regularizer<br/>visibility + transmittance cues + unlit specular penalty"]
    D --> F["Sum Diffuse, Specular & SSS<br/>3DGS Rasterization"]
    E --> F
```

### Key Designs

**1. Gaussian-Supported Transport Domain: Mesh-free interior volume from splats**

Gaussians concentrate on object surfaces, so naive voxelization produces a hollow shell with no interior for light to cross; rounding occupancy to a binary mask additionally overcounts interface area on staircase boundaries. VolS-GS lays a $64^3$ grid over the scene bounding box, rasterizes Gaussian footprints into a continuous fractional occupancy field $O(\mathbf{x})\in[0,1]$, and fills the interior using a generalized winding number over a Gaussian subsample—separating inside from outside without a watertight mesh. The grid stores no learnable parameters of its own and is rebuilt whenever densification alters the Gaussian count (or every 300 iterations).

A compact MLP maps each primitive's positional encoding, per-Gaussian latent, and frequency-encoded light and view directions to per-channel scattering and absorption coefficients $(\bm{\sigma}_s, \bm{\sigma}_a)$, yielding extinction $\sigma_t = \sigma_s + \sigma_a$ and diffusivity $\kappa = 1/(3\sigma_t)$. These coefficients are splatted onto the grid and extended inward from the nearest surface cell. For every active cell, the solver marches 32 steps toward the point light to accumulate occupancy-weighted path length $\tau(\mathbf{c})=\int O\,ds$ (ignoring empty air between disconnected parts) and forms the first-scattering source:

$$E(\mathbf{c}) = \frac{e^{-\sigma_t(\mathbf{c})\,\tau(\mathbf{c})}}{d(\mathbf{c})^2}, \qquad b(\mathbf{c}) = \sigma_s(\mathbf{c})\,E(\mathbf{c})\,O(\mathbf{c})$$

Factorizing attenuation into geometry-only path length $\tau$ (cached between grid rebuilds) and step-updated extinction $\sigma_t$ avoids re-marching heterogeneous media on every training iteration.

**2. Differentiable Finite-Volume Diffusion & Adjoint: Non-local interior transport across primitives**

Rather than evaluating a local Euclidean kernel, VolS-GS discretizes the P1 diffusion equation with Robin boundary conditions on the active domain $\Omega$ using a finite-volume stencil over each cell's six neighbors:

$$\underbrace{\frac{1}{h^2}\sum_{d\in\mathcal{N}(c)}\kappa_{cd}\,\alpha_{cd}\,(\phi_c - \phi_d)}_{D} + \underbrace{\sigma_a(c)\,O(c)\,\phi_c}_{M} + \underbrace{\frac{|\nabla O|_c}{2A(\eta)\,h}\,\phi_c}_{S} = b(c)$$

Here $D$ transports fluence $\phi$ across shared faces weighted by harmonic-mean conductance $\kappa_{cd}$ and open face fraction $\alpha_{cd}=\min(O_c, O_d)$, $M$ models absorption, and $S$ lets light exit through air-facing boundaries scaled by interface area $|\nabla O|_c$. Applying $3^3$ box smoothing and renormalization to $|\nabla O|_c$ proves crucial for grid convergence, raising the correlation of $\phi$ between $64^3$ and $96^3$ grids from 0.08 to 0.97. Because single-scattering albedo is bounded below 1 and $\sigma_a > 0$, the assembled matrix $F = D + M + S$ is strictly symmetric positive definite (SPD), solved via preconditioned conjugate gradients with a three-level geometric V-cycle (20 iterations in training; 8 iterations at inference when warm-started from a precomputed Fibonacci-shell transfer basis, staying within $-0.009$ to $+0.000$ dB of full convergence).

To backpropagate end to end without unrolling CG iterations, VolS-GS invokes the adjoint-state method: since $F$ is symmetric, one additional solve $F\lambda = \partial\mathcal{L}/\partial\phi$ yields gradients for $b$ and the diagonal of $M+S$ with constant memory in iteration count. Face conductances $\kappa_{cd}$ are stop-gradiented so medium parameters optimize cleanly through direct source and absorption pathways. Moreover, linearity in $b$ enables zero-retraining environment-map relighting by superposing directional lights at inference.

**3. Dual-Path Exit Radiance: Combining diffused fluence with near-surface single scattering**

Angle-averaged diffusion captures deep multiple scattering well but misses directional single-scattering events near the surface. VolS-GS therefore sums both paths: multiply scattered exit radiance $L_{\mathrm{ms}}(g_i)$ trilinearly samples $\phi$ one cell inward along the shading normal ($\mathbf{x}_i - h\mathbf{n}_i$) so boundary interpolation is not diluted by exterior zeros, while single-scattered radiance $L_1(g_i)$ integrates the same source $Q=\sigma_s E$ over 32 quadrature points along the view ray's interior chord $U_i$ with no extra state. Scaled by a per-primitive chromatic weight $\mathbf{k}^{\mathrm{sss}}_i$ and a scene-global scalar $g_{\mathrm{cal}}$, the subsurface radiance $L^{\mathrm{sss}}_i$ is added directly to shadowed diffuse and specular terms:

$$c_i = \frac{D_i}{d_i^2}\mathbf{a}_i\langle\mathbf{n}_i, \bm{\omega}_l\rangle + \frac{D_i}{d_i^2}f^{\mathrm{s}}_i(\bm{\omega}_l, \bm{\omega}_o) + L^{\mathrm{sss}}_i$$

Crucially, the shadow decay $D_i$ multiplies only the direct surface terms; applying it to $L^{\mathrm{sss}}_i$ would double-attenuate light that already suffered entry marching and interior absorption. On opaque scenes where $\sigma_s \to 0$, the source vanishes linearly while $F$ stays SPD, gracefully turning off the subsurface branch without disturbing local shading.

**4. Transport-Aware Shadow & Leakage Regularizer: Preventing shadow–specular trade-offs**

When both a flexible specular basis (8 anisotropic spherical Gaussians) and a shadow decay $D_i\in[0,1]$ are learned simultaneously, the specular branch can paint smooth backlit glow into shadowed pixels where direct light is suppressed, stealing appearance from the subsurface solver. VolS-GS addresses this in two steps. First, geometric visibility $V_i$ is splatted from the light's viewpoint and fed into a 3-layer 32-unit decay MLP together with stop-gradient transport cues $\mathbf{h}_i = [V_i, e^{-\bar{\sigma}_{t,i}\tau_i}, e^{-\bar{\sigma}_{t,i}U_i}, r_i, \chi_i]$—encoding light-path transmittance, view-chord transmittance, and subsurface-to-direct energy and red-channel ratios. Stopping gradients through $\mathbf{h}_i$ prevents the shadow network from distorting $\sigma_t$ to fit shadow residuals.

Second, a pixel-space shadow-aware leakage prior penalizes specular energy in unlit regions:

$$\mathcal{L}_{\mathrm{leak}} = \frac{1}{|\mathcal{P}|}\sum_{\mathbf{p}\in\mathcal{P}}\tilde{S}(\mathbf{p})\big(1 - \mathrm{sg}[\tilde{D}(\mathbf{p})]\big)$$

where $\tilde{S}$ and $\tilde{D}$ are alpha-composited specular radiance and shadow decay. Because $\tilde{D}$ is gradient-stopped, the model cannot evade the penalty by brightening shadows and must instead remove spurious specular energy from shadowed regions.

### Loss & Training
All components are trained jointly from scratch under $\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{photo}} + \lambda_\alpha \mathcal{L}_\alpha + \lambda_{\mathrm{leak}}\mathcal{L}_{\mathrm{leak}} + \lambda_{\mathrm{med}}\mathcal{L}_{\mathrm{med}}$, combining standard 3DGS $\ell_1$ + D-SSIM photometric loss, an alpha-mask $\ell_1$ loss ($\lambda_\alpha=0.2$), the specular leakage prior ($\lambda_{\mathrm{leak}}=0.05$), and medium regularization ($\lambda_{\mathrm{med}}=0.05$). $\mathcal{L}_{\mathrm{med}}$ smooths $(\log\sigma_t, \text{albedo})$ across neighboring Gaussians and constrains splat scales relative to the transport cell size so individual primitives do not span wildly different fluence regions. Following a progressive schedule, the volumetric solver stays off for the first 9k warm-up iterations while geometry and direct shading stabilize, and $g_{\mathrm{cal}}$ is frozen after 20k iterations. On a single A6000, training completes in under 3.5 hours and 8 GiB VRAM, while CUDA-graph inference reaches 64.5 FPS on SSS-GS synthetic scenes ($256^2$).

## Key Experimental Results

### Main Results
VolS-GS is benchmarked on three OLAT datasets: SSS-GS (5 synthetic + 3 real translucent scenes, 60k iterations), NRHints (7 real mostly opaque scenes, 100k iterations), and GS3 synthetic (6 diverse material scenes, 100k iterations), with all baselines retrained under matched splits, resolutions, and budgets (PSNR↑ / SSIM↑ / LPIPS↓):

| Scene / Dataset | Metric | VolS-GS (Ours) | SSD-GS | GS3 | RNG | SSS-GS | Gain vs. Best Baseline |
|---|---|---|---|---|---|---|---|
| Bunny (SSS-GS) | PSNR / SSIM / LPIPS | **40.15** / **0.9920** / **0.0112** | 38.91 / 0.9907 / 0.0129 | 34.71 / 0.9811 / 0.0239 | 35.33 / 0.9859 / 0.0177 | 36.00 / 0.9797 / 0.0323 | +1.23 dB |
| Dragon (SSS-GS) | PSNR / SSIM / LPIPS | **38.06** / **0.9835** / **0.0188** | 37.78 / 0.9828 / 0.0199 | 36.18 / 0.9769 / 0.0251 | 34.61 / 0.9715 / 0.0312 | 34.74 / 0.9596 / 0.0539 | +0.27 dB |
| Candle (SSS-GS) | PSNR / SSIM / LPIPS | **43.64** / **0.9960** / **0.0060** | 41.92 / 0.9942 / 0.0077 | 38.37 / 0.9882 / 0.0167 | 40.34 / 0.9940 / 0.0080 | 38.34 / 0.9864 / 0.0222 | +1.72 dB |
| Soap (SSS-GS) | PSNR / SSIM / LPIPS | **41.01** / **0.9935** / **0.0077** | 38.30 / 0.9884 / 0.0186 | 38.37 / 0.9852 / 0.0243 | 38.50 / 0.9896 / 0.0116 | 36.40 / 0.9762 / 0.0286 | +2.51 dB |
| Statue (SSS-GS) | PSNR / SSIM / LPIPS | **38.35** / **0.9899** / **0.0130** | 35.90 / 0.9845 / 0.0185 | 35.33 / 0.9815 / 0.0207 | 29.21 / 0.9647 / 0.0371 | 35.55 / 0.9765 / 0.0368 | +2.45 dB |
| Crystal (SSS-GS) | PSNR / SSIM / LPIPS | **35.63** / **0.9820** / **0.0189** | 35.21 / 0.9808 / 0.0205 | 35.28 / 0.9813 / 0.0196 | 33.68 / 0.9743 / 0.0291 | 34.62 / 0.9776 / 0.0231 | +0.35 dB |
| JoyfulYell (SSS-GS) | PSNR / SSIM / LPIPS | **32.19** / **0.9690** / **0.0385** | 31.89 / 0.9676 / 0.0411 | 31.55 / 0.9665 / 0.0419 | 30.10 / 0.9582 / 0.0492 | 31.50 / 0.9603 / 0.0468 | +0.29 dB |
| Physalis (SSS-GS) | PSNR / SSIM / LPIPS | **30.22** / **0.9590** / **0.0444** | 29.55 / 0.9585 / 0.0470 | 28.92 / 0.9535 / 0.0479 | 28.65 / 0.9483 / 0.0551 | 28.93 / 0.9461 / 0.0542 | +0.67 dB |
| NRHints (7-scene mean) | PSNR / SSIM / LPIPS | **32.37** / **0.9513** / **0.0779** | 32.05 / 0.9504 / 0.0802 | 31.94 / 0.9500 / 0.0795 | 30.74 / 0.9272 / 0.0998 | 25.16 / 0.8499 / 0.1589 | +0.32 dB |
| GS3 (6-scene mean) | PSNR / SSIM / LPIPS | **31.59** / **0.9702** / **0.0330** | 31.01 / 0.9672 / 0.0362 | 31.11 / 0.9676 / 0.0364 | 28.64 / 0.9560 / 0.0465 | 28.23 / 0.9452 / 0.0649 | +0.48 dB |

### Ablation Study
Single-change ablations on Bunny and Statue (where both subsurface scattering and complex shadows are prominent), each retrained from scratch:

| Config | Bunny PSNR↑ | Bunny SSIM↑ | Bunny LPIPS↓ | Statue PSNR↑ | Statue SSIM↑ | Statue LPIPS↓ | Note |
|---|---|---|---|---|---|---|---|
| Full model (VolS-GS) | **40.15** | **0.9920** | **0.0112** | **38.35** | **0.9899** | **0.0130** | best across all metrics |
| w/o Volumetric SSS | 34.67 | 0.9812 | 0.0283 | 36.19 | 0.9852 | 0.0173 | -5.48 dB on Bunny; largest SSS impact |
| w/o Transport cues on shadow | 39.17 | 0.9910 | 0.0126 | 35.09 | 0.9818 | 0.0211 | -3.26 dB on Statue; distorted shadow attenuation |
| Shadow term multiplied onto SSS | 39.02 | 0.9901 | 0.0132 | 37.66 | 0.9885 | 0.0144 | double-attenuates SSS and degrades shadow clarity |
| w/o Shadow term | 36.30 | 0.9859 | 0.0179 | 34.41 | 0.9794 | 0.0230 | flattens shading; -3.94 dB on Statue |

### Key Findings
- **Volumetric solve vs. per-primitive dipole**: Swapping only the diffusion solver for SSD-GS's per-primitive dipole kernel while holding all other VolS-GS components fixed (Appendix Table 7) hurts accuracy on 6 of 7 scenes, dropping CupFabric (37.02 → 34.61 dB) and Pikachu (32.96 → 30.73 dB) by over 2 dB; on Statue, SSD-GS's own SSS channel collapses to 0.00 of render energy (versus 0.52 for VolS-GS), confirming that local kernels fail to reliably capture transported glow.
- **Graceful degeneration on opaque scenes**: On Drums, where translucency is minimal, removing volumetric SSS costs only 0.10 dB (33.21 → 33.11 dB), empirically confirming that the solver cleanly switches off as $\sigma_s \to 0$.
- **Leakage regularization buys identifiability, not PSNR**: Across seven scenes, toggling $\mathcal{L}_{\mathrm{leak}}$ shifts PSNR by a negligible mean of $-0.08$ dB, yet on Bunny it shrinks the specular lobe's active object footprint from 68% down to 23%, eliminating backlit specular ghosts.
- **Primitive-bound runtime**: Because the transport grid is fixed at $64^3$, the solve accounts for roughly 50%–55% of frame time and scales primarily with primitive count rather than image resolution (14.81 ms on 82k-primitive Bunny vs. 47.07 ms on 550k-primitive Drums).

## Highlights & Insights
- **Mesh-free PDE solving directly on Gaussian occupancy**: Combining continuous Gaussian splatting with generalized winding numbers produces a fractional $64^3$ interior domain with an SPD finite-volume operator and zero extra voxel parameters, offering a clean template for embedding physics solvers directly into point- or splat-based neural representations.
- **Boundary-area smoothing for staircase grid convergence**: Box-smoothing and renormalizing $|\nabla O|$ over $3^3$ cells lifts cross-resolution fluence correlation ($64^3$ vs. $96^3$) from 0.08 to 0.97—a subtle, highly transferable numerical fix for any differentiable embedded-boundary solver on coarse voxel grids.
- **Disciplined gradient-stopping across coupled channels**: Applying stop-gradient to face conductances, shadow transport hints, and the leakage prior's shadow mask systematically blocks auxiliary branches from gaming the physical medium to minimize photometric loss, preserving interpretable material channels.

## Limitations & Future Work
- **Thin-geometry directional scattering**: Because P1 diffusion is angle-averaged, very thin structures only a few mean free paths wide—such as Bunny's ear tip viewed edge-on—still render slightly dark even with single-scattering quadrature, and refining the grid to $96^3$ improves the region by only 0.01 dB; discrete-volume directional scattering remains open.
- **No concave exterior inter-reflections**: The transport solve routes light exclusively through the object's interior and does not model surface-to-surface bounces across exterior concavities (e.g., the shadowed plate under the bun in Hotdog), motivating a unified solver for both interior and exterior non-local transport.
- **Image-fitted rather than physical optical constants**: Because $\bm{\sigma}_s$ and $\bm{\sigma}_a$ are learned from images and conditioned on light/view directions, they act as transport-structured appearance parameters rather than true measured material constants; extending the pipeline beyond known-light OLAT captures to unknown environment illumination also requires joint lighting estimation.

## Related Work & Insights
- **vs SSD-GS (ICLR 2026)**: Both target OLAT relightable 3DGS with explicit shadow and subsurface channels, but SSD-GS evaluates a local per-primitive dipole that cannot follow interior geometry and often collapses to zero energy; VolS-GS replaces it with a volumetric finite-volume solve on Gaussian occupancy, achieving consistent gains and faithful decomposition.
- **vs Radiosity-GS (SIGGRAPH Asia 2025) / Ref-Gaussian (ICLR 2025)**: Both break per-primitive independence by modeling non-local light transport, yet they trace inter-reflections across exterior free space between surfaces; VolS-GS complements them by solving non-local transport through the object's interior medium.
- **vs SSS-GS (NeurIPS 2024)**: SSS-GS pairs explicit shading with a light-conditioned neural residual that frequently absorbs over 100% of render energy (1.5× on Statue) and optimizes unstably on several real NRHints captures; VolS-GS replaces the unconstrained residual with a PDE-constrained solver, delivering much stronger stability and physical separability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to embed a differentiable finite-volume diffusion solver with adjoint backpropagation directly onto a 3D Gaussian occupancy domain for mesh-free interior subsurface transport.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across 21 synthetic and real scenes from three OLAT benchmarks with uniformly retrained baselines, single-change ablations, controlled dipole swaps, decomposition comparisons, and explicit failure-case analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear physical framing and transparent numerical reporting—honestly clarifying that fitted coefficients are not optical measurements and that the leakage prior preserves decomposition rather than inflating PSNR.
- Value: ⭐⭐⭐⭐⭐ Combines real-time relighting (64.5 FPS), linear light superposition for zero-retraining environment-map relighting, and clean material disentanglement, offering strong reusable value for differentiable rendering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[AAAI 2027\] Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam](../../AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i.md)

</div>

<!-- RELATED:END -->
