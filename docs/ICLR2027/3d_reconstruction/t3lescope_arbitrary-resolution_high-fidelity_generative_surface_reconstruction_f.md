---
title: >-
  [Paper Note] T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Generative Surface Reconstruction] T3lescope reuses a single fixed-resolution 3D mesh flow generator in an inference-time coarse-to-fine cascade with a cell-independent multi-scale tile bank and voxel-queried attention, reconstructing arbitrary-resolution high-fidelity meshes from posed multi-view images without per-scene optimization.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Generative Surface Reconstruction
  - Coarse-to-Fine Cascade
  - Flow Matching
  - Multi-Scale Image Conditioning
date: 2026-12-19
content_hash: 529d452ed0064b12
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f/) for clean math rendering, diagrams, and cross-venue search.

# T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images

**Conference**: ICLR 2027  
**arXiv**: [2610.03308](https://arxiv.org/abs/2610.03308)  
**OpenReview**: [https://openreview.net/forum?id=LZfkjrtKUq](https://openreview.net/forum?id=LZfkjrtKUq)  
**Paper**: [Project Page](https://pfnet-research.github.io/t3lescope/)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: 3D Reconstruction, Generative Surface Reconstruction, Coarse-to-Fine Cascade, Flow Matching, Multi-Scale Image Conditioning  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f/](https://en.papernotes.org/ICLR2027/3d_reconstruction/t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f/)  

## TL;DR
T3lescope reuses a single fixed-resolution 3D mesh flow-matching generator in an inference-time coarse-to-fine cascade—paired with a cell-independent multi-scale image tile bank and voxel-queried attention—to reconstruct arbitrary-resolution, high-fidelity 3D surface meshes from posed multi-view images across object-to-city scales without per-scene optimization.

## Background & Motivation
Reconstructing high-fidelity 3D scene meshes from posed multi-view images underpins robotic perception, simulation, and digital twins, yet all three existing paradigms hit clear ceilings. Per-scene optimization methods such as 2DGS, MILo, and GaussianWrapping recover accurate geometry under dense views, but they require optimizing every scene from scratch and lack learned 3D priors, breaking down under sparse observations, heavy occlusion, or glossy and transparent surfaces. Feed-forward models like DUSt3R, Depth Anything 3 (DA3), and MapAnything avoid per-scene optimization by predicting image-aligned depth or point maps in a single pass, yet fusing those predictions across views introduces noise, holes, and duplicate surfaces whenever cross-view consistency slips. Generative 3D reconstruction methods such as TRELLIS.2 predict complete meshes directly through learned 3D priors, but operate on a fixed voxel grid at a single scene scale, forcing a hard trade-off between spatial coverage and surface detail.

This tension sharpens dramatically on large scenes. GenRecon, the closest prior work, extends a fixed-resolution generator to larger extents by tiling the scene into overlapping local cells jointly sampled with MultiDiffusion. However, each denoiser only sees a local cell, so distant regions interact only indirectly through neighboring overlaps, making global structural consistency hard to sustain. Hierarchical coarse-to-fine 3D generators such as XCube, SCube, and LT3SD offer an alternative path to high resolution, yet they hard-code the hierarchy depth, physical extent, and output resolution during training—often requiring a separate model per level—rather than adapting to the target scene at inference time.

This paper borrows the intuition of SDEdit from 2D diffusion: because a single fixed-resolution 3D generator operating in canonical cell coordinates is agnostic to absolute world position and metric scale, one shared model can be trained across individual cells of varying physical sizes and then composed across scales at inference time. **Core idea: build an inference-time coarse-to-fine cascade around one shared fixed-resolution sparse-voxel flow-matching generator, propagating global structure from coarse parent predictions to progressively halved child cells via latent SDEdit refinement, while feeding every cell scale-matched features from a cell-independent multi-scale image tile pyramid through voxel-queried attention.**

## Method

### Overall Architecture
T3lescope takes a set of posed multi-view RGB images with known intrinsics and directly outputs a unified scene-level 3D triangle mesh without per-scene optimization or external depth fusion. Each input image is first encoded once into a multi-scale tile feature pyramid, while a DA3 point cloud is used solely to place the coarsest-level (L0) cells and score view visibility. The pipeline then steps through cascade levels $l=0,1,\dots,L-1$, halving the world-space cell edge length at every level ($s_l = s_0 / 2^l$). Within each level, overlapping half-stride cells run the shared two-stage TRELLIS.2 flow-matching generator under scene-wide MultiDiffusion—first predicting a $64^3$ sparse structure (SS) occupancy grid and then generating shape latents on active voxels decoded at $512^3$ resolution. Level 0 samples from pure noise to establish the global layout, every finer level perturbs and denoises the inherited parent occupancy via SDEdit to recover local detail, and margin-based chunk decoding stitches the final level into a seamless scene mesh.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Posed Multi-View Images"] --> B["Multi-Scale Tile Feature Bank<br/>Image Pyramid → 512×512 Tiles Encoded Once"]
    A --> C["DA3 Point Cloud Setup<br/>L0 Cell Placement & View Selection Only"]
    C --> D["L0 Coarse Reconstruction<br/>Shared Two-Stage Flow + MultiDiffusion"]
    B --> D
    D --> E["Inference-Time Coarse-to-Fine Cascade<br/>Parent 2R Subdivision → SS Encode → Noise to t_s"]
    E --> F["Child Refinement (Halved Cell Size)<br/>Voxel-Queried Image Attention + MultiDiffusion"]
    B --> F
    F -->|Refine Next Level| E
    F -->|Finest Level Reached| G["Seamless Chunk Mesh Decoding<br/>4×4×4 Cell Blocks + 4-Voxel Margin"]
```

### Key Designs

**1. Inference-Time Coarse-to-Fine Cascade: Propagating global layout from parent to child with flexible resolution**

Single-level MultiDiffusion suffers from myopic local context: in large scenes, distant structures or unobserved surfaces (such as building roofs hidden from street-level cameras) fragment because neighboring overlaps cannot carry long-range constraints. T3lescope resolves this by organizing inference into a coarse-to-fine cascade where each level halves the physical cell edge length. Level 0 spans the whole scene to lock in global geometry, and each subsequent level retains only child cells that intersect the parent's predicted occupancy (dilated by one parent SS voxel to tolerate small coarse misses), keeping computation concentrated on actual surfaces.

Geometry transfers from parent to child directly in latent space rather than via intermediate meshes. Because the TRELLIS.2 shape VAE decoder upsamples latents through doubling subdivision stages, the parent decoder is run only up to resolution $2R$ ($R=64$). A child cell with half the parent edge length maps onto an exact $R^3$ block of this subdivided grid without spatial resampling. That block is encoded and normalized by the SS VAE into an inherited latent $\bar{x}_0^{(l+1)}$, perturbed along the linear flow path to an intermediate noise time $t_s$, and integrated back to $t=0$ with a deterministic Euler sampler:

$$x_{t_s} = (1 - t_s)\,\bar{x}_0^{(l+1)} + \sigma_{t_s}\epsilon,\qquad x_{\tau_{k-1}} = x_{\tau_k} - (\tau_k - \tau_{k-1})\,v_\theta(x_{\tau_k}, \tau_k; \mathcal{I})$$

This implements flow-matching SDEdit across cascade levels. The noise time $t_s$ governs the balance between preserving the parent's global structure and incorporating high-resolution child image cues; the authors fix $t_s=0.8$ (running $K=10$ Euler steps instead of 12 from pure noise) across all benchmarks without per-scene tuning. Because the shared generator is trained on single cells at multiple scales without receiving absolute coordinates or metric edge lengths, the number of levels, physical cell sizes, and even selective region-of-interest upsampling can all be configured freely at inference time.

**2. Multi-Scale Tile Feature Bank: Cell-independent, reusable image conditioning across scales**

Existing pixel-aligned conditioners either resize every full image to a single resolution (GenRecon)—leaving fine cells in wide scenes with only a handful of pixels—or would have to crop and re-encode images for every cell–view pair, which is prohibitively expensive inside MultiDiffusion where every cell runs at every flow step.

T3lescope instead builds an isotropic $1/2^\ell$ image pyramid for each input view and partitions every pyramid level into a fixed grid of $512\times 512$ tiles, each treated as a virtual posed camera by adjusting its intrinsics for the pyramid scale and crop origin. Tiles are completely independent of 3D cell layout. Before sampling a cascade level, each cell selects the pyramid level whose pixel spacing best matches a target of 8 pixels per SS voxel, ranks visible tiles by surface-facing cosine similarity minus scale mismatch, and keeps up to 64 tiles. The frozen DINOv3 and ConvNeXt-T encoders run once over the union of tiles required by that level, caching features in BF16 for reuse across overlapping cells, both SS and mesh stages, and all flow steps. Training gains the same decoupling: cell scale and orientation augmentations read from the exact same precomputed tiles without re-encoding.

**3. Voxel-Queried Image Attention: Sub-token geometric precision and high-frequency detail without memory blow-up**

Even with scale-matched tiles, standard pixel-aligned conditioning faces two bottlenecks. First, DINOv3 tokens span $16\times 16$ pixels, so bilinear sampling loses sub-token geometry, while upsampling 1,024-channel DINO features to $512\times 512$ (as in Pixal3D) consumes 0.5 GiB per view—32 GiB for 64 views—making caching impossible under MultiDiffusion. Second, aggregating views before the 3D network prevents view weights from adapting to the evolving 3D voxel state.

T3lescope replaces standard image cross-attention in every transformer block with voxel-queried image attention. In the mesh flow, each voxel projects into all valid views, gathers the $2\times 2$ window of native DINOv3 tokens around each projection, and uses the current voxel feature as the query in a single joint softmax across all gathered tokens and views. To remain invariant to arbitrary cell locations and physical scales, the attention score encodes only three relative geometric quantities via subspace RoPE: the token viewing ray direction in cell coordinates (rotating the key as in PRoPE), the continuous pixel offset from the voxel projection to each token center (preserving sub-token position), and the log apparent voxel width in pixels. To recover geometry finer than 16 pixels (such as hair strands and shirt buttons), the mesh flow runs a parallel frozen ConvNeXt-T detail branch using stride-4, 8, and 16 feature maps—costing only 5.25 MiB per view (~1% of upsampled DINO)—bilinearly sampled at the projection, aggregated over views by voxel-queried attention, and fused via learned channel gates. The SS flow uses a lighter variant that samples native $32\times 32$ DINO features with ray and scale encodings.

**4. Scene-Wide MultiDiffusion and Seamless Chunk Mesh Decoding: Eliminating boundary seams**

Within each cascade level, cells sit on a half-stride lattice (50% overlap) and update a single shared scene-wide latent grid (dense for SS, sparse over active voxels for the mesh stage). At every flow step, each cell computes its classifier-free guided Euler update independently, and overlapping predictions are blended back into the global grid using a separable Hann window whose weights peak at the cell center, vanish at the borders, and sum to one along each axis at half-stride.

Decoding cells independently at the end would truncate the shape VAE receptive field and leave visible seams. Instead, the non-overlapping base lattice (every other cell along each axis) assembles all shape tokens into one level-wide sparse tensor, which is decoded in $4^3$-cell chunks padded with a 4-voxel latent margin from neighboring cells. Each chunk emits only faces inside its interior region, and duplicated boundary vertices across adjacent chunks are welded by their integer voxel coordinates into a single watertight, seam-free scene mesh.

### Loss & Training
Both flows are initialized from official pretrained TRELLIS.2 weights while keeping the SS VAE and shape VAE frozen. To cut compute, the 30-block mesh flow backbone is pruned to 15 transformer blocks by removing the least impactful blocks (reducing parameters from ~1.3B to 655M) and recovered via 50k steps of single-image fine-tuning on 16 H200 GPUs.

Each flow stage $q\in\{\mathrm{SS}, \mathrm{mesh}\}$ is trained independently with standard conditional flow matching along the linear path $x_t=(1-t)x_0+\sigma_t\epsilon$ ($\sigma_{\min}=10^{-5}$):

$$\mathcal{L}_{\mathrm{FM}}(\theta_q) = \mathbb{E}_{x_0, t, \epsilon}\left[\left\|v_{\theta_q}(x_t, t; \mathcal{I}) - \big((1-\sigma_{\min})\epsilon - x_0\big)\right\|_2^2\right]$$

Crucially, **training operates strictly on single independent cells and requires no paired coarse-to-fine supervision**. First, shared multi-view pretraining on TexVerse adapts both flows and the new conditioning layers under a resolution-and-view curriculum (4 views at $256^3$ → 4 views at $512^3$ → 16 views at $512^3$; ~80k steps for SS and ~200k for mesh on 16–32 H200 GPUs). Next, two specialized models are fine-tuned for 25k steps each on 8 H200 GPUs (AdamW, lr $10^{-5}$, 10% CFG dropout). The general-scene model is trained **exclusively on synthetic data**—SAGE-10K (40%), 3D-FRONT (20%), 200 procedurally generated multi-room houses (25%), and 100 procedural outdoor grass scenes (15%)—with scale-balanced sampling across `{1, 2, 4} m` and `{1.5, 3, 6} m` cell ladders plus random yaw, up to $10^\circ$ tilt, and 8 discrete $90^\circ$/reflection augmentations. The city-scale model is fine-tuned on Japanese street-level photographs paired with building information model (BIM) exterior meshes. Inference uses 12 Euler steps (10 for refined SS levels) with CFG scales of 7.5 (SS) and 4.0 (mesh).

## Key Experimental Results

### Main Results
T3lescope is benchmarked on indoor ScanNet++ (25 largest validation scenes, 32 and 256 views), outdoor/large-scale Tanks and Temples (3 small + 3 large scenes, 16 and 256 views, evaluated with official per-scene thresholds $\tau \in [3, 25]\text{ mm}$), and a held-out city-block dataset (3 urban blocks, 256 views, evaluated against full BIM meshes) against per-scene optimization (2DGS, MILo, GaussianWrapping, CityGaussianV2), feed-forward (DA3, MapAnything, Murre), and generative (GenRecon) baselines.

**Table 1: Quantitative comparison on ScanNet++ (mean over 25 largest validation scenes)**

| Method | Category | 32v MAE↓ | 32v Ang↓ | 32v CD↓ | 32v F@2↑ | 32v NC↑ | 256v CD↓ | 256v F@2↑ | 256v NC↑ |
|--------|----------|----------|----------|---------|----------|---------|----------|-----------|----------|
| 2DGS | Per-scene opt. | 0.1426 | 38.376 | 0.0723 | 0.4837 | 0.7181 | 0.0513 | 0.5345 | 0.8006 |
| MILo | Per-scene opt. | 0.2523 | 42.156 | 0.1127 | 0.4241 | 0.6910 | 0.0817 | 0.5508 | 0.7985 |
| GaussianWrapping | Per-scene opt. | 0.3467 | 35.974 | 0.2830 | 0.4413 | 0.7505 | 0.2136 | 0.6075 | 0.8113 |
| DA3 | Feed-forward | 0.0811 | 28.000 | 0.0212 | 0.7765 | 0.8658 | 0.0193 | 0.7882 | 0.9128 |
| MapAnything | Feed-forward | 0.1019 | 30.090 | 0.0249 | 0.6716 | 0.8458 | 0.0255 | 0.5761 | 0.8916 |
| GenRecon | Generative | 0.1175 | 20.928 | 0.0604 | 0.2846 | 0.8652 | 0.0611 | 0.2834 | 0.8723 |
| Ours (L0, 4m) | Generative cascade | 0.0714 | 19.207 | 0.0235 | 0.6336 | 0.9090 | 0.0233 | 0.6251 | 0.9125 |
| Ours (L1, 2m) | Generative cascade | 0.0569 | 17.098 | 0.0199 | 0.6959 | 0.9232 | 0.0217 | 0.6874 | 0.9224 |
| Ours (L2, 1m) | Generative cascade | 0.0565 | 16.330 | 0.0212 | 0.7155 | 0.9247 | 0.0202 | 0.7176 | 0.9283 |

**Table 2: Quantitative comparison on Tanks and Temples (2K inputs) and City Blocks (256 views)**

| Method | TnT Small 16v F@τ↑ / CD/τ↓ | TnT Small 256v F@τ↑ / CD/τ↓ | TnT Large 16v F@τ↑ / CD/τ↓ | TnT Large 256v F@τ↑ / CD/τ↓ | City CD↓ | City F@10↑ | City NC↑ |
|--------|----------------------------|-----------------------------|----------------------------|-----------------------------|----------|------------|----------|
| 2DGS | 0.355 / 9.42 | 0.448 / 9.64 | 0.101 / 44.95 | 0.233 / 28.08 | 4.858 | 0.076 | 0.174 |
| MILo | 0.346 / 14.79 | 0.527 / 11.63 | 0.053 / 54.04 | 0.268 / 51.29 | — | — | — |
| GaussianWrapping | 0.345 / 8.80 | 0.650 / 5.54 | 0.094 / 37.61 | 0.370 / 42.51 | — | — | — |
| CityGaussianV2 | — | — | — | — | 5.155 | 0.112 | 0.228 |
| DA3 | 0.148 / 12.48 | 0.199 / 9.25 | 0.114 / 35.34 | 0.180 / 24.26 | 5.184 | 0.015 | 0.048 |
| Murre | 0.051 / 47.77 | 0.058 / 31.85 | 0.051 / 42.13 | 0.060 / 49.72 | 9.998 | 0.001 | 0.010 |
| Ours (L0) | 0.219 / 8.19 | 0.249 / 8.04 | 0.175 / 15.71 | 0.232 / 7.08 | 0.872 (80m) | 0.245 | 0.269 |
| Ours (L2 / L3 finest) | 0.299 / 7.28 | 0.354 / 6.95 | 0.189 / 11.11 | 0.248 / 7.00 | 0.645 (10m) | 0.367 | 0.361 |

### Ablation Study

**Table 3: Ablations on parent initialization $t_s$ and image conditioning components (ScanNet++ 25 largest scenes)**

| Ablation | Config | Setting | MAE↓ | Ang↓ | CD↓ | F@2↑ | Note |
|----------|--------|---------|------|------|-----|------|------|
| Parent init. | $t_s = 0.8$ (default) | 32 views | 0.0565 | 16.33 | 0.0212 | 0.7155 | Balances global structure and local detail |
| Parent init. | $t_s = 0.9$ | 32 views | 0.1450 | 19.16 | 0.0621 | 0.6779 | Noticeable loss of global constraint |
| Parent init. | $t_s = 1.0$ (pure noise) | 32 views | 0.2170 | 22.15 | 0.1051 | 0.6306 | Inherits layout only; CD worsens ~5× |
| Conditioning | GenRecon-style baseline | 256 views | 0.0610 | 16.44 | 0.0228 | 0.6424 | Bilinear DINO sampling loses sub-token detail |
| Conditioning | + Voxel-queried attn. | 256 views | 0.0609 | 16.34 | 0.0235 | 0.6495 | Comparable metrics, sharper hair/wrinkles qualitatively |
| Conditioning | + ConvNeXt branch | 256 views | 0.0557 | 15.62 | 0.0202 | 0.7176 | +0.0681 F@2 jump; best across all metrics |

### Key Findings
- **Parent initialization is decisive for global structural coherence**: Lowering $t_s$ from 1.0 to 0.8 slashes Chamfer distance by 80% on 32-view ScanNet++ (0.1051 → 0.0212). On city blocks, omitting parent initialization causes unobserved roofs to shatter into floating fragments, whereas parent initialization keeps whole buildings intact.
- **The lightweight ConvNeXt branch drives the largest fine-detail jump**: At the finest ScanNet++ level (256 views), swapping in voxel-queried attention alone nudges F@2 from 0.6424 to 0.6495, while adding the 5.25 MiB/view ConvNeXt branch lifts F@2 to 0.7176 and resolves hair strands and shirt buttons on real human captures.
- **Adaptive pyramid-level selection pays off on high-resolution inputs**: In Appendix G.3 on 4K Tanks and Temples captures, a fixed coarse pyramid level drops L2 F@$\tau$ to 0.2305, whereas matching the pyramid level to ~8 pixels per SS voxel achieves 0.2937 and also delivers the lowest depth MAE across all ScanNet++ levels.
- **Compact attention windows speed up sampling without losing accuracy**: Appendix G.4 shows $w=2$ (4 tokens per view) matches $w=6$ (36 tokens per view) across all cascade levels while accelerating mesh-stage sampling by roughly 4×.
- **Procedural multi-room and grass training data directly govern structural generalization**: Removing these two synthetic sources (Appendix G.5) leads to missing walls in multi-room ScanNet++ scenes and flattens grassy terrain in Tanks and Temples into smooth planes.
- **Strong resilience to sparse views and glossy/transparent surfaces**: Moving from 256 down to 32 views on ScanNet++ barely affects T3lescope (F@2 0.7176 → 0.7155), whereas optimization baselines degrade clearly. Only T3lescope closes transparent truck windows, glass bottles, and glossy spheres via its generative prior, though under dense views with tight millimeter thresholds (TnT 3–25 mm), slight non-pixel-fitted surface offsets put its F-score below GaussianWrapping.

## Highlights & Insights
- **Decoupling multi-scale training from cascade layout via inference-time SDEdit**: Instead of fixing hierarchy depth and training one network per level, canonical cell normalization lets a single model train on standalone multi-scale cells and compose arbitrary cascade depths or region-of-interest upsampling at test time.
- **Clean synergy between the cell-independent tile bank and relative geometric RoPE**: Turning $512\times 512$ pyramid tiles into virtual posed cameras eliminates redundant image encoding across cells and flow steps, while encoding only ray direction, sub-token pixel offset, and apparent pixel scale makes attention invariant to scene translation and metric scaling—a pattern readily transferable to other large-scale 3D/4D generative pipelines.
- **Closing DINOv3's 16-pixel resolution gap at 1% of the memory cost**: Rather than upsampling 1,024-channel DINO maps to full tile resolution (0.5 GiB/view), pairing native-grid DINO window attention with stride-4/8/16 ConvNeXt-T features (5.25 MiB/view) hits a practical sweet spot between GPU cacheability and sub-pixel surface fidelity.
- **Pure synthetic training generalizes reliably to real-world captures**: Fine-tuning the general-scene model solely on SAGE-10K, 3D-FRONT, and 300 procedural house/grass scenes transfers cleanly to real ScanNet++, Tanks and Temples, Mip-NeRF 360, and multi-view human captures.

## Limitations & Future Work
- **High-resolution inference remains slow**: On a single NVIDIA H200 GPU, large ScanNet++ scenes take 17 minutes up to L1 (2m, ~470 cells) and 89 minutes up to L2 (1m, ~2,490 cells) with 79 GiB peak memory—on par with per-scene optimization but far slower than feed-forward models. Distilling the flow models into few-step samplers is a natural next step noted by the authors.
- **Millimeter-level surface offsets under dense views**: Because the generator does not fit input pixels directly, reconstructed surfaces can sit slightly offset from ground truth, hurting F-score at tight 3–25 mm thresholds on dense Tanks and Temples captures; a lightweight test-time geometric refinement pass could combine generative completeness with pixel-accurate alignment.
- **Reliance on posed inputs and bounded scene extent**: The pipeline assumes known camera poses, uses DA3 depth for L0 layout and view selection, and cannot reconstruct distant objects in unbounded outdoor scenes (Appendix A.5). Incorporating spatial contraction or foreground–background hybrid modeling would extend coverage to unbounded environments.

## Related Work & Insights
- **vs GenRecon**: Both build on TRELLIS.2 sparse-voxel flow matching and MultiDiffusion, but GenRecon operates at a single scale with global image resizing and only local overlap communication. T3lescope adds an inference-time coarse-to-fine SDEdit cascade for global consistency plus a multi-scale tile bank and ConvNeXt-augmented voxel-queried attention, outperforming GenRecon on all seven ScanNet++ metrics.
- **vs XCube / SCube / LT3SD**: Prior hierarchical 3D generators fix their level count, spatial extent, and per-level weights during training. T3lescope shares a single set of weights trained on individual cells across scales, allowing arbitrary cascade depth and selective local upsampling at inference without retraining.
- **vs 2DGS / MILo / GaussianWrapping / CityGaussianV2**: Per-scene optimization achieves tighter surface alignment under dense observations, but degrades severely under sparse views, reflective/transparent materials, and occluded roofs in street-level city captures where T3lescope's generative prior excels without per-scene optimization.
- **vs Depth Anything 3 (DA3) / MapAnything**: Feed-forward methods are much faster and DA3 reaches high F@2 on ScanNet++, yet fusing per-view depth produces bumpy surfaces and misses small desk objects. T3lescope leverages DA3 only for coarse layout and visibility gating while generating smoother, more complete meshes with substantially better normal consistency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unifies single-model multi-scale training, inference-time SDEdit cascading, and cell-independent multi-scale tile conditioning for arbitrary-resolution scene reconstruction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across indoor (ScanNet++), outdoor (Tanks and Temples), city-block (BIM), and real captures, backed by thorough ablations on $t_s$, conditioning, pyramid selection, window size, synthetic data, and runtime/memory.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, modular presentation, and detailed appendices covering geometric encodings, chunk stitching, and training recipes.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly reusable inference and conditioning paradigm for scaling 3D generative models to large, high-detail real-world scenes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ReDT: Resolution-Decoupled Visual Geometry Transformer](redt_resolution-decoupled_visual_geometry_transformer.md)
- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](../../NeurIPS2026/3d_reconstruction/genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction](rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)

</div>

<!-- RELATED:END -->
