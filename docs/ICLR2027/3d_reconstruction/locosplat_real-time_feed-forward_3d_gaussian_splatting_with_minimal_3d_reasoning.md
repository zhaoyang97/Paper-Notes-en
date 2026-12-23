---
title: >-
  [Paper Note] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][3D Gaussian Splatting] Replaces the heavy sparse 3D U-Net in feed-forward 3DGS with a parameter-free two-scale grid average and a 0.14M-parameter pointwise MLP, achieving 30.3 FPS reconstruction and +3.3 PSNR over VolSplat at 24 views.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - 3D Gaussian Splatting
  - Feed-Forward 3D Reconstruction
  - Novel View Synthesis
  - Real-Time Rendering
date: 2026-12-19
content_hash: 8407e5732d75129a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2610.04351](https://arxiv.org/abs/2610.04351)  
**OpenReview**: [https://openreview.net/forum?id=3nIgOGSdxt](https://openreview.net/forum?id=3nIgOGSdxt)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: 3D Gaussian Splatting, Feed-Forward 3D Reconstruction, Novel View Synthesis, Local-Context Aggregation, Real-Time Reconstruction  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/](https://en.papernotes.org/ICLR2027/3d_reconstruction/locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/)  

## TL;DR
LoCoSplat replaces the heavy sparse 3D U-Net in feed-forward 3D Gaussian Splatting with a parameter-free two-scale grid average and a 0.14M-parameter pointwise MLP, enabling the entire encoder to run as a single fp16 CUDA graph at 30.3 FPS while outperforming VolSplat across RealEstate10K, ACID, and ScanNet (including +3.3 PSNR at 24 views).

## Background & Motivation
Feed-forward 3D Gaussian Splatting (3DGS) predicts 3D Gaussian primitives from a few posed images in a single forward pass, eliminating the per-scene optimization required by NeRF and vanilla 3DGS. Dominant pixel-aligned methods such as pixelSplat, MVSplat, and DepthSplat suffer from multi-view geometric misalignment and resolution-bound Gaussian budgets. To address this, recent work has shifted reasoning into 3D with increasingly heavy learned modules; for instance, VolSplat unprojects predicted depths into voxel anchors and refines the sparse volume with a 17M-parameter sparse 3D U-Net before decoding Gaussians.

However, this sparse 3D U-Net becomes the primary system and optimization bottleneck of the pipeline. Dynamic-shape sparse tensor computation slows inference to roughly 7.3 FPS at 6 views, prevents CUDA graph capture, and barely benefits from mixed precision (the same systems stack speeds VolSplat up by only 1.4%). At 24 views, training memory surges so steeply that even with activation recomputation a 150k-step run takes 159 hours. Underlying this trend is an untested assumption that aggregating multi-view evidence in 3D requires substantial learned 3D network capacity.

Structurally, a 3D Gaussian is a local primitive: once depth is predicted, each anchor's base color and position are already determined by its own pixel, leaving the 3D stage to supply only scale, rotation, and opacity that characterize the surrounding surface layout. Moreover, at the working voxel size $v=0.001$, anchors are overwhelmingly isolated (99.6% have no occupied $3^3$ neighbor at 6 views), so fine-scale sparse convolutions already collapse to pointwise operations and useful context must come from a coarser scale. **Core idea: eliminate the learned 3D network entirely by linearly projecting anchor features, computing a parameter-free local average on fine and coarse grids, and fusing and decoding Gaussians with tiny pointwise MLPs so that the entire static-shape encoder runs as one fp16 CUDA graph while surpassing heavy 3D U-Nets in quality.**

## Method

### Overall Architecture
LoCoSplat follows the depth-guided, voxel-aligned feed-forward 3DGS paradigm, mapping $V$ posed input images to a set of 3D Gaussians in one forward pass. The 2D stage combines a frozen monocular backbone with a multi-view plane-sweep cost volume to predict per-view full-resolution depth and per-pixel features, which are unprojected and voxelized into 3D anchors. The 3D stage drops the sparse 3D U-Net in favor of parameter-free two-scale grid averaging, followed by a pointwise fusion MLP and a pointwise Gaussian head, yielding a completely static-shape encoder captured as a single fp16 CUDA graph.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["V Posed Input Images"] --> B["Lightweight Hybrid Depth & Feature Prediction<br/>Frozen ViT-B + 64-Candidate Cost Volume"]
    B --> C["Unprojection & Fine Voxelization<br/>v=0.001 3D Anchors"]
    C --> D["Two-Scale Grid Local Averaging<br/>Direct Fine Readout + Coarse Mean + Pointwise MLP"]
    D --> E["Pointwise Gaussian Decoding Head<br/>2-Layer Pointwise MLP for 38-D Params"]
    E --> F["Static-Shape Whole-Encoder CUDA Graph<br/>Padded Sort Group-By + fp16 Runtime"]
    F --> G["3D Gaussians & Differentiable Rasterization"]
```

### Key Designs

**1. Lightweight Hybrid Depth & Feature Prediction: balancing speed, monocular priors, and dense-view stability via a narrow interface and 64 plane-sweep candidates**

To cut 2D compute without losing strong monocular geometry priors, LoCoSplat retains a frozen DepthAnythingV2 ViT-B backbone (86.6M parameters) and connects it to ViT-S-width downstream layers through four trainable $768 \to 384$ linear projections, recovering roughly 88% of the quality lost by swapping to a full ViT-S backbone. In parallel, a CNN with a local-window cross-view transformer over the two nearest views extracts matching features and builds a plane-sweep cost volume over $D=64$ inverse-depth candidates (halved from VolSplat's 128). A half-width, depthwise-separable UniMatch-style regressor estimates matching probabilities and coarse inverse depth, after which two DPT heads produce full-resolution refined depth and 132-D per-pixel features (concatenating RGB, depth, and peak matching probability).

Halving the candidate count to $D=64$ not only accelerates inference but also diagnoses and prevents the severe 24-view collapse seen in depth-guided baselines. Adjacent-candidate disparity in a source view at baseline $B$ obeys:

$$\Delta u = f \, B \, \frac{i_{\max} - i_{\min}}{D - 1}$$

Because the official dense-view indices pack more frames into a fixed ~48-frame span, the neighbor spacing $B$ drops from 9.5 frames at 6 views to 2.1 frames at 24 views. At $D=128$, the relative $\Delta u$ at 24 views falls to 0.22 (half of healthy settings), causing the multi-view depth head to collapse early in training into an input-independent constant one-hot distribution where the monocular branch must carry depth alone. Keeping $D=64$ preserves a healthy relative $\Delta u = 0.45$ at 24 views and maintains peaked, input-dependent matching distributions.

**2. Two-Scale Grid Local Averaging: replacing a 17M sparse 3D U-Net with a parameter-free binned Nadaraya-Watson mean**

Pixels are unprojected along predicted depth and rounded to a fine voxel lattice ($v=0.001$), where each occupied voxel forms an anchor carrying the mean position and mean 132-D feature of its points. LoCoSplat formulates 3D context aggregation as a binned Nadaraya-Watson local average at two scales, using one learned 16-D linear projection per scale (4.3k parameters total).

At the fine scale ($h_0 = v = 0.001$), no explicit splatting is required because linear projection commutes with averaging and each voxel's mean point lies inside its own voxel, so the fine feature is simply the projected anchor mean. At the coarse scale ($h_1 = H = 0.128$), a box-kernel nearest-cell splat accumulates projected point features into coarse cells and divides by the cell point count $n_H(c)$, then reads the coarse mean back at each anchor and fuses it residually via a 0.14M-parameter pointwise MLP $g$ ($164 \to 256 \to 256 \to 132$):

$$\mathbf{u}_1(c) = \frac{1}{n_H(c)} \sum_{i:\, c_H(\mathbf{x}_i)=c} \mathbf{W}_1 \mathbf{f}_i, \qquad \mathbf{f}'_a = \mathbf{f}_a + g\big([\mathbf{u}_0(a);\,\mathbf{u}_1(a);\,\mathbf{f}_a]\big)$$

This minimal operator outperforms VolSplat's 17M sparse 3D U-Net for two concrete reasons. First, VolSplat's U-Net has an effective receptive field of only 93 fine voxels ($\pm 0.046$), roughly one-third of the coarse cell extent ($\pm 0.064$), and can only approximate count normalization through strided sums. Second, controlled ablations show that the coarse context needs neither learning nor appearance content—untrained low-pass filtering or pure geometric moments tie the learned re-splat—indicating that the 3D stage only needs low-order local surface statistics, whereas a heavy 3D U-Net plateaus earlier under a fixed training budget.

**3. Pointwise Gaussian Decoding Head: exploiting 99.6% anchor isolation to remove the final sparse convolutions**

VolSplat decodes Gaussians with two $3^3$ sparse convolution layers (0.21M parameters). However, at $v=0.001$ and 6 views, only 0.42% of anchors have any occupied neighbor in their $3^3$ neighborhood; for the remaining 99.6% isolated anchors, a $3^3$ sparse convolution mathematically reduces to its center tap. LoCoSplat therefore replaces the sparse head with a two-layer pointwise MLP ($132 \to 38 \to 38$, 6.5k parameters) that predicts raw offset, opacity, scale, unit-quaternion rotation, and higher-order degree-2 spherical harmonics.

During decoding, Gaussian center offsets are bounded to $\pm 1.5v$ around each anchor via a sigmoid, scales are computed via clipped $\text{softplus}(\bar{\mathbf{s}}_a - 4)$, and the DC spherical-harmonics color term is fixed directly to the mean RGB of the anchor's pixels. Dropping the sparse head is quality-neutral at full training budget while removing the last sparse-tensor dependency from the network.

**4. Static-Shape Whole-Encoder CUDA Graph: turning the entire reconstruction pipeline into a fixed-shape real-time runtime**

With all sparse convolutions gone, LoCoSplat implements exact voxel aggregation using a sort-based group-by padded to a static $B \cdot V \cdot H \cdot W$ row count, assigning zero opacity and out-of-view positions to padded rows. Because no operation has a data-dependent shape or triggers host synchronization, the entire encoder is captured as a single CUDA graph.

The deployed runtime applies fp16 autocast to the 2D image side while pinning depth values, pose/warp math, and the 3D stage to fp32 (achieving 68.8 dB agreement with full fp32 renders and identical metrics to four decimal places). Combined with cached-mask SDPA, fused cost-volume gathers, removal of runtime type checks, and CUDA stream parallelism between the monocular and multi-view branches, 6-view reconstruction latency drops to 33.0 ms (30.3 FPS).

### Loss & Training
Following DepthSplat and VolSplat, LoCoSplat is trained end to end with RGB supervision alone and no ground-truth depth. Across $M=8$ target views, differentiable 3DGS rasterization renders both the final-depth Gaussian set $\mathcal{G}(\mathbf{D})$ and the coarse-depth Gaussian set $\mathcal{G}(\tilde{\mathbf{D}})$ through shared anchors, 3D stage, and head:

$$\mathcal{L} = \sum_{m=1}^{M} \Big[ \ell\big(\hat{\mathbf{I}}^{(m)}_{\mathcal{G}(\mathbf{D})}, \mathbf{I}^{(m)}\big) + \beta \, \ell\big(\hat{\mathbf{I}}^{(m)}_{\mathcal{G}(\tilde{\mathbf{D}})}, \mathbf{I}^{(m)}\big) \Big], \qquad \ell(\hat{\mathbf{I}}, \mathbf{I}) = \|\hat{\mathbf{I}} - \mathbf{I}\|_2^2 + \lambda \, \mathrm{LPIPS}(\hat{\mathbf{I}}, \mathbf{I})$$

with $\lambda=0.05$ and $\beta=0.9$. All models (including the retrained VolSplat anchor) train for 150k steps on 4× NVIDIA RTX PRO 6000 GPUs (batch size 1/GPU) using AdamW with a one-cycle schedule, base learning rate $2 \times 10^{-4}$ ($2 \times 10^{-6}$ for the backbone), and exact activation recomputation for 12- and 24-view runs.

## Key Experimental Results

### Main Results
On RealEstate10K ($256 \times 256$, ~700 test scenes), LoCoSplat achieves the best PSNR, SSIM, and LPIPS across 6, 12, and 24 views while running fastest with the lowest peak inference memory on a single RTX PRO 6000 GPU:

| Method | 6v PSNR↑ / SSIM↑ / LPIPS↓ | 12v PSNR↑ / SSIM↑ / LPIPS↓ | 24v PSNR↑ / SSIM↑ / LPIPS↓ | 6v Inf. (ms)↓ | 6v FPS↑ | 6v Peak Mem. (MB)↓ | 6v Train Time↓ |
|--------|---------------------------|----------------------------|----------------------------|---------------|---------|--------------------|----------------|
| pixelSplat | 28.95 / 0.900 / 0.163 | OOM | OOM | 238.5 | 4.2 | 31,869 | ~39.6 h |
| MVSplat | 29.13 / 0.924 / 0.091 | 26.97 / 0.912 / 0.101 | 26.23 / 0.903 / 0.108 | 93.8 | 10.7 | 3,528 | ~14.3 h |
| DepthSplat | 30.52 / 0.931 / 0.079 | 28.54 / 0.919 / 0.088 | 26.26 / 0.880 / 0.115 | 81.2 | 12.3 | 7,204 | ~17.1 h |
| WorldMirror‡ | 29.20 / 0.914 / 0.106 | 29.56 / 0.921 / 0.101 | 29.37 / 0.920 / 0.103 | 90.8 | 11.0 | 5,673 | — |
| VolSplat (reported) | 31.30 / 0.941 / 0.075 | 29.40 / 0.928 / 0.085 | 27.21 / 0.896 / 0.111 | — | — | — | — |
| VolSplat (retrained, fp32) | 30.93 / 0.938 / 0.078 | 30.86 / 0.939 / 0.077 | 27.24 / 0.881 / 0.127 | 137.0 | 7.3 | 7,271 | ~35.4 h |
| LoCoSplat (fp32 eager) | 31.51 / 0.942 / 0.074 | 31.47 / 0.942 / 0.073 | 30.57 / 0.934 / 0.082 | 56.9 | 17.6 | 3,873 | ~13.2 h |
| **LoCoSplat (deployed)** | **31.51 / 0.942 / 0.074** | **31.47 / 0.942 / 0.073** | **30.57 / 0.934 / 0.082** | **33.0** | **30.3** | **1,081** | **~13.2 h** |

Out-of-domain generalization further widens LoCoSplat's margin at 6 views. Under zero-shot transfer to ACID (173 scenes), LoCoSplat reaches 33.16 PSNR / 0.931 SSIM / 0.091 LPIPS, beating retrained VolSplat (32.29 / 0.924 / 0.097) by +0.87 paired PSNR (better on 77% of scenes). After 150k-step fine-tuning on ScanNet (72 indoor sequences), LoCoSplat reaches 29.16 PSNR / 0.911 SSIM / 0.115 LPIPS, gaining +0.92 paired PSNR over fine-tuned VolSplat (28.24 / 0.905 / 0.122) and outperforming FreeSplat (27.45 PSNR). At 24 views, LoCoSplat runs in 137.4 ms with 2.9 GB peak inference memory and 27 h training, versus 548.5 ms, 27.3 GB, and 159 h for VolSplat.

### Ablation Study
The table below summarizes the cumulative architectural evolution from VolSplat to LoCoSplat (RealEstate10K, 6 views, 709 scenes), grid-scale controls, and the plane-sweep candidate count $D$ tests (differences within $\le 0.03$ PSNR replicate noise are ties):

| Config | Key Setting / Scales | PSNR↑ | LPIPS↓ | Enc. (ms) | Note |
|--------|----------------------|-------|--------|-----------|------|
| Evolution: VolSplat (sparse 3D U-Net, 17M) | 6v, $D=128$ | 30.93 | 0.078 | 137.0 | Baseline; plateaus after ~80k steps |
| Evolution: → 8-level grid + MLP | 6v, 0.001–0.128 | 31.64 | 0.073 | 118.0 | Dropping U-Net gains +0.71 PSNR |
| Evolution: → 2-level grid (Two-grid model) | 6v, {0.001, 0.128} | 31.63 | 0.072 | 94.4 | Pruning to 2 levels ties quality, 20% faster |
| Evolution: → pointwise head + $D=64$ | 6v, $D=64$ | 31.60 | 0.073 | 58.9 | Removing sparse head is nearly lossless |
| Evolution: → narrow iface + DWConv + CUDA graph (= LoCoSplat) | 6v, $D=64$ | 31.51 | 0.074 | 33.0 | Full deployed stack, 4.2× speedup |
| Scale control: 1 level (fine only) | 6v, 0.001 | 31.38 | 0.075 | — | Dropping coarse level loses 0.13 PSNR |
| Scale control: 12 levels (wider window) | 6v, 0.001–2.048 | 31.62 | 0.073 | — | Wider coarsest scale adds +0.12 PSNR |
| Candidate test: 12v LoCoSplat ($D=64$) | rel. $\Delta u=0.92$ | 31.49 | 0.073 | — | Healthy reference (Table 5 re-eval) |
| Candidate test: 12v LoCoSplat ($D=256$, pre-reg.) | rel. $\Delta u=0.23$ | 28.39 | 0.109 | — | Predicted collapse confirmed (-3.10 PSNR, 99% scenes) |
| Candidate test: 24v LoCoSplat ($D=64$) | rel. $\Delta u=0.45$ | 30.56 | 0.082 | — | Healthy dense-view model |
| Candidate test: 24v LoCoSplat ($D=128$) | rel. $\Delta u=0.22$ | 28.08 | 0.114 | — | Reproduces VolSplat drop (-2.49 PSNR, 98% scenes) |
| Candidate test: 24v LoCoSplat ($D=32$, pre-reg.) | rel. $\Delta u=0.91$ | 30.39 | 0.083 | — | Predicted healthy run confirmed (-0.18 PSNR) |

### Key Findings
- **Removing the 3D U-Net drives the largest quality and training gain**: Under the exact same 150k-step protocol, replacing the 17M sparse 3D U-Net with fixed grids and a 0.16M pointwise MLP improves PSNR by +0.70 while cutting trainable parameters by 33% and raising training throughput by 1.67×; the U-Net plateaus around 80k steps while the grid model keeps improving.
- **Coarse context requires neither learning nor appearance features**: In the two-grid coarse-source ablation (Table 11), untrained box pooling (31.58), Gaussian low-pass filtering (31.59), and a detached 10-channel geometry-only descriptor with zero appearance content (cell density, mean offset, per-axis spread, log-depth mean and s.d., 31.63 PSNR) all tie the learned coarse re-splat within replicate noise ($\le 0.03$ PSNR); only removing the coarse scale entirely hurts (-0.13 PSNR).
- **The 24-view collapse is a depth-branch candidate-spacing optimization failure**: Collapsed models exhibit zero normalized matching entropy (0.000), 100% modal-bin share, and 36%–48% multi-view depth error relative to the final depth. Conversely, retraining original VolSplat at 24 views with only $D=64$ changed puts its training loss directly onto LoCoSplat's healthy trajectory.
- **Architecture unlocks systems speedups**: Of the 4.2× speedup (137.0 → 33.0 ms), architectural simplification alone reaches 56.9 ms (2.4×) in plain fp32 eager mode; eliminating dynamic sparse tensors is what enables fp16 and whole-encoder CUDA graphs, whereas VolSplat gains only 1.4% from the same optimizations.

## Highlights & Insights
- **Falsification-style controlled analysis of the 3D stage**: Rather than merely proposing a faster module, the authors systematically strip away learning, smooth interpolation, appearance channels, and sparse convolutions—proving empirically via 99.6% anchor isolation and geometry-only descriptors how little the 3D stage actually needs.
- **Pre-registered mechanistic validation of dense-view collapse**: After deriving the disparity-spacing account $\Delta u \propto B/(D-1)$, the authors pre-register two out-of-sample predictions before training (12-view $D=256$ collapses; 24-view $D=32$ stays healthy) and confirm both, setting a high standard for empirical diagnosis.
- **Transferable static-shape voxel aggregation pattern**: Replacing dynamic sparse tensors with a statically padded sort-based group-by and parameter-free grid averaging makes the entire 3D pipeline CUDA-graph-capturable, a blueprint readily transferable to other real-time depth-unprojected point/voxel reconstruction systems.

## Limitations & Future Work
- **Narrow evaluation regime and 3D baselines**: As acknowledged by the authors, 3D-stage ablations are run only at 6 views and only against VolSplat's sparse U-Net (not smaller 3D CNNs or local attention), and all benchmarks stay within posed $256 \times 256$ inputs without testing $512^2$ resolution (where $H=0.128$ may not transfer), wider-baseline datasets like DL3DV, or noisy poses/depths.
- **Depth-dominated geometry and anchor-isolation reliance**: Because the head constrains center offsets to $\pm 1.5v$, final 3D geometry largely inherits the 2D depth branch's accuracy; furthermore, denser views or higher resolutions could reduce anchor isolation and erode the equivalence between pointwise and sparse-conv heads.
- **Boundary blurring from unweighted box averaging**: The plain cell mean is optimal under a smooth-field homoscedastic-noise model but blurs across foreground/background discontinuities at occlusion boundaries; future work could explore lightweight discontinuity-aware weighting or scale-adaptive coarse bandwidth $H$.

## Related Work & Insights
- **vs VolSplat**: VolSplat relies on a 17M sparse 3D U-Net and sparse-conv head whose dynamic shapes bottleneck latency, memory, and CUDA-graph capture; LoCoSplat preserves the depth-guided voxel-anchor pipeline while replacing all sparse 3D ops with two-scale grid averaging and tiny pointwise MLPs, achieving 4.2× faster inference, 85% lower peak memory, and higher PSNR across 6/12/24 views, though both require known camera poses.
- **vs DepthSplat / MVSplat**: Pixel-aligned feed-forward 3DGS methods avoid sparse 3D networks but suffer from multi-view ghosting, blurred thin structures, and $\ge 24$ GB peak memory at 24 views; LoCoSplat combines voxel anchors with coarse local averaging to maintain multi-view consistency at 2.9 GB (24 views) while running 2.5× faster than DepthSplat.
- **vs WorldMirror / AnySplat**: Pose-free foundation models scale billion-parameter geometry transformers across large multi-dataset corpora and stay flat across view counts (WorldMirror holds 29.37 PSNR at 24 views), but incur 85–91 ms inference latency and wash out fine textures; LoCoSplat is an order of magnitude smaller, trains on a single dataset, and delivers sharper details at 3× the speed in the posed setting, though it does not support pose-free reconstruction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Counter-intuitively beats a 17M sparse 3D U-Net with parameter-free two-scale grid averaging and nails the dense-view collapse mechanism with pre-registered tests.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong multi-view RealEstate10K, zero-shot ACID, fine-tuned ScanNet, and unified GPU timing comparisons; higher-resolution and wide-baseline tests would round it out.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined narrative with transparent paired statistics and candid limitations.
- Value: ⭐⭐⭐⭐⭐ Delivers both a practical 30 FPS feed-forward 3DGS architecture and high-signal systems/optimization insights for the 3D reconstruction community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[ICLR 2027\] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)
- [\[ICLR 2027\] Light Field Primitive for Novel View Synthesis](light_field_primitive_for_novel_view_synthesis.md)

</div>

<!-- RELATED:END -->
