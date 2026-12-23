---
title: >-
  [Paper Note] Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting
description: >-
  [ICLR 2027][3D Representation & Scene Understanding][3D Language Gaussian Splatting] SCOUP decouples codebook learning from 3DGS optimization by learning 2D region-level sparse codes and uplifting them to 3D Gaussians with Top-K consensus filtering, achieving 400x faster reconstruction and 3x lower memory than LangSplatV2 while improving LERF-OVS mIoU by 4.5%.
tags:
  - ICLR 2027
  - 3D Representation & Scene Understanding
  - 3D Language Gaussian Splatting
  - Sparse Coding
  - Open-Vocabulary 3D Scene Understanding
date: 2026-12-19
content_hash: 8f8f7b7aa29b9e45
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/) for clean math rendering, diagrams, and cross-venue search.

# Sparse Code Uplifting for Efficient 3D Language Gaussian Splatting

**Conference**: ICLR 2027  
**arXiv**: [2605.13600](https://arxiv.org/abs/2605.13600)  
**OpenReview**: [https://openreview.net/forum?id=JdWL12Zoib](https://openreview.net/forum?id=JdWL12Zoib)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: 3D Language Gaussian Splatting, sparse coding, feature uplifting, open-vocabulary 3D scene understanding, codebook learning  
**Web**: [https://en.papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/](https://en.papernotes.org/ICLR2027/3d_understanding/sparse_code_uplifting_for_efficient_3d_language_gaussian_splatting/)  

## TL;DR
SCOUP shifts codebook and sparse-coefficient learning from 3D Gaussian space to 2D SAM regions and lifts the learned sparse codes onto pretrained 3D Gaussians via weighted aggregation and Top-K consensus filtering, delivering over 400x faster semantic reconstruction and 3x lower training memory than LangSplatV2 while matching its rendering speed and storage and gaining +4.5% mIoU on LERF-OVS.

## Background & Motivation
3D Language Gaussian Splatting (3DLGS) augments pretrained 3D Gaussian Splatting (3DGS) scenes with language-aligned visual features—typically 512-dimensional OpenCLIP embeddings extracted over SAM-segmented image regions—to support open-vocabulary 3D localization, segmentation, and language-guided interaction in robotics and AR/VR. Existing approaches to transferring 2D vision-language features onto millions of 3D Gaussians fall into two camps. Training-free feature uplifting methods (such as LUDVIG, Dr. Splat, VALA, and Occam's LGS) directly aggregate 2D features onto 3D Gaussians using geometric visibility priors from a pretrained 3DGS model; while fast to build, storing full 512-dimensional vectors per Gaussian inflates storage to multiple gigabytes and slows down rendering. Conversely, optimization-based methods (such as LangSplat, Feature 3DGS, and LangSplatV2) compress per-Gaussian features via autoencoders or shared codebooks, but require hours of per-scene optimization with repeated differentiable feature rasterization.

The core tension is that no prior 3DLGS method simultaneously achieves fast 3D semantic reconstruction, compact storage, and fast rendering. Even LangSplatV2, which replaces LangSplat's neural decoder with a single matrix multiplication between sparse Gaussian coefficients and a shared codebook, still jointly optimizes the codebook and sparse codes in 3D space through repeated rasterization, resulting in hours-long training and heavy GPU memory usage. A seemingly natural compromise—first uplifting dense 2D CLIP features to 3D and then fitting a sparse codebook in 3D—also degrades accuracy because large objects contain far more Gaussians than small ones, causing large objects to dominate codebook updates and starve small objects of representational capacity.

This paper resolves the tension by decoupling language representation learning from 3D Gaussian optimization altogether. Because query-time text matching occurs in CLIP's native 2D feature space and a scene contains far fewer SAM regions than 3D Gaussians, sparse coding can be solved entirely in 2D before touching 3D geometry. **Core idea: jointly learn a scene-specific codebook and per-region Top-K sparse coefficient maps in 2D image space, lift only the non-zero coefficients to pretrained 3D Gaussians via alpha-blending weighted aggregation, and apply Top-K truncation across views as a semantic voting denoiser to achieve fast reconstruction, minimal storage, and real-time rendering simultaneously.**

## Method

### Overall Architecture
Given multi-view RGB images and a pretrained RGB-only 3DGS scene, SCOUP produces a compact 3DLGS representation where each 3D Gaussian stores only $K$ non-zero scalar weights and their codebook indices. The pipeline runs independently across three SAM granularity levels (fine, medium, coarse) in three stages: first, 2D region-level sparse coding learns a shared scene codebook and sparse coefficient maps from SAM+CLIP features; second, weighted sparse aggregation lifts only non-zero 2D coefficients to 3D Gaussians and applies Top-K filtering to enforce multi-view consensus; third, inference rasterizes the sparse coefficients directly and decodes 512-dimensional CLIP feature maps via a single matrix multiplication with the codebook.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View RGB Images + Pretrained 3DGS"] --> B["Multi-Scale SAM Masks + OpenCLIP Features"]
    B --> C["2D Region Sparse Coding<br/>Jointly learn scene codebook & sparse region codes"]
    C --> D["Weighted Sparse Uplifting & Top-K Filtering<br/>Aggregate non-zero codes via 3DGS weights & denoise"]
    D --> E["Sparse Coefficient Rendering & Codebook Decoding<br/>Rasterize K-sparse codes & multiply by codebook"]
    E --> F["Open-Vocabulary Text Querying & Segmentation"]
```

### Key Designs

**1. 2D Region Sparse Coding: decoupling codebook learning in image space while balancing object scales**

Jointly optimizing a codebook and sparse coefficients in 3D Gaussian space incurs repeated rasterization overhead, while compressing uplifted 3D features biases the codebook toward large objects with abundant Gaussians. Exploiting the fact that a single scene's semantics occupy a compact subspace of CLIP, SCOUP formulates sparse coding entirely in 2D: for each view, non-overlapping SAM masks are encoded with CLIP so all pixels inside a mask share the same feature vector, and a scene-aware codebook $\mathbf{C}\in\mathbb{R}^{L\times D}$ of $L$ basis vectors is learned so that each pixel feature is approximated as a sparse convex combination of at most $K$ atoms:

$$\mathbf{F}_v(p) \approx \mathbf{W}_v(p)\mathbf{C}, \quad \text{s.t.}\quad \|\mathbf{W}_v(p)\|_0 \le K,\ \mathbf{W}_v(p)\ge \mathbf{0},\ \mathbf{1}^\top\mathbf{W}_v(p)=1$$

Because CLIP embeddings are constant within each SAM mask, SCOUP parameterizes learnable logits per region rather than per pixel, applies a normalized soft top-$K$ softmax to enforce non-negativity, unit sum, and $K$-sparsity, and jointly optimizes the logits and codebook with a cosine reconstruction loss. Operating over SAM regions instead of millions of Gaussians shrinks the optimization problem dramatically and eliminates training-time rasterization. Moreover, region-level supervision gives small and large objects balanced influence during codebook updates, and appendix experiments show that 2D sparse coding is over 10x faster than LangSplat's MLP autoencoder while preserving higher multi-view cosine consistency across COLMAP-matched 2D observations.

**2. Weighted Sparse Uplifting & Top-K Filtering: reducing uplifting complexity to $O(K)$ and denoising across views**

Standard training-free feature uplifting (such as LUDVIG) aggregates full $D=512$-dimensional feature vectors onto each 3D Gaussian using the pretrained 3DGS alpha-blending weights $e_i(v,p)$, incurring $\mathcal{O}(|\mathcal{S}_i|D)$ time per Gaussian and heavy memory traffic. SCOUP instead uplifts the 2D sparse coefficient maps $\mathbf{W}_v(p)$: because each pixel has at most $K$ non-zero entries, a custom sparse CUDA kernel accumulates only the $K$ active coefficients weighted by $e_i(v,p)$ into each Gaussian's length-$L$ accumulator $\mathbf{w}_i$. This reduces per-Gaussian uplifting complexity to $\mathcal{O}(|\mathcal{S}_i|K)$, yielding a dimension-independent $D/K$ speedup over dense uplifting.

Since different views may activate slightly different codebook atoms due to occasional SAM mask errors or occlusions, the accumulated vector $\mathbf{w}_i$ can exceed $K$ non-zero entries. SCOUP interprets this multi-view accumulation as a weighted semantic voting process: atoms consistently supported across views accumulate large total weights, whereas view-specific noise remains small. Retaining only the top-$K$ entries and applying $L_1$ normalization restores strict sparsity while filtering noise:

$$\hat{\mathbf{w}}_i = \frac{\text{Top}_K(\mathbf{w}_i)}{\|\text{Top}_K(\mathbf{w}_i)\|_1}$$

This final $L_1$ normalization subsumes the per-Gaussian normalization scalar $Z_i$ used in dense uplifting, so $Z_i$ does not need to be tracked separately. Each Gaussian ultimately stores only $K$ weights and indices. Appendix entropy analysis confirms the consensus mechanism: removing the 50% lowest-entropy (most concentrated) Gaussians drops LERF-OVS mIoU from 64.4% to 33.1%, whereas removing the 50% highest-entropy (most diffuse) Gaussians reduces mIoU only slightly to 61.0%.

**3. Sparse Coefficient Rendering & Codebook Decoding: reusing sparse rasterization for fast open-vocabulary querying**

At query time, SCOUP avoids both dense 512-dimensional feature rasterization and per-pixel MLP decoding. Adopting LangSplatV2's sparse rasterization pipeline, it alpha-blends only the $K$ stored non-zero coefficients and indices per Gaussian to render a 2D sparse coefficient map $\hat{\mathbf{W}}_v(p) = \sum_{i\in\mathcal{N}_{v,p}} \hat{\mathbf{w}}_i e_i(v,p)$ for a target view, then recovers the full 512-dimensional CLIP feature map via one matrix multiplication with the learned codebook: $\mathbf{F}_v(p) \approx \hat{\mathbf{W}}_v(p)\mathbf{C}$. All three SAM semantic levels are rendered in parallel, and the reconstructed features are scored against CLIP text queries and canonical phrases ("object", "things", "stuff", "texture") with temperature $\alpha=10$ to produce relevancy maps and segmentation masks.

### Loss & Training
The underlying 3DGS geometry is pretrained for 30,000 iterations using RGB images only. Following LangSplat and LangSplatV2, masks are extracted at three hierarchical granularities with SAM ViT-H and encoded into 512-dimensional vectors using OpenCLIP ViT-B/16. For each semantic level independently, 2D sparse coding sets codebook size $L=64$ and sparsity $K=4$, initializes the codebook via k-means over CLIP-encoded regions, and optimizes the codebook and region logits jointly under a cosine reconstruction loss using Adam with a learning rate of $0.0007$ for 4,000 epochs. Sparse uplifting is training-free and runs in a single multi-view pass on GPU. Post-processing follows LangSplatV2 with an average-pooling kernel size of 7 and relevancy mask thresholds of 0.6 (LERF-OVS), 0.45 (Mip-NeRF360), and 0.3 (3D-OVS).

## Key Experimental Results

### Main Results
All experiments are conducted on an NVIDIA RTX A6000 GPU, with reconstruction runtime, peak GPU memory, and rendering FPS re-measured locally using synchronized CUDA clocks across LERF-OVS (4 scenes), Mip-NeRF360 (4 scenes), and 3D-OVS (5 scenes).

Table 1: Open-vocabulary 3D object localization (mAcc %) and 3D semantic segmentation (mIoU %) on LERF-OVS.

| Method | Paradigm | Ramen (mAcc / mIoU) | Teatime (mAcc / mIoU) | Kitchen (mAcc / mIoU) | Figurines (mAcc / mIoU) | Overall mAcc (%) | Overall mIoU (%) |
|--------|----------|---------------------|-----------------------|-----------------------|-------------------------|------------------|------------------|
| GS-Grouping | Optimization | 32.4 / 26.4 | 69.5 / 54.0 | 50.0 / 31.3 | 44.6 / 34.6 | 49.1 | 36.6 |
| LEGaussian | Optimization | 69.0 / 20.2 | 79.7 / 32.3 | 63.6 / 22.3 | 57.1 / 23.4 | 67.4 | 24.6 |
| GOI | Optimization | 56.3 / 33.7 | 67.8 / 55.8 | 68.2 / 54.5 | 44.6 / 23.9 | 59.2 | 42.0 |
| GAGS | Optimization | 69.0 / 46.8 | 88.1 / 60.3 | 90.9 / 55.8 | 78.6 / 53.6 | 81.7 | 54.1 |
| LangSplat | Optimization | 73.2 / 51.2 | 88.1 / 65.1 | 95.5 / 44.5 | 80.4 / 44.7 | 84.3 | 51.4 |
| LangSplatV2 | Optimization | 74.7 / 51.8 | 93.2 / 72.2 | 86.4 / 59.1 | 82.1 / 56.4 | 84.1 | 59.9 |
| Occam's LGS | Uplifting | 74.7 / 51.0 | 93.2 / 70.2 | 81.8 / 65.3 | 80.4 / 58.6 | 82.5 | 61.3 |
| VALA | Uplifting | 75.6 / 51.5 | 91.5 / 70.2 | 86.4 / 65.1 | 82.1 / 59.9 | 83.9 | 61.7 |
| **SCOUP (Ours)** | 2D Coding + Sparse Uplifting | **74.7 / 57.6** | **91.5 / 75.3** | **95.5 / 64.4** | **85.7 / 60.4** | **86.9** | **64.4** |

Table 2: 3D semantic segmentation (mIoU %) and three-level efficiency comparison on Mip-NeRF360 and 3D-OVS (RTX A6000).

| Method | Mip-NeRF360 Overall mIoU (%) | 3D-OVS Overall mIoU (%) | 2D→3D Runtime (Mip / 3D-OVS, min) | Peak GPU Mem (Mip / 3D-OVS, GB) | 3D→2D Speed (Mip / 3D-OVS, FPS) |
|--------|------------------------------|-------------------------|-----------------------------------|----------------------------------|---------------------------------|
| LEGaussian | 29.1 | 88.5 | - | - | - |
| GOI | 58.5 | 90.6 | - | - | - |
| LangSplat | 57.3 | 93.4 | - | - | - |
| LangSplatV2 | 69.4 | 94.6 | 684 / 570 | 37.7 / 28.5 | 15 / 15 |
| Occam's LGS | - | 95.0 | - | - | - |
| **SCOUP (Ours)** | **69.5** | 92.6 | **1.4 / 0.5** | **10.4 / 4.4** | **15 / 15** |

On LERF-OVS, SCOUP renders all three semantic levels in parallel at 29 FPS—matching LangSplatV2 and running at least 3x faster than VALA despite VALA pruning roughly 90% of Gaussians—while finishing 3D semantic reconstruction in under a minute (over 400x faster and 3x more memory-efficient than LangSplatV2). On Mip-NeRF360 and 3D-OVS, the reconstruction speedup reaches roughly 488x and 1140x with 3.6x and 6.5x lower peak GPU memory, respectively.

### Ablation Study
Table 3: Ablation of dense feature uplifting, sparse code uplifting, and Top-K filtering on LERF-OVS (all three semantic levels).

| Config | mIoU (%) | mAcc (%) | 2D→3D (min) | 3D→2D (FPS) | Storage (GB) | Note |
|--------|----------|----------|-------------|-------------|--------------|------|
| Dense Feature Uplifting (Full CLIP) | 60.5 | 82.0 | 21.3 | 0.5 | 7.8 | Direct 512-D uplifting; slow and memory-heavy |
| Sparse Uplifting (w/o Top-K) | 60.0 | 81.2 | 0.7 | 22.0 | 1.0 | 30x faster lifting, 44x faster rendering, comparable accuracy |
| **Sparse Uplifting + Top-K (Full)** | **64.4** | **86.9** | **0.7** | **29.3** | **0.1** | 10x smaller storage; +4.4% mIoU and +5.7% mAcc |

Table 4: Sensitivity to codebook size $L$ and sparsity level $K$ on LERF-OVS (default $L=64, K=4$).

| Hyperparameter | mAcc (%) | mIoU (%) | Note |
|----------------|----------|----------|------|
| $L=32$ ($K=4$) | 77.2 | 60.6 | Insufficient codebook capacity |
| **$L=64$ ($K=4$)** | **86.9** | **64.4** | Best accuracy-efficiency trade-off |
| $L=128$ ($K=4$) | 85.1 | 65.5 | Slight mIoU gain (+1.1%) but lower mAcc and higher decoding cost |
| $K=2$ ($L=64$) | 82.9 | 62.5 | Too sparse to represent complex region semantics |
| $K=8$ ($L=64$) | 78.1 | 63.8 | Excess non-zero atoms introduce semantic ambiguity |

### Key Findings
- **Top-K filtering is the primary accuracy booster as well as a compressor**: Adding Top-K filtering on top of sparse uplifting cuts storage 10x (1.0 GB to 0.1 GB), lifts rendering speed from 22.0 to 29.3 FPS, and boosts mIoU by +4.4% and mAcc by +5.7%—surpassing even full 512-D CLIP feature uplifting by +3.9% mIoU and +4.9% mAcc, validating its multi-view denoising effect.
- **2D sparse coding dominates runtime while uplifting takes seconds**: Per-level sparse uplifting takes only 2.5 s on Teatime and 1.5 s on Ramen regardless of original feature dimensionality, meaning roughly 80% of total reconstruction time is spent in 2D sparse coding, which itself is over 10x faster than LangSplat's MLP autoencoder.
- **Stronger small-object representation, with sensitivity to SAM preprocessing**: Qualitative results show sharper masks for small objects such as "spatula" (LERF-OVS Kitchen) and "knife" (Mip-NeRF360 Counter) thanks to balanced region-level codebook learning. On 3D-OVS "Bed", overall mIoU dips to 87.7% solely because SAM fails to separate "black leather shoe" from the white sheet in preprocessing; excluding that single query raises the scene's mIoU to 96.4%.

## Highlights & Insights
- **Flipping the compression-lifting order**: Rather than optimizing compact codes in 3D or compressing dense features after uplifting, SCOUP exploits the fact that SAM regions are orders of magnitude fewer than 3D Gaussians. Performing sparse coding in 2D before training-free sparse lifting removes both 3D rasterization overhead and large-object dominance in codebook learning.
- **Reframing Top-K truncation as multi-view consensus voting**: Usually treated as lossy compression, Top-K filtering after weighted multi-view aggregation acts as an effective noise filter that discards inconsistent view-specific atoms, backed by quantitative entropy-removal experiments.
- **Broad transferability**: The "2D region sparse coding + weighted sparse uplifting + Top-K voting" pattern is agnostic to CLIP and can be applied directly to lift other high-dimensional 2D foundation model features (e.g., DINOv2 or SigLIP) onto static or dynamic Gaussian scenes.

## Limitations & Future Work
- **Preprocessing bottleneck and inherited VLM biases**: As the authors acknowledge, SAM mask generation and CLIP feature extraction remain the dominant end-to-end preprocessing cost, and both SAM segmentation errors (e.g., merging the shoe and bedsheet on 3D-OVS) and CLIP semantic biases propagate directly into the 3D scene.
- **Reliance on appearance-optimized 3DGS opacity**: Because uplifting weights come from RGB-trained 3DGS alpha-blending, transparent surfaces such as glass have low Gaussian opacity, leading to weak and less confident semantic heatmaps.
- **Room for cross-scale sharing and dynamic extension**: Currently each SAM granularity level trains an independent codebook on static 3DGS; exploring shared or hierarchical codebooks across levels, opacity-aware uplifting for transparent materials, and extension to dynamic 4DGS scenes are natural next steps.

## Related Work & Insights
- **vs LangSplatV2**: Both methods share the same compact inference representation ($K$ sparse coefficients per Gaussian plus a matrix multiply with a shared codebook), yielding identical storage and rendering throughput. Whereas LangSplatV2 jointly optimizes the codebook and coefficients in 3D via expensive repeated rasterization, SCOUP moves codebook learning to 2D SAM regions and lifts codes without optimization—achieving over 400x faster reconstruction, 3x lower GPU memory, and +4.5% mIoU on LERF-OVS.
- **vs VALA / Occam's LGS / LUDVIG**: All rely on pretrained 3DGS rendering weights for fast training-free 2D-to-3D uplifting. However, LUDVIG and VALA uplift and store dense 512-D CLIP embeddings (even after pruning ~90% of Gaussians, VALA still renders at least 3x slower than SCOUP), while Occam's LGS requires neural decoding when paired with autoencoders. SCOUP closes the storage and rendering-speed gap of uplifting methods without pruning scene geometry.
- **vs LangSplat**: LangSplat compresses CLIP features with a 2D MLP autoencoder before 3D distillation, incurring slow neural decoding and semantic loss. SCOUP replaces the autoencoder with 2D sparse coding—over 10x faster with higher multi-view consistency—and removes 3D distillation training entirely.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Decoupling sparse codebook learning into 2D SAM regions and combining it with training-free sparse uplifting and Top-K consensus voting is a crisp, well-motivated contribution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers three standard benchmarks with synchronized local runtime/memory/FPS measurements, solid ablations, and entropy analysis, though 3D-OVS trails some baselines and no code link is provided.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, cohesive prose from motivation to math, and informative appendix analyses.
- Value: ⭐⭐⭐⭐⭐ Cuts per-scene 3DLGS reconstruction from hours to under a minute without sacrificing storage, rendering speed, or accuracy, making deployment far more practical.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] GEC: Graph-Guided Evidence Chain for Zero-Shot 3D Understanding](../../AAAI2027/3d_understanding/gec_graph-guided_evidence_chain_for_zero-shot_3d_understanding.md)
- [\[NeurIPS 2026\] Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control](../../NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_.md)
- [\[AAAI 2027\] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction](../../AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction.md)
- [\[AAAI 2027\] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation](../../AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote.md)
- [\[ICLR 2027\] Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection](argos_adapt_rich_geometric_priors_for_generalizable_online_scene-change-detectio.md)

</div>

<!-- RELATED:END -->
