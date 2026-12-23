---
title: >-
  [Paper Note] JLD: Perceptual Distance through a Jacobian Lens
description: >-
  [ICLR 2027][Image Restoration][Perceptual Distance] Label-free perceptual distance that projects early frozen vision-encoder patch features onto a fixed 64-D Jacobian sensitivity subspace, achieving 0.926 mean SRCC across four IQA benchmarks with strong resolution stability and a 4x faster variant.
tags:
  - ICLR 2027
  - Image Restoration
  - Perceptual Distance
  - Image Quality Assessment
  - Jacobian Lens
date: 2026-12-19
content_hash: 5faff8aa54c108e3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/jld_perceptual_distance_through_a_jacobian_lens/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/jld_perceptual_distance_through_a_jacobian_lens/) for clean math rendering, diagrams, and cross-venue search.

# JLD: Perceptual Distance through a Jacobian Lens

**Conference**: ICLR 2027  
**arXiv**: [2610.05967](https://arxiv.org/abs/2610.05967)  
**Area**: Image Restoration  
**Keywords**: Perceptual Distance, Image Quality Assessment, Jacobian Lens, Vision Encoder, Label-Free Metric  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/jld_perceptual_distance_through_a_jacobian_lens/](https://en.papernotes.org/ICLR2027/image_restoration/jld_perceptual_distance_through_a_jacobian_lens/)  

## TL;DR
This paper introduces the Jacobian Lens Distance (JLD), a label-free perceptual metric that distills a frozen vision encoder's (DINOv2-S) output Jacobian over 100 unlabeled images in 35 seconds into a fixed linear projection on early patch features, achieving a state-of-the-art 0.926 mean SRCC across four standard IQA benchmarks while remaining stable when image resolution doubles.

## Background & Motivation
Measuring visual similarity between two images underpins lossy compression, image restoration, and generative modeling. Pixel-wise metrics such as MSE and PSNR are fast and differentiable, yet they treat every pixel perturbation uniformly and perform near chance on equal-PSNR perceptual comparisons (51.1% agreement with human preference on TID2013). Existing perceptual distances divide into two main camps. Classical full-reference indices (SSIM, MS-SSIM, FSIM, GMSD, VSI) hand-craft early-vision priors such as luminance, contrast, phase congruency, or saliency. Learned deep feature distances (LPIPS, DISTS, PieAPP, DreamSim) compare pretrained activations and calibrate channel weights or network parameters against human quality ratings or pairwise choices. However, fitting to human labels ties these metrics to the training distortion distribution and image scale: when TID2013 is rescored at double the short-side resolution (from 256 to 512 px), DISTS drops from 0.815 to 0.717 SRCC and LPIPS-VGG falls from 0.757 to 0.661. Recent label-free geometric alternatives such as IEM and LASI avoid human supervision, but their inference cost is prohibitive (e.g., 725.7 ms per $256\times 256$ pair for IEM).

A natural question is whether a frozen self-supervised vision encoder already encodes a strong perceptual geometry without any human quality labels. The authors find that it does, but the necessary information is split across network depth. Early patch tokens in DINOv2-S preserve fine local spatial structure, yet weighting all 384 feature directions equally lets perceptually irrelevant variations dominate (reaching only 0.784 SRCC on TID2013 and dropping to 0.656 at 512 px). Late representations filter out inconsequential changes, yet spatial pooling strips away the localized detail where low-level artifacts occur (output tokens reach only 0.742 SRCC).

Rather than fitting channel weights to human judgments, this work uses the encoder's own sensitivity to bridge early and late layers. **Core idea: average the squared Jacobian $\mathbb{E}[J^\top J]$ of a frozen encoder's final output with respect to its block-1 patch tokens over unlabeled natural images, and project early patch differences onto its top-64 eigenvectors—the fixed Jacobian lens—to combine early spatial locality with late perceptual selectivity.**

## Method

### Overall Architecture
JLD compares two spatially aligned images using a single frozen DINOv2-S (ViT-S/14) backbone and one offline-calibrated projection matrix, producing both a scalar perceptual distance and a per-patch distortion map. Both images are center-cropped to a multiple of the 14-pixel patch size, passed through a fixed chroma pre-filter that attenuates high-frequency color energy, and encoded through block 1 to obtain local patch tokens. Patch-token differences are projected onto the 64-dimensional Jacobian lens and pooled via root mean square (RMS) to form the local lens term, which is combined with half the cosine distance of the final layer-normalized CLS tokens to capture global shifts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference x & Distorted y<br/>Center-crop to multiple of 14 px"] --> B["Chroma Pre-filter<br/>Gaussian blur Cb/Cr in YCbCr"]
    B --> C["Frozen DINOv2-S Block 1<br/>Extract local patch tokens"]
    C --> D["Jacobian Lens Sensitivity Projection<br/>Project onto 64-D sensitive subspace"]
    C --> E["Frozen DINOv2-S Blocks 2–12<br/>Extract final normalized CLS token"]
    D --> F["Local Lens & Global Output Fusion<br/>RMS lens distance + 0.5 × CLS cosine"]
    E --> F
    F --> G["Scalar Distance D(x, y)<br/>& Per-Patch Distortion Map"]
```

### Key Designs

**1. Chroma Pre-filter: Correcting High-Frequency Chromatic Oversensitivity**

Human contrast sensitivity rolls off much faster with spatial frequency for opponent color channels than for luminance, whereas a frozen self-supervised encoder retains excessive sensitivity to fine chromatic patterns. Psychophysical grating probes reveal that at the pixel Nyquist frequency, the unfiltered Jacobian lens still keeps 20.8% of its peak red-green response and 27.4% of its peak blue-yellow response, where human chromatic sensitivity is nearly zero.

Following S-CIELAB, JLD applies a fixed, parameter-free pre-filter before encoding: RGB inputs are converted to YCbCr, luminance $Y$ is left untouched, and chrominance channels $C_b$ and $C_r$ are convolved with a reflect-padded Gaussian kernel ($\sigma = 2$ pixels) before mapping back to RGB and clipping to $[0,1]$. Because this step is fixed and luminance-preserving, it suppresses unperceived high-frequency color noise without blurring structural edges, lifting TID2013 SRCC from 0.857 to 0.875 while requiring no human-fitted parameters.

**2. Jacobian Lens Sensitivity Projection: Weighting Early Features by Output Sensitivity**

Unweighted block-1 patch distances fail because most of the 384 feature dimensions respond to perturbations (such as chromatic noise) that barely affect what the network ultimately represents. To isolate the directions that matter, JLD examines the Jacobian $J_t(x) = \partial \mathbf{z}(x)/\partial \mathbf{h}_t(x)$ linking block-1 patch token $\mathbf{h}_t(x) \in \mathbb{R}^{384}$ to the final layer-normalized CLS token $\mathbf{z}(x)$, and averages its squared response across unlabeled images and spatial positions:

$$\mathbf{M} = \mathbb{E}_{x}\left[\frac{1}{N}\sum_{t=1}^{N} J_t(x)^\top J_t(x)\right] = \sum_{i=1}^{d} \mu_i u_i u_i^\top, \qquad \mathbf{U}_k = [u_1, \dots, u_k]$$

Squaring before averaging prevents opposing signs from canceling, so $\delta^\top \mathbf{M} \delta$ measures the expected squared output shift caused by a patch perturbation $\delta$. Empirically, $\mathbf{M}$ is sharply anisotropic: its top $k=64$ eigenvectors account for 76.5% of $\operatorname{tr}(\mathbf{M})$ and define a subspace distinct from feature variance (overlap with top-64 PCA is only 0.358 at block 1). JLD retains $\mathbf{U}_k \in \mathbb{R}^{384\times 64}$ as a **flat orthonormal projection** ($\mathbf{U}_k \mathbf{U}_k^\top$) rather than weighting by eigenvalues or using the full Mahalanobis matrix $\mathbf{M}$, which consistently underperform the flat lens across all four benchmarks.

Locally around any image $x$, the squared lens term reduces to a pixel-space pullback metric $D_{\text{lens}}(x, x+\varepsilon)^2 = \varepsilon^\top G(x) \varepsilon + o(\|\varepsilon\|^2)$, where $G(x) = \frac{1}{N}\sum_t A_t(x)^\top \mathbf{U}_k \mathbf{U}_k^\top A_t(x)$ and $A_t(x) = \partial \mathbf{h}_t(Rx)/\partial x$. Since $\operatorname{rank} G(x) \le 64N$ out of $588N$ pixel degrees of freedom, at least 89% of local pixel directions lie in the first-order null space. Direct geometric probing on real images confirms that JLD's iso-distance contours elongate along perceptually mild directions (chroma, brightness) and tighten along severe ones (blur, JPEG blocking), while its local sensitivity drops in high-contrast textured regions (Spearman $-0.86$ against local contrast), naturally reproducing visual contrast masking and the oblique effect.

**3. Local Lens & Global Output Fusion: Pairing Localized Maps with Whole-Image Sensitivity**

Pooling per-patch projected differences quadratically (RMS) aligns with exponent-two probability summation for an ideal observer and guarantees that the lens term $D_{\text{lens}}(x, y)$ is a true pseudometric—non-negative, symmetric, zero on identical inputs, and strictly obeying the triangle inequality—while providing an exact spatial distortion map. However, diffuse global shifts such as uniform color casts spread too thinly across patches to dominate the local term. Full JLD therefore adds half the cosine distance between the final normalized CLS tokens:

$$D(x, y) = \left[\frac{1}{N}\sum_{t=1}^{N}\left\|\mathbf{U}_k^\top\big(\mathbf{h}_t(Rx)-\mathbf{h}_t(Ry)\big)\right\|^2\right]^{1/2} + \frac{1}{2}\left[1 - \cos\big(\mathbf{z}(Rx), \mathbf{z}(Ry)\big)\right]$$

The $1/2$ weight is chosen by spread matching on development sets and is insensitive across $[0.25, 1.0]$ (four-dataset mean SRCC stays within 0.923–0.927). Although the cosine term does not guarantee the triangle inequality in theory, empirical auditing over 171.4 million same-reference triplets shows at most 107 violations per million (maximum violation 3.6%), and applications requiring a strict pseudometric can drop the output term (JLD-fast).

### Loss & Training
JLD freezes all encoder weights and never uses human quality labels to fit the lens. Materializing $J_t$ explicitly would require one backward pass per output dimension; instead, JLD uses unbiased Hutchinson-style Gaussian probes $v \sim \mathcal{N}(0, I_m)$ at the output. A single backward pass of $v^\top \mathbf{z}$ returns $g_t = J_t^\top v$ at every patch simultaneously, and $\mathbb{E}_v[g_t g_t^\top] = J_t^\top J_t$. Calibrating on 100 unlabeled DIV2K validation images (four $224\times 224$ crops per image, eight probes per crop) takes 34.53 s and 327.8 MB peak GPU memory on one A100, with independent refits achieving 0.962 subspace overlap. Labeled development sets (CSIQ and KADID-10k dev) are used solely to pick the simplest configuration among 245 candidates (block 1, $k=64$, $\lambda=0.5$), keeping LIVE, KADID-10k test, and PIPAL strictly held out.

Three lightweight or cross-modal variants share the exact same formulation: **JLD-fast** retains the pre-filter and block-1 lens term while dropping the output term and truncating the forward pass after block 1 (cutting cost from 118.5 GFLOPs / 12.2 ms to 10.7 GFLOPs / 2.5 ms); **JLD-lin** fits the lens on the block-0 linear patch embedding, yielding 64 fixed $14\times 14$ RGB filters with provable $O(N^{-1/2})$ grid-refinement consistency; and **JLD-video** swaps in a frozen VideoMAE-Base (Kinetics-400) encoder with a 16-D lens at block 2 calibrated on 50 unlabeled clips (no chroma filter or output term), averaging squared token differences over eight 16-frame clips to capture temporal artifacts like flicker.

## Key Experimental Results

### Main Results
Spearman rank correlation (SRCC) with human MOS under a unified evaluation protocol, and per-pair cost measured on an A100 at $512\times 384$ (IEM at $256\times 256$).

| Method | Human-Fitted | GFLOPs | Time (ms) | TID2013 (diag.) | CSIQ (dev.) | LIVE (test) | KADID-10k (test) | Mean (first 4) | PIPAL (val) |
|--------|--------------|--------|-----------|-----------------|-------------|-------------|------------------|----------------|-------------|
| LPIPS-VGG | Yes | 240.6 | 10.9 | 0.670 | 0.883 | 0.932 | 0.724 | 0.802 | 0.612 |
| DISTS | Yes | 240.7 | 9.9 | 0.818 | 0.943 | 0.954 | 0.885 | 0.900 | 0.704 |
| PieAPP | Yes | 385.7 | 16.5 | 0.844 | 0.897 | 0.918 | 0.864 | 0.881 | 0.706 |
| DreamSim | Yes | 212.2 | 51.3 | 0.812 | 0.911 | 0.910 | 0.851 | 0.871 | **0.759** |
| PSNR | No | <0.1 | **1.4** | 0.687 | 0.809 | 0.873 | 0.673 | 0.760 | 0.255 |
| VSI | No | <0.1 | 9.9 | **0.895** | 0.940 | 0.949 | 0.876 | 0.915 | 0.450 |
| DeepWSD | No | 60.2 | 13.5 | 0.855 | 0.959 | 0.955 | 0.882 | 0.913 | 0.460 |
| DeepDC | No | 326.4 | 16.1 | 0.816 | 0.954 | 0.950 | **0.900** | 0.905 | 0.751 |
| IEM | No | 4,999.1 | 725.7 | 0.810 | 0.917 | 0.922 | 0.821 | 0.868 | 0.182 |
| **JLD-fast (Ours)** | No | **10.7** | **2.5** | 0.875 | 0.956 | 0.945 | 0.870 | 0.911 | 0.578 |
| **JLD (Ours)** | No | 118.5 | 12.2 | 0.877 | **0.971** | **0.964** | 0.892 | **0.926** | 0.624 |

### Ablation Study
Step-by-step construction of JLD on frozen DINOv2-S block-1 features (SRCC across four datasets):

| Config | TID2013 | CSIQ | LIVE | KADID-10k test | Mean | Note |
|--------|---------|------|------|----------------|------|------|
| Full block 1 (384-D) | 0.660 | 0.841 | 0.859 | 0.727 | 0.772 | Uniform early features diluted by insensitive directions |
| Random 64 | 0.660 | 0.841 | 0.859 | 0.726 | 0.772 | Dimensionality reduction alone yields zero gain |
| PCA 64 | 0.766 | 0.912 | 0.925 | 0.800 | 0.851 | Variance-based subspace (+0.079) |
| Lens 64 | 0.857 | 0.956 | 0.942 | 0.866 | 0.905 | Jacobian sensitivity subspace (+0.133); primary gain |
| + Chroma pre-filter (JLD-fast) | 0.875 | 0.956 | 0.945 | 0.870 | 0.911 | Fixes high-frequency color oversensitivity (+0.018 TID2013) |
| + Output term (Full JLD) | **0.877** | **0.971** | **0.964** | **0.892** | **0.926** | Captures global shifts; boosts LIVE & KADID-10k |
| Output only (CLS token) | 0.748 | 0.840 | 0.910 | 0.808 | 0.826 | Lacks spatial locality; trails the lens term |

### Key Findings
- **Direction selection drives the gain, not compression**: Projecting onto 64 random directions gives the exact same mean SRCC as all 384 raw features (0.772), while PCA 64 reaches 0.851 and the 64-D Jacobian lens jumps to 0.905. Replacing Euclidean distance on raw block-1 tokens with Uniform LPIPS (0.795), DeepWSD-style (0.774), or DeepDC-style (0.756) comparisons lags far behind. Pooling $\mathbf{M}$ globally over natural images also beats per-image pointwise Jacobians (0.861 vs. 0.679 on 1,000 TID2013 pairs) by suppressing estimation noise.
- **Resolution stability and speed-accuracy frontier**: Doubling TID2013 short-side resolution from 256 to 512 px changes the lens term by only $-0.005$ (0.850 to 0.845), whereas unweighted block-1 features drop from 0.784 to 0.656, DISTS drops $-0.099$, LPIPS-VGG drops $-0.096$, and LPIPS-Alex drops $-0.127$. On CSIQ, the lens rises from 0.923 to 0.958 (highest among all 15 methods at 512 px). JLD-fast runs 4.3x faster than LPIPS-VGG (2.5 ms vs. 10.9 ms) and 4.0x faster than DISTS (9.9 ms) while outperforming every human-fitted deep metric on the four-dataset mean (0.911).
- **Universal transfer across 14 encoders and video**: Fitting a lens improves over raw features on all 14 tested frozen encoders spanning DINOv2, DINOv3, MAE, CLIP, SigLIP 2, VGG16, and ConvNeXt (gains up to +0.132), and beats PCA 64 on 13 of 14. On video, JLD-video reaches 0.786 SRCC on Waterloo IVC 4K versus 0.611 for VMAF and 0.710 for frame-wise image JLD, and achieves 0.912 on held-out AVT-VQDB-UHD-1 (close to VMAF's 0.932 without any human video labels), making it the only tested metric above 0.78 on both datasets.
- **Pairwise human agreement and matched-PSNR discrimination**: Across 699,534 same-reference pairs, JLD achieves the top 90.0% pairwise agreement (DeepDC 89.4%, DISTS 88.4%). On 24,623 matched-PSNR pairs ($\Delta\text{PSNR} < 0.25$ dB), JLD agrees with humans 76.0% of the time versus 48.7% for PSNR and 65.3% for LPIPS-VGG. In a 10-participant blind study on metric-disagreement trials, humans side with JLD on 24/28 decided trials versus 14/26 for DISTS.

## Highlights & Insights
- **Cross-layer decoupling of locality and selectivity**: Rather than training a supervised weighting head or fine-tuning a backbone, JLD transfers late-layer semantic sensitivity back onto early-layer spatial features through a single fixed linear map. This bypasses label overfitting and preserves resolution invariance.
- **Inspectable pullback geometry**: Because the lens is fixed and explicit, its pixel-space metric tensor $G(x)$ and iso-distance ellipses can be computed and visualized directly on real photographs. Showing that contrast masking and orientation selectivity emerge naturally from a frozen self-supervised ViT bridges representation geometry and human psychophysics.
- **Fast, label-free domain transfer**: Requiring only 100 unlabeled samples and 35 seconds on one GPU, the calibration recipe is immediately portable to modalities lacking large human-preference datasets—such as audio, medical imaging, or 3D geometry—provided a differentiable pretrained encoder is available.

## Limitations & Future Work
- **Null-space vulnerability when used as a training loss**: Discarding 320 of 384 token directions creates a large pixel-space null space (at least 89% of local directions are first-order invisible to $D_{\text{lens}}$). Directly optimizing an image restoration or generation network against JLD risks exploiting these blind spots to introduce visible artifacts; closing the null space with a full-rank metric tensor is an important next step.
- **Weaker performance on restoration/GAN artifacts and global contrast**: On PIPAL validation, JLD scores 0.624 SRCC, trailing DreamSim (0.759), DeepDC (0.751), and DISTS (0.704). It also struggles on TID2013 global contrast changes (0.378 SRCC) and exhibits residual bias by under-penalizing color block artifacts and over-penalizing heavy sharpening.
- **Alignment assumption and development-set tuning**: Patch-by-patch comparison assumes spatially aligned inputs and does not handle geometric shifts or misregistration. While the lens itself is label-free, selecting the block, rank $k$, and output weight still relies on CSIQ/KADID development splits, and full JLD (12.2 ms) is slightly slower than DISTS (9.9 ms).

## Related Work & Insights
- **vs LPIPS / DISTS / DreamSim**: These metrics fit channel weights or fine-tune backbones on human preference/MOS datasets, giving them strong specialization on in-distribution distortions (e.g., BAPPS or PIPAL restoration outputs) at the cost of sharp degradation when resolution doubles. JLD uses no human labels for fitting, surpasses all of them on the four-dataset mean and resolution stability, though it trails DreamSim on PIPAL GAN/restoration artifacts.
- **vs DeepWSD / DeepDC**: Both are label-free deep feature distances that apply Wasserstein or distance-correlation statistics across channels, yet they weight all feature directions equally and incur heavy compute (326.4 GFLOPs for DeepDC). JLD demonstrates that filtering out output-insensitive directions matters far more than sophisticated distribution statistics, while JLD-fast cuts compute by roughly 30x.
- **vs IEM / LASI**: Like JLD, IEM and LASI extract perceptual geometry from unlabeled data models without human ratings, but they require expensive per-pair inference (725.7 ms for IEM via denoising integration; 377.6 ms for LASI via test-time linear prediction). JLD amortizes geometry estimation into a single offline $384\times 64$ matrix, reducing inference to 2.5–12.2 ms.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First perceptual distance to distill a frozen encoder's output Jacobian into a fixed early-feature metric tensor, combining conceptual elegance with clear mathematical grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 image benchmarks, 2 4K video datasets, 14 encoders, resolution sweeps, gMAD/2AFC, psychophysical gratings, and a human study, with candid discussion of PIPAL and null-space limitations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear geometric intuition backed by clean proofs, visual diagnostics, and reproducible calibration instructions.
- Value: ⭐⭐⭐⭐⭐ Establishes a fast, label-free, resolution-stable paradigm for perceptual evaluation that transfers cleanly across encoders and modalities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Pairwise Distance Distillation for Unsupervised Real-World Image Super-Resolution](../../ECCV2024/image_restoration/pairwise_distance_distillation_for_unsupervised_real-world_image_super-resolutio.md)
- [\[CVPR 2025\] Augmenting Perceptual Super-Resolution via Image Quality Predictors](../../CVPR2025/image_restoration/augmenting_perceptual_super-resolution_via_image_quality_predictors.md)
- [\[CVPR 2026\] Rethinking Knowledge Transfer in Image Quality Assessment: A Perceptual Preference Structure Alignment Perspective](../../CVPR2026/image_restoration/rethinking_knowledge_transfer_in_image_quality_assessment_a_perceptual_preferenc.md)
- [\[ICLR 2026\] Seeing Through the PRISM: Compound & Controllable Restoration of Scientific Images](../../ICLR2026/image_restoration/seeing_through_the_prism_compound_controllable_restoration_of_scientific_images.md)
- [\[CVPR 2026\] Disentanglement-wise Image Dehazing through Cross-Domain Manifold Consensus](../../CVPR2026/image_restoration/disentanglement-wise_image_dehazing_through_cross-domain_manifold_consensus.md)

</div>

<!-- RELATED:END -->
