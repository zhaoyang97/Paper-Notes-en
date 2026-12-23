---
title: >-
  [Paper Note] Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators
description: >-
  [ICLR 2027][Image Restoration][Hyperspectral Super-Resolution] OmniHSR predicts band-shared local spatial operators with 2D Gaussian supports and composes them into a continuous operator field, achieving zero-shot cross-sensor arbitrary-scale HSR with 0.538M parameters.
tags:
  - ICLR 2027
  - Image Restoration
  - Hyperspectral Super-Resolution
  - Cross-Sensor Generalization
  - Arbitrary-Scale Super-Resolution
date: 2026-12-19
content_hash: 32344822e62a75de
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/) for clean math rendering, diagrams, and cross-venue search.

# Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators

**Conference**: ICLR 2027  
**arXiv**: [2609.39926](https://arxiv.org/abs/2609.39926)  
**OpenReview**: [https://openreview.net/forum?id=7X5bkYR9dA](https://openreview.net/forum?id=7X5bkYR9dA)  
**Area**: Image Restoration  
**Keywords**: Hyperspectral Super-Resolution, Cross-Sensor Generalization, Arbitrary-Scale Super-Resolution, Spatial Operators, 2D Gaussian Splatting  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/](https://en.papernotes.org/ICLR2027/image_restoration/super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/)  

## TL;DR
OmniHSR replaces direct spectral-value prediction with band-shared local spatial operators composed into a continuous 2D Gaussian operator field, allowing a single 0.538M-parameter model trained only on 31-band ARAD to achieve zero-shot SOTA across six unseen sensors and arbitrary scales from $\times 2$ to $\times 48$ at up to 36.5× faster inference.

## Background & Motivation
Hyperspectral images (HSIs) capture rich spectral signatures across dozens to hundreds of bands, but hardware trade-offs limit their spatial resolution, making single-image hyperspectral super-resolution (HSR) essential for remote sensing and computational imaging. While recent HSR research has progressed from fixed-scale models ($\times 2, \times 4, \times 8$) to arbitrary-scale architectures based on implicit neural representations or 2D Gaussian splatting (e.g., LIIF, LTE, CiaoSR, SRNO, GaussianSR), cross-sensor deployment remains an open bottleneck: sensors vary widely from 31 close-range bands to over 145 spaceborne bands, and public remote-sensing datasets often consist of only a single scene.

The root cause lies in what existing HSR networks predict. Regardless of the backbone or upsampling decoder, current models output the spectral values of every band, hard-wiring the output channel dimension to the training sensor. Deploying them on a new sensor forces either sliding-window inference over subsets of bands—multiplying latency with band count and suffering severe spectral domain shift—or target-domain retraining and adapter tuning. When extrapolating beyond the training scale range, networks that decode spectral values directly also degrade rapidly, often falling below bicubic interpolation.

This paper pivots on a physical observation: when all bands undergo the same spatial degradation, the target sensor's spectral information is already present in the low-resolution observation, and the spatial geometry governing how neighboring pixels combine to reconstruct high-resolution detail is shared across all bands. **Core idea: predict band-agnostic local spatial operators paired with 2D Gaussian supports rather than spectral values, compose them into a continuous operator field, and apply that field directly to all raw bands of any unseen sensor for zero-shot arbitrary-scale super-resolution.**

## Method

### Overall Architecture
Given a low-resolution hyperspectral image $X \in \mathbb{R}^{h \times w \times B}$ with an arbitrary band count $B$ and any target scale factor $s$, OmniHSR reconstructs $\hat{Y} \in \mathbb{R}^{sh \times sw \times B}$ through two modules: Cross-Spectral Mapping (CSM) and Continuous Operator-Field Reconstruction (COFR). CSM resamples the input bands to fixed reference positions to extract scale-conditioned features and predicts one 2D Gaussian primitive plus a $5\times 5$ zero-sum local spatial operator per low-resolution pixel. COFR bypasses the neural network to operate directly on all raw $B$ bands, composing the operators via anti-aliased Gaussian weights on a target grid spaced $1/s$ apart and adding the result to bicubic upsampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["LR Input X (h×w×B) + Scale s"] --> B["Cross-Spectral Mapping & Scale Conditioning<br/>Resample to M=31 by band order, ESSAformer + log₂s FiLM"]
    B --> C["Band-Shared Zero-Sum Operators & 2D Gaussian Primitives<br/>Predict per-pixel (μ, Σ, α) and 5×5 zero-sum kernel k"]
    A -->|Raw B bands & bicubic UsX| D["Continuous Operator-Field Reconstruction & Affine Spectral Equivariance<br/>Apply k to raw B bands, splat with anti-aliased weights, add UsX"]
    C --> D
    D --> E["HR Output Ŷ (sh×sw×B)"]
```

### Key Designs

**1. Cross-Spectral Mapping & Scale Conditioning: Decoupling the Network Input from Band Count and Wavelengths**

Because hyperspectral sensors differ in both band count and spectral range (from 400–700 nm visible to 400–2500 nm short-wave infrared), a unified encoder needs a fixed-channel input without relying on sensor-specific wavelength metadata. CSM orders the $B$ input bands by increasing wavelength, assigns each band a normalized position $(b-1)/(B-1) \in [0, 1]$, and linearly interpolates every pixel's spectrum onto $M=31$ equally spaced reference positions via a parameter-free interpolation matrix. A lightweight ESSAformer encoder ($C=32$) then extracts spatial features from this $M$-channel representation $Z$, followed by feature-wise affine modulation ($\gamma(s), \beta(s)$) generated from $\log_2 s$ by a two-layer MLP.

Normalized band order suffices without physical wavelengths because $Z$ is used solely to infer spatial structure—edges, corners, and textures shared across bands—rather than to synthesize spectra. Moreover, the encoder runs only once per image even when multiple output scales are requested.

**2. Band-Shared Zero-Sum Operators & 2D Gaussian Primitives: Predicting Spatial Combination Weights Instead of Spectra**

Directly decoding spectral values forces a network to memorize the training sensor's spectral statistics, causing severe color and spectral distortion on unseen sensors. Grounded in the band-shared operator prior—that high-resolution detail across all bands is governed by the same local spatial combination of observed pixels—CSM predicts, for each low-resolution pixel $q_n$, an anisotropic 2D Gaussian primitive (center $\mu_n$, covariance $\Sigma_n$, opacity $\alpha_n$) and a $5\times 5$ local spatial operator $\mathbf{k}_n \in \mathbb{R}^{25}$ with no band dimension.

To represent a pure detail correction on top of bicubic interpolation, the prediction head subtracts the mean of the 25 coefficients so every operator satisfies the zero-sum constraint:

$$\sum_{q \in \mathcal{N}_n} k_{n,q} = 0$$

where $\mathcal{N}_n$ is the $5\times 5$ low-resolution neighborhood centered at $q_n$. Enforcing zero sum preserves the partition-of-unity property when added to bicubic weights, ensuring constant regions remain unaltered. The operator head is zero-initialized so training starts cleanly from exact bicubic interpolation, while the anisotropic Gaussian supports stretch along sub-pixel edges.

**3. Continuous Operator-Field Reconstruction & Affine Spectral Equivariance: Arbitrary-Scale Rendering on All Raw Bands**

Applying local operators only on the low-resolution grid followed by bicubic upsampling would blur sub-pixel edges. COFR extends the $hw$ discrete operators into a continuous operator field $A_s(p, q)$ over the image plane: at any target coordinate $p$ on the $1/s$-spaced grid, each primitive's anisotropic Gaussian response is evaluated with an analytic anti-aliasing floor $\sigma_{\mathrm{eff}} = \sqrt{\sigma^2 + (0.5/s)^2}$ and normalized across primitives into weight $\omega_n(p)$. By exchanging the order of summation, COFR first applies each zero-sum kernel directly to all raw $B$ bands to obtain spectral-difference residuals $\mathbf{r}_n = \sum_{q\in\mathcal{N}_n} k_{n,q}[\mathbf{x}(q) - \mathbf{x}(q_n)]$, splats them onto the target grid via $\omega_n(p)$, and adds the bicubic upsampling $U_s X$:

$$\hat{Y} = W_s X, \qquad W_s = U_s + R_{Z,s} K_{Z,s}, \qquad W_s \mathbf{1} = \mathbf{1}$$

This linear operator formulation yields two decisive properties. First, for a given $W_s$, reconstruction commutes exactly with any per-pixel affine spectral transformation (band subsampling, band merging, or per-band gain and offset): $W_s(XP^\top + \mathbf{1}\mathbf{c}^\top) = (W_s X)P^\top + \mathbf{1}\mathbf{c}^\top$, meaning sensor radiometry and band definitions affect output only weakly through operator prediction from $Z$. Second, the only computation scaling with $B$ is the sparse product $W_s X$, which is linear in $B$ and eliminates the multi-pass sliding-window overhead of channel-bound baselines.

### Loss & Training
OmniHSR contains only 0.538M parameters (compared to 2.03M–6.97M for baselines) and is trained solely on the 900 training images of 31-band ARAD for 2000 epochs using Adam, batch size 2, $256\times 256$ patches, and scale factors sampled uniformly from $[1.5, 8]$. The learning rate starts at $2\times 10^{-4}$ and is halved at epochs 600, 1200, and 1600 on a single RTX 4090D.

The objective combines a pixel-and-band Charbonnier reconstruction loss $\sqrt{(\hat{Y}-Y)^2 + 10^{-6}}$ with three auxiliary terms: a degradation-consistency loss (weight 0.1, Charbonnier loss between antialiased bicubic-downsampled $\hat{Y}$ and $X$), a spectral-angle loss (weight 0.1), and a spectral-curvature loss (weight 0.05, mean absolute difference of second-order differences along the band axis).

## Key Experimental Results

### Main Results
All models are trained solely on 31-band ARAD for 2000 epochs and evaluated zero-shot on six unseen datasets (CAVE, Harvard, Pavia U, Pavia C, Chikusei, Botswana; 31–145 bands, 363–2500 nm). Baselines run on sliding windows of 31 adjacent bands for sensors with $>31$ bands. The table summarizes representative scales from Table 1 (12 scales from $\times 2$ to $\times 48$) and zero-shot $\times 4$ results across all seven datasets from Table 4.

| Dataset (Bands) | Metric / Scale | Bicubic | Prev. SOTA (SRNO / LTE) | Ours (OmniHSR) | Gain |
|---|---|---|---|---|---|
| ARAD (31, in-domain) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 44.04 / 37.50 / 33.37 | 45.58 / 38.49 / 33.92 | **48.41 / 40.33 / 35.24** | +2.83 / +1.84 / +1.32 dB |
| ARAD (31, in-domain) | PSNR @ $\times 16$ / $\times 48$ (extrap.) | 30.50 / 27.05 | 30.67 / 26.87 | **31.71 / 27.42** | +1.04 / +0.55 dB |
| Pavia U (103, unseen) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 32.64 / 28.13 / 25.04 | 33.24 / 28.44 / 25.19 | **34.29 / 28.94 / 25.62** | +1.05 / +0.50 / +0.43 dB |
| Pavia U (103, unseen) | PSNR @ $\times 16$ / $\times 48$ (extrap.) | 22.93 / 21.54 | 22.91 / 21.47 | **23.12 / 21.57** | +0.21 / +0.10 dB |
| Chikusei (128, unseen) | PSNR @ $\times 2$ / $\times 4$ / $\times 8$ | 33.04 / 27.60 / 24.50 | 33.81 / 27.96 / 24.62 | **35.44 / 28.95 / 25.20** | +1.63 / +0.99 / +0.58 dB |
| Chikusei (128, unseen) | PSNR @ $\times 16$ / $\times 48$ (extrap.) | 22.53 / 20.66 | 22.57 / 20.58 | **22.93 / 20.67** | +0.36 / +0.09 dB |
| 7-Dataset ($\times 4$) | CAVE (31) PSNR / SAM | 34.88 / 3.12° | 35.59 / 2.93° | **37.66 / 2.53°** | +2.07 dB / -0.40° |
| 7-Dataset ($\times 4$) | Harvard (31) PSNR / SAM | 43.09 / 2.38° | 43.53 / 2.41° | **44.85 / 2.28°** | +1.32 dB / -0.13° |
| 7-Dataset ($\times 4$) | Pavia C (102) PSNR / SAM | 30.05 / 6.39° | 30.43 / 6.19° | **31.11 / 5.97°** | +0.68 dB / -0.22° |
| 7-Dataset ($\times 4$) | Botswana (145) PSNR / SAM | 53.07 / 2.38° | 52.94 / 2.44° | **53.26 / 2.34°** | +0.32 dB / -0.10° |

Across all twelve factors on Pavia U and Chikusei, OmniHSR outperforms the strongest baseline by **+0.55 dB** on average. On 145-band Botswana at $\times 16$ (NVIDIA A40), OmniHSR takes 135.1 ms—**36.5×** faster than CiaoSR (4934.4 ms) and **8.5×** faster than SRNO (1142.5 ms). Even when baselines are trained from scratch or fine-tuned with two $1\times 1$ band adapters on the target scene, zero-shot OmniHSR still beats the best adapted baseline by 0.21 dB (Pavia U) and 0.60 dB (Chikusei) on average across seven factors ($\times 3.5$ to $\times 16$).

### Ablation Study
Results from Table 3 ($\times 4$, latency and peak memory measured on Chikusei) isolate each core component:

| Config | Pavia U PSNR / SAM | Chikusei PSNR / SAM | Time (ms) | Mem (MiB) | Note |
|---|---|---|---|---|---|
| OmniHSR (full model) | **28.94 / 4.70°** | **28.95 / 3.38°** | 32.2 | 716 | full continuous operator-field pipeline |
| w/o raw bands | 28.92 / 4.75° | 28.79 / 3.62° | 13.9 | 651 | applies operators to 31 resampled bands (-0.16 dB on Chikusei) |
| w/o zero-sum | 28.82 / 4.89° | 28.68 / 3.55° | 16.4 | 524 | removes zero-sum constraint (-0.12 / -0.27 dB) |
| w/o COFR | 28.41 / 5.09° | 27.86 / 3.89° | 14.2 | 344 | applies kernels on LR grid then bicubic upsamples (-0.53 / -1.09 dB) |
| Spectral values | 27.84 / 6.86° | 25.31 / 8.59° | 14.8 | 441 | same backbone predicting spectral values directly; worse than bicubic |
| Bicubic | 28.13 / 5.16° | 27.60 / 3.95° | – | – | bicubic interpolation baseline |

### Key Findings
- **Output representation dominates cross-sensor generalization**: Switching the exact same backbone from spatial operators to direct spectral-value prediction drops PSNR by 1.10 dB on Pavia U and 3.64 dB on Chikusei (2.29 dB below bicubic). Removing COFR causes the second-largest drop (-0.53 / -1.09 dB).
- **Graceful extreme-scale extrapolation**: All six baselines fall below bicubic interpolation at high extrapolation factors ($\ge \times 36$ on ARAD, $\ge \times 24$ on Chikusei, $\ge \times 12$ on Pavia U), whereas OmniHSR stays above bicubic across all twelve scales up to $\times 48$.
- **Insensitivity to hyperparameters and bidirectional transfer**: Varying reference positions $M \ge 8$ stays within 0.1 dB of $M=31$, and $7\times 7$ kernels differ by at most 0.04 dB from $5\times 5$. Swapping the training sensor to 128-band Chikusei transfers cleanly back to 31-band close-range datasets.
- **Trade-off under heavy additive noise**: Appendix test-time degradation experiments show that under strong Gaussian noise ($\sigma = 0.03$), linear combinations of noisy pixels denoise less aggressively than direct spectral decoders, allowing the best baseline to surpass OmniHSR in PSNR.

## Highlights & Insights
- **Paradigm shift from spectral synthesis to spatial combination**: Traditional HSR networks spend capacity memorizing sensor-specific spectral priors that hinder transfer. Restricting the network to band-agnostic zero-sum operators lets a 0.538M model outperform 4–13× larger baselines zero-shot.
- **Elegant synthesis of dynamic filtering and 2D Gaussian splatting**: Prior dynamic-filter networks operate on fixed grids, while 2D Gaussian SR models still decode fixed-channel pixel values. Attaching a zero-sum $5\times 5$ kernel to each anisotropic Gaussian primitive simultaneously unlocks continuous arbitrary-scale rendering, edge-aligned supports, and exact affine spectral equivariance.
- **Broad transferability to multi-channel physical imaging**: Any multi-channel modality with shared spatial degradation—such as multispectral remote sensing, astronomical imaging, multi-channel microscopy, or multi-variable physical fields—can adopt the same "channel-resampled encoding → shared zero-sum operator prediction → continuous field on raw channels" recipe for zero-shot cross-instrument transfer.

## Limitations & Future Work
- **Shared-degradation assumption**: Sharing a single spatial operator across all bands assumes identical spatial blur and sub-pixel registration across the spectrum; sensors with wavelength-dependent chromatic blur or inter-band misregistration would require band-varying operator modulation.
- **Synthetic degradation and heavy-noise vulnerability**: All training and primary test inputs use synthetic antialiased bicubic downsampling, leaving real-world sensor degradations untested; under heavy noise ($\sigma = 0.03$), pure spatial linear combination trails direct decoders, pointing to future noise-aware regularization or front-end denoising.
- **Memory scaling at extreme magnifications**: While much faster than sliding-window baselines, splatting $B$-band residuals onto dense high-resolution grids still scales in memory with output pixels and bands (927 MiB on 145-band Botswana at $\times 16$), which fused custom CUDA kernels could further reduce.

## Related Work & Insights
- **vs SRNO / CiaoSR / LIIF (coordinate-query arbitrary-scale SR)**: These methods decode fixed-channel spectral values at each query coordinate, requiring multi-pass sliding windows or adapter tuning on unseen sensors and degrading on extreme scale extrapolation; OmniHSR runs once per image regardless of band count and outperforms them in both accuracy and speed.
- **vs GaussianSR / ContinuousSR (2D Gaussian arbitrary-scale SR)**: Both leverage anisotropic 2D Gaussians for continuous rendering, but GaussianSR stores fixed-channel spectral/RGB values per primitive and cannot transfer across band counts; OmniHSR stores band-agnostic zero-sum operators instead, cutting parameters from 6.97M to 0.538M.
- **vs DKN / KPN (dynamic kernel prediction networks)**: Dynamic filtering also reconstructs pixels via predicted local kernels, but operates on fixed output grids and typically processes channels independently; OmniHSR extends zero-sum dynamic filtering to continuous arbitrary scales and arbitrary band counts via COFR.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combining band-shared zero-sum spatial operators with a continuous 2D Gaussian operator field solves cross-sensor and arbitrary-scale HSR from first principles.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 7 datasets, 6 sensors, 12 scales up to $\times 48$, target-trained/adapted comparisons, network-free prior validation, band-redefinition equivariance, and diverse degradations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clean mathematical formulation, and tightly structured empirical analysis with minimal fluff.
- Value: ⭐⭐⭐⭐⭐ A 0.538M zero-shot model with up to 36.5× speedup offers immediate practical value for remote sensing and general hyperspectral imaging.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Enhancing Unregistered Hyperspectral Image Super-Resolution via Unmixing-based Abundance Fusion Learning](../../CVPR2026/image_restoration/enhancing_unregistered_hyperspectral_image_super-resolution_via_unmixing-based_a.md)
- [\[ECCV 2024\] Seeing the Unseen: A Frequency Prompt Guided Transformer for Image Restoration](../../ECCV2024/image_restoration/seeing_the_unseen_a_frequency_prompt_guided_transformer_for_image_restoration.md)
- [\[CVPR 2025\] Complexity Experts are Task-Discriminative Learners for Any Image Restoration](../../CVPR2025/image_restoration/complexity_experts_are_task-discriminative_learners_for_any_image_restoration.md)
- [\[CVPR 2026\] VoDaSuRe: A Large-Scale Dataset Revealing Domain Shift in Volumetric Super-Resolution](../../CVPR2026/image_restoration/vodasure_a_large-scale_dataset_revealing_domain_shift_in_volumetric_super-resolu.md)
- [\[ICML 2026\] Degradation-Aware Metric Prompting for Hyperspectral Image Restoration](../../ICML2026/image_restoration/degradation-aware_metric_prompting_for_hyperspectral_image_restoration.md)

</div>

<!-- RELATED:END -->
