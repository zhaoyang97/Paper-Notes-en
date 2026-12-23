---
title: >-
  [Paper Note] ReDiffuse: Rotation Equivariant Diffusion Model for Multi-focus Image Fusion
description: >-
  [AAAI 2027][Image Generation][Multi-focus Image Fusion] ReDiffuse builds quarter-turn equivariance into conditional diffusion for all-in-focus fusion and leads on 22 of 24 benchmark scores.
tags:
  - AAAI 2027
  - Image Generation
  - Multi-focus Image Fusion
  - Rotation Equivariance
  - Conditional Diffusion
content_hash: 57eb44b6373fe5a7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_restoration/rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_restoration/rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion/) for clean math rendering, diagrams, and cross-venue search.

# ReDiffuse: Rotation Equivariant Diffusion Model for Multi-focus Image Fusion

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2603.21129](https://arxiv.org/abs/2603.21129)  
**Code**: [https://github.com/MorvanLi/ReDiffuse](https://github.com/MorvanLi/ReDiffuse)  
**Area**: Image Restoration  
**Keywords**: multi-focus image fusion, rotation equivariance, conditional diffusion, group convolution  
**Web**: [https://en.papernotes.org/AAAI2027/image_restoration/rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion/](https://en.papernotes.org/AAAI2027/image_restoration/rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion/)  

## TL;DR

ReDiffuse builds quarter-turn equivariance into conditional diffusion for multi-focus image fusion: jointly rotating the sources and initial noise rotates the output accordingly, and the method leads on 22 of 24 fusion scores across four benchmarks.

## Background & Motivation

Camera depth of field is limited. In near- and far-focus shots of the same scene, a nearby object's edges may be sharper in the first image, while fine details in the distance may be visible only in the second. Multi-focus image fusion (MFIF) aims to preserve those complementary details rather than average pixels. Decision-map methods first distinguish sharp from blurred regions and then combine the sources; a wrong choice where defocus spreads can leave a blurred seam. Methods such as FusionDiff instead denoise iteratively, conditioned on the source images, without an explicit decision map. A conventional denoiser, however, need not respond consistently to the same structure at different orientations.

The desired property is equivariance, not invariance: if both sources turn together, the fused image should turn with them rather than retain its original orientation. The same constraint applies to intermediate denoising states. Even if convolutional layers share rotated filters, the equivariance argument does not carry over if changes of scale disrupt grid alignment, or if pixelwise equality is demanded from runs initialized with unrelated noise.

**Core idea: use a consistent quarter-turn action for noising, conditional noise prediction, and reverse updates, and distinguish the conditions for pathwise equality from those for equality in distribution.**

## Method

### Overall Architecture

During training, forward Gaussian noising turns an all-in-focus reference into a noisy fusion state at a sampled timestep. The equivariant denoising U-Net sees that state alongside both source images and predicts the added noise. Inference uses no all-in-focus reference: it starts from Gaussian noise and alternates calls to the same denoiser with deterministic reverse updates, yielding one all-in-focus image of the input scene.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["All-in-focus reference"] --> B["Forward Gaussian noising"]
    B -->|Training: noisy state| D["Equivariant denoising<br/>U-Net"]
    B -.->|Training target: actual noise| L["Noise prediction loss"]
    C["Two source images and timestep"] --> D
    N["Initial Gaussian noise"] -->|Inference start| D
    D -.->|Training: predicted noise| L
    D -->|Inference: predicted noise| E["Deterministic<br/>reverse update"]
    E -->|Next fusion state| D
    E -->|Final iteration| F["All-in-focus fused image"]
```

### Key Designs

**1. Forward Gaussian noising: distinguish transforming the same noise from drawing it again**

Training need not run the entire forward chain to add noise to the all-in-focus reference $F_0$. Equation (3) expresses the state at step $t$ as a scalar-weighted sum of the reference and standard Gaussian noise. If the reference and the same noise realization are both rotated, rotation can be moved outside the sum: the new noisy image is exactly the rotated version of the original noisy image.

If the two runs use independent draws, their noisy images cannot be equated pixel by pixel. A quarter turn merely permutes the grid locations and preserves the isotropic Gaussian distribution, so the equality now holds between conditional distributions. Theorem 1 states the two cases in Eqs. (11) and (12), respectively; the latter does not imply equality for individual runs.

**2. Equivariant denoising U-Net: represent orientation explicitly in the features**

ReDiffuse concatenates both source images with the current noisy fusion state along the channel axis, then uses four rotated copies of a shared base kernel to construct orientation features. Rotating the input now both spatially rotates each feature map and cyclically permutes the four orientation components. Let $G=C_4$, let $\rho_g$ be spatial rotation, and let $F^r$ be the component indexed by orientation $r$. The group action in Eq. (10) can then be written as:

$$
[\pi_g(F)]^r=\rho_g\!\left(F^{g^{-1}r}\right),\qquad g,r\in G.
$$

Later group convolutions select a weight kernel by the input orientation relative to the output orientation, rotate that kernel according to the output orientation, and sum over input orientations. All orientations thus use the same relative-orientation rules rather than switching between unrelated filters. The encoder applies unpadded $2\times2$ max pooling to each orientation independently (stride 2, requiring even spatial dimensions). The decoder applies bilinear upsampling by a factor of 2 on both axes with `align_corners=False`. Quarter turns permute the pooling windows, and the upsampling grid is symmetric. These choices preserve the orientation transformation even when the spatial scale changes.

Skip connections concatenate encoder and decoder channels only within matching orientations. The timestep embedding is shared across orientations, and pointwise activation and group-shared normalization do not introduce an orientation preference. Finally, each direction is processed with its corresponding rotation of a shared output kernel, and the results are summed to predict image-domain noise. The sum removes the orientation index, not the spatial rotation of the prediction. Lemma 1 (Eq. (23)) concerns the joint rotation of both source images and the noisy state, not the rotation of one image alone.

**3. Deterministic reverse update: carry equivariance through the denoising trajectory**

At inference, each reverse step uses only the conditional Gaussian mean, with no additional random term. In Eq. (24), the update combines the current state and predicted noise using orientation-independent scalars. If both terms rotate in the same way, their combination rotates in that way too, so the one-step equivariance of Theorem 2 extends along the iteration chain.

Corollary 1 gives pathwise equivariance when the initial Gaussian noise $F_T$ rotates alongside both source images. With independent initial noise, only the output distribution is equivariant. An equivariant U-Net alone therefore does not guarantee that arbitrary pairs of runs will match after rotation; how sampling is initialized matters.

### A Worked Example

Suppose one image has sharp foreground railings and the other has a sharp distant window frame. One inference run uses the original sources and an initial noise realization. A second run rotates both sources and that same realization by $90^\circ$ in the same direction. The first noise prediction rotates accordingly, so the next fusion state does too. After repeating the update, the second run should yield the $90^\circ$ rotation of the first fused image. Redrawing the noise in the second run is useful for testing the output distribution, not this pathwise relation.

### Loss & Training

Training samples the diffusion timestep uniformly and supervises the denoiser with squared error between the predicted and injected Gaussian noise (Eq. (7)). The main text describes no separate rotation-consistency loss; the constraint comes from the architecture. Real-MFF supplies 600 training pairs and 110 validation pairs. ReDiffuse uses Adam for 3,500 epochs on an NVIDIA A100, with initial learning rate 0.0002, $256\times256$ patches, and batch size 32. Further implementation details such as the noise schedule are not in the cached main text.

## Key Experimental Results

### Main Results

Table 1 compares 11 methods with ReDiffuse; higher is better for all six metrics. The selected rows below retain the original three-decimal precision. Differences are absolute score differences, not relative percentages. $Q_{\mathrm{abf}}$ assesses how well fusion preserves source features, $Q_{\mathrm{MI}}$ is normalized mutual information, $Q_G$ is a gradient-based fusion index, and $\mathrm{FMI}_w$ measures mutual information for wavelet features.

| Dataset | Metric | ReDiffuse | Best baseline | Difference |
|---|---|---:|---|---:|
| Lytro | $Q_{\mathrm{abf}}$ | 0.750 | DB-MFIF 0.748 | +0.002 |
| Lytro | $Q_{\mathrm{MI}}$ | 0.982 | DB-MFIF 1.059 | −0.077 |
| MFFW | $Q_G$ | 0.644 | EFRUF 0.622 | +0.022 |
| MFFW | $Q_{\mathrm{MI}}$ | 0.864 | DB-MFIF 0.870 | −0.006 |
| MFI-WHU | $Q_G$ | 0.718 | EFRUF 0.706 | +0.012 |
| Road-MF | $\mathrm{FMI}_w$ | 0.542 | FusionDiff 0.504 | +0.038 |

Comparing Table 1 cell by cell, ReDiffuse leads on 22 of the 24 dataset–metric combinations, with both exceptions on normalized mutual information. On MFI-WHU, which has ground truth, the main text also reports multiscale structural similarity (MS-SSIM) of 0.996 and peak signal-to-noise ratio (PSNR) of 27.869 dB, versus runner-up values of 0.994 and 27.683 dB. For the MFFW-8 example in Fig. 4, the authors point to more natural dolphin contours and better-preserved vertical lines. One visualization cannot establish how often such improvements occur.

### Ablation Study

Table 4 separates architectural equivariance, parameter count, and rotation augmentation on MFFW. $Q_P$ measures phase consistency. This table retains the original two-decimal precision rather than mixing it with the precision of the main table.

| Config | Parameters | $Q_{\mathrm{abf}}$ | $Q_{\mathrm{MI}}$ | $Q_G$ | $Q_P$ |
|---|---:|---:|---:|---:|---:|
| I: non-equivariant, original channel widths | 26.91M | 0.70 | 0.84 | 0.61 | 0.69 |
| II: non-equivariant, parameter-matched | 7.55M | 0.67 | 0.81 | 0.59 | 0.67 |
| III: parameter-matched to II, with rotation augmentation | 7.55M | 0.68 | 0.82 | 0.59 | 0.70 |
| ReDiffuse: architecturally equivariant | 7.55M | 0.71 | 0.86 | 0.64 | 0.73 |

The full model uses about 72% fewer parameters than I while outperforming it on all four scores. Against parameter-matched III, $Q_G$ rises from 0.59 to 0.64. This ablation tests the equivariant architecture as a whole; it does not isolate the contributions of convolution, resampling, or skip connections.

### Key Findings

- Table 2 uses 20 sets of $520\times520$ Lytro images to compare rotating after fusion with fusing after jointly rotating the sources and initial noise. Normalized mean squared error (NMSE) divides the squared $L_2$ norm of the output difference by the squared $L_2$ norm of the reference; normalized mean absolute error (NMAE) uses $L_1$ norms instead. The non-equivariant model registers 0.096 and 0.187; ReDiffuse registers $10^{-5}$ and $5\times10^{-5}$, respectively (table means). These are finite-precision pathwise checks, not tests of the distribution under independent noise.
- Table 3 incorporates the design into FusionDiff, VDMUFusion, and Mask-DiFuser. All five reported MFFW scores rise relative to each corresponding original model. For example, FusionDiff's $Q_G$ rises from 0.57 to 0.60. This supports transfer across existing fusion models, not necessarily comparable gains on other restoration tasks.

## Highlights & Insights

- The rotation action must stay consistent through the data flow, not just through the filters. Group convolutions retain orientation indices, resampling preserves grid correspondence, and the output mapping returns features to the pixel domain. This makes the symmetry traceable from individual operators to the fused image.
- Separating paired-noise from independent-sampling tests avoids mistaking diffusion randomness for an architectural fault. The first makes a useful regression check across implementations; the second needs repeated samples to compare distributions.

## Limitations & Future Work

- The exact result is for grid-aligned $C_4$, not arbitrary planar rotations. Extending to $C_8$, which includes $45^\circ$ rotations, introduces interpolation error and breaks exact equivariance. Continuous-domain representations and interpolation-aware operators are directions for further work.
- Fewer parameters do not automatically mean faster inference. Four orientation components and repeated reverse updates carry costs. Deployment comparisons on the same hardware would need latency, peak memory, and sampling-step counts.
- The cache includes the main text and references but no appendices. The full proofs and the appendix results on higher-order rotations, source-order swapping, and downstream detection are not treated here as verified evidence.

## Related Work & Insights

- **vs FusionDiff**: Both methods use multiple source images as diffusion conditions. ReDiffuse constrains how the denoiser's joint inputs and output transform with orientation. The original FusionDiff is a baseline; the Proposed variant in Table 3 incorporates the equivariant design, and their numbers should not be conflated.
- **vs Cohen and Welling's group-equivariant convolution**: Sharing weights according to a group structure is established prior work. ReDiffuse uses it in a multi-source conditional denoiser and traces how the symmetry survives scale changes and sampling updates to reach the final image.

## Rating

- Novelty: 4/5. The main contribution is connecting equivariance across multi-source conditioning, scale operators, and the sampling trajectory.
- Experimental Thoroughness: 4/5. Beyond four benchmarks, the paper checks parameter matching and pathwise error, but the main text does not give a standardized runtime comparison.
- Writing Quality: 4/5. The main text distinguishes pathwise and distributional equivariance clearly; the full proofs are in the appendix.
- Value: 4/5. The architecture and tests can inform other grid-aligned conditional image restoration systems.
