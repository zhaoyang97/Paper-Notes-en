---
title: >-
  [Paper Note] Cross-Phase-Stable Prefix Anchoring with Compensatory Suffix Diffusion for Time-Conditioned DCE-MRI Synthesis
description: >-
  [AAAI2027][Medical Imaging][DCE-MRI] A fixed pre-contrast latent prefix and time-conditioned suffix diffusion improve four of five metrics on Duke and all five on external I-SPY2 against the evaluated baselines.
tags:
  - AAAI2027
  - Medical Imaging
  - DCE-MRI
  - Latent diffusion
  - Prefix anchoring
content_hash: 888bf7973356f26e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/medical_imaging/cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/medical_imaging/cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-/) for clean math rendering, diagrams, and cross-venue search.

# Cross-Phase-Stable Prefix Anchoring with Compensatory Suffix Diffusion for Time-Conditioned DCE-MRI Synthesis

**Conference**: AAAI2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.03773](https://arxiv.org/abs/2612.03773)  
**Area**: Medical Imaging  
**Keywords**: dynamic contrast-enhanced MRI, latent diffusion, prefix anchoring, residual re-quantization, time conditioning  
**Web**: [https://en.papernotes.org/AAAI2027/medical_imaging/cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-/](https://en.papernotes.org/AAAI2027/medical_imaging/cross-phase-stable_prefix_anchoring_with_compensatory_suffix_diffusion_for_time-/)  

## TL;DR

The method inherits a fixed coarse-scale latent representation from pre-contrast breast MRI and uses diffusion to predict only the compensatory suffix for the queried time, leading on four of five metrics on held-out Duke and all five on external I-SPY2 without adaptation.

## Background & Motivation

Dynamic contrast-enhanced magnetic resonance imaging (DCE-MRI) observes the same patient across phases. With adequate spatial correspondence, the large-scale tissue layout can remain similar even as signal intensity, vascular conspicuity, and local enhancement change with acquisition time. Full-target diffusion has to regenerate both the layout and the enhanced appearance even when it knows the baseline image and query time. Image-space residual prediction avoids starting the whole image from scratch, but still predicts changes over the entire spatial field.

Dividing a latent representation into shared and phase-specific components does not make the shared part directly reusable. Even when coarse codes look similar, a tokenizer that quantizes the remaining residual at each scale changes what every later scale has to fit if the first few scales are replaced. Attaching the native post-contrast suffix to the pre-contrast prefix splices two different residual paths instead of defining a target compatible with the anchor.

The paper therefore asks separately which scales are promising candidates for reuse and whether the remaining scales can recover the target once those candidates are fixed. **Core idea: inherit a validated coarse-scale prefix directly from the pre-contrast image and, under that fixed prefix, reconstruct the compensatory suffix that time-conditioned diffusion should predict.**

## Method

### Overall Architecture

The inputs are a pre-contrast slice and the query time; the output is a synthetic enhanced slice for that subject and phase. Prefix anchoring extracts fixed K1–K4 contributions from the source. During training, compensatory re-quantization uses ground truth to construct the aggregated K5–K10 supervision target; at test time, time-conditioned suffix diffusion samples that aggregate directly from noise. The denormalized suffix is added to the anchor and decoded with a frozen vector-quantized variational autoencoder (VQ-VAE).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Pre-contrast slice"] --> A["Prefix anchoring"]
    A -->|Training: fixed anchor| B["Compensatory<br/>re-quantization"]
    T["Ground-truth enhanced slice"] -->|Training only| B
    B -.->|Normalized supervision target| C["Time-conditioned<br/>suffix diffusion"]
    Q["Source slice and query time"] -->|Inference conditions| C
    A -->|Inference: fixed anchor| D["Addition and frozen decoding"]
    C -->|Inference: denormalized suffix| D
    D --> O["Synthetic enhanced slice"]
```

### Key Designs

**1. Prefix anchoring: test which scales are worth reusing**

The authors use the frozen VAR residual multi-scale VQ tokenizer. At each scale, the tokenizer projects the current residual onto that scale's grid, selects the nearest codebook vector at each location, and maps the selected vectors back to the common latent grid. It subtracts this contribution from the residual before processing the next scale. The decoder takes the sum of all contributions, not just the finest scale. A prefix here means the first few contributions in scale order, not a crop from a spatial partition of the MRI.

To identify candidates for reuse, the authors tokenize paired pre- and post-contrast images independently. At each scale, they average the cosine similarity of the selected codebook vectors at corresponding grid positions, then average across image pairs (Eq. 4). Similarity declines from coarse to fine in both cohorts, whereas frozen SD2.1 VAE features provide a nonmonotonic continuous reference. This comparison supports early scales as candidates but does not show that independently encoded prefixes are identical. K1–K4 is exactly the same across queries because inference always reuses the same pre-contrast anchor.

**2. Compensatory re-quantization: construct a new target suffix for the fixed anchor**

During training, the method first subtracts the pre-contrast K1–K4 contribution from the continuous latent of the real enhanced slice, then re-quantizes the remainder sequentially from K5 through K10. The subtraction starts from the target encoder output rather than the native discrete suffix; each later scale sees the residual left by the preceding step under the new anchor. The training target therefore neither copies the native post-contrast code indices nor subtracts the two slices in pixel space.

To compare anchor lengths, the authors recompute the suffix with the real enhanced target for each length and compare against native VQ reconstruction. This oracle analysis excludes diffusion prediction error. At K4, the suffix indices change substantially yet reconstruction stays close to the native path; the reconstruction loss increases noticeably at K5. The paper also swaps in an anchor from another subject and tests decoder responses to a 5% change in suffix magnitude. The latter takes the pixelwise absolute output difference before and after scaling. Response maps are independently normalized, so they show where outputs respond, not how their magnitudes compare across maps or whether the suffix contains only enhancement information.

**3. Time-conditioned suffix diffusion: predict an aggregate correction rather than discrete indices scale by scale**

The sum of the re-quantized K5–K10 contributions is normalized using channel means and standard deviations computed from augmented training targets. The suffix is a continuous latent tensor: discrete quantization constructs the supervision, but inference does not predict tokens scale by scale. The denoiser receives embeddings of both the diffusion step and acquisition time. The second training stage adds a ControlNet conditioned on the full pre-contrast slice, which injects multi-scale residuals into the denoiser. The source thus enters through two complementary paths: the coarse anchor fixes the component reused directly, while image conditioning can use source detail beyond the anchor to estimate compensation.

Let $A_4(x^0)$ be the sum of the first four scale contributions from the pre-contrast slice, $\hat Y^t$ the normalized suffix sampled at query time $t$, $\mu$ and $\sigma$ the channel statistics of the training targets, and $D_\psi$ the frozen decoder. The synthesis in Eq. 12 is:

$$
\hat x^t = D_\psi\bigl(A_4(x^0) + \sigma \odot \hat Y^t + \mu\bigr).
$$

The fixed term is the anchor in latent-space addition, not a set of fixed output pixels. The suffix can still change background appearance through nonlinear decoding. Each query conditions on the same pre-contrast image, without feeding back the last generated phase or imposing an explicit cross-phase trajectory loss.

### A Worked Example

Consider early and late queries for one subject. The model computes K1–K4 once from the pre-contrast slice. Training uses the early and late ground-truth slices separately, subtracting the same anchor from each before re-quantization yields two supervision suffixes. At inference neither ground-truth slice is available. The denoising diffusion implicit model (DDIM) samples separately at the two query times, and each sampled suffix is added to the same anchor for decoding. Early and late are two conditional queries, not recurrent steps.

### Loss & Training

Both training stages use squared error on the diffusion velocity target. The training noise also includes an independent standard Gaussian perturbation scaled by 0.05. The first stage trains a time-conditioned denoiser without image control, selects weights on the validation set, and freezes them. The second initializes the encoder side of ControlNet from shape-compatible denoiser weights and injects features through zero-initialized projections, updating only the control branch. Training uses 1,000 diffusion steps and inference uses 200 DDIM steps; neither is an acquisition time.

The implementation replicates 256 × 256 slices across three channels. The VQ codebook contains 4,096 entries across a tokenizer with ten residual scales, and the common latent tensor is 32 × 16 × 16. The two AdamW stages train for 60 / 100 epochs with learning rates $5\times10^{-5}$ / $2.5\times10^{-5}$ and batch sizes 64 / 32, respectively.

## Key Experimental Results

### Main Results

Duke uses 842 / 50 / 30 patients for training, validation, and testing, with 72,249 / 4,852 / 3,447 paired slices, respectively. The predefined I-SPY2 test set is used only for external evaluation and has 99 patients and 7,612 paired slices, with 3,806 pairs per early and late phase. Both cohorts assume known lesion locations for cropping and pair images on the native acquisition grid without additional motion registration. I-SPY2 tumor masks establish the crop but are not given to the model. Duke uses patient acquisition metadata; I-SPY2 lacks patient-level timestamps and uses the phase-index difference relative to pre-contrast multiplied by 90 seconds, the midpoint of the protocol's 80–100-second interval.

The table is based on the paper's Table 1. The reference is the best competing method for each metric, and the difference is ours minus that reference.

| Dataset | Metric | Ours | Best baseline | Difference |
|---|---|---:|---|---:|
| Duke | MAE ↓ | 0.034 | 0.042 (MRI-CEKWorld / ImageFlowNet) | -0.008 |
| Duke | RMSE ↓ | 0.062 | 0.068 (ImageFlowNet) | -0.006 |
| Duke | PSNR ↑ | 24.480 dB | 24.713 dB (ImageFlowNet) | -0.233 dB |
| Duke | SSIM ↑ | 0.664 | 0.614 (ImageFlowNet) | +0.050 |
| Duke | LPIPS ↓ | 0.170 | 0.176 (MRI-CEKWorld) | -0.006 |
| I-SPY2 | MAE ↓ | 0.052 | 0.058 (MRI-CEKWorld) | -0.006 |
| I-SPY2 | RMSE ↓ | 0.081 | 0.084 (ImageFlowNet) | -0.003 |
| I-SPY2 | PSNR ↑ | 22.269 dB | 22.231 dB (ImageFlowNet) | +0.038 dB |
| I-SPY2 | SSIM ↑ | 0.632 | 0.561 (T2I-Adapter) | +0.071 |
| I-SPY2 | LPIPS ↓ | 0.234 | 0.370 (MRI-CEKWorld) | -0.136 |

### Ablation Study

Held-out Duke test set with K4 fixed (Table 2 in the paper).

| Config | PSNR ↑ | SSIM ↑ | Note |
|---|---:|---:|---|
| Full model | 24.480 dB | 0.664 | Re-quantization, continuous time, no text |
| Without re-quantization | 23.986 dB | 0.651 | Drops of 0.494 dB / 0.013 from full model |
| Discrete phase labels | 24.094 dB | 0.662 | Replaces continuous time; drops of 0.386 dB / 0.002 |
| With CLIP text | 24.475 dB | 0.664 | Retains continuous time; no observed gain |

### Key Findings

- On the Duke test set, the method reaches 0.664 SSIM, but its PSNR is 0.233 dB below ImageFlowNet. It leads the evaluated baselines on all five I-SPY2 metrics without adaptation.
- In the Fig. 2(b) oracle, suffix-token index agreement drops from 96.4% to 10.6% on Duke and from 74.9% to 13.8% on I-SPY2 between K1 and K4. Relative to native VQ reconstruction, the K4 PSNR losses are 0.012 / 0.070 dB; the K5 losses are 0.084 / 0.398 dB. Recovering appearance does not require recovering the same sequence of indices.
- Fig. 6 is a separate boundary sweep on the Duke validation set and should not be pooled with the Fig. 2(b) oracle numbers or the Table 2 test results. The text reports that K4 improves over full-latent prediction (K0) by 0.318 dB PSNR and 0.017 SSIM. The same discussion separately reports that the oracle gap goes from -0.009 dB at K4 to -0.079 dB at K5.

## Highlights & Insights

- Giving the fixed anchor access to the true target before measuring decoder loss separates representation capacity from generation error. If even the oracle cannot compensate, more diffusion steps do not remove the loss caused by that representation allocation.
- Cross-phase similarity screens candidates, while target reconstruction tests whether they can be reused. This division explains the boundary better than setting a cosine-similarity threshold directly and could transfer to other synthesis problems with paired observations.

## Limitations & Future Work

- K4 is a working boundary for the chosen tokenizer, data, and spatial correspondence. With more substantial motion, both coarse-scale similarity and direct reuse require new checks. A follow-up could measure oracle reconstruction gaps across registration quality and compare fixed with adaptive boundaries.
- The model synthesizes 2D slices independently, so slice metrics do not establish volumetric or temporal consistency. There is only one external cohort, with lesion-informed crops and protocol-derived time proxies. These results do not establish recovery of individual enhancement kinetics or justify diagnosis or replacement of real acquisitions.
- This note relies on the cached main text and captions; it does not independently inspect image pixels, appendices, or reproduction results. The localized response in Fig. 2(c) is an observation about the displayed examples only.

## Related Work & Insights

- **vs ResDCE-diff**: Both avoid directly fitting the full target, but this paper changes the definition of the residual: it fixes a source prefix in multi-scale VQ latent space and recomputes a suffix for it, rather than subtracting two dense images.
- **vs MRI-CEKWorld**: MRI-CEKWorld regularizes complete latent states with patient-specific templates and trajectory constraints; this paper instead reuses the source prefix unchanged. A suffix trajectory constraint could complement fixed anchoring, but the paper does not test that combination.
- **vs VAR**: The method borrows VAR's residual quantization hierarchy to decide which contributions to inherit; it does not generate the whole token pyramid through next-scale autoregression.

## Rating

- Novelty: 4/5. The contribution connects empirical cross-phase analysis to an anchor-compatible supervision target.
- Experimental Thoroughness: 4/5. It includes internal, external, and mechanism comparisons, but uses proxy external times and does not evaluate volumetric consistency.
- Writing Quality: 4/5. Training and inference are clearly separated; the two oracle analyses need to be read with their captions.
- Value: 4/5. It gives imaging synthesis research a way to test whether a source representation can be inherited unchanged.
