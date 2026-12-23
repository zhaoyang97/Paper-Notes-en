---
title: >-
  [Paper Note] Scaling Event-Based Deblurring Supervision via Event-Guided Reblurring
description: >-
  [AAAI 2027][Image Restoration][Event Cameras] ReBlurED replaces source blurry frames with target-trained, event-conditioned samples to augment motion deblurring supervision.
tags:
  - AAAI 2027
  - Image Restoration
  - Event Cameras
  - Motion Deblurring
  - Conditional Diffusion
content_hash: b4500cc7965b6006
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_restoration/scaling_event-based_deblurring_supervision_via_event-guided_reblurring/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_restoration/scaling_event-based_deblurring_supervision_via_event-guided_reblurring/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Event-Based Deblurring Supervision via Event-Guided Reblurring

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10575](https://arxiv.org/abs/2612.10575)  
**Area**: Image Restoration  
**Keywords**: event cameras, motion deblurring, conditional diffusion, cross-domain reblurring, data augmentation  
**Web**: [https://en.papernotes.org/AAAI2027/image_restoration/scaling_event-based_deblurring_supervision_via_event-guided_reblurring/](https://en.papernotes.org/AAAI2027/image_restoration/scaling_event-based_deblurring_supervision_via_event-guided_reblurring/)  

## TL;DR

ReBlurED trains an event-conditioned diffusion model on real target triplets and replaces only the blurry frames in external triplets, beating direct real-source pooling by 0.17–0.59 dB across four cross-domain EFNet settings.

## Background & Motivation

A conventional camera integrates motion into a single blurry frame during exposure, whereas an event camera records pixel brightness changes asynchronously. These measurements provide temporal cues for recovering a sharp frame,
but acquiring real blurry frames, corresponding sharp frames, and synchronized events for supervised learning requires specialized hardware. Adding another dataset can diversify scenes, lighting, and motion,
yet also change sensor thresholds, exposure, and synchronization. Joint training can therefore yield little benefit or even hurt performance on a fixed target domain.

External sharp frames and events still provide useful content and motion cues. The challenge is to pair them with blurry frames that improve target-domain restoration.
RSBlur simulates exposure with a prescribed image-formation pipeline; ID-Blau estimates optical flow from RGB frames, which can be unreliable in low-texture regions.
The authors neither assume that camera parameters suffice to recreate target image formation nor try to convert source events into target-sensor events.
**Core idea: learn a conditional blur distribution from real target triplets, then keep the source sharp frames and events fixed while regenerating only the blurry observations to expand target-domain deblurring supervision.**

## Method

### Overall Architecture

ReBlurED first learns event-conditioned reblurring from real target triplets, then adds blur kernel guidance to model locally varying blur.
The trained generator performs cross-domain observation replacement, pairing source sharp frames and events with new blurry frames. The resulting triplets are combined with real target data to train a separate deblurring network.
At test time the deblurring network does not run the reblurring generator: it takes a target blurry frame and its events (the RGB baseline reads only the frame) and returns a restored sharp frame.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    T["Real target triplets"] --> A["Event-Conditioned<br/>Reblurring"]
    T --> B["Blur Kernel Guidance"]
    A -->|freeze backbone| B
    B -->|trained generator| C["Cross-Domain<br/>Observation Replacement"]
    S["Source sharp frames and events"] --> C
    C -->|generated triplets, training only| D["Deblurring network"]
    T -->|real training supervision| D
    I["Test blurry frame and events"] -->|inference input| D
    D -->|inference| O["Restored sharp frame"]
```

### Key Designs

**1. Event-Conditioned Reblurring: learn the range of target blur compatible with the same inputs**

In Stage 1 the diffusion target is a real target-domain blurry image $x_0$, not a sharp image. At each training step, noise is added to produce $x_t$,
which is concatenated along the channel dimension with the paired sharp image and event voxel grid before being passed to the denoising UNet. The supplement specifies 16 input channels:
3 each for the noisy and sharp images, plus 10 for events. The sharp input establishes scene appearance; the events record where and when brightness changes during exposure.
Events are not optical flow and cannot uniquely determine occlusions or camera processing. The model thus fits a target-domain conditional distribution rather than trying to recover one physical trajectory.

Noise prediction anchors the generator to real target blur: reverse sampling removes artificial diffusion noise, not the motion blur that should remain in the image.
Generation starts from noise and stays conditioned on the sharp image and events throughout; no real blurry frame is needed as an initial estimate.
When inputs are merely concatenated, the backbone must discover how to use local event activity on its own. Stage 2 imposes a structure on that interaction.

**2. Blur Kernel Guidance: separate local feature aggregation from residual modulation**

Stage 2 freezes the trained UNet and adds a parallel Blur Kernel Guidance (BKG) branch that reads the same concatenated inputs.
Local Kernel Aggregation (LKA) uses multiscale encoder features to predict spatially varying kernels. In parallel, the concatenated input is downsampled to each scale, projected, and unfolded into local neighborhoods.
The kernel at each position acts on its own neighborhood to form a residual at that scale. A static background and a rapidly moving edge therefore need not share the same aggregation weights.

Event-conditioned Blur Gating (EBG) uses an event-only encoder followed by Softplus to produce a nonnegative single-channel weight map. This map is resized to each scale, where it modulates the residual pixel by pixel and broadcasts across channels:

$$
r^\ell_{\mathrm{gated}} = r^\ell \odot \bigl(1 + \alpha^\ell w^\ell_{\mathrm{gate}}\bigr).
$$

The learned scalar $\alpha^\ell$ starts small, so the gate begins close to the identity. The modulated residuals are injected into the corresponding encoder and bottleneck blocks.
This design constrains information flow: local aggregation can use all inputs, but the weight map can only use events. It does not guarantee stronger amplification as event density increases,
nor can the hidden-space kernels and weights be interpreted as physical motion direction and magnitude, respectively.

**3. Cross-Domain Observation Replacement: preserve source content and events, resample only the blurry frame**

For a fixed target domain, a single trained generator accepts sharp frames and events from multiple sources without reading their blurry frames or retraining for each source.
The augmented data preserve the joint distribution of the source sharp frames and events; only the blur distribution conditional on those two inputs comes from the target-trained model.
This changes the suitability of the blurry observations without making the entire source dataset target-distributed. Shifts in source appearance and event statistics remain.

When longer or shorter streams are available around the same sharp frame, the method extracts different temporal windows, encodes each into the same 10 bins, and generates additional observations.
Supplementary Figure A5 compares $0.25\times$, $1.0\times$, and $2.0\times$ the original window length. Longer windows produce longer streaks in the examples,
but each variant uses its own event window: this changes the conditioning rather than simply increasing a blur radius in pixels. The ratios do not calibrate physical blur strength.

### Loss & Training

Both stages minimize squared Gaussian noise prediction error. Stage 1 optimizes the backbone, whereas Stage 2 uses the noise prediction with injected residuals to update only BKG (original equations 1 and 4).
Training uses $128\times128$ crops, AdamW, a $10^{-4}$ learning rate, 5,000 warmup steps, and an exponential moving average.
Stage 1 runs for 300,000 steps with batch size 64; Stage 2 runs for 100,000 steps with batch size 8. Training data are generated with 50 DDIM steps by default,
and each downstream deblurring model trains for 200,000 steps. Generation and restoration are optimized separately, with no restoration gradient sent back to the generator.

## Key Experimental Results

### Main Results

The cross-domain experiments use the full target training split to train the generator. Each setting compares directly pooling a given external dataset with replacing that dataset's blurry frames.
The values are target-test PSNR (dB) / SSIM from Table 5. The PSNR differences are relative to direct real-source pooling.

| Target ← Source | Target only | + Real source | + ReBlurED source | PSNR difference (dB) |
|---|---:|---:|---:|---:|
| REVD ← EventAid | 31.17 / 0.9143 | 31.09 / 0.9104 | 31.52 / 0.9169 | +0.43 |
| REVD ← EVRB | 31.17 / 0.9143 | 31.23 / 0.9116 | 31.40 / 0.9145 | +0.17 |
| EventAid ← REVD | 32.99 / 0.9259 | 33.00 / 0.9259 | 33.21 / 0.9269 | +0.21 |
| EventAid ← EVRB | 32.99 / 0.9259 | 33.02 / 0.9244 | 33.61 / 0.9270 | +0.59 |

Across all four cross-domain EFNet settings in Table 5, replacing only the source blurry frames improves both target-test PSNR and SSIM over direct real-source pooling.
The in-domain experiments instead split each dataset into disjoint target and auxiliary subsets. In Table 3, adding ReBlurED data gives X-Restormer, REDNet, EFNet, and MAT
average PSNR gains of 1.040, 1.495, 1.335, and 1.190 dB, respectively, across the two datasets relative to the target-only subsets.
All four backbones improve in PSNR and SSIM on both datasets, but this does not mean synthetic data generally beat an equal amount of added real in-domain data.

### Ablation Study

In Table 2, the generator is trained separately for each configuration, and EFNet is then trained on the resulting synthetic data. The metrics measure downstream restoration, not distortion in the synthesized images themselves.

| Generator configuration | PSNR (dB) | SSIM | Note |
|---|---:|---:|---|
| No events | 28.58 | 0.8781 | No event conditioning |
| Concatenated events | 30.95 | 0.9133 | Gains 2.37 dB over no events |
| Concatenated events + LKA | 31.04 | 0.9137 | Adds 0.09 dB |
| Concatenated events + LKA + EBG | 31.17 | 0.9151 | Adds 0.13 dB |

### Key Findings

- Event conditioning accounts for the largest incremental gain. In supplementary Table A3, replacing BKG with a ControlNet-style branch under the same training schedule yields 30.93 dB, close to Stage 1 alone at 30.95 dB and below BKG at 31.17 dB. The comparison does not independently control parameter count and injection locations.
- The REVD synthesis comparison uses withheld real blur frames from the auxiliary subset as its reference. ReBlurED's FID, KID, and LPIPS are 16.04, $2.51\times10^{-3}$, and 0.0850, respectively (Table 1), all lower than the evaluated RSBlur and ID-Blau. The first two compare feature distributions and the third measures perceptual distance; none measures motion trajectories.
- In the equal-sized REVD in-domain split, generating two instead of one observation per auxiliary sharp frame increases the EFNet training set from $2\times$ to $3\times$ and raises PSNR from 31.17 to 31.32 dB (Table 4). The real reference is available only at $2\times$, so this is not an equal-volume comparison with real data, and the same scaling curve was not tested across domains.

## Highlights & Insights

- Separating the conditions that can be reused from the observation that can be replaced makes the cross-domain comparison easier to interpret. Keeping source scenes and events fixed tests whether a different observation construction is more useful for the target task than the original source observations.
- Synthesis quality and restoration gains are checked separately. In supplementary Table A4, models trained on samples generated in 10 and 50 steps reach 31.16 and 31.17 dB, respectively, but the authors report more residual noise in synthesized images from the shorter schedule. The best setting for downstream accuracy need not be the best for visual quality.

## Limitations & Future Work

- Each target domain still requires synchronized real blurry frames, sharp frames, and events. Source events far from the target training distribution may not work well. The four cross-domain pairings use EFNet alone and do not establish gains for arbitrary sensors or restoration models.
- The gains may reflect regularization, changes in sample difficulty, or other blur statistics; they do not isolate a single image-formation factor. Qualitative figures are described from captions and text in the local extract rather than independently inspected.
- The 50-step sampler still adds cost when generating data in bulk. Future work could compare shorter schedules at a fixed training-set size and stratify source data by event noise to test whether gains concentrate on cleaner observations.

## Related Work & Insights

- **vs RSBlur**: RSBlur explicitly simulates exposure and camera processing, while ReBlurED learns blur from real target samples. Some RSBlur components were omitted because camera parameters were unavailable, so the results apply only to the evaluated implementation.
- **vs ID-Blau**: Both use diffusion for reblurring, but ID-Blau conditions on RGB-derived optical flow. ReBlurED uses paired events directly without first converting brightness changes into an explicit displacement field.
- **vs EvBS**: Both use events for blur synthesis. EvBS targets domain-adaptive deblurring, whereas the comparison here holds the external sharp frame and events fixed and replaces only the blurry observation. The direct comparison in supplementary Table A1 is limited to in-domain REVD.

## Rating

- Novelty: 4/5. The contribution lies in replacing training observations via target-domain reblurring, rather than introducing another restoration backbone.
- Experimental Thoroughness: 4/5. In-domain, cross-domain, ablation, and scaling comparisons are included, but cross-domain evaluation uses a single backbone.
- Writing Quality: 4/5. The paper distinguishes feature guidance, physical interpretation, and downstream gains.
- Value: 4/5. The method is reusable when synchronized events and sharp frames are already available but more real blur is difficult to collect.
