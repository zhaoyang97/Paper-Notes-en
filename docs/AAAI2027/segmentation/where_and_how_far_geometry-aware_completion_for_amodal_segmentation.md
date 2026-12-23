---
title: >-
  [Paper Note] Where and How Far: Geometry-Aware Completion for Amodal Segmentation
description: >-
  [AAAI 2027][Segmentation][Amodal Segmentation] GEODE uses joint shape and appearance completion and predicts visible-contour attachment sites to recover occluded object masks.
tags:
  - AAAI 2027
  - Segmentation
  - Amodal Segmentation
  - Signed Distance Fields
  - Occlusion Completion
content_hash: 511bf1e4cfa06635
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/segmentation/where_and_how_far_geometry-aware_completion_for_amodal_segmentation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/segmentation/where_and_how_far_geometry-aware_completion_for_amodal_segmentation/) for clean math rendering, diagrams, and cross-venue search.

# Where and How Far: Geometry-Aware Completion for Amodal Segmentation

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.01731](https://arxiv.org/abs/2612.01731)  
**Area**: Segmentation  
**Keywords**: amodal segmentation, occlusion completion, signed distance fields, positive boundaries, latent diffusion  
**Web**: [https://en.papernotes.org/AAAI2027/segmentation/where_and_how_far_geometry-aware_completion_for_amodal_segmentation/](https://en.papernotes.org/AAAI2027/segmentation/where_and_how_far_geometry-aware_completion_for_amodal_segmentation/)  

## TL;DR

GEODE jointly generates 2D shape and appearance to estimate how far an object extends and uses a positive-boundary map to identify where it extends; without COCO-A annotations, GEODE-Comp improves invisible mIoU on KINS by 14.75 percentage points over pix2gestalt in the same setting.

## Background & Motivation

Amodal segmentation takes an image and a target's visible mask and recovers the pixels hidden by occlusion. Several complete shapes can share the same visible contour, and hidden regions in real images are difficult to annotate. Pix2gestalt trains a diffusion model on synthetic occlusions, completes the object's RGB appearance, and extracts a mask from that image. This reduces the need for real annotations but makes the segmentation depend directly on the generated silhouette: a seamless texture transition does not imply the right position or extent.

On COCO-A, the authors find that only 45.0% of the visible contour lies near an invisible region on average. Even at these locations, the nearest distance to the complete contour varies: the median is 11 pixels and the 90th percentile is 55 pixels. Expanding along the entire contour can therefore start in the wrong place; expanding a fixed distance from the right place can still overshoot or fall short.

**Core idea: generate a global proposal with an explicit complete shape, then use relative-depth cues to find where the hidden region meets the visible contour, allowing both types of evidence to inform the final mask.**

## Method

### Overall Architecture

The model takes an RGB image and the visible mask of a specified instance and returns a complete binary mask in the image plane. Joint shape–appearance completion samples a global proposal; positive-boundary prediction extracts local attachment cues from the same input; boundary-guided decoding combines both with the observed input to predict the complete mask directly. Positive-boundary prediction does not depend on the proposal. The completion-only GEODE-Comp instead extracts its mask from non-white pixels in the generated RGB image and bypasses the other two components.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
  I["Image and visible mask"] --> C["Joint shape–appearance<br/>completion"]
  I --> B["Positive-boundary prediction"]
  C -->|RGB and shape latents| D["Boundary-guided decoding"]
  B -->|Positive-boundary probabilities| D
  I -->|Image latent and visible mask| D
  D --> M["Complete 2D mask"]
  C -->|GEODE-Comp only| T["Mask by RGB thresholding"]
```

Solid arrows show inference data flow. Complete shapes and positive-boundary labels supervise their respective modules during training; neither is a test input.

### Key Designs

**1. Joint shape–appearance completion: encode the complete contour with continuous distances**

A signed distance field (SDF) augments the RGB latent. The distance is measured to the object's complete contour in the 2D image; the sign distinguishes inside from outside and is unrelated to camera depth. The training target is formed by computing the field from the complete mask, applying 8-fold average pooling to reach $32\times32$, scaling it by $\gamma=4$, and concatenating it with the four-channel RGB latent of the complete object. A pooled binary mask saturates when an entire cell is inside the object; a continuous field can still distinguish a cell near the edge from one deeper inside. The diagnostic in §3.2 compares how well three compressed representations retain local extent near the positive boundary, using ridge regression to read it out from RGB and evaluating the binary and SDF states directly.

Both parts of the joint state are noised during training and denoised by a shared U-Net. The spatial conditions come from variational autoencoder (VAE) encodings of the occluded image and visible mask; a frozen CLIP image encoder provides the global condition. At each step, the shape head computes its features first. These features predict shape noise and also supply scale residuals and shifts through feature-wise linear modulation (FiLM), which modulates shared features before RGB noise prediction. Shape and appearance thus have separate states and output heads, but the appearance estimate changes with the evolving shape. Inference samples both latents jointly from Gaussian noise and passes shape estimates between steps through shape self-conditioning. The SDF is not itself the final mask.

**2. Positive-boundary prediction: find the contour segments where the target continues behind an occluder**

Let $m_v$ be the visible mask and $m_a$ the complete mask. The invisible region is their set difference. At $256\times256$ resolution, the intersection of the visible contour and the invisible region dilated by 4 pixels defines the positive-boundary labels:

$$
b^+=\partial m_v\cap\operatorname{Dilate}(m_a\setminus m_v,4).
$$

These labels mark attachment sites but do not say how far to extend each one. The predictor combines frozen intermediate features from Depth Anything 3 (DA3) with the original image and the visible mask to produce a target-specific positive-boundary probability map. Depth features can carry front-to-back cues even when the target and occluder share a similar color, but mapping those cues to positive contour segments still requires COCO-A supervision. Intermediate features outperform the explicit depth descriptor, suggesting the latter loses information useful for this task.

**3. Boundary-guided decoding: align the global proposal to the visible contour**

The decoder uses bilinear alignment for the sampled RGB latent, shape latent, and input-image latent and concatenates them with the visible mask and predicted positive-boundary map, for 11 channels in total. The input-image latent preserves observed details that generation may change. The visible mask identifies the target, the joint proposal indicates its global extent, and the positive-boundary map indicates where continuation behind an occluder is most likely.

The segmentation U-Net directly predicts the complete instance mask on the image plane. It neither dilates the positive boundary by a fixed distance nor binarizes the shape channel into the final result. It thresholds probabilities at 0.5. The paper does not impose a hard union of the visible mask and a predicted invisible region, so the visible mask is an explicit input rather than a guarantee built into the output formula.

### A Worked Example

Consider a car partly hidden by a roadside pole (an illustrative example). The completion module may propose a full car body spanning the pole, but its left edge may also be too broad. If the boundary predictor assigns high probability to the visible contour near the pole and low probability to the car's outer edge, the decoder has evidence for aligning the proposed body with the attachment site rather than expanding the whole silhouette. The high-probability boundary does not itself tell the decoder how far the body extends behind the pole; that evidence comes from the proposal.

### Loss & Training

The pretrained image-conditioned latent diffusion model is adapted for 10 epochs on 837,000 synthetic occluded/complete image pairs from pix2gestalt, at a learning rate of $10^{-5}$ with 100 linear warm-up steps. Both heads fit noise via mean squared error. The shape branch also uses the clean shape estimated from the current step to compute an auxiliary Dice and binary cross-entropy (BCE) term, with BCE weighted by 0.5. The cumulative signal coefficient $\bar\alpha_t$ weakens this constraint at high noise. In the notation of Eq. (4), the objective is:

$$
\mathcal L_{\mathrm{comp}}=\mathcal L_{\mathrm{rgb}}+\lambda_s\mathcal L_{\mathrm{shape}}+\lambda_a\bar\alpha_t\mathcal L_{\mathrm{aux}},\qquad \lambda_s=1,\quad\lambda_a=0.5.
$$

During completion training, a detached one-step shape estimate is fed back to the U-Net with probability 0.5. The boundary predictor is trained separately on COCO-A with class-balanced BCE and soft Dice inside a narrow band around the visible contour. For segmentation adaptation, the completion model and boundary predictor are frozen. Only the decoder is trained on COCO-A, using weighted BCE and soft Dice (coefficient 1) for 25 epochs at a learning rate of $10^{-4}$ with warm-up followed by cosine decay.

Training and evaluation both construct decoder proposals using 8 deterministic DDIM steps ($\eta=0$, guidance scale 3), so the decoder adapts to sampled proposals rather than clean ground-truth latents. The implementation also reports drawing 3 samples at test time, aggregating by per-pixel majority vote, and using exponential moving average (EMA) weights. Determinism applies to the trajectory given its initial noise, not to all samples being identical.

## Key Experimental Results

### Main Results

Table 1 reports results on COCO-A, BSDS-A, and KINS. COCO-A contains 5,000 images with a 2,500/1,250/1,250 train/validation/test split. Only the test splits of the other datasets are used, with 200 and 7,517 images respectively. The reported mIoU divides the sum of instance intersection areas by the sum of union areas rather than taking the arithmetic mean of per-instance IoUs. Invisible mIoU applies the same aggregation after subtracting the given visible mask from both predictions and ground truth. Each cell below gives amodal/invisible mIoU (%).

| Setting | Method | COCO-A | BSDS-A | KINS |
|---|---|---|---|---|
| Zero-shot | pix2gestalt | 81.75 / 52.22 | 82.42 / 55.97 | 74.08 / 22.62 |
| Zero-shot | GEODE-Comp | 83.93 / 54.98 | 84.24 / 56.08 | 75.91 / 37.37 |
| Non-zero-shot | SDAmodal | 90.73 / 71.65 | 88.09 / 66.05 | 91.61 / 47.00 |
| Non-zero-shot | SAMBA (authors' reproduction) | 84.92 / 57.80 | 79.61 / 56.00 | 84.34 / 50.71 |
| Non-zero-shot | GEODE (COCO-A adaptation only) | 91.99 / 73.40 | 89.50 / 68.86 | 88.77 / 49.70 |

After COCO-A adaptation, GEODE reaches 73.40% and 68.86% invisible mIoU on COCO-A and unseen BSDS-A, respectively, exceeding SDAmodal by 1.75 and 2.81 percentage points. It does not lead across both KINS metrics: its amodal score trails SDAmodal, and its invisible score trails SAMBA. Zero-shot GEODE-Comp uses no amodal annotations from these downstream datasets, but it does train on synthetic pairs.

### Ablation Study

The first five rows are from Table 2, and the last is a separate comparison in §5.3. All results are on COCO-A. The first two rows use RGB thresholding; the others use a learned decoder.

| Config | Amodal mIoU (%) | Invisible mIoU (%) |
|---|---:|---:|
| RGB completion baseline | 81.75 | 52.22 |
| Completion with SDF branch | 83.93 | 54.98 |
| RGB completion with decoder | 85.03 | 57.68 |
| RGB and SDF completion with decoder | 86.29 | 59.19 |
| Full GEODE: add predicted positive boundary | 91.99 | 73.40 |
| Remove generative proposal, retain decoder and positive boundary | 85.92 | 67.03 |

### Key Findings

- Adding the predicted positive boundary on top of SDF and the decoder raises amodal/invisible mIoU by 5.70/14.21 percentage points. Retaining the boundary but removing the generative proposal costs 6.07/6.37 points relative to the full system. The boundary locates where to attach the completion but does not capture all the extent information.
- At a 2-pixel tolerance, positive-boundary F1 on COCO-A is 0.776 for the image and visible mask alone, 0.852 with the explicit DA3 depth descriptor, and 0.878 with DA3 intermediate features. In a separate comparison, supplying the decoder with the predicted positive boundary instead of raw DA3 features improves amodal/invisible mIoU by 0.40/2.91 points. The former compares features for boundary prediction; the latter compares interfaces for mask decoding.
- The cached main text does not include the supplement. The full tolerance-matching definition, numerical extent-readout diagnostics, and broader geometry-feature comparisons could not be verified.

## Highlights & Insights

- Evaluate where a completion attaches and where it stops separately. An invisible region can attach to the right part of the visible contour and still overshoot. Checking both errors is more diagnostic than looking at complete-mask overlap alone.
- The continuous field is useful because it retains contour distance after pooling, not because it adds a 3D representation. Other 2D tasks with a low-resolution shape prior can test whether binary occupancy or continuous boundary distance better preserves the information they need.

## Limitations & Future Work

- The authors note that adaptation can fit geometry priors to the source distribution and limit cross-domain transfer. Full GEODE does not lead on both metrics in KINS, so COCO-A gains should not be extrapolated to all occlusion settings.
- The target's visible mask is assumed to be available. The main text does not systematically measure how errors or omissions in that mask affect boundary prediction and segmentation. A follow-up could stratify evaluation by visible-mask quality and inspect consistency across proposals instead of returning only the voted shape.
- Hidden regions can admit several plausible solutions. The authors suggest using temporal continuity in video. A follow-up could check whether newly exposed contours at different times can distinguish completions that look equally plausible in a single frame.

## Related Work & Insights

- **vs pix2gestalt**: Both approaches can extract masks from completed RGB. GEODE-Comp explicitly learns a 2D shape during generation, while full GEODE lets the decoder correct that proposal using observations and boundary cues rather than taking the thresholded mask as final.
- **vs SDAmodal**: SDAmodal uses pretrained diffusion features to predict masks. GEODE jointly samples explicit shape and appearance and conditions the decoder on a target-specific positive-boundary map. KINS shows that this interface does not confer a uniform advantage across domains.

## Rating

- Novelty: 4/5. The shape latent and positive boundary address distinct completion errors.
- Experimental Thoroughness: 4/5. The three datasets and decoder-interface ablations are informative, though the full model's cross-domain advantage is limited.
- Writing Quality: 4/5. The motivating analysis links directly to the design, but some diagnostic details require the supplement.
- Value: 4/5. The method provides an interpretable geometry interface for 2D amodal segmentation with a given visible mask.
