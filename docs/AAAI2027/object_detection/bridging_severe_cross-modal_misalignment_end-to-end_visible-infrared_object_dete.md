---
title: >-
  [Paper Note] Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration
description: >-
  [AAAI2027][Object Detection][Affine Registration] JFRDet registers infrared features to the visible reference before fusion and reaches 69.7% mAP50 on the DVMA vehicle detection benchmark.
tags:
  - AAAI2027
  - Object Detection
  - Visible-Infrared Detection
  - Affine Registration
  - Oriented Bounding Boxes
content_hash: abb8ec6213c2508d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/object_detection/bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/object_detection/bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete/) for clean math rendering, diagrams, and cross-venue search.

# Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.10680](https://arxiv.org/abs/2608.10680)  
**Area**: Object Detection  
**Keywords**: visible–infrared detection, affine registration, oriented bounding boxes, illumination-guided fusion  
**Web**: [https://en.papernotes.org/AAAI2027/object_detection/bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete/](https://en.papernotes.org/AAAI2027/object_detection/bridging_severe_cross-modal_misalignment_end-to-end_visible-infrared_object_dete/)  

## TL;DR

JFRDet explicitly registers infrared features to the visible coordinate frame before fusing the two streams according to illumination, reaching 69.7% mAP50 on DVMA, a vehicle detection benchmark with simulated large cross-modal misalignment.

## Background & Motivation

Visible images provide texture, while infrared images can still give useful object responses in low light. But direct fusion makes sense only if both responses refer to the same location. Rotation and scaling between camera images produce offsets that vary across the scene. In a dense vehicle scene, the same grid location can even refer to different vehicles in the two streams. Local deformable sampling can absorb small shifts, but it does not guarantee that a distant match falls inside its sampling neighborhood.

The degree of misalignment in the benchmark also matters. Figure 1 shows that most DroneVehicle offsets are 1–5 pixels; after backbone downsampling, many are smaller than a single feature cell. Fusion gains on a mildly misaligned benchmark therefore do not establish that the model has learned to find matches across large displacements. The paper treats severe geometric misalignment and poor visible-image quality as two distinct problems: first determine where the streams correspond, then decide which stream is more informative at those locations.

**Core Idea**: Use global matching and local refinement to fit one cross-modal affine transform for the entire infrared pyramid, fuse only after alignment, and limit how much unreliable registration can interfere with detector training.

## Method

### Overall Architecture

A dual-stream backbone separately encodes paired visible and infrared images. Cross-Modal Affine Alignment (CMAA) estimates a global infrared-to-visible transform from multiscale features; Illumination-Guided Complementary Fusion (IGCF) then fuses the aligned pyramids for an S2A-Net head that predicts oriented bounding boxes and classes. Alignment Quality-Consistency Gating (AQCG) adjusts the detection loss during training rather than filtering predictions at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["RGB–IR image pair"] --> B["Dual-stream feature pyramids"]
    B --> C["Cross-Modal<br/>Affine Alignment"]
    C -->|Registered IR features| D["Illumination-Guided<br/>Complementary Fusion"]
    B -->|Visible features| D
    D --> E["S2A-Net detection head"]
    E --> F["Oriented boxes and classes"]
    C -.->|Training only: alignment loss| G["Alignment Quality-<br/>Consistency Gating"]
    E -.->|Training only: detection loss| G
```

### Key Designs

**1. Cross-Modal Affine Alignment: find candidates globally and refine their coordinates locally**

CMAA does not start by searching a small window at the same location. It adds positional encoding to each stream's $1/16$-scale features and flattens them into tokens. Alternating self-attention adds within-stream context, while cross-attention builds correspondences across streams; the resulting tokens are compared using temperature-scaled similarities. Row-wise and column-wise softmax let each direction select its highest-confidence candidate and discard low-scoring matches independently. The final set is their union, not the set of mutual nearest neighbors. Global search at low resolution covers large displacements, while allowing multiple candidates for a point leaves some ambiguities for refinement. Padding and boundary tokens are masked out.

The model then uses the $1/16$, $1/8$, and $1/4$ features to refine each match, moving from $1\times1$ to $3\times3$ and then $5\times5$ windows. Attention passes context from each stage to the finer neighborhood. In the final window, the product of the row and column softmax scores identifies the highest-confidence local pair, which is kept if it passes the threshold. A lightweight regressor predicts a sub-grid coordinate correction for each modality. After mapping the matches back to image coordinates, confidence-weighted least squares fits an infrared-to-visible affine transform; the model falls back to the identity when fewer than 3 valid pairs remain or the transform is geometrically unreliable. If $S_l$ maps level $l$ coordinates to image coordinates, bilinear sampling at that level uses the following mapping to look up an infrared source location for each output location:

$$
\left(S_l^{-1}\bar T_{\mathrm{ir}\to\mathrm{rgb}}S_l\right)^{-1}.
$$

Here $\bar T_{\mathrm{ir}\to\mathrm{rgb}}$ is the homogeneous form of the image-level transform. The same transform is converted to the coordinate frames at $1/4$, $1/8$, $1/16$, and $1/32$; it is not refitted separately at each level. This keeps the geometry consistent across levels but limits correction to misalignment that one global affine transform can explain.

**2. Illumination-Guided Complementary Fusion: use local disagreement to guide fusion in low light**

Registration corrects location; it does not make both streams equally reliable. IGCF estimates overall illumination from the normalized mean pixel intensity of the visible image. A clipped relative shortfall below the illumination threshold grows as the scene gets darker and is zero under sufficient light. Each level first refines the two features with lightweight operations, then predicts a spatial gate from their local differences and scales it by the global darkness factor. Thus even when the scene as a whole is dark, visible refinements need not be suppressed equally everywhere.

Fusion retains both the original visible features and the registered infrared features, adding the gated visible refinement, the infrared refinement, and shared and complementary responses derived from elementwise products and absolute differences. The gate modulates the refinement branch rather than discarding all RGB information in dark images. These products and differences are meaningful only insofar as the two modalities refer to roughly the same spatial location. Infrared-related computations mask out locations beyond the valid region after warping.

**3. Alignment Quality-Consistency Gating: separate alignment error from gradient direction**

When registration is unreliable early in training, the detector sees a mixture of signals from different locations, and strong detection supervision can in turn interfere with alignment. AQCG constructs a quality proxy from an exponential moving average of the alignment loss and a reference loss stabilized after warm-up: the lower the average loss, the higher the quality after the exponential mapping. A hyperbolic tangent maps the difference from a quality threshold to a signed signal that indicates whether detection supervision should be weakened or strengthened. This is a smoothed training signal, not a calibrated per-image alignment confidence at inference time.

Error magnitude alone does not tell whether the objectives agree. AQCG also measures cosine similarity between the gradients of the two losses with respect to the same affine transform and combines that signal with the quality term to set the detection weight. The weight is detached during back-propagation; the total objective is the unchanged alignment loss plus the reweighted detection loss, not an on/off switch. The main text reports a weight range of $[0.5,2.0]$; the cached text has lost the superscript formatting, so the typeset equation is needed for the exact expression.

### A Worked Example

Consider a low-light vehicle image pair where a car's infrared response and visible response do not fall in the same local neighborhood. Coarse matching can find a distant candidate in the full-image $1/16$ features, and window refinement locates it more precisely. That match and the others together determine an affine transform, rather than moving the response for that car in isolation. After all four infrared feature levels have been resampled on the visible grid, fusion can treat the two responses as evidence about the same location. If they still disagree in a dark region, it can reduce the visible refinement; the detection head predicts the oriented box. This example illustrates the mechanism rather than a reported per-image measurement.

### Loss & Training

DVMA center-crops the visible image from DroneVehicle and introduces affine perturbations to the infrared image: rotations with magnitudes of $15^\circ$–$30^\circ$ in either direction, independent horizontal and vertical scales in $[0.90,1.10]$, and translation. Only pairs whose valid regions have intersection over union (IoU) in $[0.70,0.80]$ are kept, separating substantial geometric misalignment from cases with almost no scene overlap. Recorded transforms generate bidirectional supervision at each feature scale. Discrete target positions supply match labels, continuous coordinates supply offset targets, and out-of-bounds locations do not contribute to the loss. This automatically generated ground truth is used in training, not supplied at test time.

Section 4.2 reports a common input resolution of $480\times384$, AdamW with an initial learning rate of $10^{-4}$ and weight decay of 0.05, and 12 training epochs. Detection labels originate from the more complete infrared annotations in the source dataset, while the feature reference in Section 3.2 is visible. The main text does not fully specify how box coordinates are converted between the two frames, so the annotation implementation cannot be inferred from the registration direction alone.

## Key Experimental Results

### Main Results

DVMA has 28,439 pairs across 5 vehicle classes, with 17,990 for training, 1,469 for validation, and 8,980 for testing. The 56,878 count in Table 1 refers to individual images. The comparison below is from Table 2. mAP50 averages class AP at an oriented-box IoU threshold of 0.50; mAP50:95 also averages over thresholds from 0.50 to 0.95 in increments of 0.05.

| DVMA method | Input | mAP50 (%) | mAP50:95 (%) |
|---|---|---:|---:|
| S2ANet | RGB | 50.8 | 25.6 |
| S2ANet | IR | 61.6 | 36.0 |
| C2Former + S2ANet | RGB + IR | 59.5 | 31.4 |
| DMM + S2ANet | RGB + IR | 66.7 | 35.1 |
| JFRDet | RGB + IR | 69.7 | 36.1 |

On DVMA, JFRDet reaches 69.7% mAP50, 3.0 percentage points above DMM + S2ANet, the strongest dual-modal baseline in Table 2. Its mAP50:95, however, is only 0.1 percentage points above IR S2ANet, the strongest single-modal baseline.

### Ablation Study

| Config (paper Table 3) | mAP50 (%) | mAP50:95 (%) | Note |
|---|---:|---:|---|
| Direct fusion baseline | 66.0 | 34.3 | No explicit registration |
| CMAA | 67.3 | 34.4 | Align before fusion |
| CMAA + IGCF | 68.0 | 34.8 | Adjust fusion according to illumination |
| CMAA + AQCG | 68.2 | 35.0 | Regulate detection supervision during training, without IGCF |
| CMAA + IGCF + AQCG | 69.7 | 36.1 | Full model |

### Key Findings

- Adding CMAA to direct fusion improves mAP50 by 1.3 percentage points. Removing IGCF or AQCG from the full model costs 1.5 or 1.7 percentage points, respectively. Table 3 has no row that drops only CMAA while retaining the other two, so it cannot rank all three contributions under the same conditions.
- At quality threshold $\theta=0.50$, Table 4 shows that gradient consistency adds 1.1 percentage points of mAP50 (69.7% vs. 68.6%). At that threshold the peak in Table 5 is at $\lambda_c=0.3$. These comparisons cover the tested configurations, not the best threshold for other datasets.
- In Table 2, Truck and Freight Car AP50 reach 66.7% and 55.4%, respectively, compared with 58.7% and 50.7% for the best baselines in those classes. Not every class leads: for Car, the best baseline reaches 90.2% versus 87.9% for JFRDet.

## Highlights & Insights

- One image-level transform constrains all four feature levels rather than letting each move independently. Compared with implicit local alignment, this makes the warped responses inspectable on their own and helps separate geometric issues from fusion issues.
- Illumination and cross-modal disagreement measure different things. Global illumination limits how strongly local disagreement can activate the gate, while disagreement determines where to modulate responses; this is more selective than weighting the entire stream from mean illumination alone.
- Synthetic perturbations serve as both a detection stress test and a source of dense correspondence supervision. Other paired-imaging benchmarks could use the same evaluation design but should report controlled perturbations separately from real sensor misalignment.

## Limitations & Future Work

- The evidence comes from DVMA, where affine misalignment is synthesized from nearly aligned images and the model itself assumes global affine geometry. Real parallax, local distortions, and asynchronous captures may not fit one transform; tests on real misaligned imagery could be stratified by scene overlap and misalignment type.
- The paper supports alignment benefits with detection AP and feature visualizations, but does not report correspondence errors, fallback frequency, or variation across training runs. In particular, the 0.1 percentage point margin over IR S2ANet on the stricter metric is not evidence of a stable gain in precise localization.
- This note covers the arXiv v2 main text and tables; supplementary material and implementation were not verified. The main text also does not quantify glare, local shadows, or backlighting as separate subsets. When the global mean conflates them, local illumination estimates or independent modality-quality estimates would be useful comparisons.

## Related Work & Insights

- **vs DMM**: With S2ANet, DMM is the strongest dual-modal comparison in Table 2. JFRDet explicitly applies a global affine resampling before fusion. The gap in Table 2 is between complete systems; Table 3 is the better place to examine the marginal contribution of registration.
- **vs CF-Deformable DETR**: The paper lists it as a deformable attention approach to weak misalignment. JFRDet instead broadens correspondence search before fitting global geometry from the resulting matches. Table 2 does not compare the two directly.

## Rating

- Novelty: 4/5. The contribution combines a shared affine transform with joint detector training rather than introducing a standalone matching or fusion operator.
- Experimental Thoroughness: 3/5. Single-modal comparisons, ablations, and gate sensitivity are reported, but real severe misalignment and registration errors are not evaluated.
- Writing Quality: 4/5. The pipeline and task scope are clear, but the box annotation coordinate conversion is underspecified.
- Value: 4/5. DVMA and the infrared-only comparison show why spatial correspondence should be checked before adding a second modality.
