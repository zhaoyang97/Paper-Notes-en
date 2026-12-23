---
title: >-
  [Paper Note] ChangeFlow - Generative Remote Sensing Change Detection Using Latent Rectified Flow
description: >-
  [AAAI 2027][Image Generation][Remote Sensing Change Detection] ChangeFlow uses latent rectified flow to generate coherent change masks and reaches 80.4% mean F1 on four binary benchmarks.
tags:
  - AAAI 2027
  - Image Generation
  - Remote Sensing Change Detection
  - Rectified Flow
  - Latent Space
content_hash: 720cfec6d9987060
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/remote_sensing/changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/remote_sensing/changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f/) for clean math rendering, diagrams, and cross-venue search.

# ChangeFlow - Generative Remote Sensing Change Detection Using Latent Rectified Flow

**Conference**: AAAI 2027 (acceptance reported by the authors only; not independently verified)  
**arXiv**: [2605.15375](https://arxiv.org/abs/2605.15375)  
**Code**: [https://blaz-r.github.io/changeflow_cd](https://blaz-r.github.io/changeflow_cd)  
**Area**: Remote Sensing  
**Keywords**: remote sensing change detection, rectified flow, latent space, bi-temporal features, sampling-based ensembling  
**Web**: [https://en.papernotes.org/AAAI2027/remote_sensing/changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f/](https://en.papernotes.org/AAAI2027/remote_sensing/changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f/)  

## TL;DR

ChangeFlow conditions a latent rectified flow on two remote sensing images of the same area to generate an entire change mask, reaching 80.4% mean F1 across four binary benchmarks and 65.9 semantic change Fscd on SECOND.

## Background & Motivation

In cropland or land-cover mapping, change detection is not about finding where colors differ. It asks which locations in the two images correspond to changes as defined by the annotations. Existing methods can gather context across an image using convolution or attention, and methods such as ChangeDINO use strong pretrained features. But common discriminative objectives still penalize errors at individual pixels. Even though a prediction can draw on its neighbors, a single changed area may contain holes caused by missed detections, particularly where interior textures are less distinctive than the boundary.

Generating the entire mask directly turns the learning target from local pixel labels into a spatially structured output. Early efforts such as GCD-DDPM and SMDNet iterate in pixel space, and the former also relies on an auxiliary detector to guide generation. For a mask with few possible label values, the computational cost of a natural-image generation pipeline is hard to justify. The questions are whether the boundaries survive compression and whether a few sampling steps can recover useful region structure.

**Core Idea: First verify that a general-purpose image latent space preserves mask structure, then learn to transport noise to an entire change mask conditioned on bi-temporal feature differences.**

## Method

### Overall Architecture

ChangeFlow takes two images of the same area and outputs pixel-level change masks, not synthesized remote sensing imagery. The binary path uses Bi-temporal Difference Conditioning to guide Mask Latent Flow, then applies Multi-Sample Aggregation to obtain the final mask. The semantic path reuses the latent flow approach: the Paired Semantic Extension takes the output of a separate binary model and jointly predicts the before and after land-cover maps.

Solid arrows show inference dependencies, and dashed arrows show supervision available only during training. The semantic path also consumes the original images and shared encoder features, represented by the corresponding input nodes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Bi-temporal imagery"] --> B["Bi-temporal Difference<br/>Conditioning"]
    B --> C["Mask Latent Flow"]
    I["Gaussian noise"] --> C
    G["Ground-truth mask"] -.->|Latent supervision| C
    C --> D["Multi-Sample Aggregation"]
    D --> F["Binary change mask"]
    F --> E["Paired Semantic Extension"]
    A --> E
    B --> E
    H["Ground-truth maps and mask"] -.->|Training supervision| E
    E --> J["Before and after class maps"]
```

### Key Designs

**1. Bi-temporal Difference Conditioning: Compare the two feature maps explicitly**

The same DINOv3 ViT-L extracts final-layer spatial features $F_1,F_2$ from the two images. The class and register tokens are removed before the spatial grid is restored. The model applies LayerNorm across the feature channels at each spatial location, then takes the elementwise absolute difference. The order matters: normalization reduces sensitivity to feature scale, while the absolute value makes the condition unchanged when the two images are swapped, consistent with the direction-agnostic binary task.

$$
\Delta F=\left|\operatorname{LN}(F_1)-\operatorname{LN}(F_2)\right|.
$$

DINOv3 downsamples spatially by 16, whereas the variational autoencoder (VAE) downsamples by 8, so bicubic interpolation scales the difference grid up by a factor of 2. Once aligned, the features are concatenated with the current mask latent along the channel dimension. No additional learned fusion module is needed to find differences in the raw features. The difference operation itself has no learned parameters, but the encoder is fine-tuned and LayerNorm has learned scale parameters.

**2. Mask Latent Flow: Learn the velocity from noise to a full mask in a compact space**

The single-channel binary ground truth is repeated across three channels and encoded into the target $x_1$ by the frozen SD-XL VAE. For an input of $256\times256$, the VAE produces a $32\times32$ grid with 4 channels. Table 1 evaluates the representation by reconstructing ground-truth masks, not by detecting changes from imagery. Reconstruction F1 is at least 99.3% on all four datasets, suggesting that compression does not generally erase mask structure on these benchmarks.

At training time, Gaussian noise $x_0$ of the same shape is joined to the target by a straight line. The diffusion transformer (DiT) sees the interpolated state, the bi-temporal difference condition, and time $t$. It regresses the velocity given by the difference between the two endpoints. Supervision operates on the entire mask latent, without a per-pixel change classification head. Straight training paths do not guarantee that every learned inference trajectory is perfectly straight.

$$
 x_t=(1-t)x_0+t x_1,\qquad
 \mathcal{L}_{\mathrm{RF}}=\left\|(x_1-x_0)-v_{\mathrm{pred}}\right\|_2^2.
$$

At inference time, there is no ground-truth mask. Starting from a noise grid, the model repeatedly estimates the current velocity under the fixed image condition and accumulates updates using equally spaced Euler steps. Only then does the frozen VAE decoder restore the pixel grid. Changing the step count changes the integration resolution of the same velocity field without retraining.

**3. Multi-Sample Aggregation: Combine independent candidate masks into one output**

For the same image pair, the difference condition stays fixed, but drawing different initial noise gives different candidates. The default binary configuration integrates 5 noise starts for 5 steps each; the independent trajectories can be batched. Each trajectory is decoded separately and its RGB channels averaged. The resulting single-channel predictions are then averaged across samples. Appendix E.1 reports a continuous threshold of 0.3. Appendix B.2 describes the selected rule as requiring change support from at least 2 of 5 predictions, with threshold comparisons on the validation sets of SYSU, LEVIR, and CLCD only. That voting interpretation is not strictly equivalent for arbitrary continuous scores.

Step count and sample count are separate inference controls: the former adds serial updates along a trajectory, whereas the latter adds independent, batchable candidates. Aggregation requires no separately trained ensemble members, but its cost depends on how many trajectories the device can process in parallel.

**4. Paired Semantic Extension: Generate the before and after class maps jointly**

The binary condition deliberately removes temporal direction, but semantic change must distinguish what a location changed from and what it changed to. A palette converts the two semantic label maps into RGB images: no-change is white, and the other land-cover classes use well-separated colors. The same frozen VAE encodes both maps, and their latents are concatenated along the channel dimension to form a joint target. The starting state concatenates the two image latents and adds Gaussian noise. Image latents preserve the spatial correspondence to the labels, while noise still permits multiple samples.

The semantic model takes the two feature maps before differencing, the bi-temporal difference condition, and a binary change mask, so temporal direction is retained. It uses the ground-truth binary mask at training time and a separate binary ChangeFlow prediction at inference time. The same mask also gates the decoded output, assigning pixels outside the predicted region to no-change. RGB output is mapped to classes by nearest palette color, and semantic samples are combined by per-pixel majority vote. The binary mask restricts the search region, but its misses can propagate directly to the semantic output.

### Loss & Training

For the binary task, training time is sampled by applying a sigmoid to a standard Gaussian draw, emphasizing the middle of the trajectory where noise and signal have comparable weights. Inference still uses equally spaced steps. Semantic training puts more mass near the starting point, consistent with its image-informed initialization. Both paths learn to regress velocity without unrolling the sampling ensemble at training time.

The binary setup uses 300 epochs and batch size 32; the semantic setup uses 150 epochs and batch size 8. Both use Muon and cosine scheduling without restarts. Initial learning rates are $10^{-4}$ for the DiT and $5\times10^{-5}$ for the image encoder, while the VAE stays frozen. Binary image inputs are $256\times256$, with OSCD resized from $96\times96$ crops. SECOND uses $512\times512$ inputs.

## Key Experimental Results

### Main Results

Table 2 measures binary change detection using pixel-level F1 for the change class, with the mean taken across four datasets. SYSU covers several kinds of land-cover change, LEVIR focuses on buildings, CLCD focuses on cropland, and OSCD is a lower-resolution Sentinel-2 benchmark. Throughput follows the A100 protocol and includes all integration and aggregation for the default ChangeFlow configuration. It does not directly generalize to other hardware.

| Method | SYSU F1 (%) | LEVIR F1 (%) | CLCD F1 (%) | OSCD F1 (%) | Mean F1 (%) | Throughput (img/s) |
|---|---:|---:|---:|---:|---:|---:|
| GCD-DDPM | 64.5 | 80.7 | 46.9 | 7.0 | 49.8 | 0.02 |
| BTC | 82.4 | 91.5 | 80.9 | 54.3 | 77.3 | 32.4 |
| ChangeDINO (DINOv3) | 83.9 | 92.2 | 81.4 | 58.8 | 79.1 | 8.9 |
| ChangeFlow | 85.6 | 92.1 | 84.5 | 59.5 | 80.4 | 11.8 |

Across the four binary remote sensing benchmarks, ChangeFlow averages 80.4% F1, 1.3 percentage points above ChangeDINO, but trails it by 0.1 points on LEVIR. In the SECOND semantic evaluation in Table 3, ChangeFlow scores 73.9 mIoU, 25.3 SeK, and 65.9 Fscd, versus 73.8, 24.7, and 64.9 for TaCo. Fscd measures the quality of semantic predictions in changed regions, not merely whether change occurred.

### Ablation Study

Table 4 and supplementary Table 15 distinguish the objective, aggregation, and feature conditioning. F1 is averaged over the same four binary benchmarks. The discriminative control retains the architecture and parameter count but uses Dice loss on the decoded masks and runs single-step, single-sample inference. Its difference from the single-sample generative model is therefore not limited to the training loss.

| Config | Mean F1 (%) | Note |
|---|---:|---|
| Discriminative ChangeFlow | 79.3 | Dice supervision on decoded masks, single step and sample |
| Generative, no aggregation | 79.8 | 5 steps, 1 sample, 33.8 img/s |
| Generative, single-step aggregation | 80.3 | 1 step, 5 samples, 18.7 img/s |
| Complex conditioning | 79.6 | Learned convolutional fusion |
| No normalization | 76.8 | No LayerNorm before differencing |
| No absolute value | 72.7 | Signed difference |
| Full model | 80.4 | 5 steps, 5 samples, 11.8 img/s |

### Key Findings

- At 5 fixed steps, moving from one sample to 5 raises mean F1 by 0.6 percentage points. At 5 fixed samples, moving from 1 to 5 steps raises it by only 0.1 points. The throughput numbers follow supplementary Table 15; the associated prose in Appendix D.2 gives an ordering inconsistent with that table.
- Removing the absolute value is particularly costly on OSCD, where F1 falls from 59.5% to 35.6% (Table 4). For the semantic version, removing image-informed initialization has a larger effect: a pure-noise start lowers SECOND Fscd from 65.9 to 63.0 (supplementary Table 13).
- Figure 5 reports lower hole-count deviation and higher border F1. Hole counts include only background connected components that do not touch the image border and exceed 10 pixels in area, and are compared against the ground-truth counts. Border F1 is computed only within a 3-pixel-wide band around the ground-truth mask. Supplementary Table 6 also shows higher mean recall for ChangeFlow than for ChangeDINO (74.4% to 79.2%), but lower mean precision (85.2% to 81.7%).

## Highlights & Insights

- Evaluating label compression separately from detection is more diagnostic than showing final F1 alone. For other tasks with sparse land-cover labels, first test whether narrow boundaries survive a ground-truth round trip before deciding which errors reflect limitations of the flow model.
- Input exchange invariance in the binary task comes from the absolute difference. The semantic task retains temporal direction in the ordered features and image latents. Invariance can be applied only to the part of the signal where the output genuinely requires it.

## Limitations & Future Work

- Additional samples add inference compute, and the reported throughput depends on the A100 and compilation settings. For example, BTC has higher throughput in Table 2. A useful next test would compare extra steps with extra samples under fixed latency and memory budgets.
- The semantic evidence is limited to SECOND, and some baseline scores come from prior papers. The semantic model also depends on a separate binary model's mask. A land-cover dataset from another region could help measure how many semantic errors are caused by binary misses.
- Appendix C.3 still reports a difficult CLCD case with large missed regions. Spatial coherence is not semantic correctness, and the results do not establish that disagreement among candidates is calibrated uncertainty.

## Related Work & Insights

- **vs ChangeDINO**: Both use DINOv3, but ChangeDINO makes discriminative predictions, whereas ChangeFlow samples conditionally in the mask latent space. The shared type of image features makes the comparison informative, but parameter counts and inference compute are not matched.
- **vs GCD-DDPM**: Both generate the final change mask. GCD-DDPM uses pixel-space diffusion guided by an auxiliary detector, whereas ChangeFlow iterates in a compact latent space and conditions the binary model directly on feature differences.
- **vs SemFlow**: Both apply rectified flow to dense prediction, but the paper's attempt to adapt SemFlow to bi-temporal change detection yields only 60.4% mean F1. This supports task-specific design choices, not a judgment about SemFlow's original semantic segmentation performance.

## Rating

- Novelty: 4/5. Rectified flow is not new, but the combination of mask representations, bi-temporal differencing, and few-step multi-sample inference is useful for change detection.
- Experimental Thoroughness: 4/5. Five benchmarks and detailed binary ablations, but limited cross-dataset evidence for semantic change.
- Writing Quality: 4/5. The main pipeline and appendix complement each other, although some efficiency claims need to be cross-checked against the tables.
- Value: 4/5. Provides comparable accuracy and runtime evidence for structured mask generation on civilian remote sensing benchmarks.
