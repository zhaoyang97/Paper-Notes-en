---
title: >-
  [Paper Note] SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion
description: >-
  [AAAI 2027][Others][Remote-sensing image synthesis] SPoC selectively adjusts rotary position encoding and regional attention for large-canvas synthesis, improving three aggregate scores across six tested image sizes.
tags:
  - AAAI 2027
  - Others
  - Remote-sensing image synthesis
  - Resolution extrapolation
  - Rotary positional encoding
date: 2026-12-10
content_hash: 0f3f086e3312932f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/remote_sensing/spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/remote_sensing/spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi/) for clean math rendering, diagrams, and cross-venue search.

# SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.09512](https://arxiv.org/abs/2612.09512)  
**Code**: [https://github.com/WangyiHeng03/SPoC](https://github.com/WangyiHeng03/SPoC)  
**Area**: Remote Sensing  
**Keywords**: remote-sensing image synthesis, resolution extrapolation, rotary positional encoding, diffusion Transformer  
**Web**: [https://en.papernotes.org/AAAI2027/remote_sensing/spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi/](https://en.papernotes.org/AAAI2027/remote_sensing/spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi/)  

## TL;DR

SPoC selectively adjusts channel pairs in rotary positional encoding and regional attention during large-canvas denoising without updating model weights, achieving the highest CLIP, Aesthetic, and HPSv2 scores among the compared methods at all six sizes on the main prompt set.

## Background & Motivation

Synthesizing a fictional overhead image from text at a larger size is not simply a matter of adding detail: fine textures in shallow water must coexist with the broader shape of the lagoon. A diffusion Transformer (DiT) lets distant image tokens interact through self-attention, but larger canvases introduce more tokens and raise the cost of training at the new resolution. Direct inference with the pretrained model presents a different difficulty: a larger token grid produces relative offsets outside the training range, changing the phase relationships in rotary positional encoding (RoPE).

Coordinate compression or frequency rescaling can adjust the effective coordinate range, but rules based only on frequency or timestep do not distinguish channel pairs by their typical activity in query–key interactions. A single fictional image may contain a well-oriented shoreline and a wide expanse of nearly uniform water. Applying the same correction to both axes, or leaving the original attention mechanism to distribute weight among a growing number of keys, may serve neither region well. **Core Idea**: identify the positional channel pairs worth adjusting, then use regional structure emerging during denoising to control phase, axis-specific responses, and key/value contributions separately.

## Method

### Overall Architecture

Offline active-pair selection builds a fixed bank from reference runs of the frozen model. At inference time, tile routing estimates regional weights from image queries and keys in single-stream blocks; independently, frequency blending and regional axis gain adjust the selected pairs' RoPE frequencies and post-rotation queries and keys, respectively. These paths meet at attention. The inputs are a text prompt, initial noise, and the target canvas dimensions; the output is a synthetic image decoded from the resulting latent. The diagram includes neither training nor a low-resolution guidance branch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference runs"] --> B["Active-pair selection"]
    C["Image features in denoising block"] --> D["Tile routing"]
    C --> E["Frequency blending"]
    B -->|Fixed pair bank| E
    E --> F["Regional axis gain"]
    C -->|Regional activations| F
    D -->|Key and value weights in single-stream blocks only| G["Attention and subsequent denoising"]
    F -->|Spatial queries and keys in both block types| G
    G -->|Decode after final step| H["Synthetic remote-sensing image"]
```

### Key Designs

**1. Active-pair selection: use potential query–key interactions to decide what to adjust**

Each FLUX attention head allocates 56 RoPE channels to each of the height and width axes, giving 28 two-dimensional pairs per axis. The RoPE rotation preserves the vector norm, so the product of the query and key norms for a pair upper-bounds the absolute post-rotation dot product. Equation (1) averages that quantity over image-token traces at a reference resolution. It measures potential interaction magnitude, not actual phase alignment or the performance loss from removing a pair. Since raw magnitudes vary across axes and resolutions, the authors rank within each axis–resolution condition and then aggregate ranks, preventing larger numerical scales from dominating.

SPoC selects a fixed Top-10 bank from the frozen model's pre-rotation query and key traces, rather than reselecting pairs for each image using output scores. Figure 2 uses the bank selected on the main prompt set as a reference and compares exact Top-K membership across 48 conditions: four external prompt sources, six sizes, and two axes. Near-full banks can also look stable because few members remain available for replacement. The authors choose a compact bank and separately compare output scores across bank sizes in Table 5. Training-free does not mean calibration-free: the bank comes from reference runs, not from random initialization or automatic selection on each output.

**2. Tile routing: increase key and value contributions from relevant or heterogeneous regions**

This path does not use the active-pair bank. A larger canvas adds competing keys, and even a structurally rich tile may have a mean key that is not especially close to the global query. The tile score in Equation (7) adds two terms: the dot product of the head's mean normalized pre-rotation image query and the tile's mean key, scaled by the square root of the head dimension, and a root-mean key-variance term standardized within each sample and head. Here uncertainty is a proxy for variation within a tile, not model confidence.

Each head selects the highest-scoring tiles separately on fine and coarse grids, expanding them into token masks. Equations (8) and (9) sum the weighted mask contributions to obtain separate gains for keys and values. Key scaling changes the magnitude entering attention scores; value scaling changes the magnitude of the information aggregated. Neither is equivalent to multiplying attention probabilities by a common coefficient. Rectangular canvases use a delayed linear gate. Routing is confined to image keys and values in single-stream blocks to avoid biasing text–image alignment while it is still forming in double-stream blocks. All tokens remain in attention, so this is not a sparse attention speedup.

**3. Frequency blending: partially restore pretrained phase behavior for active pairs**

The base extrapolation schedule accommodates longer coordinate ranges, but using it unchanged can move active pairs away from pretrained phase behavior. Restoring pretrained frequencies outright would weaken extrapolation. Equation (2) applies bounded interpolation to selected pairs only: let $b=\alpha g_{\mathrm{res}}$; the blended frequency is $(1-b)\omega_{a,p}(t)+b\omega^0_p$, where $\omega_{a,p}(t)$ is the base frequency at denoising timestep $t$ for axis $a$ and pair $p$, and $\omega^0_p$ is the pretrained frequency. The resolution factor $g_{\mathrm{res}}$ is zero at the pretraining resolution and grows with the degree of extrapolation; $\alpha$ sets the maximum pullback strength.

Where methods such as YaRN use frequency bands to determine a correction rule, SPoC asks first whether a pair warrants additional correction. Unselected spatial pairs and text-related RoPE channels keep the base schedule. Frequency blending applies to both double- and single-stream blocks. It changes the frequency of the rotation angle rather than directly increasing a region's contribution to attention.

**4. Regional axis gain: distinguish height and width after rotation**

At each block, the method arranges the channel-wise mean absolute activation of image tokens into a two-dimensional map and pools it into a fixed regional grid. Sobel and Laplacian responses characterize anisotropy, orientation, detail, sharpness, and occupancy. Figure 4 shows that activations change from diffuse to locally structured at steps 3, 14, and 25. The method uses occupancy contrast to suppress modulation where structural cues are weak, and a temporal gate introduces the response gradually. The bank is split into 4 groups that share regional responses within each group. Pair 27 forms its own group: the detail- and sharpness-dependent magnitude is delayed, but the directional factor is not.

Equation (4) defines the signed orientation contrast as $\delta_r=\bar{\rho}_r\cos(2\theta_r)$. Low normalized anisotropy $\bar{\rho}_r$ makes the two axis responses nearly equal, while rotating the region's orientation $\theta_r$ by 90° reverses the sign. Equations (5) and (6) use this contrast to bias width and height in opposite directions, clip the gains, smooth across blocks with a separate exponential moving average per axis, and temper the result with an exponent. The same regional gain multiplies post-rotation queries and keys for a given region, axis, and group; unselected pairs are not modulated. This operation changes response magnitude, so even a region with a strong directional signal does not require another change to its RoPE frequency.

### A Worked Example

Consider a prompt for a fictional lagoon with curved shallows and a wide expanse of still water. Early in denoising, activations are diffuse, so regional axis gain does not immediately impose a common orientation on all regions. Frequency blending still applies to the fixed bank according to the given canvas size.

As the shoreline emerges, a clearly oriented region can receive different height and width gains; an isotropic water region receives nearly equal gains. Tile routing in single-stream blocks can emphasize key/value contributions from fine textures or a broader stretch of shoreline at different scales. Unselected water tokens still participate in attention. This example illustrates the mechanism; it is neither a reported single-sample measurement nor a reconstruction of a real location.

## Key Experimental Results

### Main Results

Table 1 uses SHARP's synthetic main prompt set. Triples below are CLIP / Aesthetic / HPSv2, with higher scores better. The best baseline is selected separately per metric and may therefore combine scores from different methods. CLIP reflects image–text matching, while Aesthetic and HPSv2 are proxies for appearance and preference; none directly verifies geographic realism. The default setup uses 50 denoising steps, a guidance scale of 3.5, and seed 42.

| Canvas | SPoC | Best baseline (per metric) | Absolute gain |
| --- | --- | --- | --- |
| 1536×1536 | 33.57 / 5.26 / 0.2721 | 33.14 / 5.16 / 0.2651 | +0.43 / +0.10 / +0.0070 |
| 2048×2048 | 33.27 / 5.29 / 0.2705 | 32.20 / 5.14 / 0.2638 | +1.07 / +0.15 / +0.0067 |
| 2560×2560 | 32.33 / 5.22 / 0.2605 | 32.07 / 5.12 / 0.2587 | +0.26 / +0.10 / +0.0018 |
| 2048×1536 | 33.28 / 5.13 / 0.2652 | 32.67 / 5.09 / 0.2591 | +0.61 / +0.04 / +0.0061 |
| 2560×1920 | 32.72 / 5.41 / 0.2625 | 31.93 / 5.19 / 0.2591 | +0.79 / +0.22 / +0.0034 |
| 3072×2048 | 32.21 / 5.23 / 0.2569 | 31.13 / 5.21 / 0.2567 | +1.08 / +0.02 / +0.0002 |

On the main prompt set at 3072×2048, SPoC scores 32.21 on CLIP versus the best baseline's 31.13, but leads the best HPSv2 baseline by only 0.0002. The authors' observation of larger gains under stronger extrapolation concerns primarily the comparison with SHARP; the lead over the best baseline per metric does not increase monotonically with canvas size.

### Ablation Study

Table 4 averages across six sizes on the main prompt set. The rows below retain the single-component variants, the complete configuration, and two combinations that illustrate different trade-offs.

| Config | CLIP | Aesthetic | HPSv2 |
| --- | ---: | ---: | ---: |
| SHARP | 31.55 | 5.09 | 0.2547 |
| Blend only | 32.24 | 5.21 | 0.2605 |
| Axis gain only | 32.31 | 5.08 | 0.2591 |
| Routing only | 31.93 | 5.15 | 0.2574 |
| Blend + axis gain | 32.87 | 5.22 | 0.2642 |
| Blend + routing | 32.36 | 5.27 | 0.2616 |
| Full configuration | 32.90 | 5.26 | 0.2646 |

Axis gain alone improves CLIP but slightly lowers Aesthetic. The full configuration has the highest CLIP and HPSv2 scores, but not the highest Aesthetic score, which goes to blending plus routing. The components complement each other across metrics; they do not each improve every score.

### Key Findings

- Larger banks are not necessarily better. In Table 5, averaged over 3072×2048 and 2560×2560, Top-10 reaches 32.43 CLIP, Top-22 reaches 31.70, and using all 28 pairs yields 30.77. A shared gain for both axes yields 31.90 CLIP, compared with 32.43 for separate axes. These two-size results should not be compared directly with the six-size averages in Table 4.
- At $\alpha=0.45$, frequency blending gives the best CLIP and HPSv2 in the strength sweep in Table 5; $\alpha=0.60$ yields a higher Aesthetic score, so the chosen strength represents a trade-off. The routing uncertainty weight is $\beta=0.5$ in the main configuration.
- Table 2 shows that adding SPoC to PI, NTK-aware, and YaRN improves all three averages over six sizes. In Table 3, averages for all four external prompt sources also improve over SHARP without source-specific retuning. The main comparisons remain within remote-sensing prompts and do not establish effectiveness in arbitrary image domains.

## Highlights & Insights

- Selecting pairs before adjusting their frequencies separates potential importance to an interaction from the choice of positional correction. The norm-based ranking is consequently more informative when paired with intervention experiments than when used as a standalone explanation of model behavior.
- Axis control and tile routing use structural cues at different levels: one changes spatial responses in selected channels, while the other changes regional key/value contributions. Their effects are not aligned on every metric, making separate scores more informative than a single composite rank.

## Limitations & Future Work

- The main text reports 7.0% runtime overhead and at most 2.05 MiB of additional peak allocated memory. The full coefficients, per-resolution timings, and offline bank-calibration costs are in the supplement. This note covers only the main text and does not verify those details or the multi-seed results.
- The authors report that in fictional scenes depicting the aftermath of a natural disaster, the method can over-preserve boundaries that should be disrupted. Controlled environmental scenes could help measure both whether requested continuous outlines are preserved and whether requested breaks actually appear.
- The three aggregate scores do not establish geographic or physical realism, and synthetic outputs cannot substitute for measured imagery. The authors report cross-model tests only on FLUX and Qwen; the same pair bank cannot be assumed to transfer directly to other architectures.

## Related Work & Insights

- **vs SHARP**: SHARP adjusts RoPE dynamically over denoising. SPoC can retain that base schedule while adding interventions on active channel pairs and regional attention. This lets the additional control be evaluated with the base schedule held fixed.
- **vs HiFlow**: HiFlow uses multistage, cross-scale sampling guidance. SPoC modifies attention within a single high-resolution denoising trajectory without requiring a separate low-resolution guide image. This does not remove the cost of high-resolution self-attention.

## Rating

- Novelty: 4/5; active-pair selection, axis-specific gain, and key/value routing serve distinct roles.
- Experimental Thoroughness: 4/5; the paper covers six sizes, external prompts, and ablations, but the main text relies primarily on aggregate proxy metrics.
- Writing Quality: 4/5; the framework and ablations correspond clearly, although some reproducibility details are delegated to the supplement.
- Value: 4/5; the method extends the resolution of frozen remote-sensing diffusion models without retraining.
