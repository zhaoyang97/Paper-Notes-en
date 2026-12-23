---
title: >-
  [Paper Note] Generative Refocusing: Flexible Defocus Control from a Single Image
description: >-
  [ICLR 2027][Image Restoration][Single-Image Refocusing] Two-stage FLUX-based refocusing framework decoupling defocus deblurring and controllable bokeh synthesis with hybrid synthetic-real supervision and custom aperture shapes.
tags:
  - ICLR 2027
  - Image Restoration
  - Single-Image Refocusing
  - Defocus Deblurring
  - Bokeh Synthesis
date: 2026-12-19
content_hash: 990382540f02b1e4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/) for clean math rendering, diagrams, and cross-venue search.

# Generative Refocusing: Flexible Defocus Control from a Single Image

**Conference**: ICLR 2027  
**arXiv**: [2512.16923](https://arxiv.org/abs/2512.16923)  
**OpenReview**: [https://openreview.net/forum?id=zEc0veD3LJ](https://openreview.net/forum?id=zEc0veD3LJ)  
**Paper**: [Project Page](https://generative-refocusing.github.io/)  
**Area**: Image Restoration  
**Keywords**: Single-Image Refocusing, Defocus Deblurring, Bokeh Synthesis, Diffusion Models, Aperture Shape Control  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/](https://en.papernotes.org/ICLR2027/image_restoration/generative_refocusing_flexible_defocus_control_from_a_single_image/)  

## TL;DR
This paper introduces Generative Refocusing (GenRefocus), a two-stage FLUX-based diffusion framework that decouples single-image refocusing into all-in-focus deblurring (DeblurNet) and defocus-map-driven bokeh synthesis (BokehNet), completing missing supervision in real bokeh datasets to achieve state-of-the-art deblurring, bokeh rendering, and refocusing with custom aperture-shape control.

## Background & Motivation
Controlling depth of field and focal placement is central to photographic composition, yet capturing the desired focus and bokeh in-camera often requires specialized lenses or repeated attempts. Single-image post-capture refocusing aims to remove this constraint, but existing approaches remain limited in three key respects. First, established bokeh renderers such as BokehMe and BokehDiff assume an all-in-focus (AIF) input paired with accurate depth, breaking down on already defocused photos where monocular depth estimation becomes brittle. Second, diffusion-based refocusing methods such as DiffCamera train exclusively on synthetic renderings, inheriting simulator artifacts while locking inference to a fixed $512 \times 512$ resolution due to explicit focus-coordinate conditioning. Third, methods trained on real captures such as Learn2Refocus and Bokehlicious are constrained by the one-dimensional nature of existing real datasets—which vary either focal plane or aperture in isolation rather than jointly—and none of these learning-based pipelines expose custom aperture-shape editing.

The underlying tension is that single-image refocusing couples two inverse operations: recovering sharp high-frequency content from blurred regions and applying physically coherent bokeh to sharp regions. Predicting the refocused image in a single pass degrades control fidelity because depth estimated from a blurry input produces misaligned defocus maps, while also preventing the model from leveraging distinct real-world datasets tailored to deblurring and bokeh rendering. Meanwhile, real optical bokeh datasets capture authentic lens aberrations that simulators miss, yet they lack either paired AIF ground truth (as in the ITW single-image collection) or EXIF metadata needed to quantify blur strength (as in LFDOF and RealBokeh).

This paper resolves both bottlenecks by explicitly decoupling deblurring from bokeh synthesis so that any input focus state is supported, and by using auxiliary models together with simulator-in-the-loop calibration to complete the missing control signals in real datasets. **Core idea: decompose single-image refocusing into FLUX-based DeblurNet (defocus deblurring) and BokehNet (defocus-map-conditioned bokeh synthesis) using unified-token conditioning, combine synthetic pretraining with real-data supervision completed via EXIF estimation and simulator-in-the-loop SSIM calibration, and enable custom aperture shapes through a dedicated shape LoRA trained on point-light scenes.**

## Method

### Overall Architecture
GenRefocus turns a single photograph in any focus state into a controllable virtual camera through a two-stage pipeline. In Stage 1, DeblurNet restores a sharp all-in-focus image $I_{\text{aif}}$ from the potentially blurry input $I_{\text{in}}$. In Stage 2, an off-the-shelf monocular depth estimator (Depth Pro) predicts scene depth $D$ from the sharp $I_{\text{aif}}$, which is combined with the user-specified focus plane $D_{\text{focus}}$ and bokeh level $K$ to form an explicit defocus map $D_{\text{def}}$; BokehNet then synthesizes the refocused output $I_{\text{out}}$ conditioned on $I_{\text{aif}}$, $D_{\text{def}}$, and an optional aperture-shape exemplar $A$. Both stages build on FLUX-1-dev with coordinate-independent unified-token conditioning, supporting arbitrary aspect ratios and ultra-high-resolution inference via overlapping tile blending.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Single Input Image<br/>AIF or defocused"] --> D1["DeblurNet All-in-Focus Recovery<br/>Unified-token deblurring + optional pre-deblur prior"]
    D1 --> Sub["Depth & Defocus Map<br/>Depth Pro + focus plane & bokeh level K"]
    Sub --> D2["BokehNet Defocus-Driven Synthesis<br/>Unified tokens fusing I_aif and D_def"]
    D3["Real-Data Signal Completion & Hybrid Training<br/>Synthetic pretrain + ITW/RealBokeh fine-tune"] -.->|Offline supervision| D2
    D4["Aperture-Shape Aware Incremental Fine-Tuning<br/>PointLight-1K + frozen base LoRA & shape LoRA"] -.->|Optional shape A| D2
    D2 --> Out["Refocused Output Image<br/>Supports tiled high-res inference"]
```

### Key Designs

**1. DeblurNet All-in-Focus Recovery: Lifting the AIF input restriction and stabilizing downstream depth**

Estimating monocular depth directly on a defocused photograph produces inaccurate object boundaries and misfocused blur maps. Following OminiControl's conditioning design, DeblurNet concatenates the noisy latent tokens and the VAE-encoded blurry input tokens into a single unified sequence at every denoising step:

$$\mathbf{S}_t = \bigl[\,X_t\,;\,\mathcal{E}(I_{\text{in}})\,\bigr]$$

After iterative DiT denoising and VAE decoding, DeblurNet outputs the all-in-focus image $I_{\text{aif}}$. For severely defocused inputs where generative restoration alone can struggle with structural ambiguity (such as blurred text), the authors also investigate a pre-deblur variant that appends the output of a non-generative defocus model (DRBNet) as an additional condition, leveraging its smooth yet structurally faithful prior. Because the unified-token design is completely coordinate-independent, it handles arbitrary resolutions without resizing, and an overlapping patch-tiling scheme inspired by MultiDiffusion enables native-resolution inference on 4K images without VRAM overflow.

**2. BokehNet Defocus-Driven Synthesis: Decoupling focus plane and aperture intensity via an explicit defocus map**

Rather than predicting fixed discrete focal stacks or conditioning on resolution-bound pixel coordinates, BokehNet computes scene depth $D$ on the clean $I_{\text{aif}}$ using Depth Pro and constructs a continuous physical defocus map from the user-chosen focus plane $D_{\text{focus}}$ and bokeh level $K$:

$$D_{\text{def}} = K \cdot \left|D - D_{\text{focus}}\right|$$

Using the same unified-token conditioning mechanism as Stage 1, BokehNet concatenates the encoded tokens of $I_{\text{aif}}$ and $D_{\text{def}}$ with the noisy latent tokens and denoises them into $I_{\text{out}}$. Computing depth on $I_{\text{aif}}$ instead of the blurry input preserves sharp occlusion edges and accurate focal placement, while the single defocus-map formulation unifies point-based refocusing, continuous aperture-size adjustment, and composite edits that vary both parameters simultaneously.

**3. Real-Data Signal Completion & Hybrid Training: Uniting synthetic geometric control with authentic lens optics**

Supervising BokehNet requires complete triplets $(I_{\text{aif}}, I_{\text{out}}, D_{\text{def}})$, yet synthetic simulators exhibit unrealistic artifacts while real datasets lack either AIF pairs or blur-strength labels. GenRefocus combines three complementary data routes. First, ~70K synthetic pairs rendered by BokehMe from sharp AIF images pretrain BokehNet to modulate the circle of confusion accurately according to $D_{\text{def}}$. Next, ~26K real bokeh images fine-tune the model to capture real optical aberrations.

For the ITW dataset (13K real single bokeh photos with EXIF but no AIF ground truth), DeblurNet first reconstructs $I_{\text{aif}}$; BiRefNet predicts an in-focus foreground mask $M$ so the focus plane is estimated as $D_{\text{focus}} = \mathrm{median}(D[M])$, and the bokeh level is derived from EXIF focal length $f$, F-number $F$, and sensor pixel ratio as $K \approx \frac{f^2 D_{\text{focus}}}{2F(D_{\text{focus}}-f)} \times \text{pixel\_ratio}$. For LFDOF and RealBokeh (13K real AIF–bokeh pairs lacking EXIF), the authors apply lightweight manual refinement to unreliable BiRefNet masks on complex scenes (4–8 seconds per image, ~8 hours total) rather than discarding hard cases, then perform simulator-in-the-loop calibration to find the best-matching bokeh level:

$$K^{\star} = \operatorname*{argmax}_{K \in (K_{\min},\,K_{\max})} \operatorname{SSIM}\!\big(R(I_{\text{aif}}, D;\,D_{\text{focus}}, K),\,I_{\text{real}}\big)$$

Only pairs exceeding an SSIM threshold are retained. Crucially, training BokehNet on DeblurNet-recovered $I_{\text{aif}}$ in the ITW route naturally aligns training inputs with the real inference distribution, improving robustness to residual deblurring and depth noise.

**4. Aperture-Shape Aware Incremental Fine-Tuning: Unlocking custom bokeh geometry without regressing base realism**

Real photographs with diverse custom aperture shapes are scarce, and simulating shape bokeh on ordinary scenes provides weak supervisory cues when strong point lights are absent. To supply clear geometric supervision, the authors build the PointLight-1K dataset by mining "night" and "bokeh" keywords from Flickr, expanding prompts via GPT-4o, generating sharp night scenes with an anti-blur FLUX.1-dev LoRA, and running DeblurNet to remove residual blur, yielding 1K sharp point-light scenes. They extend the classical BokehMe renderer to scatter through arbitrary binary/raster PSF kernels $s$ (e.g., heart, triangle, star). During fine-tuning, tokens of the aperture-shape image $A$ are appended to the unified sequence while all original BokehNet LoRA weights remain frozen; only a new dedicated shape LoRA is optimized, enabling custom aperture shapes without degrading base bokeh fidelity.

### Loss & Training
Both stages fine-tune FLUX-1-dev via LoRA using standard diffusion denoising objectives on $4 \times$ RTX A6000 GPUs (per-GPU batch size 11, gradient accumulation over 8 steps). DeblurNet uses LoRA rank $r=128$ and trains for 60K steps on 3.5K real pairs sourced from the DPDD training split plus the top 3,000 sharpest images from RealBokeh\_3MP filtered by Laplacian variance. BokehNet uses LoRA rank $r=64$ and follows a two-stage schedule: 40K steps on ~70K synthetic pairs followed by 60K steps on ~26K real examples (13K ITW + 13K LFDOF/RealBokeh). At inference, each stage runs 28 denoising steps; without tiling, the full pipeline uses ~40 GB VRAM and takes ~50 seconds per image on a single RTX A6000 GPU.

## Key Experimental Results

### Main Results
GenRefocus is evaluated across defocus deblurring (RealDOF, DPDD), bokeh synthesis (the newly introduced 200-image light-field benchmark LF-Bokeh), and refocusing (400 source–target pairs in LF-Refocus). Following prior protocols, per-image binary search over $K$ maximizes SSIM for fidelity evaluation, while LVCorr (Pearson correlation between $K$ and the Laplacian variance trend) quantifies physical blur controllability.

| Task / Dataset | Method | LPIPS ↓ | DISTS ↓ | CLIP-I ↑ | CLIP-IQA ↑ | MUSIQ ↑ | LVCorr ↑ |
|---|---|---|---|---|---|---|---|
| Deblurring / RealDOF | Bokehlicious | **0.2080** | **0.1070** | - | 0.4281 | 42.2314 | - |
| Deblurring / RealDOF | DRBNet | 0.2550 | 0.1312 | - | 0.3889 | 38.9014 | - |
| Deblurring / RealDOF | DiffCamera | 0.4523 | 0.2140 | - | 0.3861 | 37.9951 | - |
| Deblurring / RealDOF | **GenRefocus (Ours)** | 0.2408 | 0.1126 | - | **0.4595** | **43.5222** | - |
| Deblurring / DPDD | Bokehlicious | 0.1598 | 0.0918 | - | 0.4322 | 47.6057 | - |
| Deblurring / DPDD | Restormer | 0.1762 | 0.1204 | - | 0.4332 | 47.9872 | - |
| Deblurring / DPDD | **GenRefocus (Ours)** | **0.1440** | **0.0772** | - | **0.4755** | **49.4122** | - |
| Bokeh Synthesis / LF-Bokeh | BokehMe | 0.1228 | 0.0744 | 0.9511 | - | - | **0.9940** |
| Bokeh Synthesis / LF-Bokeh | DiffCamera | 0.1429 | 0.0780 | 0.9441 | - | - | 0.5632 |
| Bokeh Synthesis / LF-Bokeh | BokehDiff | 0.1708 | 0.0933 | 0.9192 | - | - | 0.8976 |
| Bokeh Synthesis / LF-Bokeh | **GenRefocus (Ours)** | **0.0833** | **0.0487** | **0.9713** | - | - | 0.9368 |
| Refocusing / LF-Refocus | DiffCamera | 0.1426 | 0.0782 | 0.9401 | 0.4669 | 40.5869 | - |
| Refocusing / LF-Refocus | Learn2Refocus | 0.1706 | 0.0967 | 0.9322 | 0.4709 | 38.3440 | - |
| Refocusing / LF-Refocus | **GenRefocus (Ours)** | **0.1324** | **0.0759** | **0.9571** | **0.5803** | **52.9706** | - |

Under a strictly controlled DPDD $512 \times 512$ central-crop comparison without tiling (Appendix Table 7) matching DiffCamera's native training setup, GenRefocus still outperforms DiffCamera by a wide margin (LPIPS 0.1285 vs. 0.2833, DISTS 0.1045 vs. 0.1793, MUSIQ 47.2070 vs. 43.2997).

### Ablation Study

| Ablation Axis | Config | LPIPS ↓ | DISTS ↓ | CLIP-I ↑ | Note |
|---|---|---|---|---|---|
| Pipeline (LF-Refocus) | Direct refocusing (single-stage) | 0.1723 | 0.0976 | 0.9345 | Blurry depth estimation degrades control and blocks per-stage real data |
| Pipeline (LF-Refocus) | **Deblurring then bokeh synthesis (Ours)** | **0.1324** | **0.0759** | **0.9571** | Two-stage decoupling reduces LPIPS by 0.0399 |
| Training Data (LF-Bokeh) | (a) Synthetic only | 0.1289 | 0.0738 | 0.9461 | Learns basic control but retains simulator bias |
| Training Data (LF-Bokeh) | (a) Synthetic + (b) ITW | 0.1156 | 0.0665 | 0.9529 | Real single images with DeblurNet/EXIF completion improve realism |
| Training Data (LF-Bokeh) | (a) Synthetic + (c) LFDOF & RealBokeh | 0.0972 | 0.0560 | 0.9666 | Real pairs with simulator-in-the-loop calibration yield the largest single gain |
| Training Data (LF-Bokeh) | **(a) + (b) + (c) Combined (full model)** | **0.0833** | **0.0487** | **0.9713** | All three sources together achieve best fidelity and optical realism |

### Key Findings
- **Two-stage decoupling drives substantial gains**: On LF-Refocus with identical synthetic training data and backbone, separating deblurring from bokeh synthesis lowers LPIPS from 0.1723 to 0.1324. Estimating depth on a deblurred AIF image prevents misaligned defocus fields while enabling tailored real-data supervision for each subtask.
- **Completing real datasets is the primary driver of bokeh fidelity**: Adding real-world supervision on top of synthetic pretraining drops LF-Bokeh LPIPS from 0.1289 to 0.0833 (-35.4%). Calibrated real pairs (LFDOF & RealBokeh) provide the largest individual boost, while ITW adds broad camera and lens diversity so that combining all three sources performs best.
- **Best fidelity and diffusion-level controllability**: GenRefocus leads all methods on bokeh fidelity and achieves the highest LVCorr (0.9368) among all diffusion-based baselines, trailing only the hybrid classical-neural renderer BokehMe (0.9940). By contrast, DiffCamera's fixed $512 \times 512$ resizing collapses its LVCorr to 0.5632, and Bokeh Diffusion's textual inversion loses fine detail (LPIPS 0.4999).
- **Stronger real-world generalization**: Although Bokehlicious edges out GenRefocus on RealDOF reference metrics (LPIPS/DISTS), GenRefocus leads all three no-reference perceptual metrics (CLIP-IQA, MANIQA, MUSIQ) and generalizes far better to legacy monochrome photographs and in-the-wild misfocused images, while avoiding the identity/expression drift seen in VLM-based editing (e.g., Gemini 3 Nano Banana Pro).

## Highlights & Insights
- **Completing incomplete real datasets via auxiliary models and simulator-in-the-loop calibration**: Instead of discarding real datasets that lack either AIF inputs or aperture metadata, GenRefocus reconstructs missing inputs with DeblurNet + BiRefNet + EXIF physics and recovers missing $K$ labels via SSIM search over a physical renderer. This pattern transfers cleanly to other computational photography tasks such as relighting, exposure control, or motion-blur editing where fully paired real supervision is scarce.
- **Implicit train-test error alignment across cascaded stages**: Feeding DeblurNet-predicted $I_{\text{aif}}$ into BokehNet during ITW training exposes Stage 2 to realistic deblurring residuals and depth estimation noise, reducing cascading error at inference time.
- **Frozen base LoRA plus dedicated shape LoRA for non-regressive attribute expansion**: Constructing a point-light-rich dataset (PointLight-1K) supplies strong PSF cues, while isolating shape learning in an additive LoRA preserves the optical realism learned from real photography. This modular strategy is broadly applicable when adding rare synthetic controls onto a real-data-aligned editing model.

## Limitations & Future Work
- **Propagation of depth errors on transparent surfaces**: Because BokehNet depends on monocular depth from Depth Pro, transparent objects such as glass often receive the foreground surface depth while ignoring the background visible through them, causing incorrect blur assignment when focusing on the foreground.
- **Generative hallucination under severe defocus**: When high-frequency structure is heavily destroyed by extreme blur, FLUX-based deblurring can hallucinate plausible yet inaccurate textures or characters, making the system unsuitable for precision-critical domains such as scientific imaging or safety-sensitive inspection.
- **Inference cost and aperture-shape generalization**: Running 28 denoising steps per stage on FLUX-1-dev requires ~40 GB VRAM and ~50 seconds per image on an RTX A6000 (without tiling), which remains far from interactive editing speeds; moreover, custom aperture shapes rely on simulator-generated templates, pointing to few-step distillation and generalization to arbitrary user-drawn PSF masks as promising future directions.

## Related Work & Insights
- **vs BokehMe / BokehDiff**: Both require all-in-focus inputs and cannot directly refocus already blurred photos; GenRefocus removes this constraint via DeblurNet and surpasses both in LF-Bokeh fidelity (LPIPS 0.0833 vs. 0.1228 / 0.1708) via real-data fine-tuning, though at higher inference cost and slightly lower LVCorr than BokehMe's classical-hybrid renderer.
- **vs DiffCamera**: DiffCamera trains only on synthetic data with explicit coordinate conditioning, restricting it to $512 \times 512$ inputs and simulator-like blur; GenRefocus's coordinate-independent unified-token design and hybrid supervision support arbitrary aspect ratios and win decisively on both LF-Refocus and $512 \times 512$ cropped DPDD evaluations.
- **vs Learn2Refocus**: Learn2Refocus relies on video diffusion to generate discrete focal stacks without aperture-size control, often missing the user's exact target focus plane; GenRefocus's continuous defocus map enables precise point focus, continuous bokeh intensity, and custom aperture shapes.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The two-stage FLUX decoupling is clean and practical, while the real-data signal completion scheme and point-light shape LoRA provide genuinely clever contributions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across deblurring, bokeh synthesis, and refocusing (including new light-field benchmarks), backed by clear ablations and honest failure-case analysis.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, informative pipeline figures, and well-structured comparisons, with only minor formatting artifacts in the arXiv source.
- Value: ⭐⭐⭐⭐⭐ Strong practical baseline for controllable single-image refocusing and a highly reusable recipe for turning incomplete real-world datasets into controllable generative supervision.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] UniPhys: Unified Planner and Controller with Diffusion for Flexible Physics-Based Character Control](../../ICCV2025/image_restoration/uniphys_unified_planner_and_controller_with_diffusion_for_flexible_physics-based.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[ICLR 2027\] BAM! Bayesian Anything Model: a foundation model for generative computational imaging](bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag.md)
- [\[CVPR 2026\] Rectifying Latent Space for Generative Single-Image Reflection Removal](../../CVPR2026/image_restoration/rectifying_latent_space_for_generative_single-image_reflection_removal.md)
- [\[CVPR 2026\] DeSpike: Defocus Deblurring and Image Reconstruction for Spike Camera](../../CVPR2026/image_restoration/seeing_through_blur_tackling_defocus_in_spike-based_imaging.md)

</div>

<!-- RELATED:END -->
