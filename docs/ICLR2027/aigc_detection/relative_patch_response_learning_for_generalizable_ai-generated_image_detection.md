---
title: >-
  [Paper Note] Relative Patch Response Learning for Generalizable AI-Generated Image Detection
description: >-
  [ICLR 2027][AIGC Detection][AI-Generated Image Detection] PRL supervises relative patch score changes across two aligned mixed views using source-unchanged patches as contextual-shift references, outperforming prior SOTA by 4.3% on standard benchmarks and 5.9% in the wild.
tags:
  - ICLR 2027
  - AIGC Detection
  - AI-Generated Image Detection
  - Relative Patch Response Learning
  - Contextual Shift
  - Aligned Image Pairs
date: 2026-12-19
content_hash: 1ec85d3f5f6a3f70
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/) for clean math rendering, diagrams, and cross-venue search.

# Relative Patch Response Learning for Generalizable AI-Generated Image Detection

**Conference**: ICLR 2027  
**arXiv**: [2610.11876](https://arxiv.org/abs/2610.11876)  
**OpenReview**: [https://openreview.net/forum?id=N1PhdtojjK](https://openreview.net/forum?id=N1PhdtojjK)  
**Code**: [https://github.com/wittyuu/Relative-Patch-Response-Learning](https://github.com/wittyuu/Relative-Patch-Response-Learning)  
**Area**: AIGC Detection  
**Keywords**: AI-Generated Image Detection, Relative Patch Response Learning, Contextual Shift, Aligned Image Pairs, Cross-Generator Generalization  
**Web**: [https://en.papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/](https://en.papernotes.org/ICLR2027/aigc_detection/relative_patch_response_learning_for_generalizable_ai-generated_image_detection/)  

## TL;DR
To address the contextual shift induced by Vision Transformer self-attention in mixed views, this paper proposes Relative Patch Response Learning (PRL), which supervises the score change of each patch across two aligned mixed views against source-unchanged reference patches, achieving 96.40% and 93.74% average balanced accuracy across eight standard and three in-the-wild benchmarks (+4.3% and +5.9% over prior SOTA).

## Background & Motivation
AI-generated image detection faces two persistent bottlenecks: generalizing to unseen generative models and staying robust under real-world web post-processing such as resizing and JPEG compression. Early detectors rely on hand-crafted forensic traces (frequency spectra, pixel residuals) or pretrained vision foundation models (VFMs) such as CLIP and DINO, but they are typically trained on separately collected real and synthetic images. Because unaligned sets differ systematically in semantic content, format, and resolution, detectors easily exploit shortcuts rather than genuine synthesis artifacts. Alignment-based approaches such as DRCT, AlignedForensics, B-Free, and DDA mitigate content bias by pairing each real photograph with a content-matched diffusion or VAE reconstruction. Yet alignment in these methods only shapes the dataset: the paired images are still trained as independent samples with image-level labels, leaving their spatial correspondence unused as a supervision signal.

Recent patch-level methods like PPL push aligned pairs further by replacing selected patches of a real image with their aligned reconstructions to form a mixed view, then supervising every patch with its own binary source label. However, this paper demonstrates that per-patch absolute labels are fundamentally imprecise targets inside a Vision Transformer. Because self-attention allows every token to gather evidence globally across the view, synthesis traces from replaced patches bleed into real patches while real patches dilute synthetic ones. Even when a real patch's pixel input is completely unchanged, its representation and score drift upward once surrounding patches are replaced—a phenomenon the authors term **contextual shift**. Each patch feature therefore entangles its local source trace with a global context term, and a per-patch source label pushes the entire feature toward a single class, contaminating local forensic supervision.

Rather than assigning absolute labels to individual patches, this work shifts supervision to how the same patch's score changes between two mixed views of an aligned pair—its patch response. **Core idea: construct two mixed views with different synthetic areas from each aligned pair, treat source-unchanged patches as direct internal references for contextual shift, and jointly optimize relative patch responses, reference group coherence, and view-level area ranking to isolate clean, generalizable generation traces.**

## Method

### Overall Architecture
PRL adapts a frozen DINOv3 ViT-L/16 backbone with LoRA, taking content-aligned real and synthetic image pairs during training and producing a single-image detector for inference. During training, aligned region mixing applies two random rectangular masks of different synthetic areas to construct a small mixed view and a large mixed view, partitioning all patch positions into two source-changed sets and two source-unchanged reference sets. Both views pass through the shared ViT encoder to produce final-layer patch tokens; a linear patch scoring head computes the per-position score difference (patch response) between the two views, driving three complementary response objectives—relative response, reference coherence, and area ranking—while a gating MLP detection head aggregates patch tokens for image-level binary classification. At inference time, no pairing or masking is required: a single test image passes through the encoder and gating detection head to output its synthetic probability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Aligned Image Pair<br/>Real Image + VAE Reconstruction"] --> B["Aligned Region Mixing & Four-Set Partition<br/>Two masks form small/large views & 4 patch sets"]
    B --> C["Shared ViT Encoder<br/>Frozen DINOv3 ViT-L/16 + LoRA"]
    C --> D["Relative Patch Response Supervision<br/>Linear head computes responses minus reference shift"]
    C --> E["Reference Coherence Constraint<br/>Penalizes variance within unchanged reference sets"]
    C --> F["Area Ranking & Gated Image Decision<br/>View-level area ranking + gating MLP BCE"]
    D --> G["Jointly Optimize LoRA / Scoring Head / Gating Head<br/>Inference: single image through encoder + gating head"]
    E --> G
    F --> G
```

### Key Designs

**1. Aligned Region Mixing & Four-Set Partition: Creating controlled local source flips alongside built-in shift references**

Supervising a single mixed view with absolute patch labels fails because one view cannot reveal how much a patch drifts when only its surrounding context changes. PRL operates on the encoder's $21 \times 21$ non-overlapping patch grid ($P=441$) and samples two binary axis-aligned rectangular masks per aligned pair, ordering them by their number of synthetic patches into a small view and a large view. Both masks share the same base image (real or synthetic with equal probability) and paste a rectangle from the counterpart, with synthetic area fractions drawn uniformly from $[0.1, 0.9]$ (resampled until unequal) and aspect ratios drawn log-uniformly from $[0.5, 2]$.

Every grid position is thus partitioned into four disjoint sets according to its source in the two views: real-to-real reference $\mathcal{S}^{\mathrm{r,r}}$, synthetic-to-synthetic reference $\mathcal{S}^{\mathrm{s,s}}$, real-to-synthetic changed set $\mathcal{S}^{\mathrm{r,s}}$, and synthetic-to-real changed set $\mathcal{S}^{\mathrm{s,r}}$. Because the pair is spatially aligned, content differences vanish at every position. Crucially, patches in $\mathcal{S}^{\mathrm{r,r}}$ and $\mathcal{S}^{\mathrm{s,s}}$ have identical pixel inputs in both views, so their score changes arise purely from contextual shift caused by replacements elsewhere in the image.

**2. Relative Patch Response Supervision: Subtracting self-attention contextual shift via same-source references**

Given final-layer patch tokens from the small and large views, a shared linear patch scoring head $\bm{w}$ maps each token to a scalar score indicating synthesis evidence, and the patch response at position $p$ is defined as $\Delta_p = z_p^{\mathrm{large}} - z_p^{\mathrm{small}}$. For a source-changed patch, $\Delta_p$ mixes its own source flip with the global contextual shift. PRL therefore pairs each changed set with the reference set sharing its source in the small view—$\mathcal{S}^{\mathrm{r,s}}$ against $\mathcal{S}^{\mathrm{r,r}}$, and $\mathcal{S}^{\mathrm{s,r}}$ against $\mathcal{S}^{\mathrm{s,s}}$. Because each pair starts from the same source and experiences the same global view transition, the reference set's mean response estimates the contextual shift of its paired changed set.

PRL enforces that real-to-synthetic patches respond above their real reference and synthetic-to-real patches respond below their synthetic reference, applying a stop-gradient ($\operatorname{sg}$) to the reference means so this objective does not push the references around:

$$\tau^{\mathrm{r}} = \frac{1}{|\mathcal{S}^{\mathrm{r,s}}|}\sum_{p\in\mathcal{S}^{\mathrm{r,s}}}\Delta_p - \operatorname{sg}\!\left(\frac{1}{|\mathcal{S}^{\mathrm{r,r}}|}\sum_{p\in\mathcal{S}^{\mathrm{r,r}}}\Delta_p\right), \qquad \tau^{\mathrm{s}} = \operatorname{sg}\!\left(\frac{1}{|\mathcal{S}^{\mathrm{s,s}}|}\sum_{p\in\mathcal{S}^{\mathrm{s,s}}}\Delta_p\right) - \frac{1}{|\mathcal{S}^{\mathrm{s,r}}|}\sum_{p\in\mathcal{S}^{\mathrm{s,r}}}\Delta_p$$

$$\mathcal{L}_{\mathrm{rel}} = \frac{1}{2}\big[\operatorname{softplus}(-\tau^{\mathrm{r}}) + \operatorname{softplus}(-\tau^{\mathrm{s}})\big]$$

Whenever any set in $\tau^{\mathrm{r}}$ or $\tau^{\mathrm{s}}$ is empty, that term is dropped and the other term is used alone. By subtracting the internal reference instead of forcing absolute patch labels, PRL tolerates global attention drift while directing clean supervision onto genuinely flipped local artifacts.

**3. Reference Coherence Constraint: Keeping unchanged reference patches shifting as a unified group**

Using a reference set's mean response as a shift estimator only holds if patches within that reference set drift together. If unchanged patches near the replacement boundary fluctuate wildly while distant ones barely move, the reference mean becomes a noisy estimate of the contextual shift experienced by the changed set.

To stabilize the reference baseline, PRL adds a reference coherence loss $\mathcal{L}_{\mathrm{coh}}$ that penalizes each reference patch's squared deviation from its own group mean across both unchanged sets:

$$\mathcal{L}_{\mathrm{coh}} = \frac{1}{|\mathcal{S}^{\mathrm{r,r}}|+|\mathcal{S}^{\mathrm{s,s}}|}\left[\sum_{p\in\mathcal{S}^{\mathrm{r,r}}}\left(\Delta_p - \bar{\Delta}^{\mathrm{r,r}}\right)^2 + \sum_{p\in\mathcal{S}^{\mathrm{s,s}}}\left(\Delta_p - \bar{\Delta}^{\mathrm{s,s}}\right)^2\right]$$

Notice that subtracting the group mean leaves the shift magnitude itself unconstrained: reference patches remain free to shift with the global context, but they must move coherently as a whole, yielding a reliable anchor for relative response supervision.

**4. Area Ranking & Gated Image Decision: Enforcing view-level monotonicity and single-image inference**

Relative response and coherence constrain patch-to-patch relationships but do not guarantee that overall view scores rise monotonically with synthetic coverage. Since the large view strictly contains $|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}| > 0$ more synthetic patches than the small view, PRL introduces an area ranking loss $\mathcal{L}_{\mathrm{rank}}$ requiring a positive total response $\sum_{p=1}^P \Delta_p$. Inside the softplus, the total score gain is normalized by the net number of added synthetic patches (measuring gain per added patch), while the outer area-fraction factor keeps gradients bounded across arbitrary area gaps:

$$\mathcal{L}_{\mathrm{rank}} = \frac{|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}|}{P}\,\operatorname{softplus}\!\left(-\frac{\sum_{p=1}^P \Delta_p}{|\mathcal{S}^{\mathrm{r,s}}| - |\mathcal{S}^{\mathrm{s,r}}|}\right)$$

For image-level classification, a gating MLP detection head predicts normalized attention weights over all final-layer patch tokens, pools them, and maps the pooled feature to a binary logit trained with binary cross-entropy ($\mathcal{L}_{\mathrm{img}}$, labeling real images as 0 and any image containing synthetic patches as 1). The three response losses shape the backbone's patch tokens through the linear scoring head, enabling the gating head to focus automatically on forged regions at test time—which also explains why PRL transfers zero-shot to locally manipulated image detection.

### Loss & Training
The full training objective combines image-level binary cross-entropy with the three response terms:

$$\mathcal{L} = \mathcal{L}_{\mathrm{img}} + \lambda_{\mathrm{rel}}\mathcal{L}_{\mathrm{rel}} + \lambda_{\mathrm{coh}}\mathcal{L}_{\mathrm{coh}} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}$$

with default weights $(\lambda_{\mathrm{rel}}, \lambda_{\mathrm{coh}}, \lambda_{\mathrm{rank}}) = (0.3, 0.3, 0.1)$ and equal batch weighting between real and synthetic images in $\mathcal{L}_{\mathrm{img}}$. Training reuses DDA's aligned pairs (MSCOCO real photographs paired with Stable Diffusion 2.1 VAE reconstructions); with probability 0.5 a training step uses the real image plus two mixed views, and otherwise uses the real image plus the full synthetic image. Images are center-cropped to $336 \times 336$ (or resized to $336 \times 336$ when both height and width exceed 1,024), with identical random JPEG compression, Gaussian blur, and color jitter applied to both images of a pair to preserve alignment. LoRA (rank 8, $\alpha=1$) is applied to all Q/K/V/O attention projections and both MLP projections in every transformer block, optimized with Adam at learning rate $10^{-4}$ and batch size 16 pairs per GPU across two A100 GPUs.

## Key Experimental Results

### Main Results
PRL is evaluated against 11 published detectors (using official checkpoints and inference code) across 8 standard benchmarks spanning GAN, diffusion, and autoregressive generators, plus 3 in-the-wild benchmarks with unknown generators and social-media post-processing (applying JPEG-96 compression to lossless synthetic subsets on format-biased benchmarks for debiasing). The authors also adapt the strongest prior method, DDA, to the exact same DINOv3 ViT-L/16 + LoRA backbone for a controlled comparison.

| Method | Standard Avg. (8) | In-the-Wild Avg. (3) | Chameleon | SynthWildX | WildRF | 11-Bench Avg. | AutoSplice Avg. |
|--------|-------------------|----------------------|-----------|------------|--------|---------------|-----------------|
| UnivFD (CVPR'23) | 59.48% | 52.69% | 50.71% | 52.27% | 55.08% | 57.63% | 59.95% |
| DRCT (ICML'24) | 68.56% | 72.54% | 68.93% | 74.47% | 74.22% | 69.65% | 64.59% |
| AlignedForensics (ICLR'25) | 71.90% | 76.48% | 68.04% | 79.21% | 82.20% | 73.15% | 50.42% |
| Effort (ICML'25) | 72.54% | 63.41% | 58.76% | 58.53% | 72.95% | 70.05% | 58.07% |
| GAPL (CVPR'26) | 92.09% | 80.51% | 69.30% | 86.23% | 86.01% | 88.93% | 80.06% |
| DDA (NeurIPS'25, DINOv2) | 89.66% | 87.83% | 82.41% | 90.87% | 90.20% | 89.16% | 71.62% |
| DDA (same DINOv3 + LoRA) | 93.78% | 91.67% | 91.82% | 89.01% | 94.17% | 93.20% | — |
| **PRL (Ours, DINOv3 + LoRA)** | **96.40%** | **93.74%** | **90.01%** | **93.60%** | **97.59%** | **95.67%** | **83.85%** |

Note: Standard and in-the-wild averages are arithmetic means of the respective columns in Tables 1 and 13; EvalGEN has no real counterpart and reports synthetic accuracy. On DailyBench's ManipulationBench subset of locally edited images, PRL likewise achieves the highest average balanced accuracy at 68.32% (vs. 66.88% for DDA and 63.41% for FPD).

### Ablation Study
Evaluated on four representative benchmarks (GenImage, AIGCDetect, Chameleon, and WildRF) using the same DINOv3 + LoRA backbone and aligned training pairs (Table 12):

| Config | GenImage | AIGCDetect | Chameleon | WildRF | Avg. | Note |
|--------|----------|------------|-----------|--------|------|------|
| Aligned pairs + image-level BCE | 94.58% | 96.06% | 85.89% | 94.06% | 92.65% | independent image-level supervision |
| + mixed views, image-level BCE | 97.33% | 97.38% | 82.84% | 93.17% | 92.68% | flat average; -3.05% on Chameleon |
| + mixed views, per-patch label | 97.45% | 96.92% | 79.29% | 93.62% | 91.82% | ignores contextual shift; -3.55% more on Chameleon |
| **PRL (full model)** | 96.83% | **97.75%** | **90.01%** | **97.59%** | **95.55%** | +2.90% vs. image-level, +3.73% vs. per-patch |
| w/o $\mathcal{L}_{\mathrm{rel}}$ | 96.32% | 96.77% | 83.20% | 95.82% | 93.03% | largest drop (-2.52% avg., -6.81% Chameleon) |
| w/o $\mathcal{L}_{\mathrm{coh}}$ | 96.05% | 96.43% | 86.83% | 96.89% | 94.05% | -1.50% avg.; unstable shift references |
| w/o $\mathcal{L}_{\mathrm{rank}}$ | 95.72% | 97.05% | 86.61% | 97.20% | 94.14% | -1.41% avg.; lacks view-level monotonicity |

### Key Findings
- **Gains come from response supervision, not from mixed views alone**: Adding mixed views under image-level BCE barely moves the average (92.65% to 92.68%) and hurts Chameleon by 3.05%. Applying naive per-patch absolute labels degrades Chameleon further to 79.29%—worse than having no patch supervision at all—directly confirming the harm of contextual shift.
- **Relative response $\mathcal{L}_{\mathrm{rel}}$ is the primary driver**: Removing any single loss term drops the 4-benchmark average by 1.4%–2.5% and Chameleon by 3.2%–6.8%, with $\mathcal{L}_{\mathrm{rel}}$ causing the steepest loss (-6.81% on Chameleon). Loss weight sensitivity sweeps over $[0.1, 0.5]$ remain within 1.5% of the default setting, confirming robustness to hyperparameters.
- **Improvements go well beyond the DINOv3 backbone upgrade**: Porting DDA onto DINOv3 + LoRA lifts its 11-benchmark mean from 89.16% to 93.20%, yet PRL still leads by 2.47% (95.67%). Notably, on CNN/GAN generators in ForenSynths, PRL achieves 92.57% despite training solely on SD2.1 VAE reconstructions, far ahead of DDA (81.41%) and AlignedForensics (51.47%).
- **Clear robustness profile and failure modes**: Across 14 post-processing degradations on debiased GenImage-JPEG96, PRL attains the highest average (92.1%), staying above 95% up to $2\times$ upscaling and above 90% up to Gaussian blur $\sigma=1.5$ and JPEG quality 80. However, it trails GAPL and DDA under heavy $0.5\times$ downscaling and JPEG quality below 80, and struggles on ForenSynths DeepFake face swaps (55.26%) as well as DDA-COCO SD3.5/Flux reconstructions (~85.2%).

## Highlights & Insights
- **Sharp root-cause diagnosis of contextual shift in ViT patch supervision**: Prior mixed-view methods assumed aligned patch replacement yields exact per-patch ground truth, overlooking how self-attention propagates synthetic cues into unchanged real tokens. Visualizing score-change maps in trained detectors makes this failure mode unmistakable and motivates switching from absolute labels to relative cross-view responses.
- **Clean interplay between stop-gradient and group-variance regularization**: Stopping gradients on reference means prevents $\mathcal{L}_{\mathrm{rel}}$ from distorting the baseline, while $\mathcal{L}_{\mathrm{coh}}$ tightens reference variance without forcing the shift mean to zero. This respects ViT's global attention dynamics rather than fighting them.
- **Transferable dual-mixed-view paradigm**: Any Transformer-based localized forensics, tampering localization, or anomaly detection task with spatially aligned pairs can adopt this two-mask relative-response formulation, using unchanged regions as an adaptive reference to cancel global context leakage.

## Limitations & Future Work
- **Vulnerability to severe low-resolution/compression degradation and face swaps**: Under $0.5\times$ downscaling or heavy JPEG compression (quality < 80), PRL falls behind GAPL and DDA. It also underperforms on DeepFake face-swapping (55.26%) and non-generative photography subsets like SITD (84.72%) and SAN (88.81%), indicating that SD2.1 VAE reconstructions alone do not fully span face-blending boundaries or extreme low-frequency distortions.
- **Dependence on spatially aligned training pairs**: The four-set partition requires pixel-aligned correspondence across views, restricting training to reconstruction-based pairs (e.g., VAE reconstructions) rather than directly ingesting massive unpaired multi-generator corpora like the thousands-of-generators set used by GAPL.
- **Complementary strengths and natural extensions**: On the same DINOv3 backbone, DDA-DINOv3 slightly edges out PRL on Chameleon (91.82% vs. 90.01%) and GenImage (97.93% vs. 96.83%), suggesting frequency debiasing and pixel mixup offer complementary signals. Future work could combine PRL with multi-VAE/multi-generator aligned pairs, heavier compression augmentation, or test-time patch response maps for explicit forgery localization masks.

## Related Work & Insights
- **vs DDA (NeurIPS'25) / AlignedForensics (ICLR'25)**: Both construct content-aligned real-reconstruction pairs to remove content shortcuts, but treat the two images as independent samples under image-level supervision. PRL reuses the exact same aligned pairs and turns their spatial correspondence into fine-grained response supervision, gaining +2.47% over DDA on the same DINOv3 backbone and substantially improving cross-architecture generalization to GANs.
- **vs PPL (ICLR'26)**: PPL also replaces local patches within aligned pairs to build mixed views, but supervises each patch with its absolute source label without accounting for self-attention contextual shift. PRL demonstrates that per-patch absolute labels hurt in-the-wild accuracy on Chameleon by 6.6%, whereas subtracting same-source reference responses turns mixed views into a strong generalization boost.
- **vs GAPL (CVPR'26)**: GAPL scales training data to thousands of generators with generator-aware prototypes on CLIP, excelling on standard benchmarks but dropping sharply in the wild (69.30% on Chameleon). PRL surpasses GAPL by 13.2% on in-the-wild benchmarks using only a single SD2.1 VAE reconstruction set, showing that cleaner local supervision can outweigh sheer generator count.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints contextual shift in ViT mixed-view supervision and replaces brittle per-patch labels with an elegant two-view relative response framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 8 standard, 3 in-the-wild, and 2 locally manipulated benchmarks, plus 14 robustness perturbations and controlled same-backbone ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, intuitive visual evidence, and restrained, self-consistent mathematical formulation.
- Value: ⭐⭐⭐⭐⭐ Achieves leading cross-generator and in-the-wild generalization from a single VAE reconstruction set while transferring zero-shot to local manipulation detection.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] PPM-CLIP: Probabilistic Prompt Modeling for Generalizable AI-Generated Image Detection](../../CVPR2026/aigc_detection/ppm-clip_probabilistic_prompt_modeling_for_generalizable_ai-generated_image_dete.md)
- [\[ICLR 2026\] All Patches Matter, More Patches Better: Enhance AI-Generated Image Detection via Panoptic Patch Learning](../../ICLR2026/aigc_detection/all_patches_matter_more_patches_better_enhance_ai-generated_image_detection_via_.md)
- [\[ICLR 2027\] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text](meld_multi-task_equilibrated_learning_detector_for_ai-generated_text.md)
- [\[CVPR 2026\] Fine-grained Image Aesthetic Assessment: Learning Discriminative Scores from Relative Ranks](../../CVPR2026/aigc_detection/fine-grained_image_aesthetic_assessment_learning_discriminative_scores_from_rela.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)

</div>

<!-- RELATED:END -->
