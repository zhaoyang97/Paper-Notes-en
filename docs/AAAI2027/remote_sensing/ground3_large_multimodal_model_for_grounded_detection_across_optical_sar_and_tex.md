---
title: >-
  [Paper Note] Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities
description: >-
  [AAAI 2027][Multimodal VLM][Remote Sensing] Ground3 compares image and text references in a unified remote-sensing benchmark.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Civilian Remote Sensing
  - Cross-Sensor Representations
  - Benchmark Evaluation
date: 2026-12-10
content_hash: b86f1d25af1e9ae1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/remote_sensing/ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/remote_sensing/ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex/) for clean math rendering, diagrams, and cross-venue search.

# Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities

**Conference**: AAAI 2027 (acceptance author-reported only; not independently verified)  
**arXiv**: [2612.11050](https://arxiv.org/abs/2612.11050)  
**Area**: Remote Sensing  
**Keywords**: multimodal grounding, civilian remote sensing, cross-sensor representations, aggregate evaluation, token compression  
**Web**: [https://en.papernotes.org/AAAI2027/remote_sensing/ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex/](https://en.papernotes.org/AAAI2027/remote_sensing/ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex/)  

## TL;DR
Ground3 represents image examples and category names in a unified vision-language model, scoring 76.9% overall F1 for visual references and 75.6% for text references in the trained-model comparison on Ground3-Bench.

## Background & Motivation
In civilian land-feature imagery, a reader may recognize what a feature looks like without knowing the dataset's label for it. A tennis court from Figure 2 illustrates the distinction: an image example conveys shape and context, while the category name is more concise.
For a single model these need not be unrelated tasks. Both references express the category the reader wants the model to understand, just in different media.

Optical and synthetic aperture radar (SAR) imagery record different signals. The same land feature may have quite different texture and brightness across sensors, so pixel similarity is not a reliable proxy for semantic similarity.
A model can also learn to emit valid coordinate tokens without learning to predict boxes that score well on geometry. A single overall score can obscure the difference between these two failure modes.

**Core idea**: Teach a shared grounding task first, calibrate cross-sensor representations, supplement token supervision with box-level feedback, and test redundancy in visual references separately.

## Method

### Overall Architecture
Training consists of **Grounding Warmup**, **Cross-Sensor Alignment**, and **Box-Level Feedback**. At inference time **Reference Compression** pertains to image references only; category text does not require compression of image tokens.
The common output is a set of category boxes on a benchmark image, not geographic coordinates or a time series. The diagram shows conceptual relationships for reading the civilian benchmark, not implementation steps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Annotated benchmark samples"] --> B["Grounding Warmup"]
    B --> C["Cross-Sensor Alignment"]
    C --> D["Box-Level Feedback"]
    D -. "Trained model" .-> F["Category boxes"]
    E["Civilian land-feature<br/>image reference"] --> G["Reference Compression"]
    G --> F
    H["Text category reference"] --> F
    I["Benchmark evaluation image"] --> F
```

### Key Designs

**1. Grounding Warmup: Unify the task semantics and output format**

The paper distinguishes reference inputs from evaluation images. The former express the category, while the latter contain the image content being scored. An image reference supplies the category for a different benchmark image rather than asking the model to repeat the reference annotation.
A common autoregressive box output lets visual and text paths be compared under the same task semantics. Warmup addresses the output format and basic task adaptation; it does not make representations automatically comparable across sensors.

Ground3-Bench pairs each of its two evaluation image types with optical, SAR, or text references for 6 conditions. The paper reports 1,000 items per condition and 6,000 in total.
Manual verification reduces ambiguous references but also alters coverage; the result is not an unbiased sample of all difficult images.

**2. Cross-Sensor Alignment: Share semantics without erasing modality differences**

Box supervision alone does not explicitly require optical and SAR representations to be semantically similar. The authors constrain observations of the same scene at image and local scales to reduce the gap across sensors.
Some modality-specific capacity remains, so not all visual processing is forced through identical representations. Specialization is not a substitute for alignment: without alignment, the branches can remain inconsistent.

The point is whether alignment can coexist with the original task, not just whether two sets of features look closer in a visualization. Table 2 uses the same warmup checkpoint to distinguish alignment alone, modality capacity alone, and both together.

**3. Box-Level Feedback: Distinguish coordinate format from geometric quality**

Token correctness does not directly measure box overlap, particularly when a near miss and a large error both get zero overlap.
The authors add training feedback that reflects box geometry. Optical and SAR conditions do not use identical scoring signals; the latter also uses distance to distinguish predictions without overlap.
This soft training score is not the same as aggregate evaluation F1, and improving a reward does not imply that all evaluation columns improve together.

**4. Reference Compression: An example need not carry every image detail**

The reference conveys class information rather than requiring the model to reproduce an entire scene. The authors test omitting redundant spatial information in the reference at inference time while leaving the evaluation image representation intact.
This reduces some computation on the visual-reference path; it does not imply that input resolution, all component runtimes, or the text path change by the same ratio.
Extreme compression is not free: the global reference token alone scores 41.2% overall F1 in Figure 6.

### A Worked Example
Consider the tennis court category in Figure 2. An image example and a category name can express the same concept. In the closed benchmark, correctness is judged against the evaluation image annotations, not by whether the reference coordinates were carried over.
This illustrates the task definition, not a separate score for the category or a procedure for use outside the benchmark.

## Key Experimental Results

### Main Results
Cached Table 1, trained-model block, intersection over union (IoU) threshold 0.5. Overall scores are macro-aggregated over merged category sets, not simple averages of the condition-specific F1 scores.
Only benchmark-wide scores are shown, not tennis court or other class-specific scores. The zero-shot block uses a different threshold and is not included here.

| Reference | Ground3 F1 (%) | Florence-2-large F1 (%) | Gain (points) |
|---|---:|---:|---:|
| Visual overall | 76.9 | 67.6 | +9.3 |
| Text overall | 75.6 | 66.1 | +9.5 |

### Ablation Study
Cached Table 2. All variants start from the same grounding warmup checkpoint. Scores are overall F1 (%).

| Config | Visual | Text |
|---|---:|---:|
| Warmup alone | 67.6 | 66.1 |
| Alignment without modality capacity | 71.2 | 65.9 |
| Modality capacity without alignment | 68.6 | 58.2 |
| Both, without box-level feedback | 73.6 | 66.2 |
| Both, with uniform distance-aware feedback | 76.5 | 76.0 |
| Both, with modality-aware feedback | 76.9 | 75.6 |

### Key Findings
- Combining alignment and modality specialization scores higher on visual references than either alone after warmup. The table does not show that modality capacity alone solves the problem.
- The final configuration does not lead in both columns. Uniform distance-aware feedback scores 76.0% on text versus 75.6% for the final configuration.
- At the reported precision, Figure 6 shows that partial reference compression can maintain 76.9% overall visual F1. The reported 48.4% reduction in LLM GFLOPs is not an end-to-end latency measure.

## Highlights & Insights
- Testing image and text references under the same task shows whether a modification benefits only one path.
- Box output and cross-sensor semantic alignment are different problems. Multiple rows from the same checkpoint explain the trade-off better than a single final ranking.

## Limitations & Future Work
- The authors note that benchmark SAR imagery comes from SARDet-100K; generalization to other sensors or bands cannot be inferred.
- Manual filtering favors readable references. Future civilian evaluation could report aggregates by image quality, a stratification absent from this table.
- Computation and measured runtime are different metrics. Compression gains do not establish speed in untested environments.

## Related Work & Insights
- **vs Florence-2**: Both can generate coordinate tokens. Ground3 mainly adds a unified reference task and explicit treatment of cross-sensor differences.
- **vs same-image visual prompting**: A same-image prompt refers to an already marked region. Here the example defines a category concept for another benchmark image.

## Rating
- Novelty: 4/5; unifies visual and text references while isolating cross-sensor issues.
- Experimental Thoroughness: 4/5; aggregate results and ablations are informative, but SAR evaluation out of domain is lacking.
- Writing Quality: 4/5; distinguishes the task, alignment, and box-level feedback.
- Value: 4/5; informs multimodal comparisons in closed civilian imagery benchmarks.
