---
title: >-
  [Paper Note] Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes
description: >-
  [ICLR 2027][Multimodal VLM][On-Policy Self-Distillation] Where-OPD provides a frozen teacher with textual spatial coordinate hints on 3,000 procedurally generated synthetic counting scenes, improving Qwen3.5-4B by +4.45% across 15 real-world visual perception benchmarks without annotations.
tags:
  - ICLR 2027
  - Multimodal VLM
  - On-Policy Self-Distillation
  - Spatial Guidance
  - Synthetic Scenes
date: 2026-12-19
content_hash: 15acd1e7b49f1c42
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s/) for clean math rendering, diagrams, and cross-venue search.

# Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes

**Conference**: ICLR 2027  
**arXiv**: [2610.02117](https://arxiv.org/abs/2610.02117)  
**OpenReview**: [https://openreview.net/forum?id=FYCUwYTT6g](https://openreview.net/forum?id=FYCUwYTT6g)  
**Area**: Multimodal VLM  
**Keywords**: on-policy self-distillation, spatial guidance, synthetic scenes, multimodal large language models, visual perception  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s/](https://en.papernotes.org/ICLR2027/multimodal_vlm/where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s/)  

## TL;DR
Where-OPD introduces spatially grounded textual hints on 3,000 procedurally generated synthetic counting scenes as privileged information for a frozen teacher in on-policy self-distillation, lifting Qwen3.5-4B by +4.45 percentage points on average across 15 real-world visual perception and understanding benchmarks without human annotations.

## Background & Motivation
On-policy self-distillation (OPSD) has recently proven effective for post-training large language models by supervising student-generated prefixes with a frozen or exponential-moving-average (EMA) copy of the model augmented with privileged information. However, how to design privileged information for multimodal large language models (MLLMs) to broadly strengthen visual perception remains underexplored. Concurrent multimodal OPSD methods—such as Vision-OPD, Imagine-OPD, OPD-V, and RP-OPSD—almost exclusively construct teacher–student asymmetry by giving the teacher enhanced visual observations, such as zoomed-in image crops, higher-resolution inputs, or contrasted original-versus-masked views. While visual zooming yields large gains on localized detail-search benchmarks like V* and ZoomBench, it requires human-annotated grounding boxes or external localization models and fails to transfer uniformly across tasks: on Qwen3.5-4B, Vision-OPD gains +14.56 points on ZoomBench yet drops -10.73 points on CountQA and -4.26 points on BLINK.

The underlying tension is that many real-world visual tasks—including counting, document reading, chart interpretation, and hallucination resistance—depend less on magnifying a single tiny patch and more on locating and integrating multiple question-relevant pieces of evidence distributed across the full image. Giving the teacher a cropped view alters what it sees rather than teaching how to gather distributed evidence from the full scene; conversely, collecting multi-object spatial annotations on real images reintroduces expensive labeling or external teacher dependencies.

This paper shifts the privileged signal from specifying *what* enhanced view the teacher sees to specifying *where* in the same image the relevant evidence resides. To obtain exact spatial supervision at scale without human labels or external models, the authors generate synthetic counting scenes procedurally so that every object's identity, attributes, and pixel coordinates are known by construction. **Core idea: use procedurally generated synthetic counting scenes to automatically produce coordinate-grounded textual hints for a frozen teacher under on-policy self-distillation, transferring multi-region evidence-gathering behavior to the student and generalizing from simple synthetic scenes to diverse real-world perception benchmarks.**

## Method

### Overall Architecture
Where-OPD forms a self-contained, annotation-free post-training pipeline with no external teacher or real-image dataset. A procedural generator samples a scene state, renders a synthetic image, and directly formats a counting question alongside an exact coordinate-grounded textual hint; during training, the student and a frozen copy of the initial checkpoint observe the exact same image and question, with the student sampling on-policy trajectories and the teacher receiving the appended spatial hint to provide token-level supervision via generalized Jensen–Shannon divergence, while inference uses only the image and question.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Scene State Sampling<br/>color · shape · radius · non-overlapping coords"] --> B["Procedural Scene & Spatial Hint Generation<br/>render 1024×1024 image I + question Q + hint h"]
    B --> C["On-Policy Student Rollout<br/>input (I, Q), sample trajectory y"]
    B --> D["Spatially Privileged On-Policy Self-Distillation<br/>frozen teacher scores prefixes with (I, Q, h)"]
    C --> D
    D --> E["Top-K Generalized JS Divergence Update<br/>update student parameters θ only"]
    E --> F["Inference: (I, Q) only<br/>hint-free transfer to real-world tasks"]
```

### Key Designs

**1. Procedural Scene & Spatial Hint Generation: Annotation-free multi-object spatial privilege**

Existing multimodal OPSD methods depend on human grounding boxes or external detectors to construct privileged inputs, limiting scalability and biasing supervision toward single cropped regions. Where-OPD replaces real labeled datasets with procedurally rendered $1024 \times 1024$ canvases: each scene samples a flat background from 10 light/dark base colors with slight per-channel jitter, draws a local vocabulary of 2–5 colors and 2–4 shapes (from 12 colors and 7 geometric shapes: circle, square, triangle, diamond, star, cross, hexagon), and places 12–40 non-overlapping objects with radii between 14 and 64 pixels. Questions ask for the count of a sampled color–shape category chosen with probability proportional to its instance count (yielding a median of 26 objects per scene and target counts from 1 to 14, median 3, across the 3,000-scene training set).

Because the full scene specification is known prior to rendering, the pipeline retrieves the exact centers $(u_i, v_i)$ of all matching instances and populates a fixed textual template $h$, such as: `Scanning for green crosses: found one near (377, 400), found one near (213, 805). Counting: 2 total.` This simultaneously gives the teacher the target category, the spatial location of every matching object, and the final count without any manual annotation or external model. For 4B models, questions use a multiple-choice format with near-miss distractors; for the 9B model, the authors switch to open-ended questions because multiple-choice prompts caused Qwen3.5-9B to emit direct option letters with minimal intermediate reasoning tokens, reducing distillation supervision.

**2. Spatially Privileged On-Policy Self-Distillation: Same-view "where to look" transfer**

Unlike visual-privilege methods that feed the teacher a modified image crop or higher resolution, Where-OPD keeps the visual observation identical for both models: the student receives $x = (I, Q)$ while the teacher receives $x^+ = (I, Q, h)$. The student samples complete responses $y \sim \pi_\theta(\cdot \mid x)$ under its current policy, and the teacher scores the exact same student-visited prefixes $(x^+, y_{<t})$ at every token position, aligning training supervision with inference-time states.

A crucial design choice is keeping the teacher strictly frozen at the initial pretrained checkpoint ($\bar{\theta} = \theta_0$) rather than updating it with EMA. Empirical sweeps over the EMA update rate $\eta$ show that any non-zero update degrades real-world benchmark performance. Updating the teacher on synthetic geometric scenes introduces a subtle synthetic domain shift that erodes pretrained real-world visual priors; freezing the teacher preserves its native perception while using the spatial hint solely to elicit multi-region evidence-gathering behavior for the student to imitate.

**3. Top-K Generalized JS Divergence Update: Efficient and stable token-level alignment**

At each token position $t$ of the student's rollout, Where-OPD minimizes the generalized Jensen–Shannon divergence ($\beta = 0.5$) between the student's predictive distribution $\tilde{p}_t$ and the frozen teacher's distribution $\tilde{q}_t$. For computational efficiency, the divergence is evaluated over the student's top $K = 100$ tokens and the corresponding teacher logits, plus a tail-probability term that preserves normalization:

$$\mathcal{L}_{\mathrm{distill}} = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \frac{1}{|y|} \sum_{t=1}^{|y|} D_{\mathrm{JS}}\bigl(\tilde{p}_t \,\|\, \tilde{q}_t\bigr) \right]$$

where $D_{\mathrm{JS}}(p \| q) = \frac{1}{2} D_{\mathrm{KL}}(p \| m) + \frac{1}{2} D_{\mathrm{KL}}(q \| m)$ and $m = \frac{1}{2}(p + q)$. The teacher distribution is treated as a fixed target so gradients flow only through the student parameters $\theta$. Combined with 8 on-policy rollouts per prompt, this symmetric token-level objective enables stable convergence in a single epoch over 3,000 synthetic scenes.

### Loss & Training
All three evaluated backbones (Qwen3.5-4B, Qwen3.5-9B, and Qwen3-VL-4B) are post-trained for 1 epoch on the same 3,000 synthetic scenes using 8 stochastic vLLM rollouts per prompt (with thinking disabled during training), a learning rate of $2 \times 10^{-6}$, and 10 warm-up steps. Global batch size is 96 for the 4B models (31 optimization steps) and 48 for Qwen3.5-9B. Total training on 4 H100 GPUs takes approximately 1.2 h for Qwen3-VL-4B, 1.4 h for Qwen3.5-4B, and 5.8 h for Qwen3.5-9B. Default evaluation uses greedy decoding with thinking disabled, scored via a unified three-stage pipeline (rule-based extraction, multiple-choice letter matching, and an LLM judge fallback).

## Key Experimental Results

### Main Results
Evaluated across 15 real-world benchmarks spanning counting, documents, charts, general perception, hallucinations, and high-resolution visual search (Table 1, greedy decoding with thinking disabled; Where-OPD on Qwen3.5-4B/9B is averaged over 3 seeds with $\pm 0.20$ std on the 15-benchmark average):

| Model / Method | CVBench | MME-RW | BLINK | CountQA | ChartQA | EvoChart | HallB | AMBER | V* | ZoomBench | 15-Bench Avg. | Gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-4B (Base)** | 87.45 | 64.11 | 66.28 | 32.00 | 79.32 | 68.32 | 69.40 | 88.80 | 82.72 | 50.65 | 73.86 | - |
| Vision-OPD | 87.53 | 75.26 | 62.02 | 21.27 | 78.52 | 67.28 | 65.83 | 86.32 | 91.62 | 65.21 | 74.39 | +0.53 |
| OPD-V | 85.97 | 75.76 | 61.91 | 26.11 | 81.12 | 70.32 | 68.03 | 82.78 | 94.24 | 65.44 | 75.34 | +1.48 |
| S2VOPD | 87.91 | 75.59 | 64.70 | 31.87 | 79.88 | 69.44 | 65.72 | 88.20 | 88.48 | 56.09 | 75.26 | +1.40 |
| **Where-OPD (Ours)** | **89.76** | 74.75 | **67.77** | **34.53** | **86.52** | **78.43** | **80.16** | **93.28** | 87.96 | 51.52 | **78.31** | **+4.45** |
| **Qwen3.5-9B (Base)** | 88.02 | 71.45 | 69.86 | 37.04 | 80.12 | 69.04 | 71.82 | 88.79 | 85.86 | 52.31 | 75.81 | - |
| Vision-OPD | 87.49 | 73.29 | 66.39 | 35.01 | 81.12 | 71.44 | 72.98 | 87.74 | 91.10 | 64.97 | 77.44 | +1.64 |
| OPD-V | 84.99 | 71.58 | 61.13 | 30.30 | 81.16 | 72.64 | 72.34 | 87.68 | 93.72 | 63.91 | 76.19 | +0.39 |
| **Where-OPD (Ours)** | 87.97 | **74.73** | 69.24 | **38.26** | **86.05** | **75.47** | **75.39** | **89.06** | 87.78 | 51.99 | **77.57** | **+1.76** |
| **Qwen3-VL-4B (Base)** | 85.44 | 63.22 | 65.49 | 27.68 | 77.20 | 62.48 | 70.66 | 89.61 | 81.15 | 45.09 | 71.81 | - |
| OPD-V | 83.89 | 68.10 | 62.70 | 24.74 | 77.24 | 62.48 | 70.14 | 88.24 | 86.91 | 54.67 | 72.66 | +0.85 |
| Imagine-OPD | 85.97 | 66.38 | 66.07 | 27.29 | 77.28 | 63.76 | 68.35 | 89.79 | 85.34 | 45.56 | 72.57 | +0.76 |
| **Where-OPD (Ours)** | **86.58** | 65.25 | 65.86 | **30.37** | **77.68** | **64.24** | **71.29** | **90.06** | 84.29 | 45.92 | **72.82** | **+1.01** |

When selecting the better of thinking-enabled vs. thinking-disabled inference per benchmark on Qwen3.5-4B (Table 3), Where-OPD still improves the 15-benchmark mean from 77.06 to 80.34 (+3.28), whereas Vision-OPD gains only +0.45 and degrades on 12 of 15 benchmarks. Under always-on thinking (Appendix Table 8), Where-OPD maintains +0.95 gain while Vision-OPD (-0.36) and OPD-V (-1.88) both underperform the base model.

### Ablation Study
Controlled comparison of training signals and privileged hint types on Qwen3.5-4B using the exact same 3,000 synthetic scenes and step budget across 7 representative benchmarks (Table 2):

| Config | CVBench | V* | HR-4K | HR-8K | Zoom | CountQA | EvoChart | 7-Bench Avg. | Note |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B (Base) | 87.45 | 82.72 | 86.25 | 80.00 | 50.65 | 32.00 | 68.32 | 69.63 | base model |
| SFT (CE on hint + answer) | 87.68 | 89.01 | 83.38 | 79.12 | 50.18 | 31.81 | 66.72 | 69.70 | negligible gain; drops on EvoChart & HR-4K |
| GRPO (verifiable binary reward) | 87.83 | 83.25 | 81.88 | 80.12 | 49.11 | 33.12 | 71.60 | 69.56 | sparse sequence reward slightly below base |
| OPSD (no privileged info) | 87.53 | 82.72 | 85.00 | 81.00 | 50.41 | 32.46 | 68.32 | 69.63 | no asymmetry yields zero gain |
| OPSD (cropped-image hint) | 88.44 | 83.77 | 82.50 | 79.25 | 52.31 | 20.22 | 74.80 | 68.76 | severe CountQA drop (-11.78) |
| OPSD (answer-only hint) | 88.48 | 84.82 | 83.25 | 79.38 | 51.12 | 33.51 | 78.32 | 71.27 | helpful, but trails spatial coordinates |
| OPSD (spatial coords, no total) | 89.88 | 87.96 | 85.25 | 81.00 | 50.77 | 34.62 | 76.96 | 72.35 | coordinates alone beat answer-only by +1.08 |
| **Where-OPD (coords + total)** | **89.92** | **88.48** | **85.50** | **83.25** | 51.01 | 33.77 | **78.64** | **72.94** | full spatial guidance (+3.31) |

### Key Findings
- **Gains come from spatially privileged OPSD, not synthetic data alone**: On the identical 3,000 synthetic scenes, SFT (69.70) and GRPO (69.56) barely move the base average (69.63). Within OPSD, supplying spatial coordinates alone without the final count reaches 72.35—outperforming answer-only hints (71.27)—and combining coordinates with the count peaks at 72.94.
- **Small data suffices and a frozen teacher outperforms EMA**: Dataset-size ablations (Appendix Table 6) show 3,000 scenes (31 steps) is optimal for both Qwen3.5-4B (72.94) and Qwen3-VL-4B (66.86), while scaling to 6,000 or 11,000 scenes reduces the average due to synthetic overfitting. Across EMA rates (Table 7), $\eta = 0$ (frozen teacher) is consistently best. Default $1024^2$ resolution and 12–40 objects yield the highest average, though denser scenes (50–200 objects) slightly favor CountQA (35.41 vs. 33.77).
- **Synthetic-to-real transfer is broad rather than counting-driven**: Per-category breakdowns (Appendix Table 4) reveal large gains on non-counting real-world categories, including MME-RealWorld autonomous driving perception/reasoning (+24.70/+22.77), HallusionBench math/chart/illusion (+27.78/+11.54/+11.81), and AMBER attribute/relation (+8.08/+8.18). Attention analysis (Figure 4, Table 9) shows Where-OPD shifts peak target-object attention enrichment from L27 (1.15) in the base model to L15 (5.79, vs. 4.75 for Vision-OPD), covering all relevant regions in real charts and stacked-object scenes.
- **Clear performance boundary**: Where-OPD dominates on multi-evidence integration, charts, and hallucination resistance, but trails crop-based baselines (Vision-OPD, OPD-V) on extreme high-resolution small-object search benchmarks like V* and ZoomBench (e.g., 51.52 vs. 65.44 on ZoomBench for Qwen3.5-4B).

## Highlights & Insights
- **Decoupling distillation from visual cropping via textual spatial hints**: Keeping the visual input identical between teacher and student while guiding the teacher with coordinates prevents the model from overfitting to single-region zooming, enabling transfer across charts, OCR, hallucination benchmarks, and natural scenes.
- **Minimal synthetic data + frozen teacher as an ultra-lightweight post-training recipe**: Achieving +4.45 average gain across 15 real benchmarks using only 3,000 flat-background geometric scenes and ~1.4 hours on 4 H100 GPUs demonstrates that a frozen teacher acts as a real-world perceptual anchor while synthetic metadata supplies clean spatial supervision.
- **Transferable paradigm**: Any procedurally renderable domain with exact structured metadata—such as synthetic document layouts, UI DOM trees, programmatic charts, or 3D scene graphs—can supply "Where-style" textual hints for annotation-free multimodal OPSD.

## Limitations & Future Work
- **Limited gains on ultra-fine-grained visual zoom tasks**: Because synthetic training objects are relatively large (14–64 px radius on $1024^2$ canvases) and no magnified crops are provided, Where-OPD underperforms crop-based OPSD on ZoomBench and V*; combining textual spatial guidance with localized visual zooming is a natural next step.
- **Narrow task and model-family coverage**: Post-training currently uses only 2D geometric counting and is evaluated solely on Qwen backbones (4B/9B); moreover, 9B required switching from multiple-choice to open-ended prompts to avoid short-circuiting reasoning tokens, indicating prompt-format sensitivity across scales.
- **Early saturation with larger synthetic sets**: Performance peaks at 3,000 scenes and declines at 6,000–11,000 scenes, suggesting that diversifying procedural scene complexity and task types (or mixing unlabeled real images) is needed to scale further.

## Related Work & Insights
- **vs Vision-OPD / OPD-V / Imagine-OPD**: These methods create teacher privilege via localized image crops or zoomed views, excelling on V* and ZoomBench but requiring grounding annotations or external detectors and suffering regressions on CountQA, BLINK, and hallucination benchmarks; Where-OPD avoids annotations and delivers broader cross-task gains, though with smaller improvements on tiny-object zoom tasks.
- **vs S2VOPD**: S2VOPD degrades the student's image with strong augmentations without needing labels, yielding +1.40 average gain on Qwen3.5-4B (with a -3.68 drop on HallusionBench); Where-OPD instead adds explicit multi-object spatial hints to the teacher, achieving substantially larger and more consistent improvements (+4.45).
- **vs GRPO / SFT on the same synthetic scenes**: Standard SFT and binary-reward GRPO on the exact same 3,000 scenes fail to transfer to real-world benchmarks, confirming that dense token-level supervision from a spatially guided teacher is the critical enabler of synthetic-to-real transfer.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Shifting multimodal OPSD privilege from "what to see" (crops) to "where to look" (coordinate text) with annotation-free procedural scenes is clean and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3 MLLMs, 15 real-world benchmarks, 4 concurrent OPSD baselines, thorough ablations (supervision, hints, scale, EMA, thinking mode), and attention enrichment analysis.
- Writing Quality: ⭐⭐⭐⭐☆ Crisp, focused narrative with clear motivation, well-controlled ablations, and informative qualitative figures.
- Value: ⭐⭐⭐⭐☆ Highly practical post-training recipe requiring only 3,000 synthetic geometric scenes and ~1.4 H100-hours for broad real-world perception and hallucination gains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis](where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno.md)
- [\[NeurIPS 2026\] Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding](../../NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou.md)
- [\[AAAI 2027\] Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs](../../AAAI2027/multimodal_vlm/learning_what_to_look_at_visual-advantage_on-policy_distillation_for_mllms.md)
- [\[ICLR 2027\] PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles](polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles.md)
- [\[ICLR 2027\] Region-Level Policy Optimization for Fine-grained MLLM Perception](region-level_policy_optimization_for_fine-grained_mllm_perception.md)

</div>

<!-- RELATED:END -->
