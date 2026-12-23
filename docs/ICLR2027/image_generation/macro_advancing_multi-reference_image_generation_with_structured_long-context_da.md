---
title: >-
  [Paper Note] MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data
description: >-
  [ICLR 2027][Image Generation][Multi-Reference Image Generation] Introduces MacroData (400K samples, up to 10 references across four dimensions) and MacroBench (4,000 samples), boosting fine-tuned Bagel from 3.03 to 5.71 on MacroBench.
tags:
  - ICLR 2027
  - Image Generation
  - Multi-Reference Image Generation
  - In-Context Generation
  - Long-Context Data
date: 2026-12-19
content_hash: 639071d7e90b37b2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/) for clean math rendering, diagrams, and cross-venue search.

# MACRO: Advancing Multi-Reference Image Generation with Structured Long-Context Data

**Conference**: ICLR 2027  
**arXiv**: [2603.25319](https://arxiv.org/abs/2603.25319)  
**OpenReview**: [https://openreview.net/forum?id=7YfXUOMINd](https://openreview.net/forum?id=7YfXUOMINd)  
**Area**: Image Generation  
**Keywords**: multi-reference image generation, in-context generation, long-context data, benchmark evaluation, token selection  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/](https://en.papernotes.org/ICLR2027/image_generation/macro_advancing_multi-reference_image_generation_with_structured_long-context_da/)  

## TL;DR
To address the severe performance degradation of open-source multi-reference image generation models beyond 3-5 input images, this paper introduces MacroData (400K structured samples with up to 10 references across Customization, Illustration, Spatial, and Temporal dimensions) and MacroBench (4,000 samples), raising fine-tuned Bagel from 3.03 to 5.71 on MacroBench and markedly narrowing the gap with closed-source models.

## Background & Motivation
In-context image generation has emerged as a central paradigm in image synthesis, enabling models to generate target images conditioned on interleaved text and visual references. Although recent open-source models such as Bagel, OmniGen2, and Qwen-Image-Edit-2511 perform well on single- or few-reference tasks like identity preservation and style transfer, real-world scenarios—including multi-subject composition, narrative illustration, novel view synthesis, and temporal forecasting—require reasoning jointly over up to ten visual references. In this long-context regime, open-source models degrade sharply: OmniGen2 is hard-capped at five input images due to fixed image embeddings, while Bagel, despite theoretically accepting unlimited inputs, suffers severe quality drops beyond three references.

The root cause is a dual bottleneck in training data and evaluation protocols. Unlike single-reference generation, which primarily extracts and reproduces features from one source, multi-reference generation demands modeling dense inter-reference dependencies—identity preservation across subjects, narrative continuity, 3D spatial consistency, and temporal dynamics. Existing datasets such as Echo4o, MICo, and OpenSubject focus narrowly on customization or editing with rarely more than 3-5 references per sample, providing insufficient long-context supervision. Likewise, existing benchmarks such as OmniContext evaluate only customization with at most three input images, leaving spatial reasoning, temporal coherence, and reference-count scaling unmeasured.

Taking a data-centric perspective, this work observes that unified multimodal architectures already possess the capacity to process long visual sequences once supplied with structured multi-reference supervision and standardized evaluation. **Core idea: construct MacroData, a 400K-sample dataset with up to 10 references structured across four complementary dimensions (Customization, Illustration, Spatial, and Temporal), pair it with the graded MacroBench evaluation suite, and combine cross-task co-training with long-context token selection to unlock open-source multi-reference generation.**

## Method

### Overall Architecture
Rather than proposing a new generative backbone, MACRO establishes an end-to-end data, evaluation, and adaptation framework spanning structured dataset construction, graded multi-reference benchmarking, dynamic-resolution fine-tuning, and inference-time token selection. MacroData allocates 100K samples to each of four complementary tasks (400K total, averaging 5.44 references and up to 10 per sample) using task-specific distillation, filtering, and corpus reorganization pipelines. MacroBench holds out 4,000 evaluation pairs stratified across tasks and reference counts (1-3, 4-5, 6-7, 8-10) scored by a human-validated Gemini-3-Flash judge, while fine-tuning adapts Bagel, OmniGen2, and Qwen-Image-Edit-2511 with dynamic input resolution, 10% text-to-image (T2I) co-training, and training-free token selection exploration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Image / Interleaved / 3D / Video Corpora"] --> B["Four-Dimensional Data Pipeline<br/>Customization / Illustration<br/>Spatial / Temporal (100K each)"]
    B --> C["Input-Scale & Task Ratio Strategy<br/>2:2:3:3 Progressive · 10% T2I Mix"]
    C --> D["Dynamic-Resolution Fine-Tuning<br/>Bagel / OmniGen2 / Qwen"]
    D --> E["Long-Context Token Selection<br/>Block-wise / Text-aligned"]
    E --> F["MacroBench Graded Evaluation<br/>4,000 Pairs · Gemini-3-Flash Judge"]
```

### Key Designs

**1. Four-Dimensional Data Pipeline: Task-specific curation and consistency filtering for dense inter-reference dependencies**

Single-task data cannot teach general cross-reference reasoning, so MacroData partitions multi-reference generation into four complementary subsets of 100K samples each. For **Customization**, source metadata are aggregated from OpenSubject (human), MVImgNet (object), DL3DV (scene), Vibrant Clothes Rental Dataset (cloth), and WikiArt (style), augmented with Echo4o. Preprocessing removes clothing images containing faces via Qwen-3VL-8B to prevent identity leakage and caps WikiArt styles at three images per fine-grained "artist-genre-style" tag. Combinations are sampled at an 8:6:3:2:1 ratio (human:object:scene:cloth:style), vetted for spatial and logical plausibility by Gemini-3-Flash, synthesized into target images by Nano Banana Pro, and filtered via Gemini-3-Flash bidirectional assessment to discard samples with unfaithful references or prompt mismatches.

The other three subsets reorganize real-world multimodal corpora without relying on synthetic target generation. **Illustration** mines interleaved web sequences from OmniCorpus-CC-210M: Qwen-3VL-8B locates semantically aligned "anchor images" as targets, and Gemini-3-Pro removes off-topic images, rewrites concise preceding narratives, and filters by quality score. **Spatial** covers both outside-in objects (40K samples from G-buffer Objaverse, filtered in HSV space to remove transparent or white-textured objects) and inside-out panoramas (30K indoor and 30K outdoor samples from DIT360, Pano360, and Polyhaven, classified by Qwen-3VL-8B after dropping fisheye formats); both sample from 10 canonical viewpoints (clockwise for outside-in, counter-clockwise with pitch in $[-10^\circ, 10^\circ]$ for inside-out) while enforcing visual overlap with the target view. **Temporal** downloads 1M videos from OmniCorpus-YT, segments shots via TransNetv2 to extract central keyframes, clusters smooth sequences using DINOv2 similarity thresholds, and uses Gemini-3-Flash for summary prompts and quality filtering, setting the final frame as the target.

**2. Input-Scale & Task Ratio Strategy: Tailoring reference-count distributions for progressive vs. non-progressive tasks**

Reference count affects tasks asymmetrically: in progressive tasks such as Customization, adding more subjects directly increases the difficulty of preserving every identity and attribute, whereas in non-progressive tasks (Illustration, Spatial, Temporal), additional references often supply richer contextual cues rather than pure difficulty. Comparing four sampling ratios across 1-3, 4-5, 6-7, and 8-10 inputs (1:1:1:1, 2:2:3:3, 1:2:3:4, and 1:3:7:9) shows that upweighting high-count samples substantially improves 6-10 image performance on Customization without harming 1-3 image quality, while Temporal remains insensitive. MacroData therefore adopts a 2:2:3:3 split (20K/20K/30K/30K) for Customization and a balanced 1:1:1:1 split (25K each) for the remaining three tasks, yielding an overall mean of 5.44 references per sample (5.84 for Customization) with a peak of ~59K samples at 6 references. Co-training with 10% T2I data further preserves general text-to-image fidelity without wasted compute.

**3. Dynamic-Resolution Fine-Tuning: Scaling open-source backbones to 10 references within bounded sequence length**

Because visual tokens grow linearly with the number of reference images, naive fixed-resolution conditioning quickly hits sequence-length and memory limits. Across Bagel, OmniGen2, and Qwen-Image-Edit-2511, the authors apply a dynamic resolution schedule: $1024\times1024$ for 1-2 inputs, $768\times768$ for 3-5 inputs, and $512\times512$ for 6-10 inputs, capping generated outputs at $768\times768$ (and ViT input tokens in Bagel at $336\times336$). For OmniGen2, whose baseline architecture hard-codes image embeddings for at most 5 inputs, the embedding table is expanded to 10 slots with normal initialization, enabling all three backbones to natively ingest up to 10 references.

**4. Long-Context Token Selection: Filtering redundant visual tokens at inference for efficiency and denoising**

Even after long-context fine-tuning, attending over all visual tokens across 10 images introduces background noise and computational overhead. The paper systematically evaluates three training-free token selection strategies at inference: **Block-wise** retains top-$K$ token blocks using mean block query-key attention scores; **Image-wise** selects top-$K$ reference images per output token during diffusion based on query-to-mean-image-key scores; and **Text-aligned** retains top-$K$ tokens per image during prefilling via text-image and image-image attention scores, pruning the remainder. Image-wise selection degrades cross-reference blending by dropping whole images, whereas Block-wise and Text-aligned both surpass the full-token baseline by suppressing irrelevant context—Text-aligned outperforms the baseline even at 30% token retention, with VAE tokens proving more critical for few inputs and ViT tokens increasingly valuable at higher image counts.

**5. MacroBench Graded Evaluation: Two-dimensional stratification with geometric and harmonic aggregation**

To pinpoint where models break down across tasks and input scales, MacroBench curates 4,000 strictly held-out test pairs (4 tasks $\times$ 4 reference-count bins $\times$ 250 samples). Observing that GPT-4.1 degrades markedly on multi-image 3D spatial judging, the authors run a 280-sample human validation study and select Gemini-3-Flash as judge (achieving 0.821 Overall Pearson correlation vs. 0.555 for GPT-4.1). Each task is scored on two 1-10 metrics: Image Consistency (ICS) and Prompt Following (PFS) for Customization; Text Consistency (TCS) and ICS for Illustration; View Transformation (VTS) and Content Consistency (CCS) for Spatial; and CCS and Image Sequence Consistency (ISCS) for Temporal, supplying ground-truth target images to the judge for Spatial and Temporal. Per-sample scores take the geometric mean to penalize single-dimension collapse, and Customization ICS takes the harmonic mean across all $n$ references so omitting any single subject heavily suppresses the score:

$$
S = \sqrt{M_1 \times M_2}, \qquad \mathrm{ICS} = \frac{n}{\sum_{i=1}^{n}\frac{1}{\mathrm{ICS}_i}}
$$

### Loss & Training
Each open-source backbone retains its native generative objective and is fine-tuned on MacroData mixed with 10% T2I data:
- **Bagel**: Fine-tuned with FSDP on 32 NVIDIA H800 GPUs (4 nodes), frozen ViT encoder, token-based dynamic batching up to 32,768 tokens, learning rate $2\times10^{-5}$.
- **OmniGen2**: Fine-tuned with DeepSpeed on 32 NVIDIA H800 GPUs (4 nodes), global batch size 64, learning rate $8\times10^{-7}$, with image embeddings extended from 5 to 10 slots.
- **Qwen-Image-Edit-2511**: DiT component fine-tuned with DeepSpeed on 128 NVIDIA H800 GPUs (16 nodes), learning rate $1\times10^{-5}$.

## Key Experimental Results

### Main Results
On MacroBench (combining 1-3/4-5 into 1-5 and 6-7/8-10 into 6-10), fine-tuning on MacroData substantially improves all three open-source backbones and outperforms alternative datasets (Echo4o, MICo, OpenSubject) under identical architectures:

| Model | Customization (1-5 / 6-10) | Illustration (1-5 / 6-10) | Spatial (1-5 / 6-10) | Temporal (1-5 / 6-10) | MacroBench Avg $\uparrow$ |
|------|------|------|------|------|------|
| Nano Banana Pro (Closed) | 9.41 / 7.60 | 9.12 / 8.88 | 3.28 / 3.20 | 8.21 / 7.25 | 7.12 |
| GPT-Image-1.5 (Closed) | 9.62 / 8.76 | 8.90 / 8.84 | 3.32 / 4.24 | 8.48 / 7.84 | 7.50 |
| BAGEL | 5.37 / 2.53 | 4.51 / 4.34 | 0.67 / 0.53 | 3.36 / 2.93 | 3.03 |
| BAGEL + Echo4o | 6.95 / 3.98 | 4.52 / 4.14 | 0.76 / 0.80 | 3.19 / 2.41 | 3.34 |
| BAGEL + MICo | 6.32 / 2.84 | 4.79 / 4.62 | 0.81 / 0.80 | 3.85 / 3.53 | 3.44 |
| **Bagel + Ours** | **8.92 / 7.12** | **5.69 / 5.56** | **3.32 / 3.48** | **6.23 / 5.40** | **5.71** |
| OmniGen2 | 5.21 / 2.27 | 4.72 / 3.80 | 0.67 / 1.01 | 3.00 / 2.41 | 2.89 |
| OmniGen2 + OpenSubject | 5.09 / 2.34 | 4.48 / 3.64 | 1.06 / 1.51 | 3.21 / 2.62 | 2.99 |
| **OmniGen2 + Ours** | **7.30 / 4.45** | **4.68 / 4.25** | **1.82 / 1.40** | **4.97 / 4.07** | **4.11** |
| Qwen-Image-Edit-2511 | 6.41 / 0.92 | 4.69 / 2.17 | 1.57 / 0.63 | 4.02 / 1.14 | 2.69 |
| **Qwen + Ours** | **8.31 / 4.69** | **5.04 / 3.49** | **2.76 / 2.60** | **5.03 / 2.98** | **4.36** |

On the external OmniContext benchmark (1-3 reference Customization), Bagel fine-tuned solely on MacroData's Customization subset reaches **8.26**, surpassing Echo4o (8.09) and MICo (7.42), while Qwen + Ours All reaches **8.45** among open-source models (vs. 8.96 for Nano Banana Pro and 9.25 for GPT-Image-1.5).

### Ablation Study
Cross-task ablation on Bagel comparing single-subset fine-tuning (100K samples each, 1/4 iterations) against full four-task co-training:

| Config | Customization (1-5 / 6-10) | Illustration (1-5 / 6-10) | Spatial (1-5 / 6-10) | Temporal (1-5 / 6-10) | MacroBench Avg $\uparrow$ |
|------|------|------|------|------|------|
| Bagel (Baseline) | 5.37 / 2.53 | 4.51 / 4.34 | 0.67 / 0.53 | 3.36 / 2.93 | 3.03 |
| Bagel + Customization | 8.61 / 6.43 | 5.19 / 4.92 | 0.81 / 0.64 | 4.43 / 3.17 | 4.27 |
| Bagel + Illustration | 5.46 / 2.16 | **5.93 / 5.70** | 1.21 / 1.22 | 5.14 / 4.59 | 3.92 |
| Bagel + Spatial | 5.08 / 2.24 | 4.89 / 4.78 | 2.72 / 2.98 | 4.99 / 4.13 | 3.97 |
| Bagel + Temporal | 5.25 / 1.87 | 4.96 / 4.84 | 1.05 / 1.07 | 6.17 / 5.19 | 3.80 |
| **Bagel + All (Full)** | **8.92 / 7.12** | 5.69 / 5.56 | **3.32 / 3.48** | **6.23 / 5.40** | **5.71** |

Inference-time long-context strategies evaluated on MacroBench Customization (token selection, think-before-generation, and collage proxy):

| Strategy / Config | 1-3 | 4-5 | 6-7 | 8-10 | Avg $\uparrow$ | Note |
|------|------|------|------|------|------|------|
| Bagel + Ours (Full Baseline) | 9.00 | 8.84 | 8.01 | 6.23 | 8.02 | Full visual token attention |
| Block-wise (90%) | 9.04 | 9.06 | 8.19 | 6.54 | **8.21** | Block sparse attention beats baseline |
| Image-wise (50% Image) | 8.32 | 7.95 | 7.40 | 5.99 | 7.42 | Hurts cross-reference blending |
| Text-aligned (30%) | 9.03 | 9.02 | 7.90 | 6.48 | 8.11 | Beats baseline with only 30% tokens |
| Text-aligned (w/ only VAE) | 9.04 | 8.84 | 8.01 | **6.82** | 8.18 | Strongest gain on 8-10 references |
| Bagel + Ours w/ Think | 6.04 | 4.50 | 3.10 | 2.40 | 4.01 | Sharp drop without multi-image CoT training |
| Bagel + Ours w/ Collage | 7.73 | 6.11 | 4.96 | 3.59 | 5.60 | Per-image resolution loss hurts detail |

### Key Findings
- **Strong cross-task synergy**: Full four-task co-training (5.71) outperforms single-subset specialists on Customization, Spatial, and Temporal, and every single-subset model still improves over base Bagel (3.03) across non-target tasks. On Spatial tasks, Bagel + Ours (3.40 average across bins) even surpasses closed-source Nano Banana Pro (3.24).
- **Data scaling and T2I mixing sweet spots**: Customization performance climbs fastest from 1K to 10K samples and begins showing diminishing returns from 10K to 20K, while scaling to 100K stabilizes convergence. Mixing 10% T2I data recovers GenEval performance effectively, with higher T2I ratios yielding negligible marginal gains.
- **Common multi-reference shortcuts fail**: Zero-shot "think-before-generation" drops Bagel + Ours Customization performance from 8.02 to 4.01, and packing references into a single grid collage drops it to 5.60 due to resolution compression—confirming that native long-context multi-reference training cannot be easily bypassed.
- **Token selection improves both efficiency and quality**: Text-aligned selection retains strong gains even at 30% retention (8.11) or with 10% additional pruning (8.16), indicating substantial background redundancy in multi-reference visual contexts; retaining VAE tokens matters more for few references, while ViT tokens grow more important as reference counts scale.

## Highlights & Insights
- **Four orthogonal task dimensions move beyond customization-only data**: Structuring multi-reference supervision across Customization, Illustration, Spatial, and Temporal tasks—and proving they mutually reinforce one another—provides a concrete data recipe for general in-context image generation.
- **Progressive vs. non-progressive reference-count allocation**: Distinguishing tasks where difficulty scales with input count (Customization, 2:2:3:3) from tasks where extra inputs supply helpful context (1:1:1:1) is a practical data-curation insight transferable to multi-document RAG and long-video benchmarks.
- **Calibrated judge selection and failure-sensitive scoring**: Validating judges against 280 human-annotated samples exposes GPT-4.1's weakness on multi-view 3D evaluation, while harmonic mean for Customization ICS and geometric mean across metric pairs prevent models from gaming scores by ignoring hard references.
- **Informative negative results on inference heuristics**: Empirically disproving collage proxies and untrained think-before-generation clarifies where architectural and training efforts actually pay off, while highlighting text-aligned token selection as an effective plug-and-play optimization.

## Limitations & Future Work
- **Residual degradation at 6-10 references**: Even after MacroData fine-tuning, models still drop subjects or blend attributes when handling 8-10 references (e.g., generating three people instead of four or swapping hairstyles), and a clear gap remains relative to GPT-Image-1.5 (7.50) and Nano Banana Pro (7.12).
- **Fine-detail perception and text rendering weaknesses**: Failure cases reveal garbled text rendering and missed small accessories in Illustration, missing scoreboards or wrong clothing colors in Temporal, and occasional left/right viewpoint confusion in Spatial tasks.
- **Reliance on closed-source distillation and fixed benchmark scope**: The Customization subset depends on Nano Banana Pro for target synthesis and Gemini models for filtering, inheriting potential teacher biases, while MacroBench currently covers four predefined task templates rather than open-ended in-the-wild multi-image editing.
- **Future directions**: Integrating sparse attention and dedicated multi-image token representations natively during training, adopting checklist-style fine-grained evaluation in MacroBench, and explicitly training multi-reference reasoning chains are promising next steps.

## Related Work & Insights
- **vs Echo4o / MICo / OpenSubject**: Prior in-context generation datasets rely on closed-source distillation or web/video matching but remain largely restricted to customization/editing with 1-5 references; MacroData scales to 10 references across four complementary tasks and consistently outperforms them under identical backbones on both MacroBench and OmniContext.
- **vs OmniContext**: OmniContext evaluates only customization with at most three input images, whereas MacroBench scales to 1-10 references across four task families and validates a stronger multimodal judge (Gemini-3-Flash) against human scores.
- **vs Bagel / OmniGen2 / Qwen-Image-Edit-2511**: These open-source unified models already possess capable multimodal architectures but lacked structured long-context multi-reference supervision; MACRO demonstrates that data curation and dynamic-resolution fine-tuning alone unlock major gains without redesigning the core generator.

## Rating
- Novelty: ⭐⭐⭐⭐ Clearly diagnoses the long-context data and evaluation bottleneck with a well-structured four-dimensional data recipe and progressive/non-progressive ratio insight, while relying on existing backbones for modeling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three open-source backbones, two closed-source SOTA models, three competing datasets, cross-task ablations, data scaling, human-judge correlation, token selection, and failure cases.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-organized, and transparent about pipeline details, evaluation formulas, training hyperparameters, and failure modes.
- Value: ⭐⭐⭐⭐⭐ MacroData (400K) and MacroBench (4,000) fill a major gap in open-source multi-reference image generation and offer immediately reusable data and evaluation resources.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] MultiBanana: A Challenging Benchmark for Multi-Reference Text-to-Image Generation](../../CVPR2026/image_generation/multibanana_a_challenging_benchmark_for_multi_reference_text_to_image_generation.md)
- [\[AAAI 2026\] LongT2IBench: A Benchmark for Evaluating Long Text-to-Image Generation with Graph-structured Annotations](../../AAAI2026/image_generation/longt2ibench_a_benchmark_for_evaluating_long_text-to-image_generation_with_graph.md)
- [\[CVPR 2026\] Re-Align: Structured Reasoning-guided Alignment for In-Context Image Generation and Editing](../../CVPR2026/image_generation/re-align_structured_reasoning-guided_alignment_for_in-context_image_generation_a.md)
- [\[AAAI 2026\] LongLLaDA: Unlocking Long Context Capabilities in Diffusion LLMs](../../AAAI2026/image_generation/longllada_unlocking_long_context_capabilities_in_diffusion_llms.md)
- [\[ICLR 2027\] MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing](mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing.md)

</div>

<!-- RELATED:END -->
