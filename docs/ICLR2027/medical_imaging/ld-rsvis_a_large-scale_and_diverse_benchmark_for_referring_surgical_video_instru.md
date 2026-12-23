---
title: >-
  [Paper Note] LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation
description: >-
  [ICLR 2027][Medical Imaging][Referring Surgical Video Instrument Segmentation] LD-RSVIS introduces a 3,536-video, 1.09M-frame RSVIS benchmark with no/single/multi-target expressions and the two-stage Cascade-RSVIS baseline reaching 37.4% J&F.
tags:
  - ICLR 2027
  - Medical Imaging
  - Referring Surgical Video Instrument Segmentation
  - Surgical Video Benchmark
  - SAM 2
date: 2026-12-19
content_hash: 032bdffc28637d30
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/) for clean math rendering, diagrams, and cross-venue search.

# LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation

**Conference**: ICLR 2027  
**arXiv**: [2609.23067](https://arxiv.org/abs/2609.23067)  
**OpenReview**: [https://openreview.net/forum?id=KCPl6bitBT](https://openreview.net/forum?id=KCPl6bitBT)  
**Area**: Medical Imaging  
**Keywords**: referring surgical video instrument segmentation, surgical video benchmark, multi-target and no-target referring, SAM 2, cascaded context mining  
**Web**: [https://en.papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/](https://en.papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/)  

## TL;DR
To address the small scale and single-target-only limitation of existing referring surgical video instrument segmentation (RSVIS) benchmarks, this paper introduces LD-RSVIS—a 3,536-video, 1.09M-frame benchmark spanning no-target, single-target, and multi-target expressions—along with Cascade-RSVIS, a two-stage SAM 2-based baseline that achieves 37.4% $\mathcal{J}\&\mathcal{F}$ on LD-RSVIS (+4.3% over FlowRVS).

## Background & Motivation
Referring surgical video instrument segmentation (RSVIS) requires segmenting specified surgical instruments or their semantic parts throughout a surgical video given a natural language description, serving as a foundational capability for surgical robotics and intelligent surgical assistants. Although prior benchmarks such as EndoVis-RS, Ref-EndoVis, UniPVOS, and Surg-IMotion initiated research in this area, two structural bottlenecks have held back real-world generalization. First, every existing RSVIS dataset contains fewer than 350 video sequences overall and fewer than 100 test sequences, which is too small for large-scale representation learning and leaves evaluations vulnerable to video-level variance. Second, all prior benchmarks assume strictly single-target referring expressions, forcing models to predict one and only one instrument per sequence.

In clinical minimally invasive surgery, however, natural language queries frequently refer to multiple instruments participating in the same maneuver or describe an instrument that never appears in the current clip; models trained solely under single-target assumptions hallucinate masks onto visually similar distractors when the target is absent. Moreover, surgical videos exhibit frequent smoke, blood, occlusion, and repeated instrument entry and exit, making single-pass text-to-mask decoding fragile under severe appearance shifts. With the availability of 15 diverse public surgical video datasets covering segmentation, phase recognition, workflow analysis, and pretraining—alongside SAM 2's strong video memory architecture—it becomes feasible to build both a general-purpose RSVIS benchmark and a stronger context-aware baseline.

**Core idea: curate LD-RSVIS from 15 public surgical video sources with multi-round manual verification to scale RSVIS by 10x and support no-target, single-target, and multi-target expressions, and pair it with Cascade-RSVIS, which first mines high-confidence target appearance context via multi-cue text representations and then performs IoU-weighted memory- and text-guided segmentation.**

## Method

### Overall Architecture
This work delivers two tightly coupled components: the LD-RSVIS benchmark and the Cascade-RSVIS baseline. On the benchmark side, LD-RSVIS curates 3,536 representative continuous clips from 15 public surgical datasets, pairs them with expert-authored expressions covering whole instruments and semantic parts across three referring settings, and refines 3.85M spatiotemporal masks through multi-round expert inspection. On the modeling side, Cascade-RSVIS extends SAM 2 (Hiera-B+ image encoder, memory encoder, memory attention, and mask decoder) with a RoBERTa text encoder and runs a cascaded two-stage inference pipeline: after constructing a multi-cue textual representation, Target-Context Mining (TCM) locates reliable target appearance cues (or short-circuits to an empty mask sequence when no target is present), and Context-Guided Segmentation (CGS) fuses those cues into an IoU-weighted memory that jointly guides full-video decoding alongside the referring text.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["LD-RSVIS Benchmark Construction<br/>15-source curation + 3 referring settings"] --> B["Multi-Cue Textual Representation<br/>word + sentence + learnable queries"]
    A --> C["Target-Context Mining (TCM)<br/>cross-attention + presence gate + Top-K"]
    B --> C
    C -->|max presence score < 0| E["Output empty masks (no-target)"]
    C -->|target present: Top-K frames & masks| D["Context-Guided Segmentation (CGS)<br/>IoU-weighted memory + temporal SA decoder"]
    B --> D
    D --> F["Full-video frame-level masks"]
```

### Key Designs

**1. LD-RSVIS Benchmark Construction: Scaling surgical diversity and generalizing referring settings**

Rather than sourcing clips solely from existing surgical segmentation datasets, the authors pool videos from 15 public datasets spanning five surgical understanding domains—scene segmentation/detection, phase and action recognition, workflow analysis, task/activity recognition, and large-scale pretraining (including MultiBypass140, SurgeYoutube, HeiCo, SurgVU, and Cholec80). Sampled uniformly at 1 fps, the resulting benchmark comprises 3,536 videos (1.09M frames, average length 308 frames) spanning 30 surgical instrument classes across 25 surgical procedures. To eliminate train-test leakage, clips extracted from the same original long surgical recording are strictly isolated into either the training split (2,853 videos, 47,500 expressions) or the test split (683 videos, 11,166 expressions).

Inspired by generalized referring expression segmentation (GRES), LD-RSVIS annotates 58,666 expressions describing both whole instruments and fine-grained semantic parts (such as instrument tips) across three settings: 34,744 single-target (STE), 14,144 multi-target (MTE), and 9,778 no-target (NTE) expressions. Annotation follows a multi-round quality-control loop in which domain experts author expressions and initial frame masks, volunteer teams propagate full spatiotemporal masklets, and experts unanimously audit boundary quality, completeness, temporal consistency, and target identity before acceptance. Independent re-annotation of 50 randomly sampled sequences by external experts yields an IoU of 0.93, confirming high annotation reliability.

**2. Multi-Cue Textual Representation: Combining word-level, holistic, and learned complementary cues**

Surgical referring expressions often combine instrument taxonomy, anatomical part references, spatial relations, and tool interactions, which a single pooled sentence vector can blur while raw word tokens lack global synthesis. Cascade-RSVIS therefore encodes the expression with RoBERTa to obtain word embeddings, applies average pooling for a global sentence feature, and introduces $N_q$ ($=3$) learnable queries that attend to the word embeddings via cross-attention followed by self-attention to distill complementary fine-grained cues. Concatenating the word, sentence, and query features produces a unified multi-cue textual representation injected into both TCM and CGS, improving referring accuracy with minimal overhead.

**3. Target-Context Mining (TCM): Distilling discriminative appearance cues and gating no-target clips**

Text alone struggles to disambiguate visually similar instruments under occlusion or motion blur, yet most surgical clips contain at least a few clear, unobstructed frames where the referred target is easier to localize. TCM injects the multi-cue text representation into per-frame Hiera-B+ visual features via cross-attention with residual connections, then applies SAM 2's mask decoder to predict each frame's mask, estimated IoU score, and object-presence score.

TCM then performs both no-target rejection and context selection. Following SAM 2's presence convention, if the maximum object-presence score across the sequence is negative, Cascade-RSVIS immediately outputs an all-empty mask sequence. Otherwise, it retains frames with non-negative presence scores and selects the Top-$K$ ($K=3$) frames ranked by predicted IoU, packaging their visual features, predicted masks, and IoU scores as target context for the second stage so noisy frames cannot corrupt memory construction.

**4. Context-Guided Segmentation (CGS): IoU-weighted memory fusion and text-temporal decoding**

Given the Top-$K$ target context from TCM, CGS encodes each selected frame-mask pair through SAM 2's memory encoder and applies self-attention across the $K$ memory features to enable cross-frame appearance interaction. Instead of uniform averaging or purely learned gating, CGS aggregates the interacted memory features into a single fused memory weighted by softmax-normalized predicted IoU scores:

$$\tilde{\mathcal{M}}_{\text{CGS}} = \sum_{i \in \mathcal{K}} \omega_i \cdot \bar{\mathcal{M}}_i, \qquad \omega_i = \frac{\exp(s_i^{\text{TCM}})}{\sum_{j \in \mathcal{K}} \exp(s_j^{\text{TCM}})}$$

This quality-aware weighting lets sharper, higher-confidence reference frames anchor the target appearance prototype. CGS injects the fused memory into all video frame features via SAM 2's memory attention, re-injects the multi-cue textual representation through cross-attention with a residual connection, models temporal interactions across frames via self-attention, and decodes the final masks with SAM 2's mask decoder.

### Loss & Training
Cascade-RSVIS supervises both TCM and CGS with SAM 2's composite frame-level objectives (focal loss, dice loss, IoU loss, and binary cross-entropy loss), summed across all frames to form $\mathcal{L}_{\text{TCM}}$ and $\mathcal{L}_{\text{CGS}}$. Optimization proceeds stage-wise on two NVIDIA A100 (40GB) GPUs (~20 hours total): TCM is trained for 18 epochs and then frozen while CGS is trained for 24 epochs using AdamW, batch size 2, $896\times 896$ input resolution, and initial learning rates of $5\times 10^{-6}$ for pretrained parameters and $1\times 10^{-4}$ for newly added modules. The full model has 292M parameters; at inference time, videos are processed in 8-frame clips ($L=8$) on a single A100 GPU, requiring 16 GB peak memory and running at 25 fps.

## Key Experimental Results

### Main Results
Twelve representative methods—3 surgical RSVIS models and 9 general RVOS models—are trained on $\text{LD-RSVIS}_{\text{Tra}}$ and evaluated on $\text{LD-RSVIS}_{\text{Tst}}$ using region similarity $\mathcal{J}$, contour accuracy $\mathcal{F}$, and their average $\mathcal{J}\&\mathcal{F}$. For no-target expressions (NTE), both $\mathcal{J}$ and $\mathcal{F}$ equal 1 only if the entire predicted sequence is empty, and 0 otherwise.

| Method | Category / Venue | Overall $\mathcal{J}$ | Overall $\mathcal{F}$ | Overall $\mathcal{J}\&\mathcal{F}$ | MTE $\mathcal{J}\&\mathcal{F}$ | STE $\mathcal{J}\&\mathcal{F}$ | NTE $\mathcal{J}\&\mathcal{F}$ |
|--------|------------------|-----------------------|-----------------------|--------------------------------------|----------------------------------|----------------------------------|----------------------------------|
| VIS-Net | Surgical RSVIS (T-MI'24) | 20.8 | 18.6 | 19.7 | 17.6 | 23.3 | 14.7 |
| ReferFormer | General RVOS (CVPR'22) | 19.0 | 23.6 | 21.3 | 27.6 | 23.7 | 10.3 |
| LMPM | General RVOS (ICCV'23) | 25.5 | 27.3 | 26.4 | 38.2 | 22.4 | 22.7 |
| ReSurgSAM2 | Surgical RSVIS (MICCAI'25) | 27.0 | 29.6 | 28.3 | 31.1 | 28.0 | 26.1 |
| SurgRef | Surgical RSVIS (AAAI'26) | 29.4 | 27.8 | 28.6 | 37.1 | 26.8 | 23.8 |
| DsHmp | General RVOS (CVPR'24) | 24.7 | 33.3 | 29.0 | 37.5 | 26.8 | 25.0 |
| SAMWISE | General RVOS (CVPR'25) | 28.8 | 32.2 | 30.5 | 35.1 | 35.8 | 15.4 |
| ReferDINO | General RVOS (ICCV'25) | 29.2 | 33.6 | 31.4 | 33.8 | 37.3 | 17.3 |
| ReferMo | General RVOS (CVPR'26) | 31.6 | 32.0 | 31.8 | 38.5 | 38.2 | 12.4 |
| FlowRVS | General RVOS (ICLR'26) | 29.8 | 36.4 | 33.1 | 38.7 | 38.8 | 16.2 |
| **Cascade-RSVIS (Ours)** | **Surgical RSVIS** | **36.1** | **38.7** | **37.4** | **39.8** | **39.6** | **30.6** |

Cascade-RSVIS also transfers strongly to existing public benchmarks: on EndoVis-RS it achieves 59.8% mAP on RS17 (+1.7% over FlowRVS) and 65.3% mAP on RS18 (+1.3%), and on Ref-EndoVis (tool subset) it achieves 80.6% $\mathcal{J}\&\mathcal{F}$ on Ref17 (+1.4%) and 82.6% on Ref18 (+0.8%).

### Ablation Study
Component and hyperparameter ablations on $\text{LD-RSVIS}_{\text{Tst}}$:

| Ablation Axis | Config | $\mathcal{J}$ | $\mathcal{F}$ | $\mathcal{J}\&\mathcal{F}$ | Note |
|---------------|--------|---------------|---------------|------------------------------|------|
| Cascade framework | TCM alone | 28.9 | 32.5 | 30.7 | -6.7% without context-guided memory |
| Cascade framework | **Cascade TCM + CGS (full model)** | **36.1** | **38.7** | **37.4** | full two-stage pipeline |
| Multi-cue text | Word feat. only | 33.7 | 36.3 | 35.0 | baseline text encoding |
| Multi-cue text | Word + Sentence feat. | 34.6 | 37.6 | 36.1 | +1.1% from holistic semantics |
| Multi-cue text | Word + Query feat. | 35.2 | 38.0 | 36.6 | +1.6% from learnable queries |
| Multi-cue text | **Word + Sentence + Query ($N_q=3$)** | **36.1** | **38.7** | **37.4** | best synergy ($N_q=1/5/7$: 36.5/36.9/36.7) |
| Context fusion | Addition | 34.8 | 37.2 | 36.0 | equal weights ignore mask quality |
| Context fusion | Gated fusion | 35.6 | 38.2 | 36.9 | learned weights outperform addition |
| Context fusion | **IoU-weighted addition** | **36.1** | **38.7** | **37.4** | mask-quality scores give best weighting |
| Top-$K$ in TCM | $K=1$ / **$K=3$** / $K=5$ | 34.9 / **36.1** / 35.9 | 37.5 / **38.7** / 38.3 | 36.2 / **37.4** / 37.1 | too few limits diversity; too many adds noise |

### Key Findings
- **Context-guided memory is the dominant driver**: Removing CGS and relying on TCM alone drops $\mathcal{J}\&\mathcal{F}$ by 6.7 points (37.4% to 30.7%), confirming that mining target appearance cues from the video before final decoding is crucial under surgical appearance shifts.
- **No-target referring exposes severe false-positive failures in general RVOS**: Top general RVOS models such as ReferMo (12.4%), SAMWISE (15.4%), and FlowRVS (16.2%) collapse on NTE due to hallucinating masks on absent targets; TCM's presence gating lifts Cascade-RSVIS to 30.6% (+14.4% over FlowRVS), though substantial headroom remains.
- **LD-RSVIS is far harder than prior surgical benchmarks**: Methods scoring above 80% $\mathcal{J}\&\mathcal{F}$ on Ref-EndoVis fall below 38% overall on LD-RSVIS, reflecting the combined challenge of cross-procedure diversity, fine-grained part-level expressions, and multi-/no-target disambiguation.
- **Consistent inverted-U sensitivity for $K$ and $N_q$**: Both $K=3$ reference frames and $N_q=3$ learnable text queries sit at clear empirical optima, with larger values introducing noisy masks or redundant textual cues.

## Highlights & Insights
- **Foundational benchmark for realistic surgical referring segmentation**: By scaling RSVIS by an order of magnitude (3,536 videos, 3.85M masks) and introducing multi-target, no-target, and part-level referring expressions, LD-RSVIS aligns benchmark evaluation with actual clinical assistant workflows.
- **Simple yet reusable self-mined memory paradigm**: Rather than adding heavy optical flow or LLM reasoning modules, Cascade-RSVIS turns SAM 2's own top-$K$ predicted masks into an IoU-weighted memory prototype, delivering a +6.7% jump; this "mine high-confidence visual prototypes then fuse by predicted quality" pattern transfers directly to general RVOS and industrial video inspection under heavy occlusion.
- **Rigorous leakage control and quality auditing**: Isolating clips from the same source procedure across train/test splits and quantifying inter-annotator agreement (0.93 IoU across 50 re-labeled sequences) establishes a strong curation standard for medical video benchmarks.

## Limitations & Future Work
- **Author-acknowledged limitations**: Cascade-RSVIS still struggles when tiny instrument parts are heavily occluded or multiple visually indistinguishable instruments appear simultaneously, and it lacks explicit motion or trajectory modeling to maintain identity during rapid movement.
- **Dataset and inference constraints**: Multi-round manual spatiotemporal annotation is labor-intensive and limits rapid scaling to new clinical centers, while inherited imbalances across the 15 source datasets still necessitate prospective clinical validation. At inference time, splitting long videos into 8-frame clips ($L=8$) restricts long-range temporal consistency and clip-wide no-target decision making.
- **Future directions**: Incorporating explicit instrument-instrument spatial interaction, motion-aware trajectory correspondence, and streaming long-term memory for global no-target detection are promising next steps.

## Related Work & Insights
- **vs EndoVis-RS / Ref-EndoVis / UniPVOS / Surg-IMotion**: Prior RSVIS datasets contain only 25–319 videos and support single-target expressions exclusively (with Ref-EndoVis and UniPVOS also including tissues); LD-RSVIS expands to 3,536 videos across 25 procedures and adds multi-target, no-target, and part-level referring expressions.
- **vs ReSurgSAM2**: ReSurgSAM2 also builds on SAM 2 using credible initial-frame selection and diversity-driven memory for long-term tracking, but lacks Cascade-RSVIS's cascaded multi-cue context mining and IoU-weighted memory aggregation, trailing by 9.1% overall $\mathcal{J}\&\mathcal{F}$ on LD-RSVIS (28.3% vs 37.4%).
- **vs FlowRVS / ReferMo**: Recent general RVOS baselines transfer well to single- and multi-target surgical referring, yet fail sharply on no-target expressions (12.4%–16.2%); Cascade-RSVIS outperforms them across all three settings while more than doubling NTE accuracy.

## Rating
- Novelty: ⭐⭐⭐⭐ Major benchmark contribution introducing large-scale cross-procedure diversity and generalized referring settings to RSVIS, paired with a clean though incremental SAM 2 cascade baseline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Fairly retrains and evaluates 12 surgical and general RVOS baselines across all three referring regimes, transfers to two public benchmarks, and includes thorough ablations plus external annotation auditing.
- Writing Quality: ⭐⭐⭐⭐ Well-structured and transparent with detailed appendices (aside from minor table cross-reference typos in Section 5.2 and quoting STE $\mathcal{F}$ instead of $\mathcal{J}\&\mathcal{F}$ in Section 5.1 prose).
- Value: ⭐⭐⭐⭐⭐ A 10x larger, clinically realistic, high-quality benchmark that is well positioned to become the standard evaluation suite for referring surgical video segmentation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] OphNet: A Large-Scale Video Benchmark for Ophthalmic Surgical Workflow Understanding](../../ECCV2024/medical_imaging/ophnet_a_large-scale_video_benchmark_for_ophthalmic_surgical_workflow_understand.md)
- [\[ICLR 2027\] Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation](structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta.md)
- [\[ICLR 2027\] SCOPE-4D: Endoscopic 4D Geometry Foundation Models](scope-4d_endoscopic_4d_geometry_foundation_models.md)
- [\[ICLR 2027\] A Common Measure of Communication for Speech Brain-Computer Interfaces](a_common_measure_of_communication_for_speech_brain-computer_interfaces.md)
- [\[ICCV 2025\] GEMeX: A Large-Scale, Groundable, and Explainable Medical VQA Benchmark for Chest X-ray Diagnosis](../../ICCV2025/medical_imaging/gemex_a_large-scale_groundable_and_explainable_medical_vqa_benchmark_for_chest_x.md)

</div>

<!-- RELATED:END -->
