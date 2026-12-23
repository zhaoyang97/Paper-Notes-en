---
title: >-
  [Paper Note] MedHorizon: Towards Long-context Medical Video Understanding in the Wild
description: >-
  [NeurIPS2026][Medical Imaging][long-context video understanding] MedHorizon introduces a 759-hour uncurated medical video benchmark with 0.166% extreme evidence sparsity, evaluating 22 MLLMs and revealing non-monotonic frame scaling, dual bottlenecks in evidence retrieval and interpretation, and attention drift toward anatomical redundancy.
tags:
  - "NeurIPS2026"
  - "Medical Imaging"
  - "long-context video understanding"
  - "multimodal large language models"
  - "sparse evidence retrieval"
  - "multi-hop clinical reasoning"
date: 2026-10-30
content_hash: 2538d7f78a9ba126
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/medhorizon_towards_long_context_medical_video_understanding_in_the_wild/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/medhorizon_towards_long_context_medical_video_understanding_in_the_wild/) for clean math rendering, diagrams, and cross-venue search.

# MedHorizon: Towards Long-context Medical Video Understanding in the Wild

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06537](https://arxiv.org/abs/2605.06537)  
**Area**: Video Understanding  
**Keywords**: long-context video understanding, multimodal large language models, medical video benchmark, sparse evidence retrieval, multi-hop clinical reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/medhorizon_towards_long_context_medical_video_understanding_in_the_wild/](https://en.papernotes.org/NeurIPS2026/video_understanding/medhorizon_towards_long_context_medical_video_understanding_in_the_wild/)  

## TL;DR

MedHorizon presents an in-the-wild benchmark comprising 759 hours of uncurated clinical procedures across 8 datasets to evaluate full-procedure medical video understanding; with an ultra-sparse evidence ratio of only 0.166%, extensive evaluation of 22 representative MLLMs reveals that the strongest system achieves merely 41.1% accuracy, highlighting non-monotonic frame scaling, dual bottlenecks in retrieval and clinical interpretation, and severe attention drift toward redundant anatomy.

## Background & Motivation

Long medical video understanding is critical for clinical quality control, mucosal inspection in endoscopy, anatomical coverage verification in fetal ultrasound, and surgical workflow parsing. In colonoscopy, gastroenterologists must inspect the entire mucosal wall across the entire withdrawal phase to ensure adequate bowel preparation and detect subtle adenomas; in obstetric ultrasound, standard diagnostic views and cine loops must be systematically confirmed across the entire examination; in laparoscopic and cardiac surgery, critical events and operative complications are separated by extended temporal intervals. However, current evaluations of medical multimodal large language models (MLLMs) remain largely restricted to static images, isolated short clips, or pre-segmented video snippets. By providing pre-localized video clips that already contain the target finding, existing benchmarks bypass the most challenging initial hurdle in real clinical practice: searching an expansive, visually homogeneous stream to localize weak diagnostic signals before reasoning over them.

The core tension between current evaluation paradigms and real-world clinical requirements stems from the unique spatiotemporal structure of medical video. Unlike open-domain videos where informative evidence is visually salient, dynamic, and discriminative, medical procedures feature extreme spatiotemporal redundancy combined with temporally sparse, spatially subtle, and context-dependent evidence. Adjacent frames predominantly display visually identical mucosal surfaces or anatomical tissue textures. Decisive clinical findings—such as diminutive polyps, micro-bleeding points during suturing, or transient instrument insertions—flash only within brief windows of hundreds of milliseconds to a few seconds, while their diagnostic meaning strictly depends on preceding anatomical landmarks and procedural phases. Consequently, existing models operating on uncurated procedural streams frequently fail to isolate rare findings amidst high background noise, or suffer from severe hallucinations due to lack of multi-hop contextual grounding.

To bridge the gap between clip-level evaluations and realistic clinical workflows, this paper introduces MedHorizon, an in-the-wild benchmark for full-procedure medical video understanding. The authors preserve 340 complete, uncurated procedural videos from 8 public clinical sources spanning 7 organ systems and two major clinical domains (diagnostic examination and surgery), totaling 759 decoded hours with procedures lasting up to 37.2 hours. **Core idea: establish MedHorizon as the first full-procedure in-the-wild medical long-video benchmark preserving complete clinical context with an ultra-sparse evidence ratio of 0.166% and 1,253 expert-grounded multi-hop multiple-choice questions, diagnosing and exposing the fundamental failure modes of MLLMs in retrieving sparse evidence, binding anatomical context, and aggregating long-range clinical observations under heavy visual redundancy.**

## Method

### Overall Architecture

The benchmark construction and diagnostic pipeline of MedHorizon is designed to prevent shortcut exploitation and enforce evidence-grounded evaluation over uncurated clinical videos. The workflow comprises three main stages: multi-source corpus curation and standardization, evidence-grounded candidate QA generation with adversarial distractor strengthening, and human-in-the-loop expert audit across multiple verification dimensions. During evaluation, models receive the raw, unsegmented video stream alongside a four-way multiple-choice question, and must autonomously search thousands of frames to retrieve weak evidence, bind clinical attributes, and perform multi-hop reasoning to select the correct clinical judgment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Raw Medical Long-Video Corpus<br/>8 public sources / 340 full procedures / 759 hours"] --> B["Multi-Source Data Curation & Standardization<br/>Identifier normalization / temporal track alignment"]
    B --> C["Evidence-Grounded QA Generation<br/>Reverse timestamp anchoring / sparse keyframe extraction"]
    C --> D["Distractor Strengthening & Linguistic Rewriting<br/>Clinically plausible distractors / balanced option space"]
    D --> E["Human-in-the-Loop Audit & Verification<br/>Four-fold check / filtering overrun & ambiguous items"]
    E --> F["Two-Tier Capability Taxonomy<br/>Fine-grained perception + multi-hop semantic reasoning"]
    F --> G["Model Diagnostics & Empirical Findings<br/>Frame scaling / modality ablation / attention drift"]
```

### Key Designs

**1. Multi-Source Data Curation & Standardization: assembling a long-tailed, multi-domain procedural corpus**
To avoid collapsing evaluation to a single surgical intervention or recording style, MedHorizon curates 340 raw videos from 8 established public datasets: AutoLaparo, Galar, GraSP, MultiBypass, PitVQA, REAL-Colon, TMVP, and US-Study. This collection spans 7 anatomical regions across laparoscopic hysterectomy, bariatric bypass, robot-assisted prostatectomy, pituitary surgery, mitral valvuloplasty, colonoscopy, capsule endoscopy, and routine obstetric ultrasound. The duration distribution exhibits an extensive long tail: numerous examinations exceed one hour, and the longest uninterrupted capsule endoscopy recording spans 37.2 hours. All videos undergo standardized decoding preserving the full temporal timeline from insertion/incision to withdrawal/closure, strictly prohibiting prefix truncation or clip trimming to replicate the exact signal-to-noise ratio encountered in clinical practice.

**2. Evidence-Grounded QA Generation: establishing ultra-sparse evidence ground truth**
To guarantee that every question is grounded in observable video evidence rather than subjective textual hallucination, candidate questions are reverse-engineered directly from professional source annotations. Every QA item is explicitly linked to an evidence unit: temporal intervals for procedural phase recognition (PR), step discrimination (SD), and anatomical region localization (RL); onset-centered transition windows for instrument recognition (IR); and expert lesion frame unions for lesion site, histology, and size binding (Site, Hist, Size). Formally, for a question $q$ associated with full video $V_q$ containing $N_q$ decoded frames and an evidence frame set $E_q$, the question-level evidence ratio is formulated as:

$$r_q = \frac{|E_q|}{N_q}$$

Across the 1,035 localizable questions, the mean evidence ratio is an ultra-sparse 0.166% (equivalent to 1.7 evidence frames per 1,000 video frames, with a median of 0.051%), making evidence localization 169 times sparser than general video grounding benchmarks such as QVHighlights.

**3. Distractor Strengthening & Linguistic Rewriting: eliminating textual shortcuts and enforcing clinical discrimination**
Standard VQA benchmarks often suffer from language shortcuts where LLMs predict answers based solely on syntactic heuristics. To neutralize this, distractors are systematically sampled from the exact clinical label space of the corresponding task, prioritizing temporally adjacent phases or visually confusable anatomical lesions from the same procedural family. For ranking and counting tasks, distractors represent adjacent numeric intervals or plausible clinical alternatives. Candidate items are subsequently rewritten into natural standalone queries using frontier language models while freezing the semantic meaning of the options, followed by option letter shuffling to ensure an evenly balanced answer key (A: 309, B: 303, C: 319, D: 322).

**4. Human-in-the-Loop Audit & Verification: four-fold verification layer**
To ensure rigorous clinical validity, three trained data reviewers conduct exhaustive audits on all 1,334 candidate items across four criteria: verifying video decodability and visual clarity; auditing question and option phrasing for grammatical correctness and clinical validity; inspecting whether the selected evidence frames unambiguously substantiate the gold option; and confirming that the final answer label matches the original expert annotation after shuffling and rewriting. Automated filtering and human verification successfully remove 81 invalid items (41 temporal overrun candidates and 40 ambiguous phase-transition instrument questions), resulting in a vetted evaluation set of 1,253 items.

**5. Two-Tier Capability Taxonomy: decoupling fine-grained perception from multi-hop semantic reasoning**
MedHorizon establishes a hierarchical evaluation schema that stratifies clinical competencies into two distinct tiers:
- Fine-grained understanding encompasses 8 localized perception tasks: procedural phase recognition (PR), step discrimination (SD), anatomical region localization (RL), bowel preparation quality scoring (BPQ), largest lesion identification (LLS), and lesion attribute binding across anatomical site (Site), histology (Hist), and morphological size (Size);
- Semantic reasoning evaluates cross-temporal evidence integration across three cognitive depths: one-hop visual-semantic mapping for instrument recognition (IR); two-hop comparative reasoning for procedural workload ranking (WR) and ranked step retrieval (RSR); and three-hop aggregative reasoning for count-proportion reasoning (CPR) and full-procedure lesion distribution analysis (LA).

## Key Experimental Results

### Main Results

The benchmark evaluates 22 representative MLLMs across four categories: closed-source commercial models, open-source general video MLLMs, specialized long-video sampling frameworks, and medical domain-specific MLLMs. For closed-source APIs, videos are sampled at 1 FPS and capped at 1,248 frames using uniform subsampling across the entire procedure. Open-source and medical models are evaluated under their maximum official configurations.

The following table summarizes the overall performance and representative task accuracies across the evaluated models:

| Model Category & Name | Size | Input Protocol | Overall Acc. (Ov.) | Phase Recog. (PR) | Region Local. (RL) | Polyp Site (Site) | Step Retrieval (RSR) | Count-Prop. (CPR) | Lesion Analysis (LA) |
|---|---|---|---|---|---|---|---|---|---|
| **Closed-Source MLLMs** | | | | | | | | | |
| GPT-5.4-mini | – | 1 FPS (≤1248) | 31.2 | 35.0 | 58.3 | 17.0 | 57.7 | 11.5 | 18.8 |
| GPT-5.4 | – | 1 FPS (≤1248) | 32.6 | 36.4 | 61.7 | 29.8 | 69.2 | 30.8 | 18.8 |
| Gemini-3.1-Pro-Preview | – | 1 FPS (≤1248) | **41.1** | 33.3 | 40.0 | 21.3 | **69.2** | **30.8** | 0.0 |
| Gemini-2.5-Flash | – | 1 FPS (≤1248) | 27.4 | 17.2 | **70.0** | 31.9 | 38.5 | 42.3 | 31.2 |
| Kimi-K2.5 | – | 1 FPS (≤1248) | 29.3 | 21.9 | 50.0 | 10.6 | 50.0 | 42.3 | 18.8 |
| Qwen3.5-Plus | – | 1 FPS (≤1248) | 28.1 | 38.9 | 60.0 | 8.5 | 69.2 | 30.8 | 18.8 |
| **Open-Source General MLLMs** | | | | | | | | | |
| Qwen3-VL-4B | 4B | 1 FPS | 23.1 | 21.5 | 20.0 | 12.8 | 65.4 | 11.5 | 28.1 |
| Qwen3-VL-8B | 8B | 1 FPS | 26.2 | 23.6 | 25.0 | 25.5 | 65.4 | 3.8 | 21.9 |
| InternVL3.5-8B | 8B | 64 frames | 27.0 | 24.4 | 25.0 | 17.0 | 65.4 | 19.2 | 28.1 |
| LLaVA-Video-72B | 72B | 1 FPS | 29.4 | 28.0 | 51.7 | 19.1 | 53.8 | 15.4 | 21.9 |
| **Specialized Long-Video Methods** | | | | | | | | | |
| AKS | 8B | 128 frames | 27.3 | 25.0 | 30.0 | 29.8 | 50.0 | 7.7 | 18.8 |
| ViLAMP | 8B | 128 frames | 27.0 | 24.8 | 21.7 | 31.9 | 42.3 | 7.7 | 18.8 |
| WFS-SB | 8B | 128 frames | 28.1 | 26.5 | 21.7 | 31.9 | 42.3 | 7.7 | 18.8 |
| VideoLLaMA3-7B | 7B | 1 FPS | 22.7 | 25.1 | 36.7 | 29.8 | 26.9 | 7.7 | **34.4** |
| **Medical Domain MLLMs** | | | | | | | | | |
| Lingshu-7B | 7B | 1 FPS | 25.0 | 26.7 | 28.3 | 12.8 | 65.4 | 19.2 | 3.1 |
| Lingshu-32B | 32B | 1 FPS | 27.9 | 24.0 | 38.3 | 31.9 | 34.6 | 15.4 | 37.5 |
| Hulu-Med-7B | 7B | 1 FPS (≤1800) | 26.2 | 25.7 | 26.7 | 25.5 | 34.6 | 23.1 | 25.0 |
| HuatuoGPT-Vision-7B | 7B | 1 FPS | 20.1 | 21.7 | 21.7 | 8.5 | 34.6 | 19.2 | 15.6 |
| MedGRPO | 7B | 1 FPS | 20.1 | 22.1 | 23.3 | 19.1 | 19.2 | 11.5 | 9.4 |

### Ablation Study

The following diagnostic experiment decouples failure modes across four experimental settings: random baseline, text-only input, uniform full-procedure video sampling (64 frames), and oracle ground-truth evidence images (GT-images):

| Evaluation Setting / Input Modality | Diagnostic Mechanism & Description | Overall Acc. (Avg.) | Fine-grained Acc. | Semantic Reasoning Acc. | Relative to Random Guess |
|---|---|---|---|---|---|
| **Random Choice** | Theoretical 4-way random baseline | 25.0% | 25.0% | 25.0% | Baseline zero |
| **Text-only Input** | Questions & options without visual input (tests language shortcuts) | ~25.2% | ~25.0% | ~25.4% | Shortcut-free (+0.2%) |
| **Uniform Full-Video (64 frames)** | Uniformly sampled frames across entire procedure (noisy context) | 24.8% | 27.2% | 18.9% | Reasoning collapse |
| **Oracle GT-Images** | Ground-truth keyframes provided directly (bypasses retrieval) | 38.4% | 39.5% | 36.8% | Dual bottleneck revealed |
| *MedGRPO (Uniform 64)* | Med-RL model under raw redundant video input | 20.1% | 22.1% | 13.6% | Misled by noise |
| *MedGRPO (Oracle GT-Images)* | Med-RL model provided with verified lesion frames | 31.5% | 30.2% | 33.9% | Significant gain (+20.3%) |
| *Lingshu-7B (Uniform 64)* | Medical foundation model under uniform video sampling | 22.9% | 24.8% | 22.9% | Impaired by redundancy |
| *Lingshu-7B (Oracle GT-Images)* | Medical foundation model provided with oracle evidence | 37.2% | 36.8% | 38.0% | Interpretation bound (<40%) |

### Key Findings

- **Frame scaling fails in long medical videos (RQ1)**: In open-domain video understanding, scaling temporal frame budgets typically yields steady accuracy improvements. On MedHorizon, however, scaling frame budgets from 4 to 512 frames exhibits no reliable monotonic trend. Qwen3-VL-8B oscillates within a narrow band before dropping at 512 frames; Lingshu-7B peaks at 32 frames and declines steadily thereafter; MedGRPO experiences severe context dilution where accuracy monotonically drops as frame counts increase. In visually homogeneous anatomical streams, naive frame addition introduces overwhelming distractors that obscure sparse findings.
- **Evidence retrieval and clinical interpretation form dual bottlenecks (RQ2)**: Text-only performance mirrors the 25% random baseline, confirming the absence of language shortcuts. Providing oracle GT-images triggers massive accuracy jumps (e.g., MedGRPO jumps from 13.6% to 33.9% on semantic reasoning), proving that temporal retrieval is the initial bottleneck. However, even with oracle evidence, all models plateau below 40% accuracy, demonstrating that subtle visual interpretation, anatomical landmark binding, and multi-hop aggregation remain a formidable secondary bottleneck.
- **Attention drift under anatomical redundancy and weak chronology (RQ3)**: Perturbing temporal order via reversing, block-shuffling, or local window shuffling causes only a modest ~2% drop in Qwen3-VL-8B, indicating that models rely on static visual histograms rather than structured procedural chronology. Cross-frame attention analysis shows that attention fails to concentrate on salient keyframes (accumulating 90% attention requires 76.7% to 85.6% of frames), while high-attention visual patches maintain over 0.90 cosine similarity with preceding frames. This confirms that model attention drifts into redundant anatomical textures rather than isolating rare diagnostic outliers.
- **Generic sampling strategies provide limited relief (RQ4)**: While specialized long-video methods (AKS, ViLAMP, WFS-SB) outperform general MLLMs at 128 frames (achieving 27.0%–28.1%), their reliance on pixel or feature motion difference preferentially samples camera movement or fluid flushing while missing static, subtle lesions, and disrupts the temporal continuity required for global workload ranking (WR).

## Highlights & Insights

- **Addressing extreme clinical sparsity**: The work departs from artificial short-clip benchmarks and tackles the realistic clinical reality where 99.8% of frames represent redundant anatomical background while decisive diagnostic evidence occupies merely 0.166%, establishing a true needle-in-a-haystack benchmark.
- **Evidence-first construction with adversarial distractor design**: Every question is anchored to traceable temporal annotations from original surgical/clinical experts and reinforced with temporally adjacent and morphologically similar clinical distractors, effectively eliminating linguistic shortcut solutions.
- **Uncovering the pathology of attention drift**: Through multi-scale patch similarity and cumulative attention curves, the paper provides mechanistic insight into why MLLMs fail in medical long videos: visual homogeneity flattens attention peaks, causing models to overlook subtle pathological anomalies.

## Limitations & Future Work

- **Multiple-choice protocol vs. free-form clinical reporting**: While four-way multiple choice ensures objective scoring without LLM-judge bias, real-world clinical practice requires generating structured diagnostic reports that document both positive findings and pertinent negatives.
- **Imbalance in ultra-long rare event cases**: Constrained by public dataset availability and expert annotation granularity, complex three-hop reasoning tasks (e.g., CPR and LA) contain relatively modest sample sizes (26–32 items).
- **Future architectural avenues**: Future architectures must move beyond naive context window expansion toward active coarse-to-fine zoom mechanisms, structured anatomical state tracking, and spatiotemporal memory stores specifically optimized for repetitive clinical workflows.

## Related Work & Insights

- **vs PitVQA / SurgeryVideoQA / SUREON**: Existing surgical VQA benchmarks feature limited video durations (1.8 to 3.0 total hours) and predominantly evaluate pre-clipped snippets or bounded steps. MedHorizon spans 759 hours and requires models to search uncurated full-procedure streams before executing multi-hop clinical reasoning.
- **vs MedVidBench / SurgPub-Video**: MedVidBench aggregates multi-granular medical clips totaling 22.4 hours, whereas MedHorizon preserves full procedural continuity up to 37.2 hours per video and imposes an extreme 0.166% evidence sparsity challenge.
- **vs Video-MME / LongVideoBench**: General long-video benchmarks depend on salient narrative shifts, character appearances, or dramatic scene transitions. In contrast, medical video exhibits uniform anatomical backgrounds where subtle anomalies must be discriminated from normal tissue, exposing the fundamental limitations of generic frame-difference sampling methods.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the first uncurated, full-procedure medical long-video benchmark with an extreme 0.166% evidence sparsity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 22 MLLMs, featuring systematic frame scaling, modality ablations, temporal shuffling, attention drift analysis, and specialized sampler comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing structured around four coherent research questions (RQ1–RQ4) bridging macroscopic findings with mechanistic explanations.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable testbed and diagnostic foundation for advancing multimodal foundation models toward real-world clinical workflow assistance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding](videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi.md)
- [\[NeurIPS 2026\] Harnessing Streaming Video in the Wild](harnessing_streaming_video_in_the_wild.md)
- [\[ECCV 2026\] EgoEverything: A Benchmark for Human Behavior–Inspired Long-Context Egocentric Video Understanding in AR Environment](https://en.papernotes.org/ECCV2026/video_understanding/egoeverything_a_benchmark_for_human_behaviorinspired_long-context_egocentric_vid/)
- [\[CVPR 2026\] VecAttention: Vector-wise Sparse Attention for Accelerating Long Context Inference](../../CVPR2026/video_understanding/vecattention_vector-wise_sparse_attention_for_accelerating_long_context_inferenc.md)
- [\[ICLR 2026\] TAPTRv3: Spatial and Temporal Context Foster Robust Tracking of Any Point in Long Video](../../ICLR2026/video_understanding/taptrv3_spatial_and_temporal_context_foster_robust_tracking_of_any_point_in_long.md)

</div>

<!-- RELATED:END -->
