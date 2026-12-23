---
title: >-
  [Paper Note] ViMU: Benchmarking Video Metaphorical Understanding
description: >-
  [NeurIPS 2026][Video Understanding][video metaphorical understanding] Addressing the limitation that existing video models remain confined to literal perceptual reasoning without comprehending deeper subtext, this paper introduces ViMU, the first hint-free benchmark evaluating video metaphorical and social subtext understanding, where even frontier models achieve below 50% overall performance.
tags:
  - "NeurIPS 2026"
  - "Video Understanding"
  - "video metaphorical understanding"
  - "secondary semiological system"
  - "multimodal large language models"
  - "social subtext"
  - "hint-free benchmark"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/vimu_benchmarking_video_metaphorical_understanding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/vimu_benchmarking_video_metaphorical_understanding/) for clean math rendering, diagrams, and cross-venue search.

# ViMU: Benchmarking Video Metaphorical Understanding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14607](https://arxiv.org/abs/2605.14607)  
**Paper**: [https://arxiv.org/abs/2605.14607](https://arxiv.org/abs/2605.14607)  
**Area**: Video Understanding  
**Keywords**: video metaphorical understanding, secondary semiological system, multimodal large language models, social subtext, hint-free benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/vimu_benchmarking_video_metaphorical_understanding/](https://en.papernotes.org/NeurIPS2026/video_understanding/vimu_benchmarking_video_metaphorical_understanding/)  

## TL;DR
Addressing the limitation that existing video models remain confined to literal perceptual reasoning without comprehending deeper subtext, this paper introduces ViMU, the first hint-free benchmark evaluating video metaphorical and social subtext understanding, where even frontier models achieve below 50% overall performance.

## Background & Motivation
Any new communication medium, once widely adopted, inevitably conveys far more than explicit, surface-level content alone. The information transmitted through video operates along two intertwined tiers: directly presented observable footage and the underlying subtext—the latent intentions, emotional stances, and social attitudes that creators communicate through multimodal symbolism. In today's rich digital video landscape, videos do not merely record objective events; they serve as expressive vehicles for irony, humor, satire, parody, and cultural commentary. As Roland Barthes articulated in semiological theory, myth and metaphor constitute a "second-order semiological system," where surface-level phenomena serve as the expressive signifier for deeper cultural and ideological connotations.

However, existing multimodal large language models (MLLMs) and video benchmarks remain comfortably anchored in literal visual comprehension. Most evaluations focus on identifying explicit objects, action categories, temporal boundaries, or physical spatial relations. Even recent benchmarks probing implicit reasoning predominantly explore hidden physical causality, occluded inter-frame relationships, or narrow domains like non-verbal slapstick humor, frequently leaking hypothesis clues within multiple-choice options. There remains an absence of a systematic, hint-free evaluation framework examining whether models can synthesize multimodal audiovisual and editing cues to decipher implicit rhetoric, social value stances, and culturally grounded references without prior leading prompts.

To bridge this fundamental gap, this paper introduces ViMU (Video Metaphorical Understanding). The principal challenge lies in strictly eliminating leading hints while structuring nuanced rhetorical mechanisms, social value stances, and grounded multimodal evidence. **Core idea: construct a comprehensive hint-free video metaphorical understanding benchmark ViMU comprising open-ended interpretation, rhetorical mechanism identification, social value signal identification, and multimodal evidence grounding, built via an iterative LLM-human verification pipeline to expose the structural deficiencies of frontier MLLMs in subtext reasoning.**

## Method

### Overall Architecture
ViMU evaluates cognitive reasoning from surface perception to latent subtext through an end-to-end pipeline: multimodal evidence extraction, decoupled two-dimensional taxonomy annotation, hint-free question generation with iterative refinement, and multi-task evaluation. The benchmark compiles 588 carefully verified video clips comprising 2,352 questions across four complementary evaluation tasks: Open-ended Interpretation (OE), Evidence Grounding (EG), Rhetoric Mechanism Identification (RM), and Social Value Signal Identification (SV).

The overarching dataset curation and task evaluation pipeline flows as follows:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Video Collection<br/>YouTube / Bilibili / TikTok"] --> B["Multimodal Evidence Extraction<br/>Sampled Video Frames + Audio Transcripts"]
    B --> C["Two-Dimensional Taxonomy Annotation<br/>Rhetoric Mechanisms + Social Value Signals"]
    C --> D["Hint-Free QA Generation & Iterative Refinement<br/>Stage 3-4: Eliminating Clues + Difficulty Filtering"]
    E["Structured Task & Evidence Construction<br/>Aggregation to 5 Macro Categories + Multimodal Evidence"]
    D --> E
    E --> F["Four Evaluation Benchmark Tasks<br/>OE Interpretation / EG Grounding / RM Rhetoric / SV Value"]
```

### Key Designs

**1. Decoupled Semantic Taxonomy: Disentangling Rhetoric Mechanisms from Social Value Signals**
Prior studies on implicit media content often conflated communicative techniques with social attitudes, obscuring evaluation attribution. ViMU introduces an orthogonal two-dimensional semantic taxonomy: Rhetoric Mechanisms define how a video constructs its figurative message (encompassing literal, opposition/contrast, bait-and-switch, role reversal, absurdism, sarcasm, irony, exaggeration, parody, and coded dog-whistles); Social Value Signals define the underlying social stance and normative judgment conveyed by the video (encompassing negative affect, contempt, humiliation, aggression, exclusion, discrimination, norm violation, anti-mainstream ethos, fatalism, and ideological signaling). To preserve evaluative stability and prevent label fragmentation, fine-grained categories are systematically aggregated into five macro categories for structured evaluation.

**2. Hint-Free QA Generation with Multi-Round Self-Refinement Loops**
In multimodal benchmarking, question phrasing and answer options frequently leak critical interpretative hypotheses, reducing complex reasoning to trivial textual matching. ViMU enforces a rigorous hint-free formulation. Given extracted visual frames $\mathcal{F}_i$ and audio transcripts $t_i$ defining evidence $\mathcal{E}_i = \{\mathcal{F}_i, t_i\}$, an advanced LLM generates candidate question-answer pairs $(q_i, a_i) = g_{\text{LLM}}(\mathcal{T}_i)$, which then undergo iterative refinement:
$$feedback^{(k)} = h_{\text{LLM}}(\mathcal{T}_i, \mathcal{Q}_i^{(k)})$$
$$\mathcal{Q}_i^{(k+1)} = g_{\text{LLM}}(\mathcal{T}_i, feedback^{(k)})$$
Over up to $K=3$ refinement rounds, the validator strictly filters out questions that disclose key symbols or rhetorical angles (e.g., barring questions like "which symbol is mimicked by the dancer's pose"). A panel of five human experts conducts subsequent blind validation, ensuring models must execute the full deductive leap from raw audiovisual cues to metaphorical subtext.

**3. Multimodal Evidence Grounding and Strict Set-Based Scoring**
To ascertain whether model predictions reflect genuine metaphorical deduction rather than ungrounded hallucination, ViMU features an Evidence Grounding (EG) task requiring models to select supporting multimodal cues across five categories: visual frames, on-screen text, editing patterns, transcripts, and vocal audio tone. In multiple-choice tasks (EG, RM, SV), the benchmark implements an anti-hallucination set-based evaluation protocol: let $\mathcal{P}$ denote predicted options and $\mathcal{G}$ denote ground-truth options. Any incorrect option selected immediately yields a zero score; otherwise, partial credit is awarded proportional to recall:
$$score = \begin{cases} \frac{|\mathcal{P} \cap \mathcal{G}|}{|\mathcal{G}|}, & \text{if } \mathcal{P} \setminus \mathcal{G} = \emptyset \\ 0, & \text{otherwise} \end{cases}$$
For open-ended interpretation (OE), an LLM-as-a-judge framework decomposes predictions into core intent (0-5), implicit signal (0-3), and social meaning (0-1), while applying strict deductions for hallucinations (0-3) and superficial literal-only answers (0-3), aligning qualitative interpretation with quantitative evaluation standards.

## Key Experimental Results

### Main Results
The benchmark assesses 16 prominent MLLMs (spanning open-weight architectures and proprietary APIs) under a zero-shot setting. The table below presents performance across Open-ended Interpretation (OE), Evidence Grounding (EG), Rhetoric Mechanism Identification (RM), Social Value Signal Identification (SV), Structured Subtext Understanding Average (SSU-Avg), and All-Task Average (All-Avg).

| Model Type | Model Name | Release Date | OE (%) | EG (%) | RM (%) | SV (%) | SSU-Avg (%) | All-Avg (%) |
|---|---|---|---|---|---|---|---|---|
| Open-weight | Ministral-8B | 2024-10 | 48.25 | 48.60 | 31.87 | 10.45 | 21.16 | 34.79 |
| Open-weight | Ministral-14B | 2025-12 | 52.19 | 55.73 | 27.29 | 6.57 | 16.93 | 35.45 |
| Open-weight | Gemma-3-4B-it | 2025-03 | 39.43 | 25.41 | 21.10 | 7.17 | 14.13 | 23.28 |
| Open-weight | Gemma-3-27B-it | 2025-03 | 55.90 | 49.38 | 32.47 | 7.95 | 20.21 | 36.43 |
| Open-weight | Qwen3-VL-32B-Instruct | 2025-10 | 64.09 | 59.64 | 27.65 | 15.17 | 21.41 | 41.64 |
| Open-weight | Qwen3.5-27B | 2026-02 | 62.80 | 60.28 | 38.18 | 22.40 | 30.29 | 45.91 |
| Proprietary API | Claude-3-Haiku | 2024-03 | 50.41 | 34.55 | 2.99 | 3.64 | 3.32 | 22.90 |
| Proprietary API | GLM-4.5v | 2025-08 | 62.52 | 23.11 | 8.87 | 9.26 | 9.06 | 25.94 |
| Proprietary API | Grok-4.1-Fast | 2025-09 | 57.62 | 63.84 | 34.91 | 28.73 | 31.82 | 46.28 |
| Proprietary API | Gemini-3-Flash-Preview | 2025-12 | 62.54 | 52.80 | 33.63 | 28.26 | 30.94 | 44.31 |
| Proprietary API | Mimo-V2-Omni | 2026-03 | 64.07 | 48.94 | 21.04 | 18.52 | 19.78 | 38.14 |
| Proprietary API | Seed-2.0-Lite | 2026-03 | 60.84 | 66.16 | 18.75 | 16.73 | 17.74 | 40.62 |
| Proprietary API | o4-mini | 2025-04 | 65.27 | 59.63 | 33.21 | 29.51 | 31.36 | **46.91** |
| Proprietary API | GPT-4.1-nano | 2025-04 | 50.12 | 22.31 | 2.32 | 9.02 | 5.67 | 20.94 |
| Proprietary API | GPT-5.2 | 2025-12 | **73.15** | **67.83** | 16.55 | 21.15 | 18.85 | 44.67 |
| Proprietary API | GPT-5.4-mini | 2026-03 | 66.19 | 64.45 | 4.17 | 11.77 | 7.97 | 36.64 |

### Ablation Study & Diagnostic Analysis
To understand failure modes in evidence grounding and taxonomy identification, the study investigates selection conservatism, error composition across four discrete types (Exact, Miss-Only, Extra-Only, Mixed), and option affinity bias.

| Diagnostic Dimension | Observed Phenomenon & Representative Models | Underpinning Cause & Analytical Insight |
|---|---|---|
| Evidence Conservatism | Predominantly negative offset ($x < 0$), e.g., severe under-selection in Claude-3-Haiku and GPT-4.1-nano | Models under-select evidence to hedge against strict penalties; excessive conservatism severely degrades Micro-F1 |
| Grounding Error Composition | Miss-Only and Mixed account for the majority of non-exact predictions; Extra-Only is rare | Errors stem primarily from failing to retrieve all required supporting signals rather than hallucinating extraneous cues |
| Co-occurrence Distortion | Uniformly negative pairwise co-occurrence matrix; largest negative deviations in editing–frame and editing–text pairs | Models manage isolated perceptual cues reasonably well but struggle to integrate montage editing with visual/textual signals |
| Rhetoric Affinity Bias | Widespread over-prediction of "Literal / Direct" and severe under-prediction of "Implicit / Coded Social Framing" | Confronted with figurative ambiguity, models regress toward safer, generic literal categories |
| Social Signal Affinity Bias | Heavy over-prediction of "Emotional Attitude" and severe under-prediction of "Identity / Ideological Signaling" | Models default to broad affective sentiment rather than deciphering explicit ideological or identity commentary |
| Taxonomy Guidance Sensitivity | Providing taxonomy definitions induces only minimal shift in Frobenius distance to ground truth | Explicit definition prompts reweight local choice probabilities without reconstructing global taxonomy geometry |

### Key Findings
- **Disconnection Between Literal and Subtext Reasoning**: GPT-5.2 dominates open-ended interpretation (73.15%) and coarse evidence grounding (67.83%), yet drops sharply on fine-grained rhetorical mechanism (16.55%) and social value (21.15%) identification. Conversely, models like Grok-4.1-Fast, o4-mini, and Qwen3.5-27B exhibit significantly more balanced subtext reasoning across structured tasks.
- **Open-Weight Competitiveness**: Open-weight Qwen3.5-27B achieves an All-Avg of 45.91% (ranking 3rd overall), surpassing frontier proprietary systems like GPT-5.2, GPT-5.4-mini, and Claude-3-Haiku, proving that metaphorical understanding does not scale strictly with parameter counts.
- **Vulnerability in Video Editing Integration**: Error analyses show models falter when implicit meaning emerges from video editing rhythms and montage juxtaposition rather than isolated audio or visual recognition.

## Highlights & Insights
- **Novel Evaluative Paradigm**: Integrates Barthesian secondary semiotics into multimodal evaluation, advancing video AI from surface-level question answering ("what happens") to intentional social reasoning ("what is meant").
- **Rigorous Hint-Free Methodology**: Incorporates multi-round LLM validator loops and expert audits to eliminate predictive leakage, closing common heuristic shortcuts present in prior QA datasets.
- **Uncovering Model Defensive Biases**: Empirically uncovers how current MLLMs exhibit defensive conservatism, frequently diluting politically coded satire into benign literal descriptions or generic affective moods.

## Limitations & Future Work
- **Cultural Subcultural Specificity**: Metaphorical and satirical interpretation relies deeply on regional cultural references and internet subculture memes; residual annotation subjectivity remains despite expert vetting.
- **Absence of Figurative Alignment Training**: The benchmark operates purely as a diagnostic benchmark without paired instruction-tuning corpora or specialized alignment recipes for figurative video reasoning.

## Related Work & Insights
- **vs FunQA / v-HUB**: FunQA and v-HUB focus primarily on video humor and physical slapstick, whereas ViMU investigates broader rhetorical structures including irony, absurdism, political dog-whistles, and societal exclusion.
- **vs I-VQA / VRR-QA**: Previous implicit VideoQA benchmarks target unobserved physical relations or spatial-temporal mechanics; ViMU targets higher-order socio-cultural subtext and communicative intent.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers a systematic benchmark for video metaphorical and subtext understanding, bridging second-order semiotic reasoning in MLLMs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 16 major frontier models with rigorous set-based scoring, error-type decomposition, and option affinity analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Strong theoretical framing bridging multimodal vision with semiotic communication theory]
- Value: ⭐⭐⭐⭐⭐ [Provides an essential diagnostic benchmark for socially intelligent agents, content moderation, and nuanced multimodal comprehension]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] MetaphorVU: Towards Metaphorical Video Understanding](../../ICML2026/video_understanding/metaphorvu_towards_metaphorical_video_understanding.md)
- [\[CVPR 2025\] MLVU: Benchmarking Multi-task Long Video Understanding](../../CVPR2025/video_understanding/mlvu_benchmarking_multi-task_long_video_understanding.md)
- [\[ECCV 2026\] GuideMe: Benchmarking Multi-Domain Task Guidance and Intervention in Streaming Video](https://en.papernotes.org/ECCV2026/video_understanding/guideme_benchmarking_multi-domain_task_guidance_and_intervention_in_streaming_vi/)
- [\[CVPR 2026\] ELV-Halluc: Benchmarking Semantic Aggregation Hallucinations in Video Understanding](../../CVPR2026/video_understanding/elv-halluc_benchmarking_semantic_aggregation_hallucinations_in_video_understandi.md)
- [\[AAAI 2026\] UVLM: Benchmarking Video Language Model for Underwater World Understanding](../../AAAI2026/video_understanding/uvlm_benchmarking_video_language_model_for_underwater_world_understanding.md)

</div>

<!-- RELATED:END -->
