---
title: >-
  [Paper Note] VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding
description: >-
  [NeurIPS 2026][Video Understanding][long video understanding] To address the shallow reasoning bottleneck in long video evaluation where questions collapse into localized frame retrieval, this paper introduces VideoOdyssey—the first ultra-long-context and omni-modal benchmark quantifying cognitive load via continuous certificate length (average duration 109 minutes, average CCL 16 minutes)—revealing profound failures of frontier MLLMs in sustained reasoning…
tags:
  - "NeurIPS 2026"
  - "Video Understanding"
  - "long video understanding"
  - "omni-modal benchmark"
  - "continuous certificate length"
  - "cognitive load"
  - "multimodal LLMs"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi/) for clean math rendering, diagrams, and cross-venue search.

# VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22907](https://arxiv.org/abs/2605.22907)  
**OpenReview**: [https://openreview.net/forum?id=HIUX5RHWKs](https://openreview.net/forum?id=HIUX5RHWKs)  
**Area**: Video Understanding  
**Keywords**: long video understanding, omni-modal benchmark, continuous certificate length, cognitive load, multimodal LLMs  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi/](https://en.papernotes.org/NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi/)  

## TL;DR
To address the shallow reasoning bottleneck in long video evaluation where questions collapse into localized frame retrieval, this paper introduces VideoOdyssey—the first ultra-long-context and omni-modal benchmark quantifying cognitive load via continuous certificate length (average duration 109 minutes, average CCL 16 minutes)—revealing profound failures of frontier MLLMs in sustained reasoning, fine-grained perception, and non-verbal acoustics.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have achieved impressive progress in video understanding, theoretically expanding context windows to millions of tokens to support embodied AI and autonomous agents. However, genuine long video understanding requires models to perform uninterrupted tracking, holistic information integration, and enduring memory retention over massive temporal horizons. Mastering this high-density, sustained cognitive load represents the true bottleneck of real-world video reasoning. Existing long video benchmarks (such as LongVideoBench, LVBench, and InfiniBench) have scaled up raw video duration to hours, yet their evaluation questions overwhelmingly collapse into needle-in-a-haystack single-frame retrieval or isolated subclip classification, leaving the actual challenge of ultra-long-context procedural reasoning unexamined.

This discrepancy stems from a severe annotation bottleneck: as raw video length scales up, the cognitive burden on human annotators to track continuous states and construct complex logical chains escalates exponentially. To bypass this barrier, annotators instinctively settle for simple questions anchored in narrow temporal windows. Prior metrics like EgoSchema's certificate length aggregate disjoint subclips to verify evidence, but fail to capture the uninterrupted tracking required for continuous tasks. For instance, counting occurrences of a target in a multi-hour surveillance video requires humans to maintain unbroken attention—not only observing the target when visible, but continuously verifying absence at all other moments. Furthermore, existing audio-visual benchmarks remain largely confined to short clips or conflate modalities without assessing whether tasks genuinely mandate cross-modal synergy or non-verbal auditory reasoning.

To explicitly quantify sustained cognitive load and probe the true limits of ultra-long reasoning, this paper introduces the continuous certificate length (CCL)—defined as the uninterrupted video length a human must watch to definitively answer a given question. Grounded in this metric, the authors construct VideoOdyssey across hours-long videos and omni-modal scenarios, establishing a 5-level cognitive diagnostic ladder from seconds to hours. **Core idea: quantify high-density cognitive load via continuous certificate length, and build VideoOdyssey—an ultra-long-context and omni-modal benchmark with an average video duration of 109 minutes and an average CCL exceeding 16 minutes—to diagnose deep-seated bottlenecks in continuous long-range reasoning, fine-grained perception, and non-verbal acoustic comprehension through 5 granular context tiers and rigorous unimodal filtering.**

## Method

### Overall Architecture
VideoOdyssey curates 100 high-definition, dynamic videos from public platforms (each exceeding 60 minutes, averaging 109 minutes, and reaching up to 4+ hours), spanning 11 macro domains and 54 fine-grained subcategories. It balances structured narrative media (TV, films) with unstructured, complex real-world temporal streams (egocentric, surveillance). The benchmark pipeline comprises raw video curation and subtitle preprocessing, decoupled dual-subset construction (VideoOdyssey-V for pure vision and VideoOdyssey-AV for audio-visual synergy), a two-stage automated and manual quality control pipeline, and a 5-tier diagnostic evaluation protocol based on continuous certificate lengths.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ultra-Long Video Multi-Source Curation<br/>100 curated videos / 109 min average / 11 domains"] --> B["Decoupled Omni-Modal Dual Subset Construction<br/>VideoOdyssey-V visual / VideoOdyssey-AV audio-visual"]
    B --> C["Two-Stage Quality Control & Shortcut Filtering<br/>Automated LLM shortcut pruning + Expert re-annotation"]
    C --> D["Five-Level Continuous Certificate Length Tiers<br/>0-0.5 min to 60+ min granular cognitive scaling"]
    D --> E["Comprehensive Benchmarking & Bottleneck Diagnosis<br/>Context degradation / Fine-grained gaps / Non-verbal deficit"]
```

### Key Designs

**1. Continuous Certificate Length Metric and Five-Level Diagnostic Framework: Quantifying Sustained Cognitive Attention**

To overcome the blind spot of discrete frame-level certificate lengths, this paper defines continuous certificate length (CCL) as the shortest uninterrupted temporal window a human must watch to reject all plausible distractors and definitively identify the ground-truth answer. For distributed evidence, the CCL spans from the earliest indispensable cue continuously to the end of the latest; for counting and absence verification, it encloses the complete duration of required attention. Based on this metric, VideoOdyssey designs 5 granular continuous certificate levels: $[0, 0.5)$ minutes, $[0.5, 3)$ minutes, $[3, 15)$ minutes, $[15, 60)$ minutes, and $[60, \infty)$ minutes. This design transforms the benchmark into a fine-grained diagnostic tool that isolates localized search difficulty from high-density, uninterrupted temporal integration.

**2. Decoupled Omni-Modal Dual Subset Construction: Isolating Modality Synergy and Non-Verbal Acoustic Types**

To assess multimodal models without modal conflation, VideoOdyssey decouples evaluation into two specialized subsets. VideoOdyssey-V probes the frontier of pure visual reasoning across 1,618 carefully curated multiple-choice questions spanning 14 tasks across perception (counting, object recognition, action recognition, attribute recognition, OCR, captioning), cognition (causal reasoning, emotional reasoning, intentional reasoning, object reasoning, temporal ordering, spatial reasoning), summarization, and temporal grounding. VideoOdyssey-AV evaluates synchronized audio-visual understanding across 1,062 QA pairs and 18 tasks, explicitly covering three real-world sound categories: speech, environmental sound, and music. Every task requires mutual corroboration between visual and acoustic signals, preventing trivial shortcut solutions.

**3. Two-Stage Rigorous Quality Control and Shortcut Filtering: Eliminating Language Priors and Unimodal Biases**

To guarantee benchmark reliability and ensure questions cannot be solved via superficial priors, a dual-stage quality control pipeline is implemented. The first stage enforces automated shortcut elimination: for VideoOdyssey-V, DeepSeek-R1 and GPT-4 are applied to filter out questions answerable from language priors alone without visual inputs; for VideoOdyssey-AV, Gemini-2.5-Pro and Qwen3-Omni run unimodal ablation tests (video-only and audio-only), discarding any question answerable by a single modality. In the second stage, human expert annotators examine all surviving QA pairs under the exact CCL window, ensuring unambiguous clarity, distractor plausibility, and tight window boundaries. This pipeline eliminated 46 questions from VideoOdyssey-V and 79 from VideoOdyssey-AV, guaranteeing high empirical fidelity.

## Key Experimental Results

### Main Results
The authors benchmarked 18 frontier pure visual MLLMs (proprietary models, open-source image LLMs, open-source video LLMs) and 12 omni-modal LLMs against human baselines. Proprietary models utilized 128 frames on V and 64 frames on AV; open-source models operated under their maximum native configurations.

| Model | Modality / Frames | VideoOdyssey-V Overall Acc (%) | VideoOdyssey-AV Overall Acc (%) | Perception (Count / OCR) | Cognition & Grounding (CaRea / TeGro) |
|---|---|---|---|---|---|
| **Human Baseline** | - | **84.4** | **80.7** | 74.3 / 85.7 | 86.9 / 96.4 |
| **Gemini-3.1-Pro** | V: 128 / AV: 64 | **56.3** | **46.1** | 34.2 / 66.5 | 59.4 / 49.2 |
| **GPT-5.2** | V: 128 | 49.0 | - | 28.3 / 64.1 | 51.6 / 44.6 |
| **Gemini-2.5-Pro** | V: 128 / AV: 64 | 50.4 | 43.9 | 31.6 / 60.5 | 52.3 / 40.0 |
| **Seed-2.0-Pro** | V: 128 | 49.7 | - | 34.9 / 50.9 | 57.8 / 47.7 |
| **Qwen3.5-Omni-Plus** | AV: 64 | - | 43.0 | 37.0 / 33.3 | 50.0 / 42.6 |
| **Kimi-K2.5** | V: 128 | 48.6 | - | 26.7 / 52.7 | 57.0 / 46.2 |
| **Qwen3.5-27B** | V: 128 | 44.6 | - | 30.9 / 48.5 | 48.4 / 21.5 |
| **Qwen3-VL-235B** | V: 128 | 40.6 | - | 27.0 / 43.7 | 45.3 / 38.5 |
| **Ola-7B** | AV: 64 | - | 31.5 | 29.6 / 25.0 | 31.0 / 32.8 |
| **Qwen3-Omni-30B** | AV: 64 | - | 28.7 | 24.7 / 29.2 | 29.3 / 37.7 |
| **Unified-IO-2 XXL** | AV: 64 | - | 25.9 | 23.5 / 20.8 | 22.4 / 31.2 |
| **VideoLLaMA2-7B** | AV: 64 | - | 24.1 | 16.1 / 25.0 | 17.2 / 31.2 |

### Ablation Study
The paper evaluates the agentic retrieval method Deep Video Discovery (DVD) across different continuous certificate lengths on a representative subset of 11 videos and 150 QA pairs.

| Model & Pipeline | $[0, 0.5)$ min | $[0.5, 3)$ min | $[3, 15)$ min | $[15, 60)$ min | $[60, \infty)$ min | Overall Acc (%) |
|---|---|---|---|---|---|---|
| **GPT-4.1-mini** (Base) | 43.8 | 29.7 | 60.0 | 40.0 | 35.0 | 40.7 |
| **DVD (GPT-4.1-mini)** | 45.8 | 51.4 | 40.0 | 25.0 | 30.0 | 41.3 |
| **GPT-5.2** (Base) | 56.3 | 48.7 | 56.0 | 50.0 | 35.0 | 50.7 |
| **DVD (GPT-5.2)** | 64.6 | 51.4 | 48.0 | 45.0 | 40.0 | 52.7 |

Additionally, human forced-choice unimodal evaluations on VideoOdyssey-AV yield 32.4% on video-only and 33.3% on audio-only inputs, confirming that neither modality alone permits reliable inference. In contrast, several MLLMs (e.g., Gemini-3-Flash) suffer noticeable performance degradation when audio or subtitles are added, exposing brittle cross-modal fusion.

### Key Findings
- **Massive Performance Gap Between MLLMs and Humans**: Even the leading proprietary model Gemini-3.1-Pro achieves only 56.3% on VideoOdyssey-V and 46.1% on VideoOdyssey-AV, trailing human performance (84.4% and 80.7%) by over 28–34 percentage points.
- **Cognitive Breakdown Under Long Continuous Certificates**: When CCL exceeds 15 minutes, model performance decays sharply; providing ground-truth certificate windows (CW) fails to rescue long-context reasoning because dense redundant tokens disrupt uninterrupted event tracking.
- **Fine-Grained Perception Deficits in Short Spans**: Even with exact certificate windows provided on $[0, 0.5)$ minute spans, models struggle significantly, demonstrating that current bottlenecks involve foundational low-level spatio-temporal perception alongside search failures.
- **RAG-Based Agentic Retrieval Fails Sustained Reasoning**: Deep Video Discovery provides minor boosts only on localized short-span queries (raising $[0, 0.5)$ accuracy by 8.3%), but severely degrades on long continuous spans ($[15, 60)$ drops from 50.0% to 45.0%), proving that discrete frame retrieval interrupts procedural event chains.
- **Pronounced Speech (ASR) Bias and Non-Verbal Acoustic Blindness**: Omni-modal models rely heavily on speech transcriptions while failing on environmental sounds and music tasks, where extra modalities often function as distracting noise.

## Highlights & Insights
- **Continuous Certificate Length Metric**: Solves the core tension in long video evaluation by moving away from inflated raw duration toward explicitly measuring uninterrupted human cognitive load.
- **Decoupled and Rigorously Filtered Benchmark Suite**: Establishes strict cross-modal validation through automated adversarial LLM filtering and expert review, preventing unimodal shortcuts and text hallucinations.
- **Actionable Roadmap for Next-Generation Video MLLMs**: Demonstrates that expanding context windows or attaching external search tools cannot substitute for native continuous state tracking, robust non-verbal acoustic representations, and fine-grained visual grounding.

## Limitations & Future Work
- **Sparse Frame Sampling Trade-Off**: Uniform deterministic sampling across multi-hour videos inevitably misses rapid, transient visual events due to compute and token limitations.
- **Potential Pretraining Contamination**: Although public video questions avoid named entities and rely on visual appearance, full web insulation remains challenging.
- **Future Directions**: Exploring dynamic frame sampling, streaming recurrent memory architectures, and end-to-end continuous audio-visual representation learning.

## Related Work & Insights
- **vs LongVideoBench & Video-MME**: Early long video datasets averaged 8–17 minutes with average certificate lengths of only 0.7–6.0 minutes; VideoOdyssey pushes average duration to 109 minutes and CCL to 16.0 minutes.
- **vs LVBench & InfiniBench**: While scaling raw durations to ~1 hour, their evidence remains localized (CCL 3.4–4.1 minutes); VideoOdyssey provides a multi-level 5-tier diagnostic framework.
- **vs LVOmniBench & Video-MME-v2**: Existing audio-visual datasets either feature short durations or conflate modalities; VideoOdyssey-AV achieves an average CCL of 12.8 minutes with rigorous unimodal filtering.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces the Continuous Certificate Length metric and 5-tier cognitive diagnostic hierarchy, exposing the illusion of "long duration, shallow reasoning" benchmarks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 30 frontier proprietary and open-source models across ground-truth window ablations, RAG agent evaluations, and unimodal tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous definitions, and profound analytical insights into multimodal failure modes.
- Value: ⭐⭐⭐⭐⭐ Provides an authoritative, high-difficulty diagnostic testbed for long-context reasoning and omni-modal foundational intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] EgoEverything: A Benchmark for Human Behavior–Inspired Long-Context Egocentric Video Understanding in AR Environment](https://en.papernotes.org/ECCV2026/video_understanding/egoeverything_a_benchmark_for_human_behaviorinspired_long-context_egocentric_vid/)
- [\[ICLR 2026\] ScaleLong: A Multi-Timescale Benchmark for Long Video Understanding](../../ICLR2026/video_understanding/scalelong_a_multi-timescale_benchmark_for_long_video_understanding.md)
- [\[NeurIPS 2026\] MedHorizon: Towards Long-context Medical Video Understanding in the Wild](medhorizon_towards_long_context_medical_video_understanding_in_the_wild.md)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[NeurIPS 2026\] FrameScout: Scouting Query-Relevant Frames for Long Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/framescout_scouting_query_relevant_frames_for_long_video_understanding/)

</div>

<!-- RELATED:END -->
