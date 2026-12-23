---
title: >-
  [Paper Note] MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing
description: >-
  [ICLR 2027][Audio & Speech][Long-Form Audio Understanding] MuLA-Bench introduces 5,038 audited open-ended questions across 16 native languages, 8 domains, and 1,377.9 hours of in-the-wild audio, exposing conditional language rankings, operation-dependent acoustic gaps, and clock-alignment failures across 10 LALMs.
tags:
  - ICLR 2027
  - Audio & Speech
  - Long-Form Audio Understanding
  - Multilingual Audio Benchmark
  - Acoustic Evidence Grounding
  - Multi-Tier Auditing
  - Temporal Localization
date: 2026-12-19
content_hash: 6eb82d16cb5e7d79
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier/) for clean math rendering, diagrams, and cross-venue search.

# MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing

**Conference**: ICLR 2027  
**arXiv**: [2609.23416](https://arxiv.org/abs/2609.23416)  
**OpenReview**: [https://openreview.net/forum?id=Hx3GpkaQ5T](https://openreview.net/forum?id=Hx3GpkaQ5T)  
**Code**: [https://github.com/QwenLM/Omnilingua-Bench/tree/main/MuLA-Bench](https://github.com/QwenLM/Omnilingua-Bench/tree/main/MuLA-Bench)  
**Area**: Audio & Speech  
**Keywords**: Long-Form Audio Understanding, Multilingual Audio Benchmark, Acoustic Evidence Grounding, Multi-Tier Auditing, Temporal Localization  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier/](https://en.papernotes.org/ICLR2027/audio_speech/mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier/)  

## TL;DR
MuLA-Bench introduces 5,038 open-ended questions over 1,769 in-the-wild recordings (1,377.9 hours) spanning 16 native languages and 8 domains through a dual-track design and multi-tier automated plus expert auditing, exposing conditional multilingual difficulty, operation-dependent acoustic-semantic gaps, and clock-alignment failures across ten audio-language models.

## Background & Motivation
Large audio-language models (LALMs) are increasingly deployed on hour-scale recordings such as full lectures, interviews, and tutorials, pushing recent benchmarks from short-clip perception toward long-context comprehension and reasoning (e.g., BLAB, ChronosAudio, VoiceGiraffe, AudioSpan). Yet long-form audio evaluation is still commonly compressed into nominal context length and a single aggregate accuracy score, obscuring how language, evidence source (spoken semantics vs. non-speech acoustic events), and requested operation jointly determine difficulty—a model can reliably retrieve a distant spoken fact while failing to identify a nearby natural sound or align an understood event to the recording clock.

Prior benchmark designs face a persistent trade-off between experimental control and naturalistic authenticity. Multilingual benchmarks such as ADU-Bench translate a shared English source across languages, while SCENEBench and parts of AudioSpan rely on composed scenes or injected anchor sounds to enforce coverage; conversely, keeping intact in-the-wild recordings preserves natural variation but mixes languages, domains, and task proportions in ways that confound diagnosis. Controlling question allocation across languages and domains without translating a shared corpus or injecting synthetic sounds—while keeping every open-ended item grounded in verifiable localized audio evidence—has remained an open engineering challenge.

Combining timestamped subtitle fact rebasing, full-recording acoustic event proposals (TimeAudio) with two-pass blind multimodal verification, and full-set language-expert playback auditing makes it possible to achieve both control and realism. **Core idea: partition long-form audio evaluation into a balanced 16x8 Language-Domain semantic track and a naturally distributed acoustic track, built via evidence-first decoupled QA generation, task-aware shortcut filtering, full-set expert review, and a six-route deterministic evaluation protocol to diagnose conditional competence rather than a single long-context score.**

## Method

### Overall Architecture
MuLA-Bench follows an end-to-end evidence-first construction and evaluation pipeline: native multilingual in-the-wild recordings are filtered for valid language and dubbing/overlap before being organized into a 16-language by 8-domain grid; semantic evidence is mined from timestamped subtitles and rebased to real cues while acoustic evidence is proposed across the full recording by TimeAudio and verified through two-pass blind multimodal listening with Gemini 3.1 Pro; decoupled LLM calls generate questions and fresh-context answers that pass three-layer semantic gates, task-aware acoustic transcript-only shortcut tests, and full-set review by 16 language experts; at evaluation time, models receive only canonical audio and the source-language question, scored under six route-specific binary rubrics with deterministic code-level temporal matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["In-the-Wild Multilingual Audio<br/>1,769 recordings · 1,377.9 hours"] --> B["Dual-Track Evaluation Space<br/>16 Languages × 8 Domains Grid"]
    B --> C["Dual-Track Evidence Grounding<br/>VTT Rebase + Two-Pass Blind Listen"]
    C --> D["Decoupled QA & Multi-Tier Audit<br/>Fresh-Context QA + Gates + Expert Review"]
    D --> E["Six-Route Deterministic Protocol<br/>Routed Rubric + ±3s Code Clock Match"]
    E --> F["10-Model Conditional Diagnostics"]
```

### Key Designs

**1. Dual-Track Evaluation Space: Balancing controlled comparisons with natural acoustic availability**

Comparing languages on raw in-the-wild recordings easily confounds linguistic difficulty with domain skew and task mix. MuLA-Bench spans 16 native languages (English, Chinese, Hindi, Spanish, French, Arabic, Portuguese, Russian, Indonesian, German, Japanese, Vietnamese, Turkish, Korean, Italian, and Thai) and 8 content domains (Knowledge, How-to, Narrative, Entertainment, Lifestyle, News, Product, and Belief), forming 128 Language-Domain cells split into two tracks. The semantic track allocates exactly 30 questions per cell (3,840 total) with an identical task mix—8 factual/completeness, 8 reasoning, 7 temporal localization, and 7 long-range retrieval items—so language and domain marginals carry equal weight and support additive-residual diagnostics.

The acoustic track (1,198 items: 867 factual, 122 reasoning, 112 temporal, and 97 long-range) intentionally avoids artificial cell balancing: 39 cells have fewer than 10 items and one cell is empty because qualified naturally occurring non-speech or paralinguistic events (such as laughter, applause, cheering, and music) do not occur uniformly across sources. Refusing to backfill sparse cells with translated prompts or injected sounds preserves real-world acoustic distributions. Meanwhile, semantic long-range status is defined strictly by evidence geometry rather than recording length alone: single-evidence items must start at or after 10 minutes ($t_1 \ge 600\text{ s}$), and multi-evidence items must satisfy either a span $\max_i t_i - \min_i t_i \ge 600\text{ s}$ or earliest timestamp $\min_i t_i \ge 600\text{ s}$ over topically coherent points.

**2. Dual-Track Evidence Grounding: Anchoring spoken facts and natural sounds to replayable timestamps**

Open-ended long-audio QA frequently suffers from ungrounded answers or hallucinated sound labels. During source curation, rules and GPT-5.6 Sol verify usable audio with matching-language VTT subtitles, inspect flagged dubbing or simultaneous interpretation candidates at the content level to drop confirmed overlaps, and assign each recording to a dominant domain. For the semantic track, GPT-5.6 Sol mines high- and medium-information atomic facts from subtitle slices up to 40 minutes long, then rebases every fact to its actual supporting VTT cue; items below a rebase score of $2.5$ (or $3.5$ for temporal plans) are discarded rather than relying on forced alignment.

Because running multimodal verification across entire hour-long recordings is prohibitively expensive, the acoustic track uses a three-stage funnel: full-recording proposals, heuristic window selection, and two-pass blind verification. TimeAudio (built on Whisper-large-v2, BEATs, and Vicuna-7B) sweeps the full audio in 20-second windows with a 20-second hop to propose events and timestamps. A heuristic selector then keeps at most 12 high-value windows per source using $S = W + 4N_{\mathrm{div}} + 2N_{\mathrm{high}}$, combining summed event informativeness weight $W$, distinct nontrivial class count $N_{\mathrm{div}}$, and high-weight event count $N_{\mathrm{high}}$. Gemini 3.1 Pro verifies each selected clip in two passes: Pass 1 is blind to TimeAudio's proposal and logs audible non-speech events (using video frames only to confirm or rule out a source while requiring audibility), and Pass 2 reveals the proposal to emit keep, modify, or delete decisions, preventing confirmation bias toward noisy proposals.

**3. Decoupled QA & Multi-Tier Audit: Eliminating leakage, text shortcuts, and timestamp drift**

Generating a question while viewing a prewritten reference answer often leaks answer keywords, timestamps, or reasoning cues into the prompt. MuLA-Bench separates question writing and answer derivation into two fresh-context GPT-5.6 Sol calls (temperature 0, high reasoning effort): the question writer sees only the structured evidence plan and is barred from including answer strings or location hints, whereas a separate fresh-context call derives the reference answer from the generated question and supporting evidence.

Candidates then pass automated gates and full-set human auditing. Semantic items go through three layers: G1 checks language programmatically; G2 verifies transcript grounding against unsupported claims, false premises, multiple valid answers, leakage, and omissions (allowing at most one minimal repair and re-verification while dropping fatal grounding errors); and G3 runs a question-only ablation without audio or transcript to discard items solvable from world knowledge. Beyond an independent localized audibility recheck, acoustic items undergo a task-aware transcript-only shortcut test where $T_{\mathrm{full}}$ is the full transcript and $T_{\mathrm{local}}$ is speech local to the cited event:

$$\mathrm{Reject}_{\mathrm{aco}}(q)=\begin{cases}1,&\tau(q)\in\{\mathrm{fact},\mathrm{long},\mathrm{time}\}\;\land\;T_{\mathrm{full}}\Rightarrow a_{q},\\[3.0pt]1,&\tau(q)=\mathrm{reasoning}\;\land\;T_{\mathrm{local}}\Rightarrow a_{q},\\[3.0pt]0,&\text{otherwise.}\end{cases}$$

Factual, long-range, and temporal acoustic items are rejected if the full transcript suffices, whereas reasoning items are rejected only when local speech already states the conclusion—preserving items where sound contributes a genuine local premise. Finally, all 5,038 released questions are audited by 16 paid language experts (one per language) who replay localized audio, inspect global transcripts for exhaustive items, and calibrate temporal ground truth directly against playback rather than trusting construction timestamps. Event-level auditing removes 56 acoustic event IDs and 8 invalid acoustic sources, and over 90% of final candidates are accepted without replacement.

**4. Six-Route Deterministic Protocol: Enforcing strict answer contracts and code-level clock tolerances**

At evaluation time, models receive only the canonical full recording (except four predefined post-3h items using a fixed later-stage three-hour segment) and the source-language question wrapped in a minimal translated instruction, with no transcripts, video, or gold crops. Open-weight models receive the longest prefix allowed by their native audio context window (3,276.8s for MOSS, 2,400s for Qwen3-Omni, and 1,800s for Audio Flamingo Next) rather than oracle evidence-centered crops, and missing or noncompliant outputs score zero under the fixed 5,038-item denominator.

To prevent lenient grading of strict open-ended requests, every item is routed to one of six binary rubrics evaluated by GPT-5.6 Sol with programmatic guards: `single_fact` (2,458 items, low reasoning effort) allows harmless paraphrases; `exhaustive_list` (79 items) and `multi_slot` (394 items) fail on any omitted item or incorrect slot; `reasoning` (1,145 items) checks the primary conclusion and supporting relation; `time_order` (388 items) evaluates event sequence only; and `time_point_program` (574 items) requires both semantic event alignment and deterministic code-level clock matching:

$$s_{q}^{\mathrm{time}}=\mathbf{1}[\mathrm{event}(\hat{a}_{q})=\mathrm{event}(a_{q})]\cdot M_{\mathrm{time}}(\hat{t}_{q},t_{q}^{\star}).$$

Here $M_{\mathrm{time}}$ enforces a $\pm 3.0\text{ s}$ tolerance in code and caps any predicted interval width at $10.0\text{ s}$, blocking models from gaming clock localization with overly wide windows. Only the final committed answer is scored; human re-scoring of 117 sampled responses agrees with the automated evaluator on 114 cases (97.4%).

## Key Experimental Results

### Main Results
Overall and slice accuracy (%) across seven hosted API models and three open-weight models under the fixed 5,038-item denominator (best in **bold**, second-best <u>underlined</u>):

| Model | Overall | Semantic | Acoustic | Factual | Reasoning | Temporal | Long-range |
|-------|---------|----------|----------|---------|-----------|----------|------------|
| **Gemini 3.8 Flash** | **73.40** | **79.06** | **55.26** | **71.29** | **72.51** | **66.67** | **85.30** |
| Gemini 3.7 Flash | <u>73.12</u> | <u>78.98</u> | <u>54.34</u> | <u>70.81</u> | **72.51** | <u>66.37</u> | <u>85.10</u> |
| Gemini 3.1 Pro | 61.31 | 72.14 | 26.63 | 56.43 | 68.85 | 39.58 | 83.99 |
| Qwen3.5-Omni-Plus | 60.92 | 66.80 | 42.07 | 61.77 | 60.73 | 40.58 | 80.16 |
| Doubao seed 2.0 Lite | 56.91 | 62.86 | 37.81 | 59.97 | 60.30 | 26.79 | 77.74 |
| Qwen3.5-Omni-Flash | 46.55 | 52.45 | 27.63 | 47.96 | 44.42 | 27.68 | 65.46 |
| Muse Spark 1.2 | 33.98 | 36.88 | 24.71 | 37.39 | 33.86 | 13.19 | 48.74 |
| Qwen3-Omni-30B-A3B-Instruct | 24.91 | 29.06 | 11.60 | 28.29 | 23.56 | 11.11 | 34.04 |
| Audio Flamingo Next 8B | 13.60 | 15.29 | 8.18 | 16.66 | 12.30 | 5.26 | 17.72 |
| MOSS-Audio-8B-Thinking | 13.48 | 13.59 | 13.11 | 14.38 | 14.49 | 6.75 | 17.42 |

### Ablation Study
As a diagnostic benchmark study, the authors pair temporal subtask decomposition with a pooled logistic regression over the fixed eight-model diagnostic cohort (40,304 item-model observations) to isolate conditional difficulty factors:

**Table A: Temporal decomposition — Event Ordering (386 items) vs. Metric Time-Point Localization (567 items) accuracy (%)**

| Model | Time-Order | Time-Point | Gap (Order - Point) |
|-------|------------|------------|---------------------|
| Gemini 3.1 Pro | 59.6 | 22.9 | +36.7 pp |
| Doubao seed 2.0 Lite | 48.7 | 8.1 | +40.6 pp |
| Muse Spark 1.2 | 26.4 | 1.1 | +25.3 pp |

**Table B: Adjusted odds ratios from the eight-model logistic regression (400 question-clustered bootstrap samples for 95% CI; category contrasts use Semantic Factual as reference, continuous terms represent +1 SD)**

| Diagnostic Factor | Adjusted OR | 95% CI | Note |
|-------------------|-------------|--------|------|
| Acoustic factual | 0.096 | [0.084, 0.109] | Steepest drop relative to semantic factual |
| Acoustic temporal | 0.105 | [0.084, 0.129] | Compounded acoustic and clock-grounding failure |
| Semantic temporal | 0.147 | [0.127, 0.167] | Physical clock alignment remains fragile even on speech |
| Semantic reasoning | 0.332 | [0.291, 0.380] | Substantially harder than semantic factual retrieval |
| Acoustic reasoning | 0.385 | [0.289, 0.525] | Stronger than acoustic factual; reverses gap on 6 models |
| Semantic long-range | 0.834 | [0.723, 0.955] | Mild degradation relative to semantic factual |
| Log duration (+1 SD) | 0.798 | [0.762, 0.832] | Longer recordings reduce accuracy overall |
| Relative earliest position (+1 SD) | 0.897 | [0.854, 0.945] | Later evidence slightly lowers accuracy |
| Relative evidence span (+1 SD) | 0.961 | [0.912, 1.015] | CI crosses 1; no strong independent span effect |

### Key Findings
- **Multilingual difficulty is conditional rather than a single global ranking**: Removing model, language, and domain marginals on the balanced semantic grid via $R_{m,\ell,d}=A_{m,\ell,d}-A_{m,\ell}-A_{m,d}+A_{m}$ shows Vietnamese shifting from +14.2 pp in Entertainment to -13.3 pp in Product, and Chinese reaching -16.4 pp in Product. Gemini 3.7 Flash's Narrative language ranking correlates negatively with its overall ranking ($\rho=-0.31$), while on Gemini 3.8 Flash Japanese drops from 1st overall to 10th on temporal items and Hindi rises from 8th overall to 1st on long-range retrieval.
- **Acoustic-semantic gaps flip sign across operations**: All ten models underperform on acoustic factual items compared to semantic factual items (from -9.3 pp for MOSS to -72.7 pp for Gemini 3.1 Pro, which scores 89.75% on semantic factual vs. 17.07% on acoustic factual). On reasoning, however, six of ten models reverse direction—MOSS climbs from 11.33% on semantic reasoning to 40.98% on acoustic reasoning, and both Qwen3-Omni-30B and Audio Flamingo Next show ~15 pp acoustic reasoning advantages.
- **Long-range retrieval holds steady while temporal grounding decays sharply with distance**: Across earliest-evidence bins from 0–10 to 60–120 minutes in the eight-model cohort, long-range accuracy stays between 64.0% and 69.7%, whereas temporal accuracy drops from 44.4% to 23.2% (both fall further in the sparse >120-minute tail of $n=47$, to 49.0% and 15.0%).
- **Event understanding dissociates from physical clock alignment**: Gemini 3.1 Pro (61.31%) and Qwen3.5-Omni-Plus (60.92%) achieve nearly identical totals with opposite strengths on time-order vs. time-point and acoustic factual items. Qualitative cases show models recovering the exact target event (e.g., a stitch count rising from 63 to 69 in Turkish) while reporting 15:57, 16:26, or 14:32 instead of the true 16:06 timestamp.
- **Open-weight systems lag far behind hosted APIs**: The strongest open-weight model reaches 24.91% (Qwen3-Omni-30B), reflecting both native audio context limits (1,800s–3,276.8s) under the no-oracle-cropping policy and weaker multilingual and natural acoustic grounding.

## Highlights & Insights
- **Balanced semantic grid paired with natural acoustic availability**: Rather than forcing superficial symmetry through translated questions or injected sound effects, MuLA-Bench enforces strict 16x8 balance only where natural content allows it and preserves sparse real-world acoustic distributions. This unlocks clean additive-residual diagnostics without compromising acoustic authenticity.
- **Two-pass blind multimodal auditing plus task-aware shortcut filtering**: Hiding TimeAudio proposals during Pass 1 prevents multimodal judges from rubber-stamping noisy labels, while applying full-transcript rejection to factual/temporal/long-range items and local-speech rejection to reasoning items protects genuine acoustic premises. This auditing pattern transfers directly to long-video and multimodal document benchmark construction.
- **Decoupling semantic event matching from code-level temporal tolerance**: Restricting the LLM judge to event-time pairing while enforcing $\pm 3.0\text{ s}$ tolerance and a $\le 10.0\text{ s}$ interval cap in deterministic code avoids both brittle string matching and inconsistent numeric judging by LLMs.
- **Diagnostic profiling over single-score leaderboards**: Combining Language-Domain interaction residuals, operation-specific evidence gaps, and question-clustered bootstrap logistic regression turns a benchmark into a diagnostic instrument capable of pinpointing concrete regressions (such as Gemini 3.1 Pro trailing Flash models heavily on acoustic facts and clock alignment).

## Limitations & Future Work
- **Non-parallel multilingual content**: Although semantic question allocation is strictly balanced across the 16x8 grid, native recordings differ naturally in topics, speakers, and acoustic conditions across languages; language rankings therefore characterize conditional performance on this evaluation space rather than intrinsic language competence on parallel content.
- **Uneven acoustic task mix and non-causal track comparisons**: Acoustic items are heavily skewed toward factual questions (867 of 1,198) and come from different item subsets than semantic questions, meaning acoustic-semantic gaps describe observed interactions rather than controlled causal substitutions of sound for speech.
- **Single-expert review per language and sparse ultra-long tail**: Full-set review relies on one paid expert per language without inter-annotator agreement measurement, the judge audit covers 117 sampled responses, and the >120-minute tail contains only 47 items, limiting statistical precision at 2–3 hour horizons.
- **Future directions**: Expanding >120-minute coverage, adding topic-controlled multilingual subsets to further separate topic from language effects, and probing internal temporal representations in LALMs could clarify why closely related models diverge so sharply on physical clock alignment and natural sound grounding.

## Related Work & Insights
- **vs ADU-Bench / SCENEBench**: ADU-Bench translates a shared English source into 9 languages and SCENEBench relies largely on composed short scenes; MuLA-Bench covers 16 native languages over intact 20-minute to 3-hour recordings, eliminating translation artifacts and synthetic mixing at the cost of non-parallel cross-lingual content.
- **vs VoiceGiraffe / AudioSpan**: VoiceGiraffe (~55m) and AudioSpan (10m–2h+, mixing Native QA with injected Anchor QA) focus on English and Chinese long-form audio; MuLA-Bench scales to 16 native languages, removes injected sounds, and introduces a controlled 16x8 semantic grid with six-route deterministic temporal scoring.
- **vs BLAB / ChronosAudio**: BLAB (~51m) and ChronosAudio ($\le 20$m) evaluate English-only long audio; MuLA-Bench extends duration up to 3 hours across 16 languages and demonstrates that strong English long-context retrieval does not guarantee multilingual stability, natural acoustic grounding, or accurate clock alignment.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Thoughtful dual-track benchmark design, two-pass blind acoustic auditing, and task-aware shortcut filtering offer strong methodological value, even though the contribution is evaluation and diagnostics rather than a new model architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 10 hosted and open-weight models on a fixed 5,038-item denominator with multi-angle diagnostics spanning interaction residuals, rank correlations, distance curves, and a 40,304-observation logistic model.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly transparent about statistical boundaries—non-parallel corpora, non-causal track comparisons, single-expert QC, and sparse tail counts are all stated upfront with reproducible appendices.
- Value: ⭐⭐⭐⭐⭐ Fills a major gap in native multilingual, hour-scale, natural-acoustic, and metric-temporal audio evaluation, providing both a durable benchmark and reusable auditing practices for future multimodal long-context benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] PlanRAG-Audio: Planning and Retrieval Augmented Generation for Long-form Audio Understanding](../../ACL2026/audio_speech/planrag-audio_planning_and_retrieval_augmented_generation_for_long-form_audio_un.md)
- [\[ACL 2026\] MSU-Bench: Musical Score Understanding Benchmark](../../ACL2026/audio_speech/musical_score_understanding_benchmark_evaluating_large_language_models39_compreh.md)
- [\[ICLR 2027\] MMAE: A Massive Multitask Audio Editing Benchmark](mmae_a_massive_multitask_audio_editing_benchmark.md)
- [\[ICLR 2027\] Phonological Interference in Multilingual Speech Models](phonological_interference_in_multilingual_speech_models.md)
- [\[ICML 2026\] MECAT: A Multi-Experts Constructed Benchmark for Fine-Grained Audio Understanding Tasks](../../ICML2026/audio_speech/mecat_a_multi-experts_constructed_benchmark_for_fine-grained_audio_understanding.md)

</div>

<!-- RELATED:END -->
