---
title: >-
  [Paper Note] MMAE: A Massive Multitask Audio Editing Benchmark
description: >-
  [ICLR 2027][Audio & Speech][Audio Editing Benchmark] MMAE introduces the first universal instruction-based audio editing benchmark with 2,000 samples across 7 modalities and 17,741 verifiable rubrics, revealing that leading models remain below 5% Exact Match Rate.
tags:
  - ICLR 2027
  - Audio & Speech
  - Audio Editing
  - Benchmark
  - Rubric-Based Evaluation
date: 2026-12-19
content_hash: 38d537cfbc6daf19
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/mmae_a_massive_multitask_audio_editing_benchmark/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/mmae_a_massive_multitask_audio_editing_benchmark/) for clean math rendering, diagrams, and cross-venue search.

# MMAE: A Massive Multitask Audio Editing Benchmark

**Conference**: ICLR 2027  
**arXiv**: [2606.07229](https://arxiv.org/abs/2606.07229)  
**Code**: [https://github.com/ddlBoJack/MMAE](https://github.com/ddlBoJack/MMAE)  
**Area**: Audio & Speech  
**Keywords**: audio editing, multitask benchmark, rubric-based evaluation, instruction following, multimodal large language models  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/mmae_a_massive_multitask_audio_editing_benchmark/](https://en.papernotes.org/ICLR2027/audio_speech/mmae_a_massive_multitask_audio_editing_benchmark/)  

## TL;DR
This paper introduces MMAE, the first universal benchmark for instruction-based audio editing spanning 7 audio modalities, 6 complexity levels, and 8 operation types, using 2,000 real-world samples and 17,741 atomic rubrics to expose that leading models achieve under 5% Exact Match Rate.

## Background & Motivation
As interactive generative editing matures in visual domains—exemplified by image editors like Nano-banana 2 and video editors like Gemini-Omni—the audio community has rapidly developed instruction-based audio editing systems such as Step-Audio-EditX, Ming-UniAudio, MMEdit, Audio-Omni, and SmartDJ to manipulate speech, music, and sound effects through open-ended natural language. Evaluation infrastructure, however, has lagged far behind. Existing benchmarks remain fragmented and narrow: speech testbeds like RealEdit target localized word-level edits, Ming-Freeform-Audio-Edit and Step-Audio-Edit-Benchmark cover a small set of speech attribute templates, and general audio suites from MMEdit, Audio-Omni, or StoryGen-Eval test only basic sound operations or storytelling clips, leaving mixed-modality scenes, implicit multi-hop reasoning, and multi-round interactive editing largely untested.

A universal audio editing benchmark has been missing for two reasons: curating real-world, cross-domain audio editing cases with fine-grained annotations is labor-intensive, and conventional evaluation metrics break down on open-ended instructions. Signal- and embedding-level metrics such as FAD, LSD, and CLAP similarity measure global statistical or semantic proximity but cannot verify whether a specific localized sound event changed as instructed, while generic MOS scores are subjective and conflate missing edits with unintended degradation of unrelated background content. The recent success of rubric-based evaluation in text reward modeling, audio reasoning, and image editing—combined with capable audio-language models (such as Qwen3-Omni) and detailed audio captioning agents (such as Omni-Detective)—now makes structured, verifiable, and automated audio editing evaluation feasible.

Seizing this opportunity, the authors advance both data coverage and evaluation methodology by pairing a compositional three-axis task taxonomy with human-agent curated, verifiable multiple-choice rubrics. **Core idea: build MMAE, a universal multitask audio editing benchmark spanning speech, music, sound effects, and their mixtures, and decompose each free-form editing instruction into atomic rubrics assessing Instruction Following and Consistency via an audio MLLM judge.**

## Method

### Overall Architecture
MMAE is an end-to-end benchmark construction and evaluation framework for general-purpose instruction-based audio editing. Starting from real-world internet media and expert brainstorming, it defines an orthogonal three-dimensional task taxonomy to govern coverage, executes a five-stage human-agent curation pipeline to produce 2,000 high-fidelity samples paired with 17,741 time-aligned rubrics, and evaluates candidate editors using Qwen3-Omni as an external MLLM judge under three-trial majority voting to report Instruction Following Rate (IFR), Consistency Rate (CR), and Exact Match Rate (EMR). The dataset is also hosted on [Hugging Face](https://huggingface.co/datasets/BoJack/MMAE).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real-World Web Media<br/>& Expert Brainstorming"] --> B["Orthogonal 3D Task Taxonomy<br/>7 Modalities × 6 Complexities × 8 Ops"]
    B --> C["Human-Agent Curation Pipeline<br/>Balanced Sampling → Omni-Detective → Blind QA"]
    C --> D["MMAE Benchmark Suite<br/>2,000 Samples · 17,741 Rubrics"]
    D --> E["Rubric-Based Evaluation Paradigm<br/>Qwen3-Omni 3x Majority Vote · Time Slicing"]
    E --> F["3-Axis Diagnostic Metrics<br/>IFR / CR / EMR"]
```

### Key Designs

**1. Orthogonal 3D Task Taxonomy: systematically covering real-world audio editing via compositional axes**

To overcome the single-domain, single-operation scope of prior test sets, MMAE characterizes audio editing along three orthogonal dimensions—**Modality**, **Complexity**, and **Operation**—that compose freely to reflect real-world production workflows. Along the modality axis, beyond single-domain Sound (21.2%), Speech (21.3%), and Music (21.3%), 36.2% of the benchmark consists of mixed modalities: Sound-Speech (9.8%), Sound-Music (8.9%), Music-Speech (8.8%), and Sound-Music-Speech (8.8%), directly stress-testing source separation and cross-domain synchronization.

Along the complexity axis, samples are split nearly evenly between Single (50.1%) and Multiple (49.9%) difficulty levels, where Multiple spans Multi-instruction (11.3%), Multi-part (10.0%), Multi-hop reasoning (10.0%, e.g., lowering the pitch and increasing damping on a second glass tap to simulate a full container), Multi-round iterative editing (9.7%), and Multi-audio reference composition (8.9%). Along the operation axis, actions are organized into Local edits (50.5%: replacement, extraction, alteration, removal, addition), Global edits (30.4%: foreground change, alteration, background change), and Mix compositions (19.1%). Across the 2,000 samples, each instance averages 14.46 seconds in duration, 1.22 operations, and a 14.00-word instruction.

**2. Human-Agent Curation Pipeline: balancing scenario diversity with hallucination-free annotation quality**

Manually authoring nearly 18,000 timestamped rubrics from scratch is prohibitively expensive, whereas pure LLM generation suffers from severe acoustic hallucination. MMAE resolves this through a five-stage curation workflow. Stages 1 and 2 run expert brainstorming sessions to collect creative, practical editing scenarios and formalize the taxonomy and evaluation protocol. Stage 3 performs instruction-centric collection from online videos, where annotators trim real clips, write natural language instructions, and label metadata under a dynamic balancing strategy across all three taxonomy axes.

Stage 4 introduces a human-agent collaborative rubric workflow: the Omni-Detective agentic pipeline first extracts fine-grained acoustic captions from raw clips to ground factual details and suppress hallucination; an LLM drafts initial rubrics from the captions, instructions, and metadata; human annotators then add, remove, and refine items and time boundaries; and an LLM performs final linguistic normalization and standardization. Stage 5 enforces a blind cross-review protocol where independent inspectors audit every sample, sending flawed items back for iterative revision and discarding irreparable cases.

**3. Rubric-Based Evaluation Paradigm: decomposing open-ended edits into verifiable dual-axis checkpoints**

Because coarse signal metrics cannot verify semantic editing accuracy and a single composite score can be gamed by leaving audio untouched, MMAE evaluates every sample along two complementary axes: **Instruction Following (IF)** for execution accuracy and **Consistency** for preserving irrelevant acoustic elements and overall fidelity. Guided by four principles—completeness, atomicity, orthogonality, and objectivity—each sample is paired with multiple-choice rubrics (averaging 8.87 rubrics per sample: 3.58 IF and 5.29 Consistency, with 3.53 choices and 25.45 words per question). Rubrics use Python-style time-slice notation (e.g., comparing `<audio output[0.0s:3s]>` against `<audio input1[0.0s:3s]>`) to pinpoint localized edits as well as background noise, timing, or timbre drift.

During evaluation, Qwen3-Omni serves as the external MLLM judge, prompted to return JSON containing factual acoustic reasoning (`reason`) before its final option (`choice`). To reduce variance and positional bias, each rubric is queried three times with shuffled option orders, awarding a binary score of 1 under majority vote (at least 2 of 3 matching ground truth) and 0 otherwise. Sample-level averages along each axis yield Instruction Following Rate (IFR) and Consistency Rate (CR), while Exact Match Rate (EMR) measures the fraction of samples passing every rubric simultaneously:

$$\text{EMR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(\forall r \in \mathcal{R}_i,\; s_{i,r} = 1\right)$$

where $N$ is the total number of samples, $\mathcal{R}_i$ is the full rubric set for sample $i$, and $s_{i,r} \in \{0, 1\}$ is the majority-voted binary outcome for rubric $r$. Reporting IFR, CR, and EMR together separates execution failures from collateral audio corruption while quantifying end-to-end editing reliability.

## Key Experimental Results

### Main Results
The authors evaluate five recent audio editing models (including SmartDJ with and without an external Gemini 2.0 Flash planner) alongside two reference baselines: Identity (returning the input unchanged) and Noise (generating duration-matched Gaussian noise). Because MMEdit, Audio-Omni, and SmartDJ are constrained to inputs of at most 10 seconds (marked with $*$), they are evaluated on the 801-sample $\le 10$s subset, while Step-Audio-EditX and Ming-UniAudio are evaluated on all 2,000 samples.

| Model | Eval Subset | Single IFR / CR / EMR (%) | Multiple IFR / CR / EMR (%) | Overall IFR (%) | Overall CR (%) | Overall EMR (%) |
|-------|-------------|---------------------------|-----------------------------|-----------------|----------------|-----------------|
| Identity (unchanged) | Full (2,000) | 23.87 / 96.15 / 2.89 | 30.90 / 92.09 / 6.32 | 27.37 | 94.13 | 4.60 |
| Noise (Gaussian) | Full (2,000) | 35.03 / 15.23 / 0.00 | 29.12 / 16.14 / 0.00 | 32.08 | 15.68 | 0.00 |
| Step-Audio-EditX | Full (2,000) | 46.64 / 59.06 / 3.99 | 43.06 / 58.69 / 2.11 | 44.86 | **58.88** | 3.05 |
| Ming-UniAudio | Full (2,000) | 31.74 / 53.83 / 4.59 | 27.90 / 51.57 / 1.81 | 29.82 | 52.71 | 3.20 |
| MMEdit$^*$ | $\le$10s (801) | 48.39 / 54.27 / 4.86 | 36.94 / 39.86 / 1.90 | 43.12 | 47.64 | 3.50 |
| Audio-Omni$^*$ | $\le$10s (801) | **58.43** / **64.57** / **6.25** | **41.70** / **47.94** / **3.52** | **50.73** | 56.93 | **4.99** |
| SmartDJ$^*$ w/o planner | $\le$10s (801) | 42.52 / 63.91 / 5.56 | 33.12 / 45.43 / **3.52** | 38.20 | 55.41 | 4.62 |
| SmartDJ$^*$ w/ planner | $\le$10s (801) | 47.54 / 55.09 / 3.47 | 36.06 / 40.38 / 2.71 | 42.26 | 48.33 | 3.12 |

### Ablation Study
To diagnose domain biases and the effect of external agentic planning, the paper breaks down performance across single vs. mixed modalities and compares SmartDJ without vs. with its Gemini 2.0 Flash planner (values reported as IFR / CR / EMR in %; $*$ denotes the $\le 10$s subset):

| Config / Model | Sound | Music | Speech | Sound-Music | Sound-Music-Speech | Note |
|----------------|-------|-------|--------|-------------|--------------------|------|
| Step-Audio-EditX | 46.51 / 51.38 / 3.07 | 42.75 / 47.84 / 1.88 | 43.52 / **77.27** / 4.69 | 41.30 / 44.61 / 0.00 | 44.73 / 58.47 / 1.71 | strong speech CR, 0% EMR on Sound-Music |
| Ming-UniAudio | 28.77 / 47.88 / 2.12 | 28.97 / 34.71 / 0.94 | 34.13 / 76.01 / **7.04** | 27.57 / 34.94 / 0.00 | 26.93 / 51.02 / 2.86 | speech specialist (7.04% EMR), weak cross-modal |
| Audio-Omni$^*$ | **56.58** / 56.02 / **7.72** | **56.97** / 52.55 / 5.51 | 43.14 / 68.29 / 1.98 | **57.32** / 43.41 / 3.28 | 42.37 / 50.97 / 1.85 | leads Sound & Music, drops sharply on 3-way mix |
| SmartDJ$^*$ w/o planner | 48.12 / **64.45** / 6.50 | 38.50 / **56.88** / **7.09** | 28.03 / 56.22 / 2.97 | 42.40 / 55.77 / 1.64 | 34.82 / 35.34 / **3.70** | single-step editing preserves context better |
| SmartDJ$^*$ w/ planner | 51.74 / 53.19 / 4.88 | 46.17 / 46.06 / 2.36 | 32.17 / 43.00 / 0.99 | 48.72 / **63.67** / **8.20** | 29.61 / 46.57 / 0.00 | planner raises IFR but cascaded artifacts hurt CR/EMR |

### Key Findings
- **Reliable editing remains far out of reach**: Overall EMR stays below 5% for every evaluated model (peaking at 4.99% for Audio-Omni on the short subset, and 3.05% / 3.20% for Step-Audio-EditX / Ming-UniAudio on the full set), dropping to 0.00% in several mixed-modality categories.
- **Complexity and mixed modalities trigger sharp degradation**: Every model drops substantially from Single to Multiple complexity (e.g., Audio-Omni falls from 58.43% to 41.70% IFR and from 64.57% to 47.94% CR). Across modalities, Sound-Music-Speech is consistently the hardest category, whereas isolated Speech yields the highest CR (up to 77.27% for Step-Audio-EditX).
- **IFR and CR exhibit a fundamental trade-off**: The Identity baseline scores 94.13% CR and 4.60% EMR (partially from extraction or self-canceling multi-round cases) with only 27.37% IFR, whereas Noise hits 32.08% IFR by accidentally satisfying removal checks at the cost of 15.68% CR. This confirms that collapsing IFR and CR into one composite score would invite trivial gaming.
- **Average competency decouples from flawless execution**: Step-Audio-EditX outperforms Ming-UniAudio by wide margins on both overall IFR (44.86% vs. 29.82%) and CR (58.88% vs. 52.71%), yet trails on overall EMR (3.05% vs. 3.20%). The authors liken this to mean-seeking generalist behavior (partially right on many samples, rarely error-free) versus mode-seeking specialist behavior (failing broadly, but executing exact edits on its Speech niche at 7.04% EMR).
- **External agentic planning yields no consistent gain**: Adding Gemini 2.0 Flash as a planner to SmartDJ raises overall IFR (38.20% to 42.26%) but degrades CR (55.41% to 48.33%) and EMR (4.62% to 3.12%). Error analysis points to dual bottlenecks: imperfect multimodal perception in the planner and artifact accumulation when cascading an unreliable base editor across multiple atomic steps.

## Highlights & Insights
- **Time-sliced multiple-choice rubric protocol**: Embedding Python-style clip slicing (`<audio output[start:end]>` vs. `<audio input1[start:end]>`) into atomic multiple-choice questions—paired with reason-first JSON prompting and 3-trial shuffled majority voting—turns subjective audio evaluation into an objective, timestamp-grounded diagnostic checklist.
- **Omni-Detective + human refinement + blind QA data pipeline**: Grounding LLM rubric drafts in detailed audio captions from Omni-Detective curbs acoustic hallucination during annotation, while human editing and blind cross-review ensure high fidelity across 17,741 rubrics.
- **Empirical distinction between mean-seeking and mode-seeking editors**: Exposing the inversion between IFR/CR and EMR demonstrates that optimizing average sub-metrics does not guarantee reliable end-to-end editing, and the SmartDJ planner ablation shows that strengthening base atomic editing fidelity must precede high-level symbolic planning.
- **Transferable evaluation blueprint**: The combination of a compositional 3D taxonomy, time-sliced atomic rubrics, and decoupled IFR/CR/EMR metrics can be directly adapted to benchmark video editing, joint audio-visual editing (AV2AV), and multi-turn interactive 3D scene editing.

## Limitations & Future Work
- **Single MLLM judge without human-judge agreement validation**: All automated scores rely exclusively on Qwen3-Omni. Although three-trial voting and option shuffling reduce randomness and positional bias, the paper reports neither human-judge agreement (e.g., Cohen's $\kappa$ or accuracy) nor cross-judge variance, leaving potential ceiling effects from the judge's own fine-grained acoustic perception unquantified.
- **Mismatched evaluation subsets across candidate models**: Because MMEdit, Audio-Omni, and SmartDJ are restricted to clips $\le 10$s (801 samples) while Step-Audio-EditX and Ming-UniAudio are tested on the full 2,000 samples—without reporting the latter two on the same 801-sample subset—direct head-to-head comparison between the two groups remains imprecise.
- **Missing per-complexity and per-operation quantitative breakdowns**: Only five editing systems are benchmarked (omitting concurrent unified models such as AudioChat), and Table 2 aggregates all five complex levels into a single "Multiple" column rather than reporting scores separately for Multi-hop, Multi-round, or Multi-audio tasks.
- **Future directions**: Calibrating the benchmark with human-annotated audit subsets or multi-judge ensembles would strengthen metric trustworthiness; on the modeling side, adapting MMAE's atomic rubrics as verifiable rewards (Rubrics as Rewards) for post-training could directly target atomic editing fidelity and context preservation.

## Related Work & Insights
- **vs RealEdit / Ming-Freeform-Audio-Edit / Step-Audio-Edit-Benchmark**: Prior speech benchmarks focus on a single modality with narrow metrics (WER, speaker similarity) or constrained attribute templates; MMAE expands to sound, music, speech, and four mixed-modality combinations with open-ended instructions and fine-grained rubrics, trading higher evaluation inference cost for universal diagnostic coverage.
- **vs MMEdit / Audio-Omni test sets & StoryGen-Eval**: Earlier general-audio testbeds cover only basic operations and rely on FAD, LSD, CLAP similarity, or FLAM metrics that cannot separate execution accuracy from unintended background corruption; MMAE explicitly decouples these via dual-axis IF/Consistency rubrics and strict EMR.
- **vs Edit-Compass & Interspeech 2026 Audio Reasoning Challenge**: While those works established rubric-based assessment for image editing and audio reasoning, MMAE adapts the paradigm to continuous-time, multi-source audio editing with explicit time-slice referencing and multi-round state verification.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First universal multitask benchmark for instruction-based audio editing, effectively bringing time-sliced dual-axis rubric evaluation to the audio domain.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Evaluates five recent editors plus two reference baselines with insightful diagnostics, but lacks human-judge agreement metrics, matched-subset comparisons across all models, and per-complexity breakdowns.
- Writing Quality: ⭐⭐⭐⭐☆ Clear organization and intuitive taxonomy, supported by rich appendix examples, metadata schemas, and exact judge prompts.
- Value: ⭐⭐⭐⭐⭐ Exposes the sub-5% EMR reality of current audio editors and provides a high-leverage diagnostic testbed for next-generation audio editing models and rubric-guided post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MAEB: Massive Audio Embedding Benchmark](../../NeurIPS2026/audio_speech/maeb_massive_audio_embedding_benchmark.md)
- [\[ICLR 2027\] MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing](mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier.md)
- [\[ICLR 2026\] MMSU: A Massive Multi-task Spoken Language Understanding and Reasoning Benchmark](../../ICLR2026/audio_speech/mmsu_a_massive_multi-task_spoken_language_understanding_and_reasoning_benchmark.md)
- [\[ICLR 2027\] AudioFM: Towards General Purpose Audio Representation Learning](audiofm_towards_general_purpose_audio_representation_learning.md)
- [\[ICLR 2026\] SmartDJ: Declarative Audio Editing with Audio Language Model](../../ICLR2026/audio_speech/smartdj_declarative_audio_editing_with_audio_language_model.md)

</div>

<!-- RELATED:END -->
