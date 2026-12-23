---
title: >-
  [Paper Note] A Benchmark for Omni-Modal Reasoning in Long Videos
description: >-
  [NeurIPS 2026][VLM Reasoning][Long Video Understanding] LongShOTBench introduces an omni-modal long-video benchmark covering 274 hour-scale videos (avg. 41 mins), 3,401 intent-driven QA samples across single/multi-turn dialogues with weighted criterion-level rubrics, alongside LongShOTAgent, a training-free search-refine-verify agent that achieves the state-of-the-art score of 66.64% across 105 evaluated systems.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "Long Video Understanding"
  - "Omni-Modal Reasoning"
  - "Video Benchmark"
  - "Rubric-Guided Evaluation"
  - "Agentic Video Reasoning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/a_benchmark_for_omni-modal_reasoning_in_long_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/a_benchmark_for_omni-modal_reasoning_in_long_videos/) for clean math rendering, diagrams, and cross-venue search.

# A Benchmark for Omni-Modal Reasoning in Long Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2512.16978](https://arxiv.org/abs/2512.16978)  
**Code**: [https://longshot.cvmbzuai.com/](https://longshot.cvmbzuai.com/)  
**Area**: VLM Reasoning  
**Keywords**: Long Video Understanding, Omni-Modal Reasoning, Video Benchmark, Rubric-Guided Evaluation, Agentic Video Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/a_benchmark_for_omni-modal_reasoning_in_long_videos/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/a_benchmark_for_omni-modal_reasoning_in_long_videos/)  

## TL;DR
LongShOTBench introduces an omni-modal long-video benchmark covering 274 hour-scale videos (avg. 41 mins), 3,401 intent-driven QA samples across single/multi-turn dialogues with weighted criterion-level rubrics, alongside LongShOTAgent, a training-free search-refine-verify agent that achieves the state-of-the-art score of 66.64% across 105 evaluated systems.

## Background & Motivation
Long-form video understanding represents one of the most demanding frontiers for multimodal foundation models. Natural videos are not isolated visual snapshots or detached speech transcripts; rather, they weave continuous visual observations, human dialogue, and non-speech environmental acoustic signals along a shared temporal dimension. Real-world users who interact with hour-long lectures, sports broadcasts, documentaries, or tutorials regularly demand answers that require tracing causal clues across dozens of minutes, resolving spoken referents to off-screen visual entities, or recognizing that an ambient acoustic event shifts the semantic interpretation of the on-screen action. However, existing video benchmarks make fundamental compromises: extended-duration benchmarks (such as LVBench, MoVQA, and InfiniBench) focus almost exclusively on visual frames and subtitle-level transcripts, completely discarding non-speech audio; meanwhile, benchmarks that incorporate audio-visual-speech signals (such as Video-MME, WorldSense, and LongVALE) remain constrained to brief clips or narrow segment retrieval and captioning tasks.

Beyond modality and duration restrictions, question design and scoring protocols present severe diagnostic bottlenecks. Most existing datasets construct questions using rigid templates or static taxonomies, producing single-turn questions that isolate discrete factual lookups from real-world human viewing intentions and multi-turn dialogue workflows. Even more critically, the prevailing multiple-choice question (MCQ) format fosters an "illusion of comprehension": models frequently exploit option-level shortcuts such as canonical positional bias, lexical overlap with question stems, and process of elimination. As shown in empirical probes, stripping options drops monolithic model performance by over 20 points. Conversely, evaluating open-ended answers with a single LLM yields uninterpretable, high-variance holistic scores that fail to trace whether a model missed visual evidence, misheard speech, ignored acoustic cues, or failed in multi-step deduction.

To bridge these gaps across duration, modality integration, and diagnostic evaluation, this work presents a unified benchmarking and agentic reasoning framework. **The core idea is to introduce LongShOTBench, the first hour-scale omni-modal video benchmark combining vision, speech, and ambient audio with intent-driven single- and multi-turn interactions, evaluated via traceable criterion-level rubrics and accompanied by LongShOTAgent, a training-free search-refine-verify agent.**

## Method

### Overall Architecture
The proposed methodology encompasses two interdependent components: the diagnostic benchmark construction pipeline (**LongShOTBench**) and a training-free omni-modal agent (**LongShOTAgent**). In the benchmark pipeline, raw long videos are split into speech-activity segments and processed in parallel by unimodal specialist models to distill aligned cross-modal metadata. User-driven viewing scenarios then guide the generation of single- and multi-turn questions, each paired with gold answers and independently verifiable, weighted rubrics that undergo comprehensive human validation. For inference, LongShOTAgent bypasses brute-force long-context windows by constructing a multimodal vector store and orchestrating iterative semantic retrieval, clip-level specialist refinement, and claim verification in a ReAct loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Video Input<br/>avg. 41 mins / max 90 mins"] --> B["Omni-Modal Temporal Metadata Distillation<br/>Whisper + Qwen2.5-VL + AF3"]
    B --> C["Intent-Driven QA & Hierarchical Rubric Generation<br/>single/multi-turn QA + 1-10 weighted rubrics"]
    C --> D["Rigorous Human Validation & Calibration<br/>450+ annotation hours removing bias/hallucination"]
    D --> E["Cross-Modal Retrieval Store Indexing<br/>SigLIP frame embeddings + speech/audio text embeddings"]
    E --> F["ReAct Search-Refine-Verify Agent Loop<br/>search_video / refine_video / verify_claim"]
    F --> G["Multi-Verifier Weighted Rubric Evaluation<br/>Qwen3-14B + Gemma-4-31B + GPT-5-mini"]
```

### Key Designs

**1. Omni-Modal Temporal Metadata Distillation: Resolving multi-stream asynchrony and long-context dilution**

Directly sampling raw frames or transcribing speech alone risks dropping crucial non-speech acoustic cues and missing key visual moments across hour-long videos. The authors design a parallel segment-wise distillation pipeline: raw videos are first partitioned into segments using voice activity detection (VAD), preserving natural silent boundaries. Three dedicated specialist models process each segment simultaneously: Whisper-Large-v3 transcribes timestamped speech; Qwen2.5-VL-32B-Instruct generates dense visual descriptions from representative frames; and Audio Flamingo 3 detects and captions ambient sounds, background music, and acoustic transitions. A central language model (Qwen3-30B) then reconciles cross-modal discrepancies into a globally aligned, high-level narrative, preserving temporal fidelity across both dialogue and non-speech video periods.

**2. Intent-Driven QA and Hierarchical Rubric Generation: Replacing subjective LLM grading with verifiable atomic binary decisions**

Traditional benchmarks rely either on easily exploitable MCQs or ungrounded holistic LLM scores that cannot trace error sources. The benchmark pipeline frames questions around realistic user intents across four systematic categories: Core Perception (CP), Information (Info), Multimodal (MM), and Reasoning (RE), spanning single-turn queries and multi-turn dialogues under an ideal-trajectory isolation setting. Each question is paired with a gold reference answer and a set of atomic, verifiable criteria $c_i$, weighted from 1 to 10 ($w_i \in [1, 10]$: 7-10 for essential facts, 4-6 for supporting details, 1-3 for contextual enrichment). During evaluation, verifier LLMs perform atomic binary textual matching ($\mathbf{1}[c_i] \in \{0, 1\}$) against the gold reference rather than assessing candidate outputs through ungrounded generative grading, ensuring partial credit and complete diagnostic traceability.

**3. Cross-Modal Retrieval Store and ReAct Agent Loop: Leveraging test-time compute over brute-force context scaling**

Monolithic models struggle with hour-scale video inputs due to attention dilution ("lost-in-the-middle") and massive memory footprints. LongShOTAgent addresses this through a modular, training-free agentic architecture. In an offline indexing pass, video frames are embedded at 5 FPS / $512\times 512$ via SigLIP, while speech transcripts and audio descriptions are embedded via sentence-transformers into a per-video ChromaDB store. At query time, a central orchestrator (Qwen3.6-35B-A3B) navigates a ReAct loop over three specialized tools: `search_video` retrieves top candidate intervals; `refine_video` re-inspects short sub-60-second clips using the visual or audio specialist; and `verify_claim` validates intermediate hypotheses against grounded observations. By allocating test-time compute dynamically to relevant moments, the agent outperforms massive monolithic models by wide margins.

### A Worked Example
Consider a 45-minute cooking competition video where a query asks: "What seasoning did the contestant add to the saucepan right before the oven alert sounded, and why did the judges react unfavorably during tasting?"
1. **Semantic Search (`search_video`)**: The orchestrator searches the cross-modal index for "oven alert" and "seasoning", locating candidate timestamps around $t = [18:20, 20:15]$ matching acoustic buzzer events and kitchen preparation frames.
2. **Specialist Refinement (`refine_video`)**: The orchestrator extracts a 50-second clip and invokes the vision specialist (Qwen2.5-VL) to perform high-resolution visual inspection on the container label (identifying "sea salt") and the audio specialist (Audio Flamingo 3) to confirm the seasoning action occurred 15 seconds prior to the timer beeper.
3. **Claim Grounding (`verify_claim`)**: The orchestrator locates the judge tasting segment around $t = [24:10, 25:30]$, confirming that the spoken critique explicitly noted excessive saltiness, linking the physical action to the judge's reaction.
4. **Rubric Evaluation**: The candidate output is checked against the gold rubric: $c_1$ (correctly identified sea salt, weight 8) is satisfied; $c_2$ (correctly localized action before the buzzer, weight 7) is satisfied; $c_3$ (linked salty taste to judge critique, weight 8) is satisfied. The three-verifier ensemble aggregates these into an exact, reproducible numerical score.

### Loss & Training
LongShOTAgent operates entirely training-free at test time, utilizing frozen, publicly available weights across all components (Qwen3.6-35B-A3B orchestrator, SigLIP ViT-B-16, Whisper-Large-v3, and Audio Flamingo 3).

For evaluation, each evaluation instance is scored by the percentage of weighted rubric criteria satisfied:

$$
\text{Score} = \frac{\sum_{i} w_i \cdot \mathbf{1}[c_i]}{\sum_{i} w_i} \times 100
$$

where $\mathbf{1}[c_i]$ indicates binary satisfaction of criterion $c_i$ and $w_i$ denotes its assigned priority weight. The benchmark averages binary decisions across three independent verifier models (Qwen3-14B, Gemma-4-31B-it, and GPT-5-mini), minimizing verifier-specific prompt sensitivity and aligning with expert human consensus at Pearson $r = 0.92$.

## Key Experimental Results

### Main Results
Evaluating 105 video-capable systems reveals that LongShOTBench poses an immense challenge for state-of-the-art models, with our training-free LongShOTAgent establishing the benchmark frontier.

| Model Paradigm | Model Name | Input Modality | Core Perception (CP) | Reasoning (RE) | Information (Info) | Multimodal (MM) | Overall Score |
|---|---|---|---|---|---|---|---|
| **Agentic System** | **LongShOTAgent (Ours)** | **V+A** | **55.28** | **75.69** | **69.57** | **66.00** | **66.64** |
| Omni-modal Native | Qwen3-Omni-30B-A3B-T | V+A | 51.44 | 72.86 | 65.40 | 66.50 | 64.05 |
| Closed-source API | Gemini 3.1 Pro Preview | V+A | 43.01 | 65.82 | 55.57 | 58.15 | 55.63 |
| Omni-modal Native | Nemotron-3-Nano-Omni 30B-R | V+A | 30.90 | 50.39 | 42.00 | 40.55 | 40.96 |
| Audio-Only LLM | Voxtral-Mini 3B | A | 33.92 | 53.31 | 42.90 | 40.41 | 49.27 |
| Video-Native VLM | Qwen3-VL 235B-T | V | 39.84 | 53.12 | 45.36 | 50.60 | 47.23 |
| Video-Native VLM | Qwen3-VL 32B-T | V | 38.57 | 50.79 | 44.32 | 50.97 | 46.16 |
| Frame-based VLM | Gemma-3 27B | F | 34.67 | 47.20 | 39.14 | 45.22 | 41.55 |
| Prior Video Agent | VideoMind | V+A | 8.22 | 9.90 | 8.74 | 16.43 | 10.83 |
| Prior Video Agent | Video-RAG | V+A | 5.41 | 5.99 | 7.35 | 7.88 | 6.66 |

### Ablation Study
The ablation investigations validate the modular orchestrator gains within LongShOTAgent and examine system robustness when eliminating MCQ option shortcuts on Video-MME and WorldSense.

| Study Focus | Base Model / Configuration | Baseline / MCQ Score | Agent / Open-ended Score | Degradation / Gain ($\Delta$) |
|---|---|---|---|---|
| **Orchestrator Gain (LongShOTAgent)** | Qwen3.6-35B-A3B | 27.17 | 65.69 | **+38.52** |
| Orchestrator Gain (LongShOTAgent) | Qwen3-VL-30B-A3B | 25.82 | 52.54 | +26.72 |
| Orchestrator Gain (LongShOTAgent) | Gemma-4-31B-IT | 34.22 | 47.17 | +12.95 |
| **MCQ Shortcut Removal (Video-MME)** | Qwen3.5-35B-A3B (VLM) | 78.90 | 58.40 | -20.50 |
| MCQ Shortcut Removal (Video-MME) | Qwen3-Omni-30B Instruct | 70.50 | 51.81 | -18.69 |
| MCQ Shortcut Removal (Video-MME) | Qwen3-Omni-30B Thinking | 69.70 | 56.11 | -13.59 |
| MCQ Shortcut Removal (Video-MME) | **LongShOTAgent (Ours)** | 71.24 | 69.91 | **-1.33** |
| **MCQ Shortcut Removal (WorldSense)** | Qwen3-Omni-30B Thinking | 52.65 | 33.58 | -19.07 |
| MCQ Shortcut Removal (WorldSense) | **LongShOTAgent (Ours)** | 46.56 | 43.38 | **-3.18** |

### Key Findings
- **Architecture trumps parameter scale**: Models with dedicated audio pathways consistently outperform substantially larger vision-only counterparts. Qwen3-Omni-30B-T (64.05%) decisively beats the 235B Qwen3-VL-T (47.23%) by roughly 17 points, highlighting cross-modal alignment and temporal indexing as the true bottlenecks over parameter volume.
- **Inverted difficulty ("Reasoning exceeds Perception")**: Models across the board score 20+ points higher on Reasoning (RE) than on Core Perception (CP) (e.g., Qwen3-Omni-30B-T scores 72.86% on RE vs. 51.44% on CP; Gemini 3.1 Pro shows a 22.8-point gap). Models lean heavily on language priors to infer high-level narrative arcs, but falter when grounding specific perceptual facts across long horizons.
- **Non-speech ambient audio is the weakest link**: Environmental sound recognition lags behind vision and speech across all omni-modal systems by over 6 points, proving that temporal grounding of ambient acoustic cues remains largely unaddressed.
- **Test-time thinking delivers massive boosts**: Explicit reasoning traces (-T / -R variants) yield enormous gains across long videos (e.g., Qwen3-Omni-30B-T outperforms its -Instruct sibling by 24.88 points, 64.05% vs. 39.17%), organizing temporal evidence across complex contexts.
- **Prior visual-centric agents collapse**: Video-centric agents like VideoMind and Video-RAG score below 15% on LongShOTBench, confirming that non-speech audio cannot be neglected in real-world long-video understanding.

## Highlights & Insights
- Formulates a weighted, criterion-level rubric grading system verified by a 3-model ensemble, achieving high agreement with expert human consensus (Pearson $r = 0.92$, Cohen's $\kappa = 0.75$) and overcoming the variance of single-LLM evaluators.
- Uncovers the pervasive option-shortcut bias in multiple-choice benchmarks, demonstrating that monolithic models degrade severely when options are removed, while agentic systems reason stably from grounded evidence.
- Establishes LongShOTAgent as a proof-of-concept for test-time computation and specialist orchestration, demonstrating that training-free modular systems can outperform massive monolithic architectures on long-horizon reasoning.

## Limitations & Future Work
- **Residual verifier biases**: Although the 3-verifier ensemble grounds checks in gold answers, verifier prompt sensitivity and implicit model biases may still slightly influence boundary criteria.
- **Single-pass generation protocol**: Due to the severe compute cost of hour-long video evaluation across 105 models, inference is performed with a single generation pass, leaving temperature-dependent sampling variance unquantified.
- **Language and cultural diversity**: Source videos are predominantly English-language content from YouTube, offering limited coverage of low-resource languages and diverse cultural environments.

## Related Work & Insights
- **vs. Video-MME / WorldSense**: Video-MME focuses on visual comprehension in shorter clips, while WorldSense incorporates audio under short contexts with MCQ formats. LongShOTBench extends temporal context to 41 minutes and introduces rubric-guided open-ended evaluation.
- **vs. VideoMind / Video-RAG**: Prior long-video agents restrict tool use to visual frames or text transcripts. LongShOTAgent incorporates dedicated ambient audio modeling, closing the performance gap on multi-sensory tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first hour-scale omni-modal video benchmark paired with a fine-grained, rubric-guided diagnostic framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 105 models spanning APIs, open omni-modal models, VLMs, and agents with rigorous human calibration and robustness audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Thoroughly articulated, transparent methodology, and insightful empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable, non-gameable diagnostic testbed and reference agent for future multimodal foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos](mmou_a_massive_multi_task_omni_understanding_and_reasoning_benchmark_for_lo.md)
- [\[NeurIPS 2026\] OmniJigsaw: Enhancing Omni-Modal Reasoning via Modality-Orchestrated Reordering](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/omnijigsaw_enhancing_omni_modal_reasoning_via_modality_orchestrated_reorder/)
- [\[ICML 2026\] Native Active Perception as Reasoning for Omni-Modal Understanding](../../ICML2026/vlm_reasoning/native_active_perception_as_reasoning_for_omni-modal_understanding.md)
- [\[ICLR 2026\] ThinkOmni: Lifting Textual Reasoning to Omni-modal Scenarios via Guidance Decoding](../../ICLR2026/vlm_reasoning/thinkomni_lifting_textual_reasoning_to_omni-modal_scenarios_via_guidance_decodin.md)
- [\[ACL 2026\] OMHBench: Benchmarking Balanced and Grounded Omni-Modal Multi-Hop Reasoning](../../ACL2026/vlm_reasoning/omhbench_benchmarking_balanced_and_grounded_omni-modal_multi-hop_reasoning.md)

</div>

<!-- RELATED:END -->
