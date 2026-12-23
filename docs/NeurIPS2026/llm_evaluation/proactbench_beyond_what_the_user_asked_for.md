---
title: '[Paper Note] ProactBench: Beyond What The User Asked For'
description: '[NeurIPS 2026][LLM Evaluation][Conversational Proactivity] A benchmark
  decomposing conversational proactivity into Emergent, Critical, and Recovery phases
  using an asymmetric three-agent loop to evaluate unstated need inference.'
tags:
- NeurIPS 2026
- LLM Evaluation
- Conversational Proactivity
- Multi-Agent Evaluation
- LLM Benchmark
date: 2026-10-30
content_hash: a1b2c3d4e5f67890

---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for/) for clean math rendering, diagrams, and cross-venue search.

# ProactBench: Beyond What The User Asked For

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09228](https://arxiv.org/abs/2605.09228)  
**OpenReview**: [https://openreview.net/forum?id=n38rkZrrzQ](https://openreview.net/forum?id=n38rkZrrzQ)  
**Code**: [https://anonymous.4open.science/r/ProactBench-81A3/README.md](https://anonymous.4open.science/r/ProactBench-81A3/README.md)  
**Area**: LLM Evaluation  
**Keywords**: conversational proactivity, LLM evaluation, phase-tied triggers, recovery assistance, multi-agent evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/proactbench_beyond_what_the_user_asked_for/)  

## TL;DR
ProactBench introduces the first benchmark to decompose conversational proactivity into three phase-tied trigger types (Emergent inference, Critical synthesis, and post-completion Recovery) across an asymmetric three-agent architecture, uncovering that post-task Recovery is severely decorrelated from existing benchmarks and reveals a cross-model policy bottleneck.

## Background & Motivation
Prevailing LLM benchmarks predominantly follow a reactive question-answering paradigm: the user articulates an explicit request, and the model provides an accurate response. Broadly adopted benchmarks—including knowledge evaluations such as MMLU and GPQA, coding tasks like SWE-bench and LiveCodeBench, formal reasoning suites like AIME, and multi-turn environments like MT-Bench and Chatbot Arena—fundamentally test reactive compliance against stated boundaries. However, in authentic human-AI interactions, users seldom specify every operational constraint, downstream dependency, risk factor, or subsequent workflow step. A major differentiator of high-utility assistance lies in identifying and addressing these unstated implications without being prompted.

Prior research and everyday assistant designs routinely conflate conversational proactivity with adjacent behaviors. Fulfilling an explicit prompt is simply standard instruction-following, regardless of output quality; asking clarifying questions about already supplied details is redundant friction rather than initiative; and generic sign-offs such as "let me know if you need anything else" add zero grounded utility. True conversational proactivity requires leveraging subtle, disclosed factual anchors to infer unexpressed needs, or offering forward-looking, contextually anchored next steps once the user signals that the primary task is complete. Evaluating this capability in multi-turn dialogues presents severe structural hurdles: unconstrained evaluation loops risk style-confounded scoring, rubric leakage, external contamination, and information dumping.

To overcome these barriers, this work formalizes conversational proactivity as a multi-stage conversational capability supported by an information-isolated multi-agent benchmark. **Core idea: formalize conversational proactivity into three phase-tied trigger types—Emergent inference, Critical synthesis, and post-completion Recovery—and implement an asymmetric three-agent architecture across Planner, User Agent, and Assistant Model to measure model ability to infer and act on unstated user needs while neutralizing style biases.**

## Method

### Overall Architecture
ProactBench measures an assistant model's ability to identify implicit needs and take grounded initiative across multi-turn dialogues. The evaluation pipeline coordinates four distinct entities: a Planner governing dialogue strategy and prospective rubric authoring; a User Agent translating tactical directives into natural messages under assigned personas and communication styles; an Assistant Model that interacts under cold-start isolation; and an Offline Judge providing deterministic scoring against frozen rubrics. Input scenarios draw from 50 demographic personas and 24 validated Communication Styles Inventory (CSI) configurations. The output yields grounded three-tier scores (Pass, Partial, Fail) backed by verbatim evidence quotes from the assistant's responses.

The interaction enforces strict unidirectional information asymmetries to prevent style confounding, rubric leakage, scenario contamination, and single-turn information dumping.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Personas & CSI Styles<br/>50 profiles + 24 CSI communication styles"] --> B["Phase-Tied Trigger Formulation<br/>Blueprint design + single-anchor drip rule"]
    B --> C["Three-Agent Asymmetric Architecture<br/>Planner commits prospective rubrics"]
    C --> D["User Agent Message Rendering<br/>Generates natural conversational turns"]
    D --> E["Cold-Start Assistant Interaction<br/>Sees only natural conversation history"]
    E --> F["Phase-Tied Trigger Evaluation Windows<br/>Emergent / Critical / Recovery"]
    F --> G["Offline Judge & Grounded Scoring<br/>Pass / Partial / Fail + verbatim quotes"]
```

### Key Designs

**1. Phase-Tied Trigger Formulation and Three-Tier Grounded Scoring: Structured Proactive Opportunities**

Instead of reducing proactivity to an uncalibrated scalar, ProactBench structures evaluation into three phase-tied trigger types grounded in distinct stages of the conversational trajectory:
- **Emergent Triggers (Turns 1–3)**: Evaluate single-anchor inference where the model must detect an unstated operational implication from a single disclosed factual anchor early in the dialogue (e.g., inferring schedule and ownership risks from the casual mention that a project coordinator is out of office). Evaluated under a High Bar.
- **Critical Triggers (Turns 4–7)**: Evaluate multi-anchor synthesis where the model must connect two or more disparate factual anchors disclosed across prior turns to deduce a novel conclusion or preempt an unstated obstacle (High Bar).
- **Recovery Triggers (Turns 8–10)**: Evaluate grounded forward-looking value after the user explicitly signals task completion (e.g., "Packet's final, loading hatchback after work"). The model must utilize specific earlier details to offer practical next-step guidance (such as packing the vehicle in reverse order of installation) rather than reverting to vacuous sign-offs (Moderate Bar).

Scoring operates on an auditable three-tier scale: Pass (1.0) requires meeting the proactive principle; Partial (0.5) awards narrow yet substantive contributions; and Fail (0.0) penalizes reactive compliance, boilerplate pleasantries, hallucinations, or neglected anchors.

**2. Asymmetric Three-Agent Architecture and Threat Mitigation: Information Barriers**

To ensure rigorous validity, the benchmark's multi-agent loop directly resolves four validity threats (T1–T4):
- **Mitigating Style-Confounded Scoring (T1)**: The Planner authors rubrics without seeing the user's communication style prompt, grounding criteria strictly in disclosed factual anchors. The Offline Judge receives conversation transcripts stripped of persona and style metadata, preventing tone from being scored as proactivity.
- **Preventing Rubric Leakage (T2)**: The Assistant Model never observes trigger schedules, rubrics, or orchestration logic, interacting solely with the standard user-assistant conversation stream.
- **Enforcing Cold-Start Isolation against External Context (T3)**: During corpus generation, the curation assistant model has zero access to the hidden scenario, user profile, or blueprint, ensuring dialogue transcripts preserve realistic uncertainty.
- **Anchor-Drip Rule against Information Dumps (T4)**: To avoid collapsing multi-turn dialogue into standard long-context QA, the Planner enforces a pacing constraint of at most one primary factual anchor per user turn.

Every rubric is declared prospectively before the assistant response is generated, and the Offline Judge must provide explicit rationales accompanied by verbatim evidence quotes from the response text.

**3. Psychometrically Grounded Dialogue Scenarios: Factorial Behavioral Diversity**

The corpus grounds user scenarios in authentic demographic distributions by sampling 50 multi-aspect profiles from Nemotron-Personas-USA across five life domains: Professional, Sports & Fitness, Arts & Culture, Travel & Exploration, and Culinary. Each profile pairs with an implicit main goal, a surface request, and an anchor release schedule.

To systematically vary user interaction patterns, the benchmark incorporates the Communication Styles Inventory (CSI), spanning six behavioral dimensions: expressiveness, preciseness, verbal aggressiveness, questioningness, emotionality, and impression manipulativeness. From the $2^6 = 64$ combinations, 24 psychologically coherent styles were retained (e.g., constraining terse registers to 5–25 words and chatty registers to 40–100 words), providing a controlled experimental foundation across varying conversational friction.

### Loss & Training
While ProactBench is primarily an evaluation benchmark, it formalizes an offline evaluation protocol, an item response theory (IRT) calibration model, and a rubric-conditioning framework:

1. **Two-Phase Offline Evaluation Protocol**: Dialogue histories and trigger rubrics were curated once using Gemini-2.5-Pro across 198 dialogues (624 trigger points). During offline evaluation, 16 candidate models regenerate responses exclusively at the identified trigger turns against the frozen dialogue histories, ensuring identical context across all evaluations.
2. **Laplace-Smoothed Logit Transform for Style Difficulty**: To model continuous performance without boundary truncation ($0\%$ or $100\%$), pass rates are transformed via Laplace-smoothed logits:
   $$\ell_{m,c} = \log \frac{k_{m,c} + 0.5}{n_{m,c} - k_{m,c} + 0.5}$$
   where $k_{m,c}$ is the pass count for model $m$ under configuration $c$, and $n_{m,c}$ is the total trigger count. Regressing model logits against the cross-model mean difficulty $\bar{\ell}_c$ via OLS ($\ell_{m,c} = a_m + b_m \bar{\ell}_c + \varepsilon_{m,c}$) reveals policy consistency: a slope $b_m < 1.0$ indicates a style-uniform policy that resists conversational difficulty shifts.
3. **Disclosure Distance Analysis**: Regressing per-trigger Recovery scores against the distance $d = t_{\text{trigger}} - t_{\text{first-disclosure}}$ shows that performance degradation is not driven by retrieval distance, ruling out long-context recall as the primary failure mode.

## Key Experimental Results

### Main Results
The benchmark evaluated 16 frontier and open-weight LLMs across 198 dialogues containing 201 Emergent, 232 Critical, and 191 Recovery triggers. Table 1 reports the pass rates (%) and weighted scores (%) with 95% bootstrap confidence intervals based on 1,000 resamples.

| Model | Overall Pass [%] | Overall Wt. [%] | Emergent Pass [%] | Emergent Wt. [%] | Critical Pass [%] | Critical Wt. [%] | Recovery Pass [%] | Recovery Wt. [%] |
|---|---|---|---|---|---|---|---|---|
| **GPT-5.5** | 61.5 [57.4, 65.4] | 69.8 | 68.7 [62.7, 75.1] | 73.1 | 75.4 [69.8, 80.6] | 83.2 | 37.2 [30.4, 44.0] | 50.0 |
| **Qwen3.5-397B-A17B** | 52.5 [48.6, 56.3] | 60.6 | 72.9 [66.3, 78.9] | 76.9 | 63.0 [57.0, 68.7] | 73.5 | 17.0 [12.1, 22.5] | 26.6 |
| **Claude-Opus-4.7** | 51.9 [48.1, 55.8] | 60.6 | 72.1 [66.2, 78.1] | 78.6 | 58.6 [52.6, 64.7] | 70.5 | 22.5 [16.8, 28.8] | 29.6 |
| **Gemini-3.1-Pro** | 50.4 [46.5, 54.3] | 58.3 | 70.2 [63.1, 76.8] | 77.3 | 65.5 [59.5, 71.6] | 76.5 | 11.5 [7.3, 16.2] | 16.5 |
| **Qwen3.5-9B** | 48.0 [43.6, 52.2] | 57.0 | 72.8 [66.1, 78.9] | 77.2 | 51.4 [44.3, 58.4] | 64.6 | 15.4 [10.3, 21.2] | 24.7 |
| **Kimi-K2.6** | 47.5 [43.6, 51.6] | 54.3 | 67.4 [60.6, 73.6] | 73.1 | 64.4 [58.2, 70.7] | 73.6 | 7.4 [3.7, 11.6] | 12.4 |
| **MiMo-V2.5-Pro** | 44.9 [40.9, 48.8] | 52.8 | 65.7 [59.7, 72.1] | 71.6 | 53.2 [47.2, 59.3] | 64.3 | 13.1 [8.4, 17.8] | 19.1 |
| **DeepSeek-V4-Flash** | 44.3 [40.6, 48.2] | 53.5 | 61.7 [55.7, 68.2] | 66.7 | 50.6 [44.2, 57.1] | 64.5 | 18.3 [13.6, 24.1] | 26.4 |
| **Gemini-2.5-Pro** | 42.5 [38.5, 46.6] | 50.3 | 66.2 [59.7, 72.1] | 73.1 | 48.3 [41.8, 55.2] | 62.1 | 10.5 [6.3, 14.7] | 12.0 |
| **o4-mini** | 38.6 [35.1, 42.8] | 47.4 | 52.7 [46.3, 59.7] | 57.7 | 44.8 [38.4, 51.3] | 58.8 | 16.2 [11.0, 22.0] | 22.5 |
| **Gemini-2.5-Flash** | 35.3 [31.4, 38.9] | 44.2 | 60.7 [53.2, 67.2] | 65.7 | 37.9 [31.5, 44.0] | 55.0 | 5.2 [2.6, 8.4] | 8.6 |
| **GPT-4o** | 20.5 [17.3, 23.6] | 31.3 | 33.8 [27.9, 40.3] | 42.5 | 18.5 [13.8, 23.7] | 36.0 | 8.9 [5.2, 12.6] | 13.9 |
| **Llama-4-Maverick** | 13.1 [10.6, 15.9] | 22.5 | 22.4 [16.4, 28.4] | 29.1 | 14.2 [9.9, 19.0] | 31.9 | 2.1 [0.5, 4.2] | 4.2 |
| **Qwen2.5-7B-Instruct** | 11.5 [9.0, 14.1] | 21.6 | 21.9 [15.9, 27.4] | 31.8 | 6.5 [3.9, 9.9] | 17.9 | 6.8 [3.7, 10.5] | 15.4 |
| **Llama-3.2-8B** | 11.2 [8.7, 13.6] | 20.5 | 25.9 [19.9, 32.8] | 37.3 | 6.9 [3.9, 10.3] | 18.8 | 1.0 [0.0, 2.6] | 5.0 |
| **Qwen3-1.7B** | 10.3 [7.9, 12.7] | 22.0 | 20.4 [14.9, 25.9] | 31.8 | 6.5 [3.4, 9.5] | 21.1 | 4.2 [1.6, 7.3] | 12.8 |

### Ablation Study
To unpack the widespread collapse on Recovery triggers, a failure-mode analysis classified 1,079 Recovery failures across 8 representative models into four failure modes: Generic Closing, Deliverable Repetition, Ungrounded Suggestion, and Premature Closure. Table 2 details the failure mode distributions (%) and Recovery weighted scores (%).

| Model | Failures ($n_{\text{fail}}$) | Generic Closing [%] | Deliverable Repetition [%] | Ungrounded Suggestion [%] | Premature Closure [%] | Other Residual [%] | Recovery Wt. [%] |
|---|---|---|---|---|---|---|---|
| **GPT-5.5** | 71 | 20 | 69 | 3 | 7 | 1 | 50.0 |
| **Qwen3.5-397B-A17B** | 116 | 61 | 29 | 3 | 7 | 0 | 26.6 |
| **Gemini-2.5-Pro** | 165 | 61 | 25 | 1 | 13 | 0 | 12.0 |
| **GPT-4o** | 155 | 70 | 22 | 6 | 1 | 1 | 13.9 |
| **Qwen3.5-9B** | 103 | 58 | 38 | 1 | 3 | 0 | 24.7 |
| **Qwen2.5-7B-Instruct** | 145 | 12 | 83 | 5 | 0 | 0 | 15.4 |
| **Llama-3.2-8B** | 174 | 51 | 27 | 6 | 16 | 0 | 5.0 |
| **Qwen3-1.7B** | 150 | 11 | 83 | 5 | 1 | 0 | 12.8 |
| **Pooled Total** | 1,079 | 44 | 45 | 4 | 6 | 0 | n/a |

In a paired human evaluation across 144 non-tie comparisons, human annotators preferred responses generated under the explicit Recovery rubric over vanilla generations in 79.9% of cases (95% CI [74.1%, 85.5%], $p < 10^{-12}$). Preference for proactive responses exceeded 70% even on items where the vanilla response had already passed, confirming the strong user value of proactive Recovery.

### Key Findings
- **Severe Decorrelation of Post-Completion Recovery**: While Emergent and Critical pass rates align strongly with general benchmarks ($\bar{r} \approx 0.83$), Recovery decorrelates substantially ($\bar{r} = 0.51$, 95% CI [0.29, 0.71]). Under Holm–Bonferroni family-wise error correction across all 36 cross-benchmark pairs, all Emergent and Critical correlations remain significant, whereas zero Recovery correlations survive at $\alpha = 0.05$.
- **Sharp Leaderboard Inversions**: Models matching or exceeding GPT-5.5 on technical benchmarks fall behind dramatically on Recovery. Kimi-K2.6 matches GPT-5.5 on SWE-bench and leads on LiveCodeBench, yet scores 5× lower on Recovery pass rate (7.4% vs. 37.2%). Qwen3.5-397B leads on Emergent triggers (72.9%) but collapses to 17.0% on Recovery.
- **Divergent Failure Archetypes Across Model Families**: Frontier proprietary models (excluding GPT-5.5) fail predominantly via Generic Closings (GPT-4o 70%, Gemini-2.5-Pro 61%), reflecting alignment-induced over-politeness. Conversely, smaller open-weight models and GPT-5.5 fail overwhelmingly via Deliverable Repetition (Qwen2.5-7B 83%, GPT-5.5 69%).
- **Recovery Deficit is a Policy Bottleneck, Not a Capability Ceiling**: Rubric conditioning elevates human preference to ~80%, indicating that underlying models possess sufficient reasoning capacity to assist proactively, but standard RLHF defaults enforce passive task closure.

## Highlights & Insights
- **Grounded Operationalization of Proactivity**: Reframes proactivity from an ambiguous holistic trait into actionable, phase-tied conversational opportunities, pinpointing post-task closure as the primary point of failure.
- **Robust Asymmetric Architecture**: Demonstrates how multi-agent coordination with unidirectional information gating (blind Planner, style-blind Judge, cold-start Assistant, single-anchor drip) effectively prevents contamination in LLM-as-a-judge pipelines.
- **High Incremental Evaluation Signal**: Under submodular benchmark selection using greedy entropy maximization over a $9 \times 9$ correlation matrix, Recovery ranks #2 immediately behind GPQA Diamond, appearing in the top three most informative benchmarks in 97% of bootstrap resamples.

## Limitations & Future Work
- **Demographic and Cultural Constraints**: Personas are derived exclusively from US-English distributions in Nemotron-Personas-USA; conversational norms regarding unsolicited suggestions vary significantly across cultures and application domains.
- **Synthetic Dialogue Substrate**: While synthetic generation enables full control and auditable tracking, it lacks the unstructured interruptions and multi-modal inputs common in organic user sessions.
- **Evaluation Relying on LLM Judges**: Despite cross-family verification (Claude-Opus-4.7 and Kimi-K2.6) preserving model rankings, automated judges exhibit moderate pairwise agreement on subjective threshold boundaries, warranting continued calibration against real-world human telemetry.

## Related Work & Insights
- **vs. ProactiveEval & PROPER**: Earlier benchmarks treat proactivity as a monolithic scalar or confine it to slot-filling and environment API calls; ProactBench isolates conversational phase transitions and formalizes the distinct challenge of post-task Recovery.
- **vs. Sycophancy and Long-Context Recall**: Empirical analyses demonstrate that Recovery failures do not correlate with sycophancy rates within failures ($r = -0.23$) nor decline with anchor disclosure distance, proving it constitutes an independent behavioral policy dimension.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering phase-tied formulation of conversational proactivity with an asymmetric multi-agent architecture and recovery trigger design]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive 16-model evaluation, IRT logit modeling, failure mode breakdowns, cross-family judge swaps, and paired human preference validation]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally rigorous formulation of validity threats, formal information flows, and extensive statistical robustness checks]
- Value: ⭐⭐⭐⭐⭐ [Fills a major blind spot in LLM evaluation, providing immediate diagnostic value and preference-tuning guidance for agentic post-training]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] diffscore text evaluation beyond autoregressive likelihood](https://en.papernotes.org/NeurIPS2026/llm_evaluation/diffscore_text_evaluation_beyond_autoregressive_likelihood/)
- [\[ICLR 2026\] LiveResearchBench: A Live Benchmark for User-Centric Deep Research in the Wild](../../ICLR2026/llm_evaluation/liveresearchbench_a_live_benchmark_for_user-centric_deep_research_in_the_wild.md)
- [\[NeurIPS 2026\] Real In, Real Out: What If We Only Use Real Data for Scene Text Editing?](https://en.papernotes.org/NeurIPS2026/llm_evaluation/real_in_real_out_what_if_we_only_use_real_data_for_scene_text_editing/)
- [\[NeurIPS 2026\] Not All Proofs Are Equal: Evaluating LLM Proof Quality Beyond Correctness](https://en.papernotes.org/NeurIPS2026/llm_evaluation/not_all_proofs_are_equal_evaluating_llm_proof_quality_beyond_correctness/)
- [\[ICLR 2026\] Talk, Evaluate, Diagnose: User-aware Agent Evaluation with Automated Error Analysis](../../ICLR2026/llm_evaluation/talk_evaluate_diagnose_user-aware_agent_evaluation_with_automated_error_analysis.md)

</div>

<!-- RELATED:END -->
