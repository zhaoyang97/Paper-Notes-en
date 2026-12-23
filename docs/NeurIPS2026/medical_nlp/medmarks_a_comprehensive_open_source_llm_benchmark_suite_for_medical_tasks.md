---
title: >-
  [Paper Note] Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks
description: >-
  [NeurIPS 2026][Medical Imaging][Medical LLM Evaluation] Evaluates 61 models across 71 configurations on 30 open-source medical benchmarks spanning verifiable (Medmarks-V) and open-ended (Medmarks-OE) tasks, providing RLVR training environments (Medmarks-T).
tags:
  - NeurIPS 2026
  - Medical Imaging
  - Medical LLMs
  - Benchmarking
  - LLM-as-a-Judge
  - Reinforcement Learning
date: 2026-10-30
content_hash: e0eb0baaeec33787
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/) for clean math rendering, diagrams, and cross-venue search.

# Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.01417](https://arxiv.org/abs/2605.01417)  
**Code**: [https://github.com/MedARC-AI/Medmarks](https://github.com/MedARC-AI/Medmarks)  
**Area**: Medical LLM  
**Keywords**: Medical LLM Evaluation, Open-Source Benchmark Suite, Clinical Reasoning, RLVR Verification Environments, LLM-as-a-Judge  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/)  

## TL;DR
Medmarks introduces a fully open-source automated evaluation suite spanning 30 medical task benchmarks across verifiable tasks (Medmarks-V) and open-ended clinical reasoning (Medmarks-OE), systematically evaluating 61 language models across 71 configurations and packaging 8 train/test split environments as Medmarks-T to directly support post-training reinforcement learning.

## Background & Motivation
As large language models (LLMs) are progressively investigated and embedded into routine hospital administrative workflows, clinical decision support systems, and electronic health record interactions, accurately evaluating their medical capabilities and characterizing their safety failure modes is essential. However, existing medical evaluation suites suffer from widespread performance saturation, narrow task focus, or closed access. Early benchmarks such as MultiMedQA consist primarily of basic medical knowledge recall through multiple-choice questions where modern generalist models have largely reached saturation. Conversely, contemporary suites either restrict their scope almost exclusively to patient-facing conversations (e.g., HealthBench) or rely heavily on private, gated, or credentialed hospital records (e.g., MedHELM, where only 14 of 35 datasets are fully open), preventing full community auditability and replication.

The core tension in this domain is that genuine clinical workflows are multifaceted: they encompass deterministic medical knowledge extraction, exact numerical clinical calculations, and medical coding on the one hand, as well as complex open-ended diagnostic formulation, multi-turn doctor-patient communication, and agentic clinical exploration under uncertainty on the other. Yet, the community has lacked an automated, unified platform that simultaneously achieves complete openness, wide clinical task diversity, and native support for downstream post-training reward loops.

To bridge this gap, Medmarks brings together 30 open-source medical benchmarks within a unified evaluation suite, pairing robust multiple-choice parsing and a calibrated dual-judge LLM-as-a-Judge protocol with native reinforcement learning environments. **Core idea: construct the first fully open-source 30-benchmark medical LLM evaluation suite spanning 61 models and 71 configurations, structured into verifiable tasks (Medmarks-V), open-ended clinical reasoning (Medmarks-OE), and native reinforcement learning environments (Medmarks-T) to enable both evaluation and medical post-training.**

## Method

### Overall Architecture
Medmarks is built on a modular, extensible architecture implemented via the open-source `verifiers` library, providing standardized data ingestion, prompt formatting, model inference, scoring verification, and reinforcement learning reward feedback. The suite standardizes 30 medical datasets into consistent environments and categorizes them into two primary evaluation tracks: a deterministic, verifiable subset (Medmarks-V, comprising 19 benchmarks) and an open-ended, non-verifiable generation subset (Medmarks-OE, comprising 11 benchmarks). The execution pipeline integrates the Prime Intellect Inference API for frontier proprietary endpoints and local vLLM deployments across multi-GPU nodes for open-weight models. Model outputs are routed through dedicated formatting parsers or multi-judge LLM evaluation networks before computing dataset-size-weighted win rates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: 30 Fully Open-Source Medical Benchmarks"] --> B["Task Standardisation & Environment Abstraction<br/>Unified via verifiers library"]
    B --> C["Task Dispatch Pipeline"]
    C --> D["Deterministic Tasks: Medmarks-V<br/>Exams, Medical Calculations, EHR Extraction"]
    C --> E["Open-Ended Tasks: Medmarks-OE<br/>Clinical Dialogue, Diagnostic Reasoning, Agents"]
    D --> F["Robust Multiple-Choice Grading Engine<br/>Trace stripping and negation-aware matching"]
    E --> G["Dual-Model LLM-as-a-Judge System<br/>GPT-5 mini + Grok 4.1 Fast / Gemini 3 Flash"]
    F --> H["Log-Size Weighted Mean Win Rate<br/>MWR_logN aggregated metric"]
    G --> H
    B -.->|8 Datasets with Train/Test Splits| I["Medmarks-T RL Training Environments<br/>Directly supports GRPO / RLVR post-training"]
```

### Key Designs

**1. Robust Multiple-Choice Grading Engine: Eliminating Formatting False Negatives**
A major challenge in evaluating multiple-choice clinical questions is that models often choose the correct option while violating rigid output formatting constraints. Preliminary investigations revealed that smaller models and specialized medical fine-tunes regularly disregard concise formatting prompts, while even frontier thinking models (such as GPT-5.1) occasionally produce full explanatory paragraphs instead of single tokens. To address this, Medmarks implements a multi-stage grading function that normalizes whitespace and punctuation, extracts dangling thinking traces, and matches candidate answers across multiple priority levels: standalone option letters, full answer text, canonical prefixes (e.g., "the answer is:", "in conclusion"), and trailing option characters guarded by local negation checks (rejecting phrases like "C is incorrect"). This pipeline prevents trivial formatting deviations from degrading true clinical accuracy.

**2. Dual-Model LLM-as-a-Judge System: Mitigating Single-Judge Bias and Inflation**
Evaluating open-ended clinical narratives, discharge summaries, and patient dialogues has traditionally relied on lexical overlap metrics (ROUGE-L) or semantic embeddings (BERTScore), which fail on medical synonyms, clinical acronyms, and subtle conceptual divergence. Conversely, using a single LLM judge introduces systematic bias and score inflation. Medmarks establishes a calibrated dual-judge protocol. Following crowd-sourced blind evaluations across ten candidate small-to-medium models, GPT-5 mini was selected as the universal baseline judge. It is paired with Grok 4.1 Fast for numerical ratings (which prevents grade inflation observed with other models) and Gemini 3 Flash Preview for categorical and qualitative criteria. On specialized diagnostic case reasoning (MedCaseReasoning), human expert preference guided the selection of GPT-5 nano, ensuring high clinical fidelity without prohibitive API costs.

**3. Log-Size Weighted Mean Win Rate: Normalizing Rankings Across Diverse Benchmarks**
To aggregate performance across 30 datasets featuring widely varying instance counts and heterogeneous difficulty scales, Medmarks employs a log-size weighted mean win rate. For any dataset $d \in \mathcal{D}$, model $m$ is compared pairwise against every peer $m' \in \mathcal{M}$, with indicator score $\mathbb{I}_{m,m',d} \in \{1, 0.5, 0\}$ corresponding to win, tie, or loss based on raw metrics $s_{m,d}$ and $s_{m',d}$. The single-dataset win rate is computed as:
$$\mathrm{WR}_d(m) = \frac{1}{|\mathcal{M}| - 1} \sum_{m' \in \mathcal{M}} \mathbb{I}_{m,m',d}$$
To combine win rates across the suite without allowing massive synthetic datasets to dominate smaller expert-curated benchmarks, Medmarks weights each dataset by the logarithm of its evaluation sample size $N_d$:
$$\mathrm{MWR}_{\log N}(m) = \frac{\sum_{d \in \mathcal{D}} \log(N_d) \, \mathrm{WR}_d(m)}{\sum_{d \in \mathcal{D}} \log(N_d)}$$

**4. Medmarks-T Medical RL Environments: Closing the Loop from Evaluation to Policy Evolution**
Rather than treating benchmarks purely as passive scorecards, Medmarks operationalizes 8 datasets that include verified training splits (MedQA, MedMCQA, PubMedQA, MedCalc-Bench, MeQSum, MEDEC, MedDialog, and MedCaseReasoning) as interactive reinforcement learning environments named Medmarks-T. Each environment exposes verifiable reward signals, encompassing exact mathematical tolerance checks ($5\%$ error threshold on medical formulas), discrete accuracy verifiers, and automated LLM-as-a-Judge reward functions. Using the Prime-RL framework with an IcePop-style Group Relative Policy Optimization (GRPO) variant without KL penalty, the authors demonstrate successful medical post-training of Qwen-3-4B-Instruct across heterogeneous tasks, establishing an open foundation for medical reinforcement learning with verifiable rewards (RLVR).

## Key Experimental Results

### Main Results
The authors evaluated 61 models across 71 configurations spanning frontier proprietary APIs, large-scale open-weight models, and specialized medical fine-tunes. The table below summarizes the top model rankings and comparative win rates across verifiable tasks (Medmarks-V) and open-ended generation tasks (Medmarks-OE):

| Model & Configuration | Model Scale | Medmarks-V Win Rate (MWR) | Medmarks-OE Win Rate (MWR) | Architectural Profile & Key Behavior |
|-----------------------|-------------|---------------------------|----------------------------|--------------------------------------|
| Gemini 3 Pro Preview | API | 0.6628 | 0.4713 | Top verifiable performer; struggles on open-ended clinical tasks |
| GPT-5.1 (med reasoning) | API | 0.6395 | 0.6244 | Highly balanced frontier performance across both benchmarks |
| Grok 4 | API | 0.6343 | — | Strong reasoning score achieved via heavy token expenditure |
| Claude Sonnet 4.5 | API | 0.6258 | 0.4998 | Top-tier non-thinking baseline; superior token generation efficiency |
| GPT-5.2 (med reasoning) | API | 0.6236 | 0.6389 | First place overall on open-ended medical tasks (Medmarks-OE) |
| GLM 4.7 FP8 | Large | 0.6199 | 0.4519 | Leading open-weight model; rivals proprietary models on verifiable QA |
| Qwen3 235B-A22B Thinking | Large | 0.6032 | 0.5161 | Leading open-source reasoning model with broad cross-task stability |
| Baichuan M3 235B | Large | 0.5983 | 0.5678 | Medically fine-tuned frontier model; excels on open-ended clinical tasks |
| gpt-oss 120b (high reasoning) | Large | 0.5865 | 0.5507 | Strongest Western open-weight model; large gains from reasoning budget |
| Baichuan M2 32B | Medium | 0.5520 | 0.4761 | Medical specialist model outperforming larger generalist baselines |
| Qwen3 30B-A3B Thinking | Medium | 0.5587 | 0.4130 | Punches substantially above its parameter weight class |
| Qwen3 8B (Thinking) | Small | 0.5019 | 0.3634 | Outstanding small-scale reasoner exceeding 0.50 win rate on Medmarks-V |

### Ablation Study
The paper conducts detailed comparative ablations examining model size scaling, domain-specific medical adaptation, reasoning budget controls, and multiple-choice ordering robustness:

| Evaluated Dimension / Configuration | Win Rate (MWR) | Relative Delta | Core Empirical Takeaway |
|-------------------------------------|----------------|----------------|--------------------------|
| Size Baseline: Tiny Average | 0.3730 | Baseline | Parameter constraints limit medical recall and adherence |
| Size Baseline: Small Average | 0.4550 | +0.0820 | Significant jump in baseline medical comprehension |
| Weight-Class Punching: Qwen3 4B Thinking | 0.4891 | +0.0341 vs Small | 4B reasoning model exceeds the entire Small model class average |
| Weight-Class Punching: Qwen3 14B Thinking | 0.5367 | +0.0347 vs Medium | 14B reasoning model exceeds the entire Medium class average |
| Generalist Base: Gemma 3 4B | 0.3214 | Baseline | Base model without domain-specific medical alignment |
| Medical Fine-Tuning: MedGemma 4B | 0.3779 | +0.0565 | Domain adaptation yields near-Pareto performance gains |
| Medical Fine-Tuning: MedGemma 27B vs Gemma 3 27B | 0.5024 vs 0.4610 | +0.0414 | Consistent medical adaptation benefit preserved at 27B scale |
| Reasoning Budget: gpt-oss 120b (low) | 0.5524 | -0.0247 vs med | Constrained reasoning tokens limit multi-step clinical deductions |
| Reasoning Budget: gpt-oss 120b (med) | 0.5771 | Baseline | Standard reasoning budget |
| Reasoning Budget: gpt-oss 120b (high) | 0.5865 | +0.0940 vs low | Monotonic gains across datasets when scaling test-time compute |
| Quantization: Qwen3 30B FP8 vs 8-bit vs 4-bit | 0.5601 / 0.5591 / 0.5481 | -0.0120 (4-bit) | 8-bit and FP8 are benign; 4-bit introduces measurable degradation |

### Key Findings
- **Proprietary Frontier Models Exhibit a 5× Token Efficiency Advantage**: GPT-5.1, GPT-5.2, and Claude Sonnet 4.5 achieve superior win rates (>0.62) while generating fewer than 500 tokens per query on average. In contrast, top open-weight models like GLM 4.7 FP8 generate over 2,700 tokens to reach comparable accuracy, indicating an optimization gap in reasoning density.
- **Reasoning Models Exhibit "Overthinking" on Failed Questions**: Across model architectures and sizes, models consistently generate substantially more reasoning tokens on queries they answer incorrectly compared to correct queries (e.g., Mirothinker 1.5 30B hits its 32K token generation limit on 13% of its failed examples). Overthinking reflects struggling over missing domain knowledge rather than reasoning causing failure.
- **Answer-Order Bias and Distraction Susceptibility Persist**: Randomly shuffling multiple-choice option order across three rollouts induces significant performance variance, particularly in smaller models and Grok 4. Furthermore, adding a fifth distractor option in MedBullets triggers substantial accuracy degradation, exposing fragility in clinical certainty.

## Highlights & Insights
- **First Truly Open 30-Benchmark Medical Evaluation Suite**: Unlike prior benchmark collections that remain partially gated behind data-use agreements or proprietary institutional repositories, Medmarks is completely open-source, reproducible, and verifiable.
- **Post-Training RLVR Readiness via Medmarks-T**: By formalizing train/test split datasets as `verifiers` environments, Medmarks unifies benchmarking with post-training policy optimization, demonstrating how Group Relative Policy Optimization (GRPO) can directly train medical reasoning models using programmatic and LLM verifiers.

## Limitations & Future Work
- **Predominance of Single-Turn Text Modality**: While incorporating multi-turn agent benchmarks like AgentClinic and MedAgentBench, Medmarks remains largely centered on single-turn text interactions and completely omits medical imaging modalities (e.g., CT, MRI, X-ray, histopathology).
- **Limited Evaluation of Clinical Bias and Safety**: The evaluation focuses heavily on cognitive accuracy and diagnostic reasoning, with minimal coverage of demographic bias, healthcare equity, and safety refusal calibration.

## Related Work & Insights
- **vs MedHELM**: MedHELM provides a broad evaluation across 35 medical tasks, but only 14 are fully public, restricting community research; Medmarks covers 30 benchmarks with complete open-source availability and evaluates 61 models.
- **vs MultiMedQA / HealthBench**: MultiMedQA is predominantly multiple-choice and has reached performance saturation; HealthBench evaluates patient conversations exclusively. Medmarks combines both verifiable objective benchmarks and open-ended diagnostic reasoning along an explicit difficulty gradient.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a comprehensive, fully open-source medical evaluation suite that bridges evaluation and RLVR post-training environments.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 61 models across 71 configurations, thoroughly analyzing reasoning efficiency, quantization impact, answer-order bias, and tool integration.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally organized, transparently documented methodology with clear ablation taxonomies.
- Value: ⭐⭐⭐⭐⭐ An invaluable open infrastructure for auditing clinical LLMs and advancing reinforcement learning for medical reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MedZERO: Self-Evolving Agents for Open-Ended Medical Reasoning Through Controlled Knowledge Accumulation](https://en.papernotes.org/NeurIPS2026/medical_nlp/medzero_self_evolving_agents_for_open_ended_medical_reasoning_through_contr/)
- [\[AAAI 2026\] Measuring Stability Beyond Accuracy in Small Open-Source Medical Large Language Models for Pediatric Endocrinology](../../AAAI2026/medical_nlp/measuring_stability_beyond_accuracy_in_small_open-source_medical_large_language_.md)
- [\[ICLR 2026\] MedAraBench: Large-scale Arabic Medical Question Answering Dataset and Benchmark](../../ICLR2026/medical_nlp/medarabench_large-scale_arabic_medical_question_answering_dataset_and_benchmark.md)
- [\[ACL 2026\] HeteroRAG: A Heterogeneous Retrieval-Augmented Generation Framework for Medical Vision Language Tasks](../../ACL2026/medical_nlp/heterorag_a_heterogeneous_retrieval-augmented_generation_framework_for_medical_v.md)
- [\[NeurIPS 2026\] EHRNote-ChatQA: A Benchmark for Evidence-Grounded Multi-Turn Clinical Question Answering over Longitudinal Discharge Summaries](https://en.papernotes.org/NeurIPS2026/medical_nlp/ehrnote-chatqa_a_benchmark_for_evidence-grounded_multi-turn_clinical_question_an/)

</div>

<!-- RELATED:END -->
