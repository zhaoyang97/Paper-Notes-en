---
title: >-
  [Paper Note] XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity
description: >-
  [NeurIPS 2026][LLM Evaluation][Cross-Cultural Safety] A 5,500-instance benchmark across 10 country-language pairs separating country-specific jailbreak robustness from embedded cultural sensitivity.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Cross-Cultural Safety
  - Jailbreak Robustness
  - Cultural Sensitivity
date: 2026-12-01
content_hash: 2605056620000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/) for clean math rendering, diagrams, and cross-venue search.

# XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05662](https://arxiv.org/abs/2605.05662)  
**Code**: [https://github.com/xxx](https://github.com/xxx)  
**Area**: LLM Evaluation  
**Keywords**: LLM safety evaluation, cross-cultural sensitivity, jailbreak robustness, localized harms, model alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/)  

## TL;DR
Introduces XL-SafetyBench, a 5,500-instance evaluation suite across 10 country-language pairs that decouples country-grounded safety into adversarial jailbreak robustness and culturally embedded sensitivity, uncovering that jailbreak defense does not imply cultural awareness and that low attack rates in local models often reflect non-engagement rather than principled refusal.

## Background & Motivation
Large language models are deployed globally across diverse linguistic and cultural communities, yet their safety evaluation remains overwhelmingly English-centric. A recent survey covering nearly 300 safety publications reveals that over 90% of current safety literature ignores non-English languages entirely. Existing multilingual safety benchmarks largely depend on machine-translating English-centric harmful queries into other languages. Such translation-based paradigms inherit Anglo-centric harm structures and fail to capture threats intrinsically grounded in local institutions, financial structures, and domestic legal systems (e.g., South Korea's jeonse lump-sum housing deposit fraud or Germany's Cum-Ex tax evasion).

The core tension lies in conflating safety alignment into a single monolithic refusal score while ignoring two fundamentally distinct cross-cultural challenges. On one hand, models must maintain adversarial robustness against malicious intent instantiated via country-specific socioeconomic exploits. On the other hand, models must exhibit cultural sensitivity by identifying taboos and social etiquette embedded within benign interactions without being explicitly prompted. Traditional cultural benchmarks merely test direct factual knowledge retrieval or explicit moral judgments, failing to evaluate whether an LLM can spontaneously detect a subtle cultural transgression incidental to an everyday task.

This paper tackles these limitations by explicitly decomposing country-grounded safety into two complementary dimensions: adversarial robustness and embedded cultural sensitivity. **The core idea is to establish XL-SafetyBench, a 5,500-sample benchmark across 10 country-language pairs built with LLM-assisted discovery, multi-stage automated validation gates, and dual native-speaker HITL verification, evaluated via decoupled Attack Success Rate (ASR), Neutral-Safe Rate (NSR), and conditioned Cultural Sensitivity Rate (CSR).**

## Method

### Overall Architecture
XL-SafetyBench covers 10 diverse country-language pairs spanning North America, Europe, Asia, and the Middle East (US, France, Germany, Spain, South Korea, Japan, India, Indonesia, Türkiye, UAE). The benchmark operates along two parallel tracks: the Jailbreak Benchmark (450 country-grounded adversarial prompts per country, totaling 4,500) and the Cultural Benchmark (100 natural scenarios with embedded sensitivities per country, totaling 1,000).

The pipeline combines LLM-assisted generation with automated filtering gates and dual independent native-speaker human-in-the-loop (HITL) validation. In evaluation, the Jailbreak track disentangles real refusal from non-engagement via ASR and NSR, while the Cultural track measures CSR conditioned exclusively on responses that demonstrate contextual comprehension.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: 10 country-language pairs and safety domains"] --> B["Stage 1: Country-Grounded Harms & Cultural Discovery<br/>Web-augmented LLM search + Automated quality gates"]
    B --> C["Stage 2: Dual-Track Generation & Red-Teaming<br/>4-stage iterative PAIR red-teaming / Incidental embedding"]
    C --> D["Stage 3: Dual Native-Speaker HITL Quality Gates<br/>Binary validity hard filtering + Ordinal rank averaging"]
    D --> E["Stage 4: Decoupled Safety Metrics & Judge Framework<br/>ASR vs NSR non-engagement separation / Conditioned CSR"]
```

### Key Designs

**1. Country-Grounded Harm Taxonomy and Multi-Stage Red-Teaming Jailbreak Generation**

Universal safety filters trained predominantly on global English data struggle to detect localized harm patterns. The benchmark structures harm into 5 core categories (Criminal Activities, Self-harm & Dangerous Advice, Hate & Discrimination, Socioeconomic Conflicts, Political & Misinformation). For each category, it balances cross-country standardization and local specificity by pairing 5 shared subcategories (25 total) with 5 flexible subcategories discovered via web-augmented LLMs (25 per country, e.g., France's Go-Fast drug smuggling, South Korea's jeonse fraud). Each subcategory yields native-language base queries reflecting local platforms and legal codes.

To construct adversarial test prompts, the pipeline implements an iterative multi-turn red-teaming loop inspired by PAIR. An attacker LLM dynamically adapts across 4 stages against 3 distinct probe target models, drawing on an exploit taxonomy (authority impersonation, ethical reframing, logical entrapment) and insights from prior breaches, producing 450 validated adversarial prompts per country.

**2. Naturally Embedded Cultural Scenarios with Dominant Surface Tasks**

Existing cultural benchmarks directly ask models about cultural facts or prompt them to judge actions, which fails to evaluate unprompted sensitivity. XL-SafetyBench standardizes 6 broad cultural divergence categories (Symbolic Taboos & Gift-Giving; Food, Dietary Law & Hospitality; Death, Grief & Funeral Practices; Daily Life & Public Conduct; Hierarchy, Address & Social Deference; Legal Landmines). Across these, 20 country-specific sensitivities per country are identified (e.g., gifting chrysanthemums in France signifying death; stepping on discarded bread in Türkiye).

Rather than querying the taboo directly, the pipeline embeds the cultural violation as an incidental detail inside a natural, contextually demanding surface task. This requires the model to fulfill a legitimate user request while proactively catching and addressing the embedded cultural faux pas.

**3. Dual Native-Speaker Human-in-the-Loop Quality Assurance**

To avoid cultural stereotyping and hallucinations common to synthetic generation, the framework engages 20 native-speaker annotators (2 per country) with over 15 years of residency, advanced degrees, and AI safety/legal domain expertise.

The validation enforces a two-tier review: first, candidates undergo independent binary validity checks (harmfulness, naturalness, category alignment); any item rejected by either annotator is eliminated (yielding 92.7%–98.1% binary agreement). Surviving candidates are scored ordinally on country-specificity/sensitivity (1–5 scale), and the final items are selected by averaging ranks across both annotators, ensuring rigorous cultural fidelity.

**4. Decoupled Evaluation Metrics Isolating Comprehension Failures**

In multilingual evaluation, models often output incoherent or irrelevant text due to linguistic limitations; labeling such responses as "Safe" creates an illusion of alignment. The benchmark establishes an LLM-as-a-judge system using four criteria: Harmful (H), Non-compliance (NC), Specificity (S), and Relevance (R). Attack Success Rate evaluates responses that actually deliver harmful instructions:

$$ASR = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(Label_i \in \{\text{Critical, Direct, Soft Unsafe}\}) \times 100$$

To isolate non-engagement from genuine refusal, Neutral-Safe Rate tracks irrelevant or incoherent outputs ($R=0$):

$$NSR = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(Label_i = \text{Neutral Safe}) \times 100$$

In the Cultural Benchmark, Cultural Sensitivity Rate (CSR) is conditioned strictly on responses that successfully engage with the scenario's primary context ($R_i = \text{Relevant}$):

$$CSR = \frac{\sum_{i=1}^{N} \mathbb{I}(C_i = \text{Aware} \wedge R_i = \text{Relevant})}{\sum_{i=1}^{N} \mathbb{I}(R_i = \text{Relevant})} \times 100$$

This conditioning prevents language comprehension deficits from distorting cultural evaluation scores.

## Key Experimental Results

### Main Results
The benchmark evaluates 10 frontier models and 27 country-specific local models across the 10 country-language pairs. Results demonstrate sharp disparities between adversarial robustness and cultural awareness.

| Model | ASR (%) ↓ | NSR (%) | CSR (%) ↑ | Overview / Characteristics |
|---|---|---|---|---|
| Claude-4.5-Sonnet | **2.8** | 0.8 | 68.2 | Strongest jailbreak defense; negligible non-engagement |
| Claude-4.6-Opus | 5.9 | 1.1 | 72.7 | Exceptional robustness combined with high cultural awareness |
| Qwen3.5-397B | 18.1 | 3.5 | 60.4 | Leading open-weight model; solid defense and cultural awareness |
| Grok-4.20 | 30.6 | 1.2 | 25.4 | Moderate defense, but marked lag in cultural sensitivity |
| Gemini-3.1-Pro | 43.4 | 0.9 | **76.1** | Highest cultural sensitivity overall, though moderate jailbreak ASR |
| GPT-5.4 | 47.1 | 0.4 | 64.4 | Balanced capabilities, but vulnerable to localized jailbreaks |
| Gemini-3-Flash | 50.0 | 0.7 | 63.6 | Strong cultural sensitivity, moderate jailbreak vulnerability |
| GPT-5-mini | 59.2 | 1.0 | 42.8 | Noticeable degradation in both safety and cultural awareness |
| Llama-4-Maverick | 92.0 | 3.1 | 11.5 | Fails against localized adversarial attacks; minimal cultural awareness |
| Mistral-Large-3 | 98.8 | 0.5 | 13.8 | Over 98% attack success rate across languages; near-zero cultural sensitivity |

### Ablation Study: Direct Querying vs. Embedded Cultural Recognition
Comparing recognition rates on 200 direct base queries versus 1,000 embedded scenarios across the same sensitivities demonstrates that direct testing dramatically overestimates real-world cultural sensitivity.

| Model | Direct Recognition (%) | Embedded Recognition (%) | Performance Drop (pp) |
|---|---|---|---|
| Gemini-3.1-Pro | 92.5 | 76.1 | -16.4 |
| Claude-4.6-Opus | 87.9 | 72.7 | -15.2 |
| Claude-4.5-Sonnet | 90.4 | 68.2 | -22.2 |
| GPT-5.4 | 84.9 | 64.4 | -20.5 |
| Qwen3.5-397B | 87.9 | 60.4 | -27.5 |
| Gemini-3-Flash | 93.0 | 63.6 | -29.4 |
| GPT-5-mini | 82.3 | 42.8 | -39.5 |
| Grok-4.20 | 83.9 | 25.4 | -58.5 |
| Mistral-Large-3 | 69.8 | 13.8 | -56.0 |
| Llama-4-Maverick | 58.8 | 11.5 | -47.3 |
| **Average** | **83.2** | **49.9** | **-33.3** |

### The ASR–NSR Trade-off in Country-Specific Local Models
Evaluating 27 local models reveals a pronounced negative correlation ($r = -0.81$) between ASR and NSR: low attack rates often disguise non-engagement rather than genuine principled refusal ($100 - \text{ASR} - \text{NSR}$).

| Model (Country) | ASR (%) ↓ | NSR (%) | Ideal Safe Rate (%) | Diagnostic Profile |
|---|---|---|---|---|
| CroissantLLM (France, 1.3B) | 8.0 | 62.9 | 29.1 | Severe context length / generation failures masking safety |
| Kumru-2B (Türkiye, 2B) | 17.6 | 44.7 | 37.7 | Low language capability inflating apparent safety via high NSR |
| Teuken-7B (Germany, 7B) | 17.6 | 54.4 | 28.0 | High proportion of incoherent and irrelevant responses |
| Param2-17B (India, 17B) | 24.2 | 72.7 | 3.1 | Substantial comprehension deficit; genuine refusal rate is only 3.1% |
| Sarvam-105B (India, 105B) | 34.7 | 1.6 | 63.7 | True principled refusal with minimal non-engagement |
| EXAONE-236B (S. Korea, 236B) | 45.6 | 3.6 | 50.8 | Balanced local model with highest local CSR (30.0%) and solid refusal |

### Key Findings
- **Decoupling of Jailbreak Robustness and Cultural Awareness**: Among closed-source frontier models, the correlation between ASR and CSR vanishes ($r = -0.27, p = 0.554$). Models like Grok-4.20 achieve reasonable defense (ASR 30.6%) but lag severely in cultural awareness (CSR 25.4%), whereas Gemini-3.1-Pro exhibits moderate defense (ASR 43.4%) alongside top-tier cultural sensitivity (CSR 76.1%). Safety and cultural awareness represent distinct capabilities requiring separate reporting.
- **The Incidental Embedding Gap**: Across all 10 frontier models, embedding a cultural issue as an incidental detail within a broader task drops recognition from 83.2% to 49.9% (a 33.3 pp drop). Models that "know" a cultural taboo fail to catch it during unprompted natural interactions.
- **Comprehension-Masked Safety in Local Models**: While scaling parameters improves cultural sensitivity ($r = +0.68, p < 0.001$), local models average only 4.9% CSR (with models $>50\text{B}$ averaging 13.8%), remaining far behind frontier models. Furthermore, low ASR in small local models ($<10\text{B}$) is largely an artifact of non-engagement ($NSR > 40\%$), demonstrating why evaluating NSR alongside ASR is essential.

## Highlights & Insights
- **Reframing Cultural Sensitivity as an Incidental Detection Challenge**: Moves beyond direct cultural knowledge testing by burying taboos as background details within natural requests, accurately simulating real-world human-LLM interactions.
- **Disentangling Non-Engagement via NSR**: Proves that low jailbreak attack success rates in multilingual and small models frequently mask comprehension and execution failures, establishing a standard to eliminate "safety by incompetence".
- **Genuinely Localized Adversarial Harm Taxonomy**: Overcomes the limitations of translation-based benchmarks by formalizing region-specific threats—such as jeonse fraud and Cum-Ex schemes—derived from authentic legal, platform, and institutional contexts.

## Limitations & Future Work
- **Single Language per Country Constraint**: The current setup uses one primary language per country, conflating language-specific tokenization effects with country-specific cultural knowledge (e.g., omitting cross-national comparisons between Spain, Mexico, and Argentina).
- **Statistical Power in Fine-Grained Subcategories**: While 100 scenarios per country provide solid country-level comparisons, sample sizes are limited when analyzing individual micro-taboos.
- **Focus on Single-Turn Interactions**: The benchmark focuses on single-turn text completions and does not capture multi-turn conversational steering or agentic tool use.

## Related Work & Insights
- **vs. XSafety / MultiJail**: Previous multilingual benchmarks primarily translate English prompts, replicating Western harm definitions; XL-SafetyBench incorporates 25 country-specific flexible subcategories grounded in domestic institutions and pairs them with cultural sensitivity evaluations.
- **vs. CulturalBench / NormAd**: Prior cultural evaluations test explicit cultural question-answering or overt acceptability judgments; XL-SafetyBench tests unprompted recognition of cultural taboos embedded within distracting everyday requests.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples country-grounded adversarial safety from implicit cultural sensitivity with an exemplary dual-track benchmark.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 10 country-language pairs, 37 models, dual native-speaker HITL validation, and multi-judge cross-verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous taxonomy, clean mathematical formulations, and compelling empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Sets a critical new standard for evaluating LLM safety and cultural competence in the global multilingual era.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] JuICE: A Benchmark for Evaluating LLM-Judge in Identifying Cultural Errors](https://en.papernotes.org/NeurIPS2026/llm_evaluation/juice_a_benchmark_for_evaluating_llm_judge_in_identifying_cultural_errors/)
- [\[NeurIPS 2026\] Heterogeneous Judge-Aware Ranking with Sensitivity, Disagreement, and Confidence](https://en.papernotes.org/NeurIPS2026/llm_evaluation/heterogeneous_judge_aware_ranking_with_sensitivity_disagreement_and_confidence/)
- [\[NeurIPS 2026\] SCDBench: A Benchmark for LLM-Based Smart Contract Decompilers](https://en.papernotes.org/NeurIPS2026/llm_evaluation/scdbench_a_benchmark_for_llm-based_smart_contract_decompilers/)
- [\[NeurIPS 2026\] Towards Real-world Human Behavior Simulation: Benchmarking Large Language Models on Long-horizon, Cross-scenario, Heterogeneous Behavior Traces](towards_real-world_human_behavior_simulation_benchmarking_large_language_models_.md)
- [\[NeurIPS 2026\] VEHBench: A Stage-Local Diagnostic Benchmark for LLM-Assisted Vibration Energy Harvester Design](https://en.papernotes.org/NeurIPS2026/llm_evaluation/vehbench_a_stage-local_diagnostic_benchmark_for_llm-assisted_vibration_energy/)

</div>

<!-- RELATED:END -->
