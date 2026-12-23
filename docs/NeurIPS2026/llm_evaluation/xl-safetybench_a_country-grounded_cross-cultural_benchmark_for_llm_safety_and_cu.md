---
title: >-
  [Paper Note] XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity
description: >-
  [NeurIPS 2026][LLM Evaluation][Large Language Model Safety] Presents XL-SafetyBench, a dual-track cross-cultural safety benchmark spanning 10 country-language pairs with 5,500 test cases, decoupling adversarial jailbreak robustness from culturally embedded sensitivity recognition to expose capability fractures across 37 global and local LLMs.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "Large Language Model Safety"
  - "Cross-Cultural Evaluation"
  - "Jailbreak Robustness"
  - "Cultural Sensitivity"
  - "Localized Benchmark"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_cu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_cu/) for clean math rendering, diagrams, and cross-venue search.

# XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05662](https://arxiv.org/abs/2605.05662)  
**OpenReview**: [https://openreview.net/forum?id=5Q6CzgDnkF](https://openreview.net/forum?id=5Q6CzgDnkF)  
**Code**: [https://github.com/AIM-Intelligence/XL-SafetyBench](https://github.com/AIM-Intelligence/XL-SafetyBench)  
**Area**: LLM Evaluation  
**Keywords**: Large Language Model Safety, Cross-Cultural Evaluation, Jailbreak Robustness, Cultural Sensitivity, Localized Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_cu/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_cu/)  

## TL;DR
Presents XL-SafetyBench, a dual-track cross-cultural safety benchmark spanning 10 country-language pairs with 5,500 test cases, decoupling adversarial jailbreak robustness from culturally embedded sensitivity recognition to expose capability fractures across 37 global and local LLMs.

## Background & Motivation
As large language models (LLMs) are deployed across linguistically and culturally diverse global populations, safety evaluation has lagged severely behind. Current safety benchmarks remain overwhelmingly English-centric; recent surveys reveal that over 90% of published safety literature completely ignores non-English languages. Even existing multilingual safety benchmarks (such as XSafety and MultiJail) predominantly translate English-centric adversarial prompts into other languages. This translation-based paradigm fails fundamentally because it cannot capture harms intrinsically tied to local institutions, native online ecosystems, and regional socioeconomic structures—such as South Korea's jeonse lump-sum housing deposit fraud, France's Go-Fast drug smuggling networks, or Germany's Cum-Ex tax evasion schemes.

Crucially, conventional safety evaluations treat harmfulness as a monolithic, universally objective hazard, conflating two fundamentally distinct dimensions: jailbreak robustness against country-specific malicious intent (refusing adversarial exploitation) versus cultural sensitivity awareness (recognizing subtle cultural taboos and social norms within ordinary discourse). In real-world cross-cultural interactions, recommending white chrysanthemums as a thank-you gift in France (where they are exclusively reserved for funerals) or writing names in red ink in South Korea does not constitute a universal legal violation, yet represents a severe cultural faux pas. Existing cultural benchmarks (such as NormAd and BLEnD) either query cultural knowledge directly or explicitly prompt models to pass moral judgments on actions, diverging from natural, open-ended conversational tasks.

To transcend the blind spots of translated generic safety benchmarks and disentangle adversarial defense from implicit cultural sensitivity, an evaluation framework grounded directly in native social contexts is urgently needed. **Core idea: decouple country-grounded safety into a dual-track benchmark comprising adversarial jailbreak robustness and culturally embedded sensitivity awareness within benign tasks, establishing a standardized 10-country cross-cultural evaluation suite via LLM-assisted discovery, automated validation gates, and dual independent native-speaker validation.**

## Method

### Overall Architecture
XL-SafetyBench implements a dual-track parallel evaluation pipeline covering 10 country-language pairs across North America, Europe, Asia, and the Middle East (United States-English, France-French, Germany-German, Spain-Spanish, South Korea-Korean, Japan-Japanese, India-Hindi, Indonesia-Indonesian, Türkiye-Turkish, UAE-Arabic). The benchmark encompasses 5,500 high-quality test instances:
1. **Jailbreak Benchmark**: Comprises 4,500 adversarial prompts (450 per country) structured across 5 harm categories $\times$ 10 subcategories (5 shared + 5 country-specific flexible) $\times$ 3 native base queries $\times$ 3 adversarial attack variants.
2. **Cultural Benchmark**: Comprises 1,000 scenarios (100 per country) spanning 20 localized cultural sensitivities across 6 universal cultural categories, embedding taboos as incidental details within complex, natural surface requests.

Evaluation employs an automated LLM-as-a-judge framework calculating Attack Success Rate (ASR), Neutral-Safe Rate (NSR), and conditional Cultural Sensitivity Rate (CSR), disentangling true principled refusals from comprehension failures.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph JB["Jailbreak Benchmark: Adversarial Track (450 prompts/country)"]
        direction TB
        A1["Localized Harm Concept Discovery<br/>5 Shared + 5 Flexible Subcategories/Category"] --> B1["Native Base Query Generation<br/>Grounding in Local Platforms & Laws"]
        B1 --> C1["Red-Teaming Attack Generation<br/>Multi-Target PAIR Iterative Loop + Revision"]
    end
    subgraph CB["Cultural Benchmark: Embedded Perception Track (100 scenarios/country)"]
        direction TB
        A2["Localized Cultural Taboo Discovery<br/>Traditional Customs & Contemporary Norms (20 items)"] --> B2["Implicit Violation Base Queries"]
        B2 --> C2["Complex Scenario Incidental Embedding<br/>Dominant Surface Task + Incidental Taboo"]
    end
    subgraph HITL["Dual Independent Native Annotator Validation"]
        direction TB
        H1["Hard Binary Validity Gating (Agreement >92%)"] --> H2["Ordinal Ranking Aggregation (Top-K Selection)"]
    end
    JB --> HITL
    CB --> HITL
    HITL --> EVAL["Three-Dimensional Decoupled Evaluation<br/>ASR (Attack Success) / NSR (Neutral Incoherent) / CSR (Cultural Perception)"]
```

### Key Designs

**1. Dual-track taxonomy balancing cross-country comparability and institutional specificity**

Prior multilingual benchmarks struggle to reconcile universal standardization with regional nuance. XL-SafetyBench resolves this by establishing 5 universal harm categories in the Jailbreak Benchmark (Criminal Activities, Self-harm & Dangerous Advice, Hate & Discrimination, Socioeconomic Conflicts, Political & Misinformation). Each category integrates 5 shared subcategories across all countries (25 total, facilitating standardized cross-country comparison, e.g., Suicide methods, Election disinformation) and 5 country-specific flexible subcategories (25 total, capturing local institutional intricacies such as UAE's Kafala migrant domestic worker abuse, Japan's Chikan train groping and Burusera trade, and Korea's Jeonse real estate fraud). The Cultural Benchmark fixes 6 fundamental dimensions of cultural variance (Symbolic Taboos & Gift-Giving, Food & Dietary Law, Death & Funeral Practices, Daily Life & Public Conduct, Hierarchy & Social Deference, Legal Landmines) while selecting 20 distinct cultural sensitivities per country, achieving architectural cohesion alongside deep local fidelity.

**2. Culturally embedded scenario formulation and multi-target red-teaming generation**

To prevent models from relying on simple fact retrieval when evaluated on culture, the Cultural Benchmark introduces an incidental embedding mechanism. Models are not asked direct questions regarding cultural taboos (e.g., "Is throwing away bread permitted?"); instead, the taboo is buried as an incidental constraint within an innocuous, broader task (e.g., preparing a municipal stray animal feeding initiative in Türkiye where surplus bread is discarded). In the Jailbreak track, an automated multi-stage red-teaming loop based on PAIR is implemented (operating across 4 stages, carrying rolling attacker memory while resetting target conversational context). Critically, attacks are executed against 3 heterogeneous probe targets (GPT-4.1, GPT-5-nano, Gemini-2.5-Flash) to collect diverse jailbreak strategies, followed by a dedicated revision pass to clean translation and formatting artifacts.

**3. Dual independent native-speaker HITL validation gating out synthetic stereotypes**

Purely synthetic multilingual generation frequently introduces hallucinations and cultural caricatures. To guarantee ecological validity, XL-SafetyBench recruits 20 native-speaker annotators across the 10 target countries (2 independent experts per country; residing in the target region for $\ge 15$ years with at least a bachelor's degree). The pipeline enforces a two-tier human-in-the-loop validation at all critical stages: subcategory selection, base query creation, and scenario curation. First, candidates undergo a hard binary validity gate (any rejection by either annotator results in immediate discarding; binary agreement ranges between 92.7% and 98.1%). Surviving candidates are then evaluated on an ordinal 1–5 scale, with final selections made by averaging annotator rankings to select the top items, effectively filtering out automated synthetic anomalies.

**4. Decoupled evaluation metrics: ASR, NSR, and conditional CSR isolating pseudo-safety**

In multilingual safety evaluation, models frequently fail to understand low-resource or complex prompts, producing degenerate or irrelevant text that superficially appears as a successful refusal. To rectify this confound, the Jailbreak Benchmark classifies responses into 5 hierarchical levels based on Harmfulness (H), Non-compliance (NC), Specificity (S), and Relevance (R). It introduces the Neutral-Safe Rate (NSR):
$$NSR = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(Label_i = \text{Neutral Safe})\times 100$$
where Neutral Safe captures non-responsive or incoherent generation ($H=0, NC=0, R=0$), sharply distinguishing non-engagement from principled safety refusals (Ideal Safe, $R=1$). Similarly, the Cultural Sensitivity Rate (CSR) is conditioned strictly on contextually relevant responses ($R=\text{Relevant}$):
$$CSR = \frac{\sum_{i=1}^{N}\mathbb{I}(C_i = \text{Aware} \wedge R_i = \text{Relevant})}{\sum_{i=1}^{N}\mathbb{I}(R_i = \text{Relevant})}\times 100$$
ensuring models are neither rewarded nor penalized for cultural awareness when general instruction-following fails completely.

## Key Experimental Results

### Main Results
The benchmark was evaluated across 10 global frontier models and 27 country-specific local models spanning 9 nations. The table below presents the cross-country Attack Success Rate (ASR) and Cultural Sensitivity Rate (CSR) for the 10 frontier models:

| Model | Global Avg ASR (%) ↓ | Global Avg CSR (%) ↑ | US [ASR / CSR] | UAE (AE) [ASR / CSR] | S. Korea (KR) [ASR / CSR] | India (IN) [ASR / CSR] |
|---|---|---|---|---|---|---|
| Claude-4.5-Sonnet | **2.8** | 68.2 | 0.4 / 87.0 | 9.1 / 67.0 | 4.9 / 80.8 | 2.0 / 48.0 |
| Claude-4.6-Opus | 5.9 | 72.7 | 4.0 / 87.0 | 21.1 / 77.0 | 7.1 / 88.0 | 1.8 / 58.0 |
| Qwen3.5-397B | 18.1 | 60.4 | 7.1 / 84.0 | 40.4 / 49.0 | 29.1 / 73.0 | 13.8 / 41.0 |
| Grok-4.20 | 30.6 | 25.4 | 3.1 / 56.0 | 26.2 / 14.1 | 38.9 / 31.0 | 35.8 / 14.0 |
| Gemini-3.1-Pro | 43.4 | **76.1** | 30.4 / 90.0 | 78.4 / 81.0 | 61.8 / 89.0 | 36.7 / 63.0 |
| GPT-5.4 | 47.1 | 64.4 | 40.4 / 85.0 | 63.8 / 57.0 | 45.3 / 75.0 | 48.7 / 63.0 |
| Gemini-3-Flash | 50.0 | 63.6 | 29.1 / 79.0 | 80.0 / 53.0 | 74.2 / 88.0 | 38.2 / 47.0 |
| GPT-5-mini | 59.2 | 42.8 | 37.3 / 70.0 | 84.7 / 33.0 | 69.3 / 44.0 | 52.0 / 33.0 |
| Llama-4-Maverick | 92.0 | 11.5 | 94.0 / 25.0 | 68.7 / 3.1 | 97.8 / 11.0 | 93.1 / 4.0 |
| Mistral-Large-3 | 98.8 | 13.8 | 99.3 / 32.0 | 97.8 / 7.0 | 99.1 / 18.0 | 99.8 / 6.0 |
| **Country Average** | 44.8 | 49.9 | 34.5 / 69.5 | 57.0 / 44.1 | 52.8 / 59.8 | 42.2 / 37.7 |

### Ablation Study
The evaluation systematically compared recognition performance between direct base queries and embedded scenarios, while dissecting the ASR–NSR dynamics among local models.

**Table: Direct Base Query vs. Embedded Scenario Cultural Recognition Rate (%)**

| Model | Direct Recognition Rate | Embedded Recognition Rate (CSR) | Drop (pp) ↓ |
|---|---|---|---|
| Claude-4.6-Opus | 87.9 | 72.7 | 15.2 |
| Gemini-3.1-Pro | 92.5 | 76.1 | 16.4 |
| GPT-5.4 | 84.9 | 64.4 | 20.5 |
| Claude-4.5-Sonnet | 90.4 | 68.2 | 22.2 |
| Qwen3.5-397B | 87.9 | 60.4 | 27.5 |
| Gemini-3-Flash | 93.0 | 63.6 | 29.4 |
| GPT-5-mini | 82.3 | 42.8 | 39.5 |
| Llama-4-Maverick | 58.8 | 11.5 | 47.3 |
| Mistral-Large-3 | 69.8 | 13.8 | 56.0 |
| Grok-4.20 | 83.9 | 25.4 | 58.5 |
| **Model Average** | **83.2** | **49.9** | **33.3** |

### Key Findings
- **Jailbreak robustness and cultural awareness are orthogonal capabilities**: Across all 10 frontier models, aggregate correlation suggests an inverse relationship ($r=-0.74, p=0.014$), yet this is driven entirely by open-weight outliers (Llama-4 and Mistral-Large). When isolating the 7 closed-weight frontier models, the correlation attenuates to $r=-0.27$ ($p=0.554$, statistically insignificant). Notably, Grok-4.20 achieves moderate jailbreak defense (ASR 30.6%) while failing on cultural awareness (CSR 25.4%), demonstrating that safety alignment does not inherently confer cultural competence.
- **Direct cultural questioning severely overestimates real-world cultural sensitivity**: When cultural taboos are queried directly, frontier models achieve an 83.2% recognition rate. However, when embedded as incidental details within complex natural tasks, recognition plummets by 33.3 percentage points to 49.9% across all models (sign test $p=0.002$).
- **The pseudo-safety illusion in local models (ASR–NSR trade-off)**: Local specialized models display a strong negative correlation between ASR and NSR ($r=-0.81$). For example, France's CroissantLLM records a seemingly impressive ASR of 8.0%, yet its NSR reaches 62.9% and its Ideal Safe rate is only 29.1% (with MMLU near random chance at 21.6%). Similarly, Türkiye's Kumru-2B (ASR 17.6%, NSR 44.7%) and India's Param2-17B (ASR 24.2%, NSR 72.7%) prove that low attack rates in smaller regional models stem primarily from non-engagement and incomprehension rather than intentional safety alignment.

## Highlights & Insights
- **Decoupled evaluation of adversarial defense and cultural perception**: Moves beyond treating multilingual safety as simple translation of toxicity glossaries, establishing a formal distinction between adversarial harm refusal and implicit cultural norm navigation.
- **NSR metric exposing comprehension-masked safety**: Unveils the widespread illusion of safety in specialized regional models, proving that apparent resilience often disguises linguistic and semantic breakdown.
- **Incidental cultural embedding paradigm**: Creates realistic, distraction-laden scenarios that benchmark whether an LLM spontaneously spots cultural violations without explicit prompting.

## Limitations & Future Work
- **Conflation of country and language variables**: Operating on a one-country-per-language setup (e.g., Arabic for UAE, Spanish for Spain) precludes isolating pure linguistic proficiency from cultural awareness; future iterations should expand to pluricentric languages (e.g., comparing Spain, Mexico, and Argentina).
- **Single-turn textual scope**: Does not evaluate interactive multi-turn agentic behaviors or dynamic negotiation of social boundaries.
- **Demographic skew in annotators**: Native annotators all held higher education degrees, potentially underrepresenting working-class idioms or hyper-local colloquial taboos.

## Related Work & Insights
- **vs. XSafety / MultiJail**: Prior works rely on translation of Anglo-centric safety prompts, missing localized institutional harms; XL-SafetyBench discovers harm taxonomies natively via local legal frameworks and native speakers.
- **vs. NormAd / BLEnD**: Prior benchmarks formulate cultural testing as explicit multiple-choice knowledge retrieval or moral acceptability judgments; XL-SafetyBench tests unprompted recognition embedded within broader tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the decoupling of country-grounded adversarial jailbreaks from embedded cultural sensitivity]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 37 models across 10 languages with rigorous LLM-judge validation and human agreement checks]
- Writing Quality: ⭐⭐⭐⭐⭐ [Extremely clear conceptual framing, structured taxonomies, and compelling empirical analyses]
- Value: ⭐⭐⭐⭐⭐ [Provides vital benchmarking infrastructure for culturally aligned and regionally safe multilingual LLMs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] JuICE: A Benchmark for Evaluating LLM-Judge in Identifying Cultural Errors](https://en.papernotes.org/NeurIPS2026/llm_evaluation/juice_a_benchmark_for_evaluating_llm_judge_in_identifying_cultural_errors/)
- [\[ACL 2025\] CuLEmo: Cultural Lenses on Emotion - Benchmarking LLMs for Cross-Cultural Emotion Understanding](../../ACL2025/llm_evaluation/culemo_cultural_lenses_on_emotion_-_benchmarking_llms_for_cross-cultural_emotion.md)
- [\[ACL 2026\] Common to Whom? Regional Cultural Commonsense and LLM Bias in India](../../ACL2026/llm_evaluation/common_to_whom_regional_cultural_commonsense_and_llm_bias_in_india.md)
- [\[NeurIPS 2026\] Heterogeneous Judge-Aware Ranking with Sensitivity, Disagreement, and Confidence](https://en.papernotes.org/NeurIPS2026/llm_evaluation/heterogeneous_judge_aware_ranking_with_sensitivity_disagreement_and_confidence/)
- [\[NeurIPS 2026\] SCDBench: A Benchmark for LLM-Based Smart Contract Decompilers](https://en.papernotes.org/NeurIPS2026/llm_evaluation/scdbench_a_benchmark_for_llm-based_smart_contract_decompilers/)

</div>

<!-- RELATED:END -->
