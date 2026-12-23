---
title: >-
  [Paper Note] Benchmarks Are Not Atomic: Composition-Aware LLM Evaluation using BenchHub
description: >-
  [NeurIPS 2026 Datasets and Benchmarks Track][LLM Evaluation][Benchmark Composition] Introduces BenchHub, a composition-aware framework that treats LLM benchmarks as distributions over multi-dimensional instance-level attributes across 54 datasets (839K questions in 10 languages), showing that aggregate scores mask critical category variations and ranking shifts.
tags:
  - "NeurIPS 2026 Datasets and Benchmarks Track"
  - "LLM Evaluation"
  - "Benchmark Composition"
  - "Instance-level Annotation"
  - "Controllable Evaluation"
  - "Leaderboard Analysis"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmarks_are_not_atomic_composition-aware_llm_evaluation_using_benchhub/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmarks_are_not_atomic_composition-aware_llm_evaluation_using_benchhub/) for clean math rendering, diagrams, and cross-venue search.

# Benchmarks Are Not Atomic: Composition-Aware LLM Evaluation using BenchHub

**Conference**: NeurIPS 2026 Datasets and Benchmarks Track  
**arXiv**: [2506.00482](https://arxiv.org/abs/2506.00482)  
**Code**: [https://github.com/rladmstn1714/BenchHub](https://github.com/rladmstn1714/BenchHub)  
**Area**: LLM Evaluation  
**Keywords**: LLM Evaluation, Benchmark Composition, Instance-level Annotation, Controllable Evaluation, Leaderboard Analysis  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmarks_are_not_atomic_composition-aware_llm_evaluation_using_benchhub/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmarks_are_not_atomic_composition-aware_llm_evaluation_using_benchhub/)  

## TL;DR
Introduces BenchHub, a composition-aware framework that treats LLM benchmarks as distributions over multi-dimensional instance-level attributes across 54 datasets (839K questions in 10 languages), showing that aggregate scores mask critical category variations and ranking shifts.

## Background & Motivation
With the rapid emergence of large language models, evaluation datasets have expanded at an unprecedented pace, exemplified by a 4.5x surge in submissions to the NeurIPS Datasets and Benchmarks Track over recent years. However, the community predominantly treats benchmarks as monolithic, atomic units of measurement, collapsing heterogeneous evaluation instances into single aggregate scores on public leaderboards. This scalar aggregation inherently conflates genuine model capability with the underlying, uninspected dataset composition, obscuring what benchmarks actually measure and concealing where models succeed or fail.

Treating benchmarks as atomic entities produces critical evaluation blind spots. Models displaying nearly identical overall benchmark scores often exhibit entirely disjoint strengths and weaknesses across different knowledge domains or reasoning skills. Furthermore, benchmark titles and high-level descriptions routinely understate their actual contents, leaving vast amounts of usable evaluation data hidden and neglected. Most crucially, when benchmark mixtures undergo even mild reweighting or sampling shifts, comparative model rankings can dramatically flip, misleading model selection decisions for concrete real-world deployments.

Resolving this tension requires breaking the convention of treating benchmarks as black boxes and instead making their internal composition explicit, inspectable, and controllable. **Core idea: deconstruct LLM benchmarks into joint distributions over multi-dimensional instance-level attributes via a unified taxonomy and an automated expansion pipeline, transforming static benchmarks into transparent, reusable, and customizable evaluation resources.**

## Method

### Overall Architecture
BenchHub provides an end-to-end composition-aware evaluation framework that converts fragmented benchmark datasets into a unified pool organized by explicit attribute distributions. The overall pipeline ingests raw benchmark sources, parses schema structures, annotates multi-dimensional attributes, and curates them into a standardized repository comprising 54 benchmarks and 839K questions across 10 languages. Practitioners can transparently audit attribute skewness, extract cross-benchmark reusable items, specify target composition constraints tailored to specific downstream tasks (such as specialized legal assistants or cultural docent agents), and execute reproducible, scenario-aligned model evaluations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Benchmark Repository<br/>54 benchmarks / 839K instances / 10 languages"] --> B["Multi-Dimensional Taxonomy Construction<br/>3 dataset-level + 3 instance-level attributes"]
    B --> C["Automated Dynamic Expansion Pipeline<br/>Schema reformatting and BenchHub-Cat-7B tagging"]
    C --> D["Deduplication and Controllable Testbed Assembly<br/>Embedding manifold uniform sampling and filtering"]
    D --> E["Composition-Aware Evaluation and Selection<br/>Fine-grained profile analysis and application alignment"]
```

### Key Designs

**1. Multi-Dimensional Taxonomy Construction: Disentangling six orthogonal evaluation attributes**
To overcome the descriptive inadequacy of benchmark titles, BenchHub establishes a complementary two-tier taxonomy covering six key dimensions. Dataset-level attributes capture macro-level operational characteristics: (1) Task, identifying the overarching functional family (e.g., mathematical reasoning, code generation); (2) Answer format, categorizing responses into binary, multiple-choice QA (MCQA), short-form, free-form, and comparison; (3) Tool usage, indicating whether tasks are language-only or necessitate external tool integration (e.g., code interpreters, search engines). Instance-level attributes inspect granular content: (4) Subject, spanning 6 coarse categories (Science, Technology, Humanities and Social Science [HASS], Art & Sports, Culture, Social Intelligence) and 64 fine-grained subfields under multi-label assignment; (5) Skill, delineating Knowledge, Reasoning, and Value/Alignment; and (6) Cultural-specificity, separating General culturally agnostic items from Local culturally specific instances. This taxonomy maps ambiguous benchmark names into precise coordinates in attribute space.

**2. Automated Dynamic Expansion Pipeline: Scalable annotation via fine-tuned classifiers**
To absorb newly introduced datasets sustainably, BenchHub automates ingestion via a four-stage pipeline: rule-and-LLM-based schema reformatting to harmonize key fields; metadata extraction from abstracts; instance-level attribute assignment using a specialized Qwen-2.5-7B-Instruct categorizer (BenchHub-Cat-7B); and integration into the core repository. To guard against single-model bias while preserving computational efficiency, the pipeline incorporates an uncertainty-triggered ensemble: when the primary classifier's average logit probability drops below a confidence threshold of -0.04, it invokes majority voting across Qwen-2.5-7B, Llama-3.1-8B, and Mistral-7B, boosting human agreement by 1.4 pp to 2.4 pp at negligible marginal inference overhead.

**3. Deduplication and Controllable Testbed Assembly: Manifold uniform sampling**
Merging dozens of independently released benchmarks inevitably yields extensive cross-benchmark instance overlap and verbatim question duplicates (e.g., between MMLU and MATH, or GSM8K and ToolQA). Aggregating them naively leads to double-counting and distorted accuracy metrics. BenchHub addresses this via an embedding-based deduplication procedure: instance queries are embedded using mpnet-base-v2, projected onto a 2D manifold via t-SNE, and uniformly sampled across the projected space. By exploiting localized semantic clustering in latent space, this approach constrains duplicate instances to 0–1 per batch even at sample sizes above 1,250, where random sampling suffers from more than 5 duplicates. Users can subsequently configure fine-grained ratios across language, skill, format, and subject dimensions to export target testbeds with automated BibTeX attribution reports.

**4. Fine-Grained Profile Analysis: Exposing variations masked by scalar scores**
To quantify the information destruction caused by scalar score aggregation, BenchHub defines the Profile Gap across any taxonomy dimension $D$. Given two models $M_1, M_2$, their profile discrepancy is computed as the mean absolute accuracy gap across all categories $c \in D$:

$$\text{ProfileGap}_D(M_1, M_2) = \frac{1}{|D|} \sum_{c \in D} \left| \text{Acc}_{M_1}(c) - \text{Acc}_{M_2}(c) \right|$$

This formulation reveals that even when two models exhibit aggregate accuracy differences under 1.24 pp, their median profile gap across subjects reaches 4.70 pp, with extreme gaps reaching 8.46 pp. This confirms that identical aggregate numbers frequently mask divergent capability trade-offs, establishing an empirical foundation for fine-grained diagnosis.

### A Worked Example
Consider constructing an evaluation set for a "Docent agent for Korean traditional arts":
1. **Intent Interpretation and Filtering**: The natural language intent module maps requirements to BenchHub attributes, isolating Korean (KO) instances whose fine-grained subjects are labeled under Art & Sports/Architecture, Art & Sports/Sculpture, and Art & Sports/Painting.
2. **Stratified Non-redundant Sampling**: From the filtered pool, the embedding manifold sampler extracts 150 instances per fine-grained art category in balanced proportions, eliminating cross-benchmark duplicate entries.
3. **Target Evaluation and Ranking Shift**: Under the default generic stratified ranking, Mistral-Small-3.2-24B-Instruct-2506 ranked 5th overall; under this specialized cultural profile, its superior traditional arts competence propels it to 3rd place. Conversely, Qwen3-30B-A3B-Instruct falls out of the top 5 due to relative deficiencies in visual art and traditional knowledge. The process demonstrates how composition control directly reshapes deployment decisions.

### Loss & Training
The BenchHub-Cat-7B classifier is fine-tuned from Qwen-2.5-7B-Instruct via supervised full-parameter tuning (SFT). Training employs a Cosine Decay learning rate schedule with a peak learning rate of $2 \times 10^{-5}$, warmup ratio of 0.05, effective global batch size of 256, and sequence length of 8,192 tokens over 3 epochs. To circumvent the high cost of manual annotation and avoid unnatural synthetic questions, training pairs use real benchmark queries paired with synthetic rationales generated by GPT-4o, conditioning the model to master the underlying taxonomy decision boundaries.

## Experimental Results

### Main Results
Evaluations across 15 prominent open-weight models (spanning Qwen3, Gemma3, Llama-3, Mistral, and OLMo3 families) demonstrate substantial performance variations across BenchHub taxonomy dimensions. The table below reports accuracies (%) across core subject and skill dimensions on the English evaluation set (extracted from Table 17):

| Model | Art & Sports (%) | Culture (%) | HASS (%) | Science (%) | Social Intel. (%) | Tech. (%) | Knowledge (%) | Reasoning (%) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-Next-80B-A3B-Instruct | **66.2** | **69.8** | **72.3** | 81.6 | **57.7** | 75.1 | **77.1** | 68.2 |
| Qwen3-30B-A3B-Instruct-2507 | 61.0 | 64.7 | 69.8 | **82.9** | 53.2 | **84.7** | 74.4 | **74.4** |
| Qwen3-32B | 53.0 | 59.6 | 66.9 | 80.9 | 53.8 | 71.3 | 70.6 | 66.5 |
| Meta-Llama-3-70B-Instruct | 54.1 | 62.9 | 68.7 | 72.4 | 54.6 | 70.1 | 72.7 | 56.6 |
| Mistral-Small-3.2-24B-Instruct | 61.1 | 63.6 | 68.2 | 71.4 | 47.7 | 66.6 | 73.8 | 53.2 |
| OLMo-3.1-32B-Instruct | 53.5 | 63.2 | 64.5 | 76.6 | 51.6 | 74.9 | 70.3 | 63.7 |
| Gemma3-12b-it | 58.8 | 64.5 | 64.3 | 76.0 | 50.6 | 68.3 | 70.5 | 61.1 |
| Qwen3-4B | 46.5 | 53.1 | 57.9 | 73.1 | 42.6 | 63.4 | 63.2 | 58.1 |

When tested on application-aligned scenarios (Table 1), custom attribute weighting reshapes candidate leaderboards compared to standard generic stratified sampling:

| Rank | Legal Chatbot (EN) - Customized | Legal Chatbot (EN) - Stratified | Docent Agent (KO) - Customized | Docent Agent (KO) - Stratified |
|---|---|---|---|---|
| Top 1 | Qwen3-30B-A3B-Instruct-2507 | Qwen3-Next-80B-A3B-Instruct | Qwen3-Next-80B-A3B-Instruct | Qwen3-Next-80B-A3B-Instruct |
| Top 2 | Qwen3-Next-80B-A3B-Instruct | Qwen3-30B-A3B-Instruct-2507 | Qwen3-32B | Qwen3-32B |
| Top 3 | Olmo-3.1-32B-Instruct | Qwen3-32B | Mistral-Small-3.2-24B-Instruct | Qwen3-30B-A3B-Instruct-2507 |
| Top 4 | gemma-3-12b-it | Olmo-3.1-32B-Instruct | Meta-Llama-3-70B-Instruct | Meta-Llama-3-70B-Instruct |
| Top 5 | Meta-Llama-3-70B-Instruct | Meta-Llama-3-70B-Instruct | gemma-3-12b-it | Qwen3-14B |

### Ablation & Robustness Studies
Accuracy of BenchHub-Cat-7B on human-aligned validation sets (Table 3) and stability under simulated synthetic and systematic categorization label noise (Table 4 & Table 5):

| Metric / Noise Perturbation Rate | 0% Noise Baseline | 10% Noise | 20% Noise | 30% Noise | Notes |
|---|---|---|---|---|---|
| Subject Classification Accuracy | 0.871 | - | - | - | Coarse inclusion against gold labels |
| Skill Classification Accuracy | 0.967 | - | - | - | Knowledge vs Reasoning vs Alignment |
| Cultural-Specificity Accuracy | 0.986 | - | - | - | General vs Local binary classification |
| Outside Advertised Scope (Systematic %) | 65.07 | 66.33 ± 0.02 | 67.65 ± 0.04 | 68.97 ± 0.08 | Unadvertised instance ratio remains stable |
| Ranking Spearman $\rho$ (Systematic) | 1.000 | 0.988 | 0.974 | 0.960 | Model ranking stability across subject noise |

### Key Findings
- **Advertised scopes understate actual coverage**: 65.1% of English benchmark instances fall outside their creators' explicitly advertised subject categories. Datasets like ToolBench contain numerous sports-roster queries, while NQ-open contains cultural questions on world culinary traditions, highlighting substantial reusable evaluation material.
- **Functionally similar benchmarks exhibit diverging compositions**: While Chatbot Arena, MMLU, and MixEval all target general LLM capabilities, HASS questions comprise only 25.5% in Chatbot Arena compared to over 50% in MMLU and MixEval. Across languages, English MMLU emphasizes HASS, whereas Korean KMMLU is dominated by STEM (76.1%), confounding cross-lingual capability tracking.
- **Rankings are highly sensitive to benchmark distributions**: Across four sampling methods (Random, Stratified, MixEval-aligned, Chatbot Arena-aligned), models exhibited an average accuracy swing of 3.39 pp in English and 4.95 pp in Korean. Over 53% of model-by-method pairwise comparisons showed statistically significant rank distribution differences ($p < 0.01$).

## Highlights & Insights
- **De-atomizing benchmark datasets**: Rather than accepting benchmark suites as black-box scoring rubrics, BenchHub reframes benchmarks as decomposable distributions over structured attributes, enabling systematic benchmark auditing and reusability.
- **Cost-effective, noise-resilient expansion pipeline**: Fine-tuning Qwen-2.5-7B with synthetic rationales combined with confidence-gated multi-model voting achieves 87%–98% annotation accuracy, maintaining ranking stability ($\rho \ge 0.960$) even under 30% label corruption.
- **Embedding manifold deduplication**: Uniform sampling across low-dimensional t-SNE embedding projections effectively suppresses duplicate instances across merged benchmarks, preventing synthetic inflation from redundant questions.

## Limitations & Future Work
- **Unfinished coverage of long-tail benchmarks**: While integrating 54 benchmarks and 839K instances, BenchHub does not exhaust the expansive universe of specialized English datasets; continuous community submissions remain necessary.
- **Categorization biases in automated LLM annotators**: Relying on fine-tuned 7B models can introduce systematic domain confusions (e.g., mislabeling Culture as Science or HASS in complex multi-label cases), warranting active human-in-the-loop verification.
- **Inherited pre-training contamination**: Because BenchHub aggregates existing public datasets, it inherently inherits any contamination present in the constituent benchmarks.

## Related Work & Comparison
- **vs FLASK (Ye et al., 2024)**: FLASK introduces fine-grained skill-set evaluations but relies on expensive, non-scalable human annotations; BenchHub establishes an automated, scalable pipeline accommodating hundreds of thousands of samples across 10 languages.
- **vs MixEval (Ni et al., 2024)**: MixEval blends multiple datasets to align with user query distributions while still condensing results into aggregate indicators; BenchHub makes attribute mixtures transparent and customizable.
- **vs HELM (Liang et al., 2023)**: HELM tests models across predefined multi-metric grids; BenchHub offers an underlying composition-aware infrastructure allowing dynamic, objective-specific evaluation set assembly.

## Ratings
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers composition-aware evaluation by treating benchmarks as decomposable attribute distributions]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 15 LLMs, 54 benchmarks, and 839K samples with rigorous sensitivity analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear problem formulation, insightful empirical analysis, and well-structured presentation]
- Practical Impact: ⭐⭐⭐⭐⭐ [Directly resolves the disconnect between leaderboard rankings and practical downstream model selection]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Solving Every Step Is Not Enough: Milestone Oracles Reveal a Composition Gap in LLM Math Reasoning](https://en.papernotes.org/NeurIPS2026/llm_evaluation/solving_every_step_is_not_enough_milestone_oracles_reveal_a_composition_gap_in_l/)
- [\[NeurIPS 2026\] Not All Proofs Are Equal: Evaluating LLM Proof Quality Beyond Correctness](https://en.papernotes.org/NeurIPS2026/llm_evaluation/not_all_proofs_are_equal_evaluating_llm_proof_quality_beyond_correctness/)
- [\[NeurIPS 2026\] BayesJudge: Uncertainty-Aware Bayesian Meta-Evaluation of Human and LLM Judgments](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bayesjudge_uncertainty-aware_bayesian_meta-evaluation_of_human_and_llm_judgments/)
- [\[ACL 2025\] Atomic Calibration of LLMs in Long-Form Generations](../../ACL2025/llm_evaluation/atomic_calibration_of_llms_in_long-form_generations.md)
- [\[ICLR 2026\] Can LLMs Refuse Questions They Do Not Know? Measuring Knowledge-Aware Refusal in Factual Tasks](../../ICLR2026/llm_evaluation/can_llms_refuse_questions_they_do_not_know_measuring_knowledge-aware_refusal_in_.md)

</div>

<!-- RELATED:END -->
