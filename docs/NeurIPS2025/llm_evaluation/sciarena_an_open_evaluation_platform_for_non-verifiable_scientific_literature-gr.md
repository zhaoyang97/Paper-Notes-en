---
title: >-
  [Paper Note] SciArena: An Open Evaluation Platform for Non-Verifiable Scientific Literature-Grounded Tasks
description: >-
  [NeurIPS 2025 (Datasets & Benchmarks Track, Spotlight)][Dialogue Systems][scientific literature evaluation] SciArena is a community-driven open evaluation platform for scientific literature tasks. It adopts a Chatbot Arena-style human preference voting paradigm to rank 47 foundation models, collecting over 20,000 votes, and releases SciArena-Eval as a meta-benchmark for assessing the ability of automated evaluation systems to judge answer quality on literature-grounded tasks.
tags:
  - "NeurIPS 2025 (Datasets & Benchmarks Track, Spotlight)"
  - "LLM Evaluation"
  - "scientific literature evaluation"
  - "foundation models"
  - "human preference"
  - "Chatbot Arena"
  - "meta-benchmark"
date: 2026-05-08
content_hash: e4fec247d177aa0d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/llm_evaluation/sciarena_an_open_evaluation_platform_for_non-verifiable_scientific_literature-gr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/llm_evaluation/sciarena_an_open_evaluation_platform_for_non-verifiable_scientific_literature-gr/) for clean math rendering, diagrams, and cross-venue search.

# SciArena: An Open Evaluation Platform for Non-Verifiable Scientific Literature-Grounded Tasks

**Conference**: NeurIPS 2025 (Datasets & Benchmarks Track, Spotlight)
**arXiv**: [2507.01001](https://arxiv.org/abs/2507.01001)  
**Code**: Available  
**Area**: LLM Evaluation  
**Keywords**: scientific literature evaluation, foundation models, human preference, Chatbot Arena, meta-benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2025/llm_evaluation/sciarena_an_open_evaluation_platform_for_non-verifiable_scientific_literature-gr/](https://en.papernotes.org/NeurIPS2025/llm_evaluation/sciarena_an_open_evaluation_platform_for_non-verifiable_scientific_literature-gr/)  

## TL;DR
SciArena is a community-driven open evaluation platform for scientific literature tasks. It adopts a Chatbot Arena-style human preference voting paradigm to rank 47 foundation models, collecting over 20,000 votes, and releases SciArena-Eval as a meta-benchmark for assessing the ability of automated evaluation systems to judge answer quality on literature-grounded tasks.

## Background & Motivation

**Background**: Scientific literature understanding and synthesis is a critical application scenario for foundation models, encompassing open-ended tasks such as paper-based question answering, literature review generation, and hypothesis proposal. Traditional benchmarks typically rely on closed-set tasks with automatically verifiable answers (e.g., multiple-choice or short-answer questions); however, answers to scientific literature tasks are often long-form and open-ended, making programmatic quality assessment infeasible.

**Limitations of Prior Work**: Existing scientific literature benchmarks are either restricted to simple extractive question answering or rely on fixed reference answers for scoring, failing to capture researchers' holistic preferences for model responses. Automated evaluation systems (e.g., LLM-as-judge) also offer limited guarantees of alignment with human judgments on such non-verifiable tasks.

**Key Challenge**: Evaluating model capabilities on scientific literature tasks requires domain expert involvement, yet large-scale and sustained human evaluation is prohibitively expensive. Achieving scalable, community-driven evaluation without sacrificing quality is a key challenge. Drawing on the success of Chatbot Arena, this paper constructs a community-driven evaluation platform tailored to scientific literature tasks, enabling researchers to compare model outputs through pairwise preference voting, while releasing a meta-evaluation benchmark to advance more reliable automated evaluation methods.

## Method

### Overall Architecture
SciArena adopts a two-tier framework combining human preference voting and an automated evaluation meta-benchmark. The lower tier is a web-based interactive platform where researchers submit scientific literature task queries; the system routes each query to two anonymous models and collects pairwise preference votes. The upper tier constructs the SciArena-Eval meta-benchmark from the collected preference data to evaluate automated evaluators.

### Key Designs

1. **Community-Driven Evaluation Platform**:

    - Function: Provides an open, collaborative web platform where researchers can submit scientific literature tasks (e.g., paper QA, literature synthesis) and cast pairwise comparison votes on model outputs.
    - Mechanism: Adopts the pairwise comparison paradigm from Chatbot Arena — upon query submission, the system randomly pairs two anonymous models, and users vote based on response quality (A is better / B is better / Tie).
    - Design Motivation: The quality of scientific literature task responses is difficult to assess programmatically, necessitating expert judgment from domain researchers. Chatbot Arena has already validated the effectiveness of community voting in general-purpose dialogue settings.

2. **Model Ranking and Elo Rating System**:

    - Function: Generates reliable model rankings from preference voting data.
    - Mechanism: Applies Elo rating or the Bradley-Terry model to convert pairwise votes into global rankings, supporting fair comparison across 47 foundation models.
    - Design Motivation: Pairwise comparisons are more stable and more consistent with human judgment than absolute scoring; the ranking system can be dynamically updated as new data are collected.

3. **SciArena-Eval Meta-Evaluation Benchmark**:

    - Function: Measures the accuracy of automated evaluation systems (e.g., LLM-as-judge) in judging the quality of responses to literature-grounded tasks.
    - Mechanism: Uses human votes as the gold standard and checks whether the pairwise judgments of automated evaluators align with human preferences.
    - Design Motivation: High-quality human evaluation is costly; reliable automated methods would substantially reduce evaluation overhead. However, the accuracy of existing methods on scientific literature tasks is unknown, motivating the need for a standardized meta-benchmark.

### Data Collection and Quality Assurance
The platform employs vote consistency analysis and statistical testing to verify data quality, ensuring that collected preference votes reflect genuine differences in model capability rather than random noise. All votes are provided by human researchers spanning multiple scientific disciplines, including computer science, physics, biology, and medicine. The platform incorporates bias-control measures such as model anonymization (to eliminate brand preference), random pairing (to avoid oversampling specific model pairs), and statistical anomaly detection on voting patterns.

## Key Experimental Results

### Main Results

| Dimension | Data |
|-----------|------|
| Supported models | 47 foundation models |
| Total votes | 20,000+ from human researchers |
| Coverage | Multiple scientific disciplines |
| Task types | Open-ended scientific literature tasks requiring long-form, literature-grounded responses |

### Ablation Study

| Configuration | Key Metric | Notes |
|---------------|-----------|-------|
| LLM-as-judge baseline | Agreement rate with human votes | Automated evaluation systems show substantial room for improvement in alignment with human judgments on scientific literature tasks |
| Different models as evaluators | Preference alignment | Significant variation in alignment with human preferences across different judge models |
| Data quality analysis | Vote consistency | Statistical analysis confirms high quality of the collected data |

### Key Findings
- Top-tier models (e.g., GPT-4, Claude series) rank highest on scientific literature understanding and synthesis tasks, with clear capability stratification across models.
- Automated evaluation methods exhibit relatively low alignment with human preferences, indicating that automatic evaluation of scientific literature tasks remains an open and challenging problem.
- Community voting data are confirmed to be of high quality through statistical analysis.
- Voting distributions and model performance vary across scientific disciplines, suggesting that domain specificity must be considered in scientific literature evaluation.
- Performance gaps between models are larger on complex tasks requiring deep literature understanding and synthesis, and smaller on simple factual question answering.

## Highlights & Insights
- The first community-driven evaluation platform for non-verifiable scientific literature tasks; awarded NeurIPS Spotlight, filling a critical gap in this evaluation landscape.
- Successfully transfers the Chatbot Arena paradigm to the scientific literature domain, validating the feasibility and effectiveness of community-driven evaluation in a specialized vertical domain.
- SciArena-Eval quantifies the shortcomings of automated evaluation methods, providing a clear improvement direction and baseline for subsequent research.
- Represents an infrastructure-level contribution whose value will continue to grow as the community expands and data accumulate.
- Covers diverse scientific task types (literature QA, review synthesis, hypothesis evaluation, etc.), with task designs closely aligned with real-world research needs.

## Limitations & Future Work
- Voting quality depends on researchers' willingness to participate and their level of expertise, which may result in uneven coverage across scientific disciplines.
- Pairwise comparison cannot directly yield absolute capability scores for specific sub-tasks; only relative rankings are produced.
- The evaluation requirements differ substantially across sub-tasks (e.g., QA vs. review generation), making a single unified ranking system difficult to generalize.
- Future work should explore combining citation verification and fact-checking methods to improve the reliability of automated evaluation.
- Coverage is currently limited primarily to English-language scientific literature; multilingual extension and participation from non-English academic communities remain a challenge.
- The disciplinary background of voters may affect the fairness of judgments on interdisciplinary task responses.
- As the number of participating models grows, the number of vote pairs available per model may be diluted, potentially reducing ranking precision.

## Related Work & Insights
- **Chatbot Arena**: The general-purpose dialogue evaluation platform and direct inspiration for this work, demonstrating the scalability and reliability of community voting-based evaluation.
- **LLM-as-judge** (e.g., MT-Bench): SciArena-Eval directly benchmarks the reliability of such methods in the scientific literature domain, revealing substantial room for improvement.
- **MMLU / SciQ and similar science benchmarks**: Traditional closed-set evaluation benchmarks that cannot assess model capabilities on open-ended scientific literature tasks.
- **Semantic Scholar / OpenReview**: Academic literature platforms upon which SciArena's model evaluation is built.
- Insight: The core difficulty in scientific literature evaluation lies in its *non-verifiability* — there is no single correct answer. This challenge is equally present in code review, medical diagnosis, legal reasoning, and other domains; SciArena's platform-based approach thus has broader transferability.

## Rating
- Novelty: ⭐⭐⭐⭐ — First community-driven evaluation platform for scientific literature tasks, filling an important gap.
- Experimental Thoroughness: ⭐⭐⭐ — Considerable scale (47 models / 20K+ votes), though in-depth analysis of detailed rankings and meta-evaluation is limited by available paper information.
- Writing Quality: ⭐⭐⭐⭐ — Problem definition is clear, platform design is well-motivated, and the rationale is thoroughly articulated.
- Value: ⭐⭐⭐⭐⭐ — An infrastructure-level contribution; NeurIPS Spotlight; with long-term impact on the scientific literature evaluation community.

<!-- end -->

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Investigating Non-Transitivity in LLM-as-a-Judge](../../ICML2025/llm_nlp/investigating_non-transitivity_in_llm-as-a-judge.md)
- [\[AAAI 2026\] Canoe: Teaching LLMs to Maintain Contextual Faithfulness via Synthetic Tasks and RL](../../AAAI2026/llm_nlp/teaching_large_language_models_to_maintain_contextual_faithfulness_via_synthetic.md)
- [\[ACL 2025\] PersonaLens: A Benchmark for Personalization Evaluation in Conversational AI Assistants](../../ACL2025/llm_evaluation/personalens_a_benchmark_for_personalization_evaluation_in_conversational_ai_assi.md)
- [\[ACL 2025\] SHARE: Shared Memory-Aware Open-Domain Long-Term Dialogue Dataset Constructed from Movie Script](../../ACL2025/llm_nlp/share_shared_memory-aware_open-domain_long-term_dialogue_dataset_constructed_fro.md)
- [\[ACL 2026\] STRIDE-ED: A Strategy-Grounded Stepwise Reasoning Framework for Empathetic Dialogue Systems](../../ACL2026/llm_nlp/stride-ed_a_strategy-grounded_stepwise_reasoning_framework_for_empathetic_dialog.md)

</div>

<!-- RELATED:END -->
