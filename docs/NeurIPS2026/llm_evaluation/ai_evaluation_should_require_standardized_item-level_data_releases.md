---
date: 2026-10-29
content_hash: 9f94619e0bbc5155
description: '[NeurIPS 2026][LLM Evaluation][AI Evaluation] Addressing the crisis
  where aggregate benchmark scores conceal construct misalignment and item degradation,
  this paper proposes standardizing item-level data releases as essential AI evaluation
  infrastructure and introduces OpenEval, archiving 10.7M+ responses across 444 models.'
tags:
- NeurIPS 2026
- LLM Evaluation
- AI Evaluation
- Item-Level Data
- Construct Validity
- Classical Test Theory
- OpenEval
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_evaluation_should_require_standardized_item-level_data_releases/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_evaluation_should_require_standardized_item-level_data_releases/) for clean math rendering, diagrams, and cross-venue search.

# AI Evaluation Should Require Standardized Item-Level Data Releases

**Conference**: NeurIPS 2026  
**arXiv**: [2604.03244](https://arxiv.org/abs/2604.03244)  
**OpenReview**: [https://openreview.net/forum?id=MTjR4BxEXy](https://openreview.net/forum?id=MTjR4BxEXy)  
**Code**: [https://open-eval.com/](https://open-eval.com/)  
**Area**: LLM Evaluation  
**Keywords**: AI Evaluation, Item-Level Data, Construct Validity, Classical Test Theory, OpenEval  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_evaluation_should_require_standardized_item-level_data_releases/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/ai_evaluation_should_require_standardized_item-level_data_releases/)  

## TL;DR
Addressing the crisis where aggregate benchmark scores conceal construct misalignment and item degradation, this paper proposes standardizing item-level data releases as essential AI evaluation infrastructure and introduces OpenEval, archiving 10.7M+ responses across 444 models.

## Background & Motivation
Generative artificial intelligence is transitioning rapidly into high-stakes deployments, positioning AI benchmarking as the primary operational instrument for understanding model capabilities, shaping public policy, and establishing safety standards. However, the empirical foundation underlying these critical evaluative instruments remains surprisingly fragile. The prevailing paradigm revolves around releasing benchmark suites, populating competitive leaderboards, and drawing deployment conclusions based almost entirely on aggregate summary scores. Meanwhile, the rich item-level response data generated during evaluation—which would allow the scientific community to audit whether tests measure what they purport to measure—is routinely discarded once summary metrics are computed. Critical design decisions, such as capability definitions, operationalized test items, and evaluation metrics, remain opaque and inadequately justified.

This pervasive lack of transparency has compounded severe validity challenges from the rapid evolution of foundation models. Benchmarks suffer from rapid saturation as models outgrow test difficulties, outdated factual knowledge, and widespread, insidious data contamination. When benchmark-level accuracy distributions shift dramatically to the right, aggregate scores provide no empirical leverage to distinguish whether performance gains stem from genuine advancements in high-level reasoning, test ceiling effects, or test-train leakage. Although new benchmarks and automated generation techniques proliferate continuously, they frequently recycle flawed practices without shared data infrastructure, forcing research groups to duplicate extensive data engineering efforts in isolation.

Resolving these fundamental challenges requires grounding evaluation science at the item level, borrowing foundational principles from educational and psychological measurement where item-level analysis has long served as the cornerstone of construct validation. **The core idea is to establish standardized item-level benchmark data—encompassing item content, adapted test environments, model responses, and per-item scores—as the default infrastructure for AI evaluation, operationalized through a unified repository, OpenEval, that leverages psychometric analyses to audit and restore benchmark validity.**

## Method

### Overall Architecture
The proposed approach establishes an integrated framework spanning data infrastructure, psychometric diagnostic toolkits, and community governance mechanisms. At its foundation, the OpenEval repository organizes heterogeneous evaluation artifacts into a unified three-tier schema. This standardized data layer directly powers Classical Test Theory (CTT) and Item Factor Analysis (IFA) pipelines to detect defective test items, expose construct misalignment, and verify the dimensionality of measured capabilities, supported by controlled release mechanisms that reconcile openness with anti-contamination safeguards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Evaluation Runtime Outputs<br/>Raw Item + Model Response + Per-Item Score"] --> B["OpenEval Unified Three-Tier Schema"]
    B --> C["Classical Test Theory (CTT) Item Quality Diagnostics"]
    B --> D["Item Factor Analysis (IFA) Internal Construct Alignment"]
    C --> E["Identify Low-Quality Items & Saturation"]
    D --> F["Disentangle Latent Reasoning from Surface Artifacts"]
    E --> G["Controlled Release & Anti-Contamination Governance"]
    F --> G
```

### Key Designs

**1. OpenEval Unified Three-Tier Schema: Harmonizing Expressiveness and Contextual Fidelity**

To overcome the fragmentation among disparate evaluation harnesses (e.g., HELM, Chatbot Arena, Open LLM) while preserving compatibility with emerging agentic workflows, OpenEval introduces a hierarchical schema. The repository organizes data entries across benchmark-level metadata, item-level content, and response-level outcomes, linked hierarchically via structured keys (such as `response_id` prefixed by `item_id`). This modular design permits appending new benchmarks, items, or evaluated models without restructuring historical archives.

To guarantee empirical replicability, the schema rigorously separates raw canonical items (`item_content`) from the exact adapted inputs delivered to the model (`item_adaptation`), while capturing an immutable snapshot of execution conditions—including system prompts, decoding parameters, and invocation artifacts (`model_adaptation.tools`). Loosely constrained content containers combined with typed auxiliary arrays facilitate the ingestion of multi-turn dialogues, tool-use traces, and multi-metric evaluations. Automated converters and schema validators streamline third-party contributions across diverse benchmarking platforms.

**2. Classical Test Theory (CTT) Item Quality Diagnostics: Quantifying Difficulty and Discrimination**

Classical Test Theory provides a non-parametric, computationally tractable framework for evaluating item behavior directly from empirical score matrices without imposing restrictive latent trait assumptions. For the $i$-th item in a benchmark evaluated across $M$ distinct models, the Item Difficulty Index $p_i$ is computed as the mean proportion of the maximum achievable score:

$$p_i = \frac{1}{M} \sum_{m=1}^{M} \frac{s_{m, i}}{s_{i}^{\max}}$$

where $s_{m, i}$ denotes the observed score of model $m$ on item $i$, and $s_i^{\max}$ is the full item credit; higher $p_i$ values denote easier test items. Item Discrimination $r_i$ is formalized as the Pearson correlation between the item score and the Rest-Total Score ($s^{\text{rest}}_i = \sum_{j \neq i} s_j$) across the evaluated model cohort:

$$r_i = \text{Corr}\left(s_i, s^{\text{rest}}_i\right)$$

A high positive discrimination ($r_i > 0$) confirms that the item effectively distinguishes high-performing models from lower-performing models. Conversely, negative or near-zero values of $r_i$ flag pathological items where superior overall models systematically underperform weaker models, pinpointing flawed answer keys, misleading prompts, or confounding sub-constructs. Binning models by rest-total scores further produces empirical Item Characteristic Curves (ICCs), revealing saturation thresholds and non-monotonic response behaviors.

**3. Item Factor Analysis (IFA) Internal Construct Alignment: Disentangling Latent Competence via Low-Rank Modeling**

Standard benchmark reporting collapses performance into a single aggregate accuracy metric, implicitly assuming unidimensional capability. To audit the internal structural validity of benchmark instruments, the framework deploys Item Factor Analysis via Singular Value Decomposition (SVD) and Generalized Low Rank Models (GLRM). The model-by-item response matrix $\mathbf{X}$ is projected onto low-rank latent dimensions followed by Varimax rotation:

$$\mathbf{X} \approx \sum_{k=1}^{K} \mathbf{u}_k \mathbf{v}_k^{\top}$$

where $\mathbf{v}_k$ captures factor loadings across items. Unsupervised clustering of items according to their factor loadings uncovers whether model differentiation is driven by intended problem-solving competencies or spurious nuisance factors. In toy reasoning benchmarks, this reveals when model accuracy is driven primarily by label-word priors rather than deductive logic. In advanced benchmarks, IFA isolates distinct cognitive dimensions—such as formal quantitative modeling versus domain-specific factual recall—enabling rigorous convergent and discriminant validation against external reference benchmarks (e.g., GPQA and Omni-MATH).

**4. Controlled Release & Anti-Contamination Governance: Balancing Open Auditing with Benchmark Integrity**

To address concerns that open data releases exacerbate pre-training contamination, the framework establishes three complementary controlled release mechanisms:
- Hold-out designs: Withholding an undisclosed partition of benchmark items exclusively for periodic blind evaluation, allowing researchers to detect overfitting by contrasting public versus private item performance curves;
- Verified access: Restricting access to sensitive or high-stakes items to credentialed researchers subject to formal data use agreements and non-redistribution commitments;
- Staged release: Imposing an embargo window (such as one competitive evaluation cycle) before making item responses publicly available, ensuring that benchmarks retain protective utility while guaranteeing long-term audibility. Combined with community contamination reporting channels and federated governance standards, this infrastructure transforms item-level data into an active defense mechanism against undisclosed test-set contamination.

## Key Experimental Results

### Main Results
Empirical analyses were conducted on OpenEval data, contrasting MMLU (66 models evaluated pre-Nov. 2023 across 567 items) with MMLU-Pro (72 models evaluated post-June 2024 across 1,000 items). Across five difficulty-index bins, within-bin Mann–Whitney U tests evaluate whether MMLU-Pro's expert curation achieved superior item discrimination over the original benchmark.

| Difficulty Bin $p_i$ | Dataset | Bin Size | Mean Discrimination | $p$-value (Mann–Whitney U) | Validity Assessment |
|---|---|---|---|---|---|
| $(0.0, 0.2)$ (Hardest) | MMLU<br/>MMLU-Pro | 144<br/>86 | -0.0174<br/>**0.0615** | $2.48 \times 10^{-3}$ | MMLU exhibits negative discrimination (noise-dominated); MMLU-Pro significantly rectifies this defect |
| $[0.2, 0.4)$ (Hard) | MMLU<br/>MMLU-Pro | 172<br/>86 | 0.1444<br/>**0.2933** | $3.43 \times 10^{-6}$ | MMLU-Pro achieves substantially higher discrimination in separating capable models |
| $[0.4, 0.6)$ (Moderate) | MMLU<br/>MMLU-Pro | 175<br/>152 | 0.4161<br/>**0.4708** | $3.33 \times 10^{-1}$ | No statistically significant difference; standard multiple-choice discrimination baseline |
| $[0.6, 0.8)$ (Easy) | MMLU<br/>MMLU-Pro | 74<br/>281 | 0.4605<br/>**0.5876** | $7.16 \times 10^{-13}$ | MMLU-Pro exhibits strong discrimination, but massive item concentration signals incoming saturation |
| $[0.8, 1.0)$ (Easiest) | MMLU<br/>MMLU-Pro | 2<br/>373 | 0.3803<br/>**0.4967** | $1.18 \times 10^{-1}$ | Only 2 MMLU items compared to 373 MMLU-Pro items, proving that contemporary models have largely solved this subset |

### Ablation Study
To verify the stability of CTT item difficulty and discrimination metrics against model population sampling variations, the model sample was expanded from 72 to 122 models (covering 17 developers). Sensitivity was tested via 1,000 bootstrap resamples and a Leave-One-Developer-Out (LODO) exclusion protocol.

| Evaluation Setting / Ablation | Excluded Model Count | Difficulty Corr. | Discrimination Corr. | Mean SE | 90% CI Width |
|---|---|---|---|---|---|
| Bootstrap (72 models drawn w/ replacement × 1,000) | 0 (Random sampling) | 0.9916 | 0.9732 | 0.0523 / 0.0691 | 0.1714 / 0.2295 |
| LODO Overall Mean (17 developers iteratively excluded) | Rotating exclusion | 0.9988 | 0.9973 | 0.0718 / 0.0646 | 0.2361 / 0.2127 |
| Exclude Qwen Family | 27 | 0.9951 | 0.9899 | Jackknife summary | Highly stable against dominant provider removal |
| Exclude OpenAI Family | 21 | 0.9936 | 0.9882 | Jackknife summary | Highly stable against proprietary frontier removal |
| Exclude Google Family | 19 | 0.9976 | 0.9924 | Jackknife summary | Minimal shift relative to full-pool estimates |
| Exclude Anthropic Family | 10 | 0.9980 | 0.9952 | Jackknife summary | Minimal shift relative to full-pool estimates |
| Exclude Meta Family | 8 | 0.9993 | 0.9976 | Jackknife summary | Preserves near-perfect ranking fidelity |

### Key Findings
- **Empirical Detection of Benchmark Saturation**: Despite MMLU-Pro's design goal to elevate reasoning complexity, 373 out of 1,000 items fell into the highest difficulty index bracket ($p_i \ge 0.8$) for models evaluated post-June 2024, empirically confirming benchmark saturation and emphasizing the urgency of dynamic item updating.
- **Pinpointing Defective Items via Discrimination Inversion**: CTT discrimination metrics successfully flagged items with near-zero or negative values (e.g., MMLU items #55 and #374), where top-tier models failed more frequently than lower-performing models, isolating misleading distractors and miskeyed ground-truth answers.
- **Uncovering Construct Misalignment in Deductive Benchmarks**: In bAbI Task 15, SVD-based factor clustering demonstrated that item groupings were strictly determined by the target entity in the answer key (e.g., sheep, mouse, cat, wolf) rather than formal property-inheritance logic, revealing that models exploited common-sense priors rather than deductive validity.
- **Resilience to Model Lineage Dependencies**: Jackknife and bootstrap analyses confirmed that item rankings remained exceptionally stable (Pearson $r > 0.988$) even when an entire developer cohort representing 22% of the test pool (Qwen) was eliminated.

## Highlights & Insights
- **Psychometric Grounding for LLM Evaluation**: By transplanting Classical Test Theory and Item Factor Analysis into foundation model evaluation, the work upgrades benchmarking from an empirical scoring race to an auditable measurement science.
- **Context-Faithful Schema Decoupling**: OpenEval's explicit separation of raw item prompts from runtime adaptations and execution parameters prevents prompt-engineering variations from corrupting downstream comparability.
- **Reframing Open Data as an Anti-Contamination Tool**: Rather than viewing data releases as a contamination vector, the paper shows that item-level transparency provides the forensic data required to audit decontamination claims and detect unauthorized pre-training leakage.

## Limitations & Future Work
- **Unverified Sample Independence Assumptions**: Psychometric estimators traditionally assume independent observations, whereas modern language models share web crawl data, open-weight ancestor checkpoints, and shared architectural backbones, introducing inter-model dependencies that warrant network-adjusted measurement models.
- **Heuristic Factor Interpretation**: Interpreting IFA factor loadings relies partially on LLM-assisted semantic summarization followed by manual curation, which remains exploratory and potentially susceptible to subjective framing.
- **Generalization to Open-Ended Agentic Workflows**: While the schema accommodates external tool traces, defining discrete, standardized "items" remains non-trivial for multi-turn, goal-directed autonomous agents operating in dynamic non-deterministic environments.

## Related Work & Insights
- **vs HELM (Liang et al., 2023) & Open LLM (Fourrier et al., 2024)**: Existing benchmark repositories focus primarily on tracking leaderboard scores across diverse tasks; OpenEval establishes an item-centric repository preserving full prompt adaptations, multi-metric evaluations, and raw response strings to enable fine-grained psychometric auditing.
- **vs MMLU-Pro (Wang et al., 2024)**: MMLU-Pro improved on MMLU through distractor expansion and expert curation; this paper provides the quantitative psychometric tools to demonstrate that despite expert review, benchmark saturation and negative-discrimination items persist.
- **vs Decontamination Studies (Zhang et al., 2025; Xu et al., 2025a)**: While previous contamination research relies on surface $n$-gram overlap or loss discrepancy heuristics, standardized item-level releases enable behavioral anomaly detection across difficulty curves to detect subtle data leakage.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a compelling position paper and operational data standard for item-level AI evaluation science.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Backed by 10.7M+ responses from 444 models with rigorous bootstrap and jackknife sensitivity analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously argued, seamlessly connecting classical psychometric principles with modern foundation model challenges.
- Value: ⭐⭐⭐⭐⭐ Critical roadmap for diagnosing benchmark saturation, unmasking construct misalignment, and standardizing evaluation infrastructure.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Can We Trust Item Response Theory for AI Evaluation?](can_we_trust_item_response_theory_for_ai_evaluation.md)
- [\[ICLR 2026\] AirQA: A Comprehensive QA Dataset for AI Research with Instance-Level Evaluation](../../ICLR2026/llm_evaluation/airqa_a_comprehensive_qa_dataset_for_ai_research_with_instance-level_evaluation.md)
- [\[ICML 2026\] From Human-Level AI Tales to AI Leveling Human Scales](../../ICML2026/llm_evaluation/from_human-level_ai_tales_to_ai_leveling_human_scales.md)
- [\[NeurIPS 2026\] Evaluation Cards: An Interpretive Layer for AI Evaluation Reporting](evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting.md)
- [\[ICML 2026\] Nonparametric LLM Evaluation from Preference Data](../../ICML2026/llm_evaluation/nonparametric_llm_evaluation_from_preference_data.md)

</div>

<!-- RELATED:END -->
