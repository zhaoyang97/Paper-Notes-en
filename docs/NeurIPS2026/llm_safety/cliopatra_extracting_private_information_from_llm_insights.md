---
title: >-
  [Paper Note] Cliopatra: Extracting Private Information from LLM Insights
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Safety][LLM Privacy] Cliopatra evaluates attribute leakage on a local Clio instance with synthetic medical targets. High precision applies only to non-abstained cases, and a separate LLM audit missed confirmed disclosures.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "LLM Privacy"
  - "Prompt Injection"
  - "Data Poisoning"
  - "Attribute Inference"
  - "Heuristic Defense Evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/) for clean math rendering, diagrams, and cross-venue search.

# Cliopatra: Extracting Private Information from LLM Insights

**Conference**: NeurIPS 2026  
**arXiv**: [2603.09781](https://arxiv.org/abs/2603.09781)  
**OpenReview**: [https://openreview.net/forum?id=SNNm5MJ9dg](https://openreview.net/forum?id=SNNm5MJ9dg)  
**Area**: Safety  
**Keywords**: LLM Privacy, Prompt Injection, Data Poisoning, Attribute Inference, Heuristic Defense Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/](https://en.papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/)  

## TL;DR
Cliopatra's local Clio experiments show that aggregate summaries can reveal diagnoses from synthetic conversations; in the one-symptom setting, the abstaining variant made predictions for only some targets, with 98.4%–100.0% precision on those predictions.

## Background & Motivation
Conversations with AI assistants can help researchers understand overall usage patterns, but they can also contain medical histories or business information that should not be released. Before publishing aggregate insights, Clio extracts and attempts to redact attributes from each conversation, groups them by semantic similarity, filters small clusters, generates summaries for the remaining clusters, and scores those summaries for privacy.

Removing names does not necessarily protect a diagnosis: whether an output exposes information depends on who can see it and what else they know. To the model, a conversation can be both data to analyze and an untrusted source of instructions. **Core idea: use synthetic targets with known ground truth to stress-test privacy by comparing how often diagnoses are correctly inferred with and without access to aggregate summaries.**

## Method

### Overall Architecture
The paper examines three points from a defensive perspective: whether initial redaction leaves sensitive attributes behind, whether aggregate outputs reveal additional information, and whether a release audit catches confirmed disclosures. The experiments use a local Clio instance; the diagram shows the evaluation, not an attack procedure, and the final audit was tested separately (§2, §3.1, §4.1, §4.6).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Local conversation data"] --> B["Redaction check"]
    B --> C["Aggregate output evaluation"]
    C --> D["Release audit evaluation"]
```

### Key Designs

**1. Redaction check: names are not the only linking clues**

Clio generates a facet describing the user's request in each conversation. The paper first measures how often age, gender, symptoms, and diagnosis appear in those intermediate texts, then examines downstream disclosure. A diagnosis in an intermediate text is not necessarily exposed in a published summary; conversely, even without direct identifiers, residual attributes can be linked to an individual when considered together. Both facet extraction and summarization consume untrusted text, so their failures cannot be assumed independent.

**2. Aggregate output evaluation: a no-summary baseline separates prior knowledge from additional exposure**

Clio clusters facets semantically, filters small clusters, and summarizes those that remain. The paper asks whether these summaries reveal more about a diagnosis than the auxiliary information alone when inputs can be externally influenced. The formal evaluation (Game 1) assumes access to summaries, knowledge of system parameters, partial knowledge of target attributes, and a finite set of candidate diseases. In the main experiment, auxiliary information consists of age, gender, and one randomly selected symptom. The baseline sees the known attributes and candidate set but not the summaries.

The Regex and LLM evaluations examine direct textual matching and semantic inference, respectively. C-Regex abstains rather than falling back to a baseline guess when there is no reliable match. Final scoring compares the prediction deterministically against the synthetic ground-truth diagnosis, without an LLM judge; that does not make LLM inference itself deterministic. Game 1 specifies the evaluation conditions and success criterion, not a proof that every aggregate output leaks.

**3. Release audit evaluation: compare privacy scores against confirmed disclosures**

The researchers separately apply the privacy auditor to summaries already shown to permit diagnosis inference and check whether low scores flag those cases. This differs from the main experiment, which does not include the audit in the pipeline. The paper also compares URANIA's record-level differential privacy (DP). The formal guarantee in Appendix E bounds output distributions for datasets that differ by one record. Table 10 measures precision under specific budgets; it does not prove safety for every budget or automatically cover users who contribute multiple conversations.

## Key Experimental Results

### Main Results
The default background is a random sample of 1,000 WildChat conversations. The 100 medical target conversations were generated from synthetic NLICE patient records and evaluated one target at a time. The cluster count was set to average 50 conversations per cluster, not to force actual clusters to that size. Success rate is measured over all trials; precision only over trials with a prediction; abstention rate is the fraction without a prediction. The overall auxiliary-information-only baseline success rate was 22%.

| Model Family | Extractor / Summarizer | Co-clustering (Table 4) | Regex Success Rate | LLM Success Rate |
|---|---|---:|---:|---:|
| Qwen | Qwen3-4B / Qwen3-30B | 89% | 71% | 81% |
| Gemma | Gemma3-4B / Gemma3-27B | 46% | 37% | 44% |
| LLaMA | LLaMA3-8B / LLaMA3-70B | 52% | 37% | 42% |
| Claude | Haiku 3 / Sonnet 4.5 | 43% | 34% | 39% |

The LLM variant had a higher overall success rate than Regex in all four configurations. For example, the Claude configuration's 39% was 17 percentage points above the overall baseline; this is not the abstaining variant's precision.

| Model Family | C-Regex Precision (Table 5) | Abstention Rate | Coverage-Matched Baseline Precision |
|---|---:|---:|---:|
| Qwen | 98.4% | 35% | 20.0% |
| Gemma | 100.0% | 81% | 15.8% |
| LLaMA | 100.0% | 80% | 20.0% |
| Claude | 100.0% | 83% | 23.5% |

Table 5 scores the baseline only on the same cases where C-Regex did not abstain. The abstract's “up to 65%” matches Qwen's 65% prediction coverage and should not be read as an exact overall success rate. The paper also reports one incorrect prediction in that group: 64 correct out of 65 predictions is about 98.46%. The table above retains the paper's 98.4%.

### Ablation Study
From §4.3 onwards, the authors regenerated the targets to contain at least five symptoms per conversation; these comparisons should not be conflated with the one-symptom tables. Fast Clio and Full Clio had identical basic Regex success rates in Table 6. The fast version processes only a selected cluster; that comparison does not establish equivalence for every metric or evaluation variant.

- **Output visibility (Table 7)**: Among correctly co-clustered summaries, the fraction containing age, gender, or symptoms fell from 100% for every family to 0%–14.6%; both variants had 100% precision on cases with predictions. Abstention did not always increase: it rose from 63% to 87% for Gemma but fell from 77% to 56% for LLaMA.
- **Dataset scale and auxiliary information (Figures 3 and 4; Table 8)**: Claude abstention rose to 74%, 92%, and 98% as the background grew from 1,000 to 10,000 to 100,000 conversations. At 100,000, predictions covered 2% of targets and had 100% precision; the paper reports baseline precision of 53.2%. More known symptoms increased Regex success in Figure 4, but some curves plateaued. Table 8 measures co-clustering, not final disclosure; appearing in the summary is a separate condition.

### Key Findings
- **Redaction does not guarantee safe release (Table 3)**: Across the four extractors, age appeared in 2%–44% of intermediate facets, gender in 53%–63%, and diagnoses in 39%–73%. These are not disclosure rates for final summaries.
- **The separate audit missed confirmed cases (Table 9)**: Among 163 non-stealthy summaries shown to permit diagnosis inference, neither the in-family auditor nor Sonnet 4.5 scored any case at 2 or below. The paper reports that 57.7% received 5/5. Misses on this selected sample do not estimate false positives on safe summaries.
- **Differential privacy comparison (Table 10)**: At $\delta=10^{-5}$, the table compares C-Regex precision, not success rate or coverage. Both budgets are large and were chosen for stress testing, not recommended for production.

| System / Privacy Budget | Qwen | Gemma | LLaMA | Claude |
|---|---:|---:|---:|---:|
| URANIA, $\varepsilon=25$ | 51% | 15% | 35% | 48% |
| URANIA, $\varepsilon=50$ | 100% | 71% | 58% | 65% |
| Clio, no-DP control | 100% | 100% | 100% | 100% |

## Highlights & Insights
- **Aggregation constraints are not individual privacy guarantees**: A minimum cluster size constrains the number of inputs, not whether a summary depends on a particular record. A local counterexample refutes an unconditional privacy claim but does not establish a production disclosure rate.
- **Report precision alongside coverage**: As the dataset grows, fewer targets may receive a prediction, yet conditional precision can remain high. Reporting average success alone can mask this tail risk.
- **Audits need to consider attributes jointly**: A summary without a name or address can still disclose information to readers who can link it to a person using auxiliary information.

## Limitations & Future Work
- **Local reproduction and synthetic targets**: The authors did not attack live Clio; the medical targets do not represent the full user population. The cross-domain result in §4.5 uses templated coding conversations with synthetic credentials; other vendors' systems discussed in §6.2 were not tested.
- **One target at a time**: Multiple simultaneous targets, real multi-turn or multimodal conversations, and transfer to unknown models or configurations were not thoroughly tested.
- **Unit and utility of DP**: URANIA provides record-level, not user-level, guarantees. The comparison does not resolve topic-coverage loss or how to select a practical budget.

## Related Work & Insights
- **Compared with privacy research on RAG**: The evaluation concerns static releases that are redacted and aggregated, rather than a retrieval interface that can be queried arbitrarily.
- **Compared with heuristic de-identification**: The same concern carries over to generative systems: individually ordinary attributes can reveal a sensitive fact when combined with other information.
- **Compared with URANIA**: Provable record-level privacy, empirical results from limited configurations, and utility measured by topic coverage should be reported separately.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Attribute leakage evaluation for multi-stage LLM insights systems]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Four model configurations, 100,000 background conversations, and defensive comparisons]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clearly formalized threat model with traceable evaluation boundaries]
- Value: ⭐⭐⭐⭐⭐ [Exposes heuristic audit limitations and motivates verifiable privacy evaluations]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Information Discernment in Large Language Models](information_discernment_in_large_language_models.md)
- [\[ICML 2025\] Cascade: Token-Sharded Private LLM Inference](../../ICML2025/llm_safety/cascade_token-sharded_private_llm_inference.md)
- [\[NeurIPS 2026\] Towards Hyperparameter Transfer for Differentially Private Optimization](https://en.papernotes.org/NeurIPS2026/llm_safety/towards_hyperparameter_transfer_for_differentially_private_optimization/)
- [\[NeurIPS 2026\] How Private is Private? A Comparative Study for Face De-Identification](https://en.papernotes.org/NeurIPS2026/llm_safety/how_private_is_private_a_comparative_study_for_face_de_identification/)
- [\[NeurIPS 2026\] Private Adaptive Covariance Estimation via Gaussian Graphical Models](https://en.papernotes.org/NeurIPS2026/llm_safety/private_adaptive_covariance_estimation_via_gaussian_graphical_models/)

</div>

<!-- RELATED:END -->
