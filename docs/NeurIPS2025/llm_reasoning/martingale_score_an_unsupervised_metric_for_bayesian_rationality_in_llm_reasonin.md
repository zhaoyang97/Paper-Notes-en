---
title: >-
  [Paper Note] Martingale Score: An Unsupervised Metric for Bayesian Rationality in LLM Reasoning
description: >-
  [NeurIPS 2025][Reasoning][Martingale Score] This paper proposes the Martingale Score as an unsupervised metric that quantifies belief entrenchment in LLM reasoning processes based on the martingale property from Bayesian statistics. The study finds that belief entrenchment is pervasive across models and domains, and is significantly correlated with degraded accuracy.
tags:
  - "NeurIPS 2025"
  - "Reasoning"
  - "Martingale Score"
  - "belief entrenchment"
  - "Bayesian rationality"
  - "LLM reasoning"
  - "unsupervised evaluation"
date: 2026-05-08
content_hash: 264282e07abcac0f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/llm_reasoning/martingale_score_an_unsupervised_metric_for_bayesian_rationality_in_llm_reasonin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/llm_reasoning/martingale_score_an_unsupervised_metric_for_bayesian_rationality_in_llm_reasonin/) for clean math rendering, diagrams, and cross-venue search.

# Martingale Score: An Unsupervised Metric for Bayesian Rationality in LLM Reasoning

**Conference**: NeurIPS 2025
**arXiv**: [2512.02914](https://arxiv.org/abs/2512.02914)  
**Code**: None  
**Area**: LLM Reasoning Evaluation / Time Series
**Keywords**: Martingale Score, belief entrenchment, Bayesian rationality, LLM reasoning, unsupervised evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2025/llm_reasoning/martingale_score_an_unsupervised_metric_for_bayesian_rationality_in_llm_reasonin/](https://en.papernotes.org/NeurIPS2025/llm_reasoning/martingale_score_an_unsupervised_metric_for_bayesian_rationality_in_llm_reasonin/)  

## TL;DR

This paper proposes the Martingale Score as an unsupervised metric that quantifies belief entrenchment in LLM reasoning processes based on the martingale property from Bayesian statistics. The study finds that belief entrenchment is pervasive across models and domains, and is significantly correlated with degraded accuracy.

## Background & Motivation

**Background**: LLM reasoning techniques (CoT, reinforced reasoning, etc.) are advancing rapidly, yet whether reasoning processes genuinely "seek truth" remains unclear.

**Limitations of Prior Work**: Existing evaluation methods are primarily outcome-based and cannot assess the quality of the reasoning process itself; they are also inapplicable in open-ended domains lacking ground truth, such as value judgments and academic peer review.

**Key Challenge**: LLM reasoning may exhibit "belief entrenchment"—systematically biasing belief updates toward prior views rather than new evidence—yet it is difficult to distinguish rational updating from bias in individual cases.

**Goal**: To propose a ground-truth-free, domain-agnostic metric for evaluating the quality of reasoning processes.

**Key Insight**: The martingale property in Bayesian statistics states that the direction of rational belief updates should not be predictable from the prior.

**Core Idea**: If a model's belief updates can be reliably predicted from its prior beliefs, the martingale property is violated, indicating the presence of belief entrenchment.

## Method

### Overall Architecture

The LLM reasoning process is modeled as a belief-updating procedure: the output at the start of reasoning is treated as the "prior belief" $b_{\text{prior}}$, and the output after reasoning as the "posterior belief" $b_{\text{posterior}}$. Regression analysis is then used to test whether the belief update $\Delta b$ is predictable from $b_{\text{prior}}$.

### Key Designs

1. **Definition of Martingale Score**:

    - **Function**: Quantifies the strength of the linear relationship between belief updates and prior beliefs.
    - **Design Motivation**: The martingale property requires $E[\Delta b | b_{\text{prior}} = p] = 0$, meaning the direction of belief updates must not be predictable from the prior.
    - **Mechanism**: The regression $\Delta b = \beta_1 \cdot b_{\text{prior}} + \beta_0 + \epsilon$ is estimated, and the Martingale Score is defined as $M = \hat{\beta}_1$:
    $$M = \hat{\beta}_1 = \frac{\sum_{i=1}^{n}(\Delta b_i - \overline{\Delta b})(b_{\text{prior},i} - \overline{b_{\text{prior}}})}{\sum_{i=1}^{n}(b_{\text{prior},i} - \overline{b_{\text{prior}}})^2}$$
    - **Novelty**: The linear coefficient is preferred over $R^2$ (to avoid confounding factors) or logistic regression (which ignores update magnitude), yielding a simple yet empirically reliable metric.

2. **Theoretical Grounding (Proposition 1)**:

    - **Function**: Establishes that the Martingale Score is a statistically principled measure of martingale property violations.
    - **Design Motivation**: Ensures the statistical rigor of the proposed metric.
    - **Mechanism**: It is proven that if the martingale property holds, the population coefficient $\beta_1 = 0$, and the OLS estimator $\hat{\beta}_1$ is an unbiased and consistent estimator of $\beta_1$.
    - **Key Implication**: $E(M) = 0$ and $M \xrightarrow{p} 0$ as sample size grows.

3. **LLM-as-Judge Belief Extraction**:

    - **Function**: Extracts "expressed belief" scores $b \in [0,1]$ from LLM outputs.
    - **Design Motivation**: LLM internal confidence calibration is poor; expressed beliefs better reflect what users actually perceive.
    - **Mechanism**: An independent judge model (e.g., GPT-4o) evaluates reasoning steps and assigns belief scores.
    - **Validation**: High agreement is observed across multiple judge models and between human and LLM judges (Pearson $r$ up to 0.88).

### Experimental Domain Design

Three domains are selected to satisfy: (1) non-memorizable, (2) containing new evidence capable of shifting beliefs, and (3) possessing post-hoc verifiable ground truth:
- **Forecasting**: Prediction questions from Metaculus/Polymarket.
- **Value Judgment (r/ChangeMyView)**: Opinion debates on Reddit.
- **Academic Peer Review (OpenReview)**: Acceptance decisions for ICLR papers.

## Key Experimental Results

### Main Results

Martingale Scores under CoT reasoning across models and domains (positive values indicate belief entrenchment):

| Model | Forecasting (CoT) | ChangeMyView (CoT) | OpenReview (CoT) |
|------|-------------------|---------------------|-------------------|
| GPT-4o (No Prompt) | +0.0018 | +0.0671* | +0.0734* |
| DeepSeek R1 (No Prompt) | +0.0207* | +0.0502* | +0.0676* |
| DeepSeek V3 (No Prompt) | +0.0335* | +0.1155* | +0.1028* |
| Gemini 2.0 Flash (No Prompt) | +0.0764* | +0.1209* | +0.1012* |
| Llama 4 Scout (No Prompt) | +0.0350* | +0.1420* | +0.0890* |
| Llama 4 Maverick (No Prompt) | +0.0178* | +0.1038* | +0.0823* |

*Denotes $p < 0.05$ significance. Under CoT, 51 out of 54 experimental conditions yield positive scores.

### Relationship Between Belief Entrenchment and Accuracy

- The absolute value of the Martingale Score is positively correlated with the Brier Score: stronger belief entrenchment corresponds to lower forecasting accuracy.
- This relationship remains significant after controlling for confounding factors (domain, reasoning method, model, prompt).
- At a Martingale Score of 0.04, predictive performance already falls below random chance.

### Ablation Study

| Condition | Mean Martingale Score (95% CI) |
|---------|-------------------------------|
| Prior-conforming prompt | 0.082 ± 0.018 |
| No system prompt | 0.075 ± 0.014 |
| Critical thinking prompt | 0.072 ± 0.018 |

### Key Findings

- Belief entrenchment is pervasive across **all models, all domains, and all prompt types**.
- The value judgment domain (r/ChangeMyView) exhibits the most severe entrenchment, while the forecasting domain shows the least.
- Even with "critical thinking" prompts, belief entrenchment remains significant, ruling out prompt-induced artifacts.
- Debate-based reasoning partially mitigates entrenchment in some settings, but results are inconsistent.

## Highlights & Insights

- **Highly innovative theoretical framework**: Introducing the Bayesian martingale property into LLM reasoning evaluation establishes a mathematically grounded metric for reasoning process quality.
- **Unsupervised and domain-agnostic**: The Martingale Score requires no ground truth and is applicable to open-ended problems.
- **Bridging process and outcome**: It fills the gap left by outcome-based evaluation and reveals how reasoning processes affect final accuracy.
- **Thorough validation of judge consistency**: Cross-LLM and human–LLM agreement are rigorously verified.

## Limitations & Future Work

- The correlation between the Martingale Score and the Brier Score could not be established in the OpenReview domain, possibly due to ground truth quality issues.
- The degree of entrenchment in reinforced reasoning (e.g., DeepSeek R1's deep reasoning mode) has not been systematically studied.
- The analysis is restricted to belief updates within the internal reasoning process and does not address external evidence retrieval scenarios.
- The metric relies on LLM judges for belief extraction, introducing an indirect measurement step.

## Related Work & Insights

- The work is deeply connected to confirmation bias theory in **cognitive bias research**; belief entrenchment can be viewed as its operational definition.
- The framework can be extended into a unified paradigm for evaluating other LLM behavioral issues such as **sycophancy** and **herd conformity**.
- A promising future direction is using the Martingale Score as a training objective for debiasing.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ — First application of the martingale property to LLM reasoning evaluation; the theoretical framework is highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐ — Covers 6 models × 3 domains × 3 prompt types × 2 reasoning methods comprehensively; reinforced reasoning is notably absent.
- Writing Quality: ⭐⭐⭐⭐⭐ — Logic is clear, theoretical derivations are rigorous, and figures are intuitive.
- Value: ⭐⭐⭐⭐⭐ — Introduces a broadly applicable tool for evaluating reasoning processes, with significant implications for AI safety and trustworthy AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] First SFT, Second RL, Third UPT: Continual Improving Multi-Modal LLM Reasoning via Unsupervised Post-Training](first_sft_second_rl_third_upt_continual_improving_multi-modal_llm_reasoning_via_.md)
- [\[ICLR 2026\] Sample Lottery: Unsupervised Discovery of Critical Instances for LLM Reasoning](../../ICLR2026/llm_reasoning/sample_lottery_unsupervised_discovery_of_critical_instances_for_llm_reasoning.md)
- [\[AAAI 2026\] In-Token Rationality Optimization: Towards Accurate and Concise LLM Reasoning via Self-Feedback](../../AAAI2026/llm_reasoning/in-token_rationality_optimization_towards_accurate_and_concise_llm_reasoning_via.md)
- [\[ICCV 2025\] Unsupervised Visual Chain-of-Thought Reasoning via Preference Optimization](../../ICCV2025/llm_reasoning/unsupervised_visual_chain-of-thought_reasoning_via_preference_optimization.md)
- [\[NeurIPS 2025\] A Theoretical Study on Bridging Internal Probability and Self-Consistency for LLM Reasoning](a_theoretical_study_on_bridging_internal_probability_and_sel.md)

</div>

<!-- RELATED:END -->
