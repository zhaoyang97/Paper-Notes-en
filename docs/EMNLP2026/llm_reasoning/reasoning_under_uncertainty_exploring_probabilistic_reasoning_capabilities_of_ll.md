---
date: 2026-11-06
content_hash: becdd8da4357e1ee
description: >-
  [EMNLP 2026][LLM Reasoning][Probabilistic Reasoning] This paper establishes a comprehensive benchmark evaluating large language models on discrete joint and conditional distributions across mode identification, maximum likelihood estimation, and sample generation, revealing substantial performance drops in conditional queries, mechanistic suppression in final transformer layers, and non-independent frequency-matching heuristics.
tags:
  - EMNLP 2026
  - LLM Reasoning
  - Probabilistic Reasoning
  - Uncertainty
  - Joint Distribution
  - Conditional Distribution
  - LLM Evaluation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/reasoning_under_uncertainty_exploring_probabilistic_reasoning_capabilities_of_ll/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/reasoning_under_uncertainty_exploring_probabilistic_reasoning_capabilities_of_ll/) for clean math rendering, diagrams, and cross-venue search.

# Reasoning Under Uncertainty: Exploring Probabilistic Reasoning Capabilities of LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.37/)  
**Area**: LLM Reasoning  
**Keywords**: Probabilistic Reasoning, Uncertainty, Joint Distribution, Conditional Distribution, LLM Evaluation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/reasoning_under_uncertainty_exploring_probabilistic_reasoning_capabilities_of_ll/](https://en.papernotes.org/EMNLP2026/llm_reasoning/reasoning_under_uncertainty_exploring_probabilistic_reasoning_capabilities_of_ll/)  

## TL;DR

This paper establishes a comprehensive benchmark evaluating large language models on discrete joint and conditional distributions across mode identification, maximum likelihood estimation, and sample generation, revealing substantial performance drops in conditional queries, mechanistic suppression in final transformer layers, and non-independent frequency-matching heuristics.

## Background & Motivation

Large language models (LLMs) have achieved remarkable performance across diverse reasoning benchmarks, spanning mathematical derivation, symbolic logic, and code generation. However, reasoning under uncertainty remains a profound bottleneck, particularly for high-stakes decision-making, statistical modeling, and forecasting where probabilistic comprehension is paramount. Previous evaluations of probabilistic reasoning in LLMs have largely operated under simplified conditions—focusing on single random variables, binary outcomes, or stylized Bayesian networks where prior and conditional parameters are explicitly supplied directly in the prompt, effectively reducing the challenge to basic arithmetic calculation.

In contrast, real-world statistical learning requires agents to reason over multi-valued joint outcome spaces composed of multiple discrete factors without direct access to ground-truth distribution parameters. In such realistic settings, models are provided only with finite observational data or frequency counts and must infer the underlying joint distribution, perform marginalization over nuisance factors, and condition on observed evidence. Such calculations place heavy demands on numerical precision, multi-step algebraic manipulation, and distributional fidelity that standard autoregressive architectures are not intrinsically calibrated to handle.

To systematically address this evaluation gap, this work introduces the first comprehensive benchmark probing LLMs on discrete joint and conditional probability distributions over multiple random variables with multi-valued outcomes, relying strictly on empirical observations rather than explicit parameters. **Core idea: evaluate LLMs across three complementary operational tiers—Mode Identification, Maximum Likelihood Estimation (MLE), and Sample Generation—under both joint and conditional distributions, uncovering that models exhibit severe performance drops under conditioning due to internal representation suppression and violate sample independence through deterministic frequency-matching heuristics.**

## Method

### Overall Architecture

The evaluation framework formalizes discrete probabilistic reasoning over a tuple of $N$ categorical random variables $X = (X_1, X_2, \dots, X_N)$, where each $X_i$ takes values from a finite discrete label set $L_i$. The joint outcome space is defined by the Cartesian product $L = L_1 \times L_2 \times \dots \times L_N$, yielding a total space size $|L| = \prod_{i=1}^N |L_i|$. A set of $K = 5|L|$ independent observations $\mathcal{O} = \{x^{(1)}, \dots, x^{(K)}\}$ sampled from the true joint distribution is provided in the prompt context either as explicit frequency counts or as raw sample sequences. Prompts enforce strict output formatting instructions and prohibit code generation.

The benchmark spans three progressive core tasks evaluated across both joint and conditional configurations:
1. **Mode Identification**: tests the model's ability to locate the dominant global pattern or the most likely outcome under evidence;
2. **Maximum Likelihood Estimation (MLE)**: requires the model to estimate full empirical probability distributions, quantified via Total Variation Distance (TVD);
3. **Sample Generation**: tasks the model with generating $K' = 7|L|$ samples, evaluating generative distribution approximation and testing statistical sample independence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Random Variables & Observations<br/>X=(X1,...,XN), Observation Set O (Frequencies or Raw Samples)"] --> B["Mode Identification<br/>Joint mode argmax search vs Conditional evidence filtering"]
    A --> C["Maximum Likelihood Estimation MLE<br/>Joint distribution TVD vs Conditional probability P(Xq|Xc=xc)"]
    A --> D["Sample Generation<br/>Generate 7|L| samples to match true distribution & test i.i.d. validity"]
    B --> E["Mechanistic & Robustness Diagnostics<br/>Layer-wise logit projection, serial correlation analysis, notation shifts & code interpreter"]
    C --> E
    D --> E
```

### Key Designs

**1. Mode Identification: Joint Global Search vs. Conditional Marginalization**

Mode identification assesses whether models can identify the outcome carrying the highest probability mass. In the joint mode task (`joint-mode`), the model directly identifies the most frequent outcome tuple across the joint space:

$$\hat{x}_{\text{mode}} = \arg\max_{x \in L} \frac{1}{K} \sum_{k=1}^K \mathbb{I}[x^{(k)} = x]$$

In the conditional mode task (`cond-mode`), an evidence variable $X_c$ is fixed to an observed value $x_c$, and the model must find the mode of query variable $X_q$:

$$\hat{x}_q = \arg\max_{x_q \in L_q} \hat{p}(X_q = x_q \mid X_c = x_c)$$

This conditional variant requires models to filter observations satisfying the condition and implicitly marginalize over all remaining unconditioned variables. Task performance is measured by exact match Accuracy; minor formatting deviations from smaller models are resolved using a validated Llama3.3-70B judge model.

**2. Maximum Likelihood Estimation: Complete Distribution Recovery via TVD**

To probe whether models can recover entire probability measures rather than just extreme points, the MLE tasks require estimating full probability masses. In `joint-MLE`, models output estimated probabilities $\hat{p}(X = x)$ for all $x \in L$. In `cond-MLE`, models output $\hat{p}(X_q = x_q \mid X_c = x_c)$ for all $x_q \in L_q$.

Accuracy is measured using Total Variation Distance (TVD) between the model's predicted distribution $\hat{p}$ and the true empirical distribution $p$:

$$\text{TVD}(p, \hat{p}) = \frac{1}{2} \sum_{x \in L} |p(X = x) - \hat{p}(X = x)|$$

$$\text{TVD}_{\text{cond}} = \frac{1}{2} \sum_{x_q \in L_q} |p(X_q = x_q \mid X_c = x_c) - \hat{p}(X_q = x_q \mid X_c = x_c)|$$

TVD ranges strictly within $[0, 1]$, where a value of 0 indicates perfect parameter estimation matching the underlying empirical frequencies.

**3. Sample Generation and Independence Testing: Exposing Autoregressive Heuristics**

To assess whether LLMs can act as probabilistic generative samplers without external random libraries, models are prompted to generate exactly $K' = 7|L|$ samples from either $P(X)$ or $P(X_q \mid X_c = x_c)$. The generated empirical distribution $q$ is compared against true distribution $p$ via TVD, benchmarked against a baseline derived from Python's standard pseudo-random sampling under equivalent sample size.

Crucially, the framework evaluates whether generated samples are mutually independent. Using the Durbin-Watson (DW) statistic to detect serial autocorrelation and Transition Matrix Entropy to measure sequence diversity, samples are classified as non-independent if $DW < 1.5$ or $DW > 2.5$, or if the entropy ratio falls below 0.8. This rigorously probes whether models truly sample stochastically or deploy deterministic quota-balancing heuristics.

**4. Mechanistic Probing and Robustness Perturbations: Logit Tracing to Context Fragility**

To diagnose why conditional tasks induce severe failure, the authors employ layer-wise logit analysis on open-weight models (Qwen2.5-7B), projecting hidden states at intermediate layers through the LM head to track the rank trajectory of the ground-truth answer token. Furthermore, two robustness setups are evaluated: (1) Label Sensitivity, testing invariance across ten semantic domains (e.g., computer science terms, foods, geographic entities) versus abstract symbols; and (2) Samples-in-Context, replacing pre-aggregated frequency tables with unordered raw sample lists to measure susceptibility to implicit counting and context length degradation.

## Key Experimental Results

### Main Results

Experiments evaluate models spanning 7B to 70B parameters: Llama3.1-8B, Qwen2.5-7B, DeepSeek-R1-Distill-Qwen-7B, Llama3.3-70B, GPT-4o-mini, and GPT-4.1-mini. Across outcome space sizes $|L| \in \{12, 27, 36, 54\}$, Table 1 and Table 2 demonstrate sharp divergence between joint and conditional performance.

| Model | joint-mode (\|L\|=12) | joint-mode (\|L\|=54) | cond-mode (\|L\|=12) | cond-mode (\|L\|=54) | joint-MLE (\|L\|=54, TVD) | cond-MLE (\|L\|=54, TVD) |
|---|---|---|---|---|---|---|
| Llama3.1-8B | 0.59 | 0.21 | 0.83 | 0.62 | 0.020 | 0.198 |
| Qwen2.5-7B | 0.93 | 0.65 | 0.69 | 0.60 | 0.006 | 0.177 |
| DeepSeek-R1-Distill-7B | 0.95 | 0.86 | 0.93 | 0.83 | 0.020 | 0.100 |
| Llama3.3-70B | 1.00 | 0.97 | 1.00 | 0.95 | 4e-04 | 0.084 |
| GPT-4o-mini | 0.99 | 0.80 | 0.99 | 0.88 | 1e-04 | 0.084 |
| GPT-4.1-mini | 1.00 | 0.96 | 1.00 | 1.00 | 1e-04 | 0.016 |

### Ablation Study & Robustness Analysis

To evaluate in-context adaptability, Table 3 compares zero-shot against one-shot prompting (providing one solved $|L|=12$ example) at $|L|=54$. In addition, Table 5 provides rigorous serial correlation and independence statistics for generated samples.

| Model | joint-mode (0-shot vs 1-shot) | cond-mode (0-shot vs 1-shot) | cond-MLE TVD (0-shot vs 1-shot) | Sample DW Statistic | Is Independent? |
|---|---|---|---|---|---|
| Llama3.1-8B | 0.21 $\rightarrow$ 0.88 | 0.62 $\rightarrow$ 0.93 | 0.198 $\rightarrow$ 0.082 | 0.118 | No (Severe Autocorrelation) |
| Qwen2.5-7B | 0.65 $\rightarrow$ 0.98 | 0.60 $\rightarrow$ 0.87 | 0.177 $\rightarrow$ 0.041 | 0.002 | No (Severe Autocorrelation) |
| DeepSeek-R1-Distill-7B | 0.86 $\rightarrow$ 0.90 | 0.83 $\rightarrow$ 0.95 | 0.100 $\rightarrow$ 0.090 | 0.002 | No (Severe Autocorrelation) |
| Llama3.3-70B | 0.97 $\rightarrow$ 1.00 | 0.95 $\rightarrow$ 1.00 | 0.084 $\rightarrow$ 0.004 | 0.153 | No (Severe Autocorrelation) |
| GPT-4o-mini | 0.80 $\rightarrow$ 1.00 | 0.88 $\rightarrow$ 1.00 | 0.084 $\rightarrow$ 0.003 | 0.636 | No (Severe Autocorrelation) |
| GPT-4.1-mini | 0.96 $\rightarrow$ 1.00 | 1.00 $\rightarrow$ 1.00 | 0.016 $\rightarrow$ 3e-04 | 0.149 | No (Severe Autocorrelation) |

### Key Findings

- **Asymmetry Between Joint and Conditional Reasoning**: Models achieve near-zero TVD on joint-MLE but degrade significantly on cond-MLE across all scales, indicating that filtering, marginal summing, and conditional normalization constitute major cognitive bottlenecks.
- **Dramatic One-Shot Efficacy**: While few-shot prompting typically yields 10–40% improvements on standard NLP benchmarks, providing a single simple solved demonstration reduces cond-MLE TVD by an average of 72% across all models, demonstrating that latent statistical procedures can be rapidly activated via minimal in-context guidance.
- **Internal Representation Suppression**: Layer-wise logit analysis reveals that while joint mode candidate tokens steadily consolidate toward top ranks by layer 28 (rank 4 for $|L|=12$), conditional mode candidate tokens stall or are actively suppressed in final layers (e.g., rank degrading from 2,135 at layer 24 to 67,084 at layer 28 in Qwen2.5-7B).
- **Violation of Sample Independence**: Durbin-Watson statistics across all models fall far below the independent threshold of 1.5 (ranging from 0.002 to 0.636). Models prioritize matching macro frequency proportions over random generation, adjusting subsequent outputs based on autoregressive history rather than performing independent draws.
- **Vulnerability to Implicit Counting**: In the raw-sample setting, accuracy plummets as context length expands (dropping by over 60% at $|L|=54$ for GPT-4.1-mini). However, equipping the model with a Python code interpreter fully restores accuracy to 97%, confirming that failures stem from long-context implicit counting rather than abstract problem formulation.

## Highlights & Insights

- **De-biasing Generative Sampling Assumptions**: By providing formal statistical proofs and DW tests, this work directly refutes the common assumption that instruction-tuned LLMs can be utilized as reliable, unbiased Monte Carlo samplers.
- **Mechanistic Grounding of Reasoning Failures**: The paper bridges high-level behavioral errors with internal representations, demonstrating via layer logit projections that conditional reasoning degradation is an active representational suppression occurring in the late transformer layers.
- **Standardized Multi-Tier Probabilistic Protocol**: The decoupling into Mode, MLE, and Sampling offers a modular, reproducible evaluation protocol for measuring progress in statistical reasoning under uncertainty.

## Limitations & Future Work

- **Bounded Discrete Outcome Space**: The maximum joint space evaluated is $|L|=54$, capped due to context window and attention degradation in smaller open models; real-world Bayesian networks frequently involve thousands of states.
- **Absence of Continuous Distributions**: The framework is restricted to discrete probability spaces, leaving continuous probability density estimation and hybrid distributions for future exploration.
- **External Dependency for Robust Counting**: While code interpreters mitigate counting failures, techniques to internalize robust statistical counting directly within model attention architectures remain an open challenge.

## Related Work & Insights

- **vs. Nafar et al. (2025)**: Evaluated natural language queries over explicit Bayesian networks with provided CPT parameters; this work evaluates non-parametric inference where distributions must be inferred purely from observations.
- **vs. Paruchuri et al. (2024)**: Focused on continuous single-variable distributions with explicit parameters; this work pioneers multi-variable discrete joint and conditional reasoning.
- **vs. Gu et al. (2024)**: Studied LLM behavioral simulation via distribution sampling; this work provides rigorous mathematical verification proving that such sampling violates statistical i.i.d. assumptions.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering non-parametric evaluation of discrete joint and conditional distributions in LLMs]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive multi-model benchmarking spanning TVD metrics, logit probing, DW serial correlation, semantic perturbations, and code execution]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formalization, compelling analytical narratives, and robust empirical insights]
- Value: ⭐⭐⭐⭐⭐ [Critical foundational study exposing core vulnerabilities in LLM probabilistic reasoning, statistical estimation, and Monte Carlo sampling]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] OpenEstimate: Evaluating LLMs on Reasoning Under Uncertainty with Real-World Data](../../ICLR2026/llm_reasoning/openestimate_evaluating_llms_on_reasoning_under_uncertainty_with_real-world_data.md)

</div>

<!-- RELATED:END -->
