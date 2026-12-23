---
title: >-
  [Paper Note] Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Agent][Hypothesis Testing] Introducing P-Bench and Fisher-R1, an open-weight agent trained via outcome-grounded RL with z-score p-value rewards whose 14B variant leads the reported baselines on Hard Strict pass@1 at 33.0%.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Hypothesis Testing
  - Statistical Inference
  - Reinforcement Learning
date: 2026-11-30
content_hash: 6fa37eee13d77f83
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/) for clean math rendering, diagrams, and cross-venue search.

# Fisher-R1: Training LLM Agents for Reliable Hypothesis Testing

**Conference**: NeurIPS 2026  
**arXiv**: [2608.07437](https://arxiv.org/abs/2608.07437)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Hypothesis Testing, Statistical Inference, Reinforcement Learning, Scientific Discovery  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/](https://en.papernotes.org/NeurIPS2026/llm_agent/fisher-r1_training_llm_agents_for_reliable_hypothesis_testing/)  

## TL;DR
This paper exposes the critical failure mode where frontier LLM agents execute runnable code yet make subtle inferential errors during hypothesis testing, introduces P-Bench with 425 expert-audited tasks, and trains Fisher-R1 using synthetic tasks and z-score outcome-grounded RL to score 33.0% on Hard Strict pass@1 with the 14B variant, ahead of the reported baselines on that metric but not on every metric.

## Background & Motivation
In empirical scientific research across medicine, economics, and genomics, drawing valid conclusions relies fundamentally on the rigorous execution of hypothesis testing. An investigator translates a scientific inquiry into a formal null hypothesis, inspects empirical data distributions and experimental designs, selects an appropriate statistical test, computes a test statistic and p-value, and reaches an inferential verdict. With the rapid maturation of code-generation and tool-use capabilities, LLM coding agents are increasingly deployed to automate this end-to-end empirical workflow. However, hypothesis testing is not merely syntactically valid code execution: if a statistical procedure violates data-generating assumptions, even an accurately computed p-value can produce a false discovery and mislead scientific inquiry.

Existing data analysis benchmarks predominantly focus on code executability, workflow completion, or exact-match answers to simple factual queries (such as reporting means or training ML predictors). Consequently, they overlook whether the selected statistical test is theoretically valid for the underlying data. Frontier models frequently encounter statistical traps: when presented with high-leverage outliers, severe skewness, or heteroskedasticity, models such as GPT-5.4 readily identify the anomalies yet fall back on naive linear regressions, generating clean, executable code alongside confident but completely invalid scientific claims.

Closing this gap requires high-quality, verified evaluation benchmarks and scalable training signals that can supervise statistical validity. Constructing such tasks from real published papers is challenging because reported analyses are selective, public data requires extensive cleaning, and statistical decisions are rarely packaged as machine-verifiable targets. **Core idea: introduce P-Bench, an expert-verified benchmark of 425 open-ended hypothesis-testing tasks on real scientific data, and train Fisher-R1, an open-weight agent optimized via synthetic task generation, SFT warm-start, and DAPO reinforcement learning with a continuous z-score p-value reward.**

## Method

### Overall Architecture
Fisher-R1 operates within a multi-turn interactive environment where the agent receives an analysis request, a dataset CSV, and a study description without any prescribed statistical method. The agent interacts with an R execution sandbox, performs exploratory data analysis, runs diagnostic assumption checks, executes the chosen statistical test, and outputs the method name, computed p-value $\hat{p}$, and binary decision $\hat{\delta}$ in a formatted `<answer>` block.

The P-Bench Real-Data Benchmark is held out for evaluation. Cartesian Grid Synthetic Tasks supply teacher trajectories for SFT and hidden reference answers for DAPO's outcome reward. The trained agent follows the same multi-turn protocol at evaluation without access to the test answer key.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    B["P-Bench Real-Data Benchmark"] -->|Evaluation inputs| I["Trained agent<br/>Multi-turn R analysis"]
    C["Cartesian Grid Synthetic Tasks"] --> D["SFT Warm-Start and Outcome Reward<br/>Teacher demonstrations, then DAPO"]
    D --> I
    I --> O["Selected method, p-value and decision"]
    O --> V["Raw / Strict scoring"]
    B -->|Hidden evaluation answers| V
```

### Key Designs

**1. P-Bench Real-Data Benchmark: Tracing Answers to Reference Analyses**

The 425 tasks come from Harvard Dataverse, cBioPortal, and Vanderbilt Biostatistics. P-Bench covers 17 categories, none above 19%, including Cox proportional hazards models, IV/2SLS, mixed-effects models, Tobit/Probit, and rank-sum tests. Economics tasks rerun deposited scripts, biology tasks reimplement methods on released data, and biostatistics tasks rerun course analyses. Experts independently audit results extracted from execution logs. Metadata rules assign tasks with complex model specification or challenging data perturbations to P-Hard (222); the remainder are P-Easy (203).

**2. Cartesian Grid Synthetic Tasks: Providing Reproducible Training Answers**

Training varies statistical method, scenario, sample size, effect size, prompt style, and seed, producing 8,642 tasks across 27 methods. Effects are null, simulation-calibrated borderline, or medium; some regression tasks include missing or extreme and invalid observations. The simulation script executes the reference method on the generated dataset instead of treating its simulation parameters as answers. Perturbed variants get their own reference results under the corresponding handling protocol.

**3. SFT Warm-Start and Outcome Reward: Learning the Workflow Before Optimizing the Report**

Claude-Sonnet-4.6 demonstrates basic EDA, detailed EDA, candidate-method assumption checks, method selection and execution, and conclusion. Of 4,611 demonstrations, 3,851 enter CodeAct SFT: they must have a valid trace, a parseable conclusion, and a matching decision; if reported, the p-value must also agree in significance and be within one order of magnitude. With Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO), training then uses a reward that rescales p-values with a two-sided standard normal quantile without assuming normally distributed data:
$$z(p) = \Phi^{-1}(1 - p/2)$$
$$r_p(o) = \exp\left(-\frac{|\min\{z(\hat{p}), 5\} - \min\{z(p^*), 5\}|}{\sigma}\right),\quad \sigma = 1$$
The complete scalar reward couples formatting validity, continuous z-space p-value fidelity ($w_p = 0.9$), and final decision agreement ($w_c = 0.1$):
$$R(o) = \mathbb{I}_{\text{valid}}(o) \left(0.9 \cdot r_p(o) + 0.1 \cdot r_c(o)\right)$$
The validity gate requires reasoning, executable code, and a parseable final answer; $r_c$ checks agreement with the reference decision. The reward does not directly score the test choice or independently verify that the p-value came from the executed test.

### A Worked Example
Appendix C.3.1 gives a synthetic task comparing API latency on two servers ($n=200$), with a hint that the distribution is heavily right-skewed. The reference Mann–Whitney test gives $p\approx0.018$ and rejects the null at $\alpha=0.05$, whereas Welch's t-test on the same sample gives about 0.07 and reaches the opposite decision. This compares two analyses, not observed trajectories for Fisher-R1 or a baseline.

### Loss & Training
SFT minimizes masked autoregressive cross-entropy across assistant reasoning and action tokens over 3 epochs (batch size 16, learning rate $1\times 10^{-5}$). RL training executes for 1 epoch using verl on a single NVIDIA H200 node (learning rate $1\times 10^{-6}$, rollout group size $G=8$, max prompt length 2,048, max response length 4,096). The full RL training of Fisher-R1-14B completes in approximately 36 hours.

## Key Experimental Results

### Main Results
Evaluations are reported across P-Easy and P-Hard splits over 3 independent trials. **Raw** measures decision agreement ($\alpha=0.05$), with unparseable rollouts counted as incorrect; **Strict** also requires an uncapped z-distance $|z(\hat p)-z(p^*)|<0.5$. pass@1 represents mean $\pm$ standard deviation, while pass@3 denotes at least one successful trial.

| Model | Parameters | P-Easy Raw (pass@1) | P-Easy Strict (pass@1) | P-Hard Raw (pass@1) | P-Hard Strict (pass@1) | P-Hard Strict (pass@3) |
|---|---|---|---|---|---|---|
| **GPT-5.4** (Proprietary) | - | 92.9 ± 1.0 | 64.7 ± 3.3 | 58.3 ± 0.9 | 30.5 ± 1.6 | 39.2 |
| **DeepSeek-V4-Pro** | - | 70.9 ± 0.5 | 54.2 ± 0.5 | 46.8 ± 1.2 | 26.3 ± 3.0 | 42.5 |
| **GPT-OSS** | 120B | 48.1 ± 4.3 | 26.3 ± 3.6 | 37.4 ± 4.3 | 18.2 ± 3.5 | 38.7 |
| **Qwen-3-Coder** | 30B | 76.9 ± 2.2 | 45.0 ± 1.1 | 59.8 ± 0.9 | 27.8 ± 1.8 | 36.0 |
| **Qwen-3** | 32B | 82.8 ± 0.0 | 46.1 ± 1.7 | 58.4 ± 0.7 | 27.2 ± 0.7 | 38.7 |
| **DataMind** | 14B | 69.0 ± 5.2 | 39.6 ± 3.0 | 48.2 ± 2.1 | 22.1 ± 1.2 | 33.8 |
| **Qwen-2.5-Coder (Base)** | 14B | 78.5 ± 1.2 | 41.4 ± 2.5 | 51.5 ± 4.3 | 23.7 ± 1.6 | 33.3 |
| **Fisher-R1-7B** (Ours) | 7B | 87.0 ± 1.6 | 65.7 ± 1.2 | 63.4 ± 2.5 | 30.6 ± 1.2 | 44.1 |
| **Fisher-R1-14B** (Ours) | 14B | 87.4 ± 1.9 | 64.2 ± 0.6 | **65.8 ± 0.8** | **33.0 ± 1.7** | **45.5** |

### Ablation Study
Ablation of SFT warm-start and DAPO reinforcement learning on the Qwen-2.5-Coder-7B backbone compares each stage alone against the full two-stage procedure:

| Configuration | P-Easy Raw (pass@1) | P-Easy Strict (pass@1) | P-Hard Raw (pass@1) | P-Hard Strict (pass@1) | Note |
|---|---|---|---|---|---|
| Qwen-2.5-Coder-7B (Base) | 61.4 ± 8.5 | 36.3 ± 5.5 | 37.5 ± 2.8 | 13.2 ± 0.5 | High variance, weak assumption checking |
| + DAPO alone | 81.6 ± 2.8 | 44.4 ± 0.9 | 52.3 ± 3.6 | 25.2 ± 0.8 | Improved exploration, suboptimal convergence |
| + SFT alone | 51.6 ± 6.1 | 30.2 ± 4.6 | 33.5 ± 3.9 | 14.3 ± 1.1 | Learns structure but lacks robust verification |
| **+ SFT + DAPO (Full)** | **87.0 ± 1.6** | **65.7 ± 1.2** | **63.4 ± 2.5** | **30.6 ± 1.2** | Best performance and lowest rollout variance |

### Key Findings
- **Decision agreement is not numerical agreement**: GPT-5.4 drops from 58.3% Raw to 30.5% Strict on P-Hard pass@1. This identifies reports that match the decision but fail the numerical check, not necessarily guesswork or invalid methods.
- **The lead is metric-dependent**: Both Fisher-R1 models exceed the listed larger open models on the displayed Strict metrics. Fisher-R1-14B reaches 33.0% on P-Hard Strict pass@1 but trails GPT-5.4 on P-Easy Strict pass@1 (64.2% vs. 64.7%).
- **Prompts are not near-duplicates by this comparison**: Using text-embedding-3-small, the authors find lower mean cosine similarity to the five nearest training prompts for evaluation prompts than for other training prompts. This weighs against prompt memorization, but does not rule out other forms of overlap.

## Highlights & Insights
- **z-space reduces compression near zero**: The transformation rescales small p-values regardless of the test that produced them; the training cap still removes distinctions in the extreme tail.
- **R Ecosystem Standardization**: The authors deliberately selected R over Python due to the standardized parameterizations and authoritative implementations of Cox survival models, instrumental variables, and mixed-effects estimators.
- **Automated Curation from Scientific Reproducibility**: Grounding benchmarks in logged execution of open replication scripts establishes a trustworthy methodology for evaluating scientific discovery agents.

## Limitations & Future Work
- **Single Hypothesis Testing Scope**: P-Bench currently isolates single hypothesis tests; extending to multi-stage testing with family-wise error rate or FDR corrections is left to future work.
- **Absence of Model Uncertainty**: The agent commits to a single deterministic test rather than conveying epistemic uncertainty when multiple competing modeling assumptions are plausible.
- **Human oversight**: The authors position Fisher-R1 as an evaluation and oversight tool, not a substitute for human statistical review; its output could also lend weak claims false legitimacy.

## Related Work & Insights
- **vs DABStep & InfiAgent-DABench**: Conventional data analysis benchmarks reward syntactic code executability and simple factual lookups; P-Bench checks reported p-values and decisions against a reference analysis without independently auditing method choice.
- **vs StatQA**: StatQA assesses procedure selection solely through multiple-choice formats without executing code on raw data; Fisher-R1 handles end-to-end interactive code generation and data cleaning.
- **vs DeepSeek-R1 & DAPO**: Extends reasoning-oriented RL from deterministic formal domains (mathematics and unit-test coding) to empirical statistical inference characterized by distributional nuances.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the evaluation and reinforcement learning optimization of statistical inferential validity in LLM agents]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive 425-task expert-audited benchmark with extensive baselines and ablation studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulation, well-structured prose, and coherent motivation]
- Value: ⭐⭐⭐⭐⭐ [Essential milestone for ensuring statistical reliability in AI-driven scientific discovery]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents.md)
- [\[NeurIPS 2026\] Recursive Semantic Divergence for LLM Agent Consistency](https://en.papernotes.org/NeurIPS2026/llm_agent/recursive_semantic_divergence_for_llm_agent_consistency/)

</div>

<!-- RELATED:END -->
