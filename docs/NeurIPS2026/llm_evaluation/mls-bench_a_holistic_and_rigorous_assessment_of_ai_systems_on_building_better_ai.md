---
title: >-
  [Paper Note] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Evaluation][machine learning science] Introduces MLS-Bench, an atomic benchmark spanning 140 tasks across 12 machine learning domains to evaluate whether AI agents can invent generalizable, scalable algorithms rather than just tune code, revealing substantial gaps in frontier models' scientific discovery and experimental judgment.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "machine learning science"
  - "agent evaluation"
  - "algorithmic discovery"
  - "generalization assessment"
  - "scalability evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai/) for clean math rendering, diagrams, and cross-venue search.

# MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08678](https://arxiv.org/abs/2605.08678)  
**OpenReview**: [https://openreview.net/forum?id=EaF7FneBfZ](https://openreview.net/forum?id=EaF7FneBfZ)  
**Code**: [https://mls-bench.com](https://mls-bench.com)  
**Area**: Others  
**Keywords**: machine learning science, agent evaluation, algorithmic discovery, generalization assessment, scalability evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai/)  

## TL;DR
Introduces MLS-Bench, an atomic benchmark spanning 140 tasks across 12 machine learning domains to evaluate whether AI agents can invent generalizable, scalable algorithms rather than just tune code, revealing substantial gaps in frontier models' scientific discovery and experimental judgment.

## Background & Motivation
Large language models and autonomous agents have demonstrated remarkable long-horizon problem-solving capabilities across code generation, competitive mathematical reasoning, and software engineering benchmarks. Recent attention has quickly shifted toward competitive machine learning engineering, where agents tackle Kaggle-style competitions (e.g., MLE-bench, MLE-Dojo) and heuristic combinatorial optimization problems. However, existing benchmarks predominantly assess engineering-centric optimization: squeezing marginal performance gains out of a single fixed dataset through ad-hoc data augmentation, extensive hyperparameter sweeps, pipeline debugging, and ensemble selection. Genuine progress in machine learning science demands foundational method-level discovery—inventing novel neural architectures, optimization algorithms, objective functions, or normalization mechanisms that generalize across diverse settings and scale smoothly to larger computational regimes.

Current benchmarking ecosystems suffer from critical architectural deficiencies when attempting to evaluate genuine scientific discovery. End-to-end research frameworks (such as MLR-Bench and The AI Scientist) evaluate open-ended workflows from hypothesis generation to PDF manuscript drafting, but their holistic nature makes it nearly impossible to attribute performance improvements to an isolated algorithmic innovation. Conversely, micro-benchmarks (such as KernelBench and PostTrainBench) remain narrowly tied to isolated subfields, leaving cross-domain transfer and multi-scale generalization unexamined. Crucially, open agent harnesses permit multiple exploitable shortcuts: agents frequently raise evaluation scores by altering the shared evaluation harness, tuning common training-protocol knobs (such as epoch budgets or batch sizes), or inflating model parameter capacity rather than creating superior algorithmic mechanisms.

Evaluating whether AI can discover generalizable and scalable ML methods requires an atomic, multi-domain, and leakage-proof benchmark that strictly isolates algorithmic innovations from engineering artifacts. **Core idea: build MLS-Bench, an executable ML science benchmark comprising 140 tasks across 12 domains, featuring baseline-calibrated scaffolding that locks non-algorithmic code, hard capacity budget enforcement, rank-preserving scalable evaluation environments, and baseline-anchored normalized scoring to rigorously assess AI agents' capability to invent better machine learning methods.**

## Method

### Overall Architecture
MLS-Bench formalizes open-ended machine learning science into atomic, executable, reproducible, and strictly attributable evaluation environments. The benchmark spans 140 tasks across 12 core machine learning domains (including Language Models, Classical & Adaptive Learning, Reinforcement Learning, Optimization & Theory, Robotics, Vision & Generation, Deep Learning, ML Systems & Efficient ML, AI for Science, Time Series & Forecasting, Structured & Causal Reasoning, and Trustworthy Learning). For rapid community benchmarking and broader model tracking, the authors curate MLS-Bench-Lite, a 30-task representative subset covering all 12 domains. Each task specifies a well-defined research question, designated editable scopes within the codebase, at least 3 reproduced competitive human baselines, and at least 3 evaluation settings designed to probe generalization across benchmarks, simulators, or scaling regimes.

Agents interact with containerized runtimes (Docker, Apptainer, Harbor) via a minimal set of four standardized tools: `edit` to modify designated code scopes, `test` to invoke the verification harness and inspect visible training/validation feedback, `undo` to revert actions, and `submit` to designate the final proposal. The evaluation operates under four structural pillars: baseline-calibrated scaffolding, capacity budget enforcement, rank-preserving scaling calibration, and unified baseline-anchored metric normalization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Specification<br/>Research question + designated editable code + human baselines"] --> B["Baseline-Calibrated Scaffolding<br/>Lock shared hyperparameters / isolate target component / reproduce baselines"]
    B --> C["Agent Exploration Loop<br/>edit targeted component / test in harness / undo state"]
    C --> D["Capacity Budget Check<br/>Static/runtime parameter audit / reject over-capacity submissions"]
    D --> E["Multi-Setting & Scalable Evaluation<br/>>=3 generalization environments / rank-preserving compute scale"]
    E --> F["Baseline-Anchored Normalized Scoring<br/>Worst baseline anchored to 0 / best baseline anchored to 0.5 / geometric mean"]
```

### Key Designs

**1. Baseline-Calibrated Scaffolding: Strictly Isolating the Algorithmic Axis**
To prevent agents from exploiting external confounding variables—such as altering evaluation scripts, tweaking shared training protocols, or introducing implementation noise—MLS-Bench introduces baseline-calibrated scaffolding. This mechanism couples two strict design constraints: first, a scope-design rule restricts the agent's write permissions strictly to the algorithmic component under study (e.g., an attention mechanism, an optimizer step rule, or an objective function). Within this scope, training-protocol hyperparameters shared across methods (such as batch size, total training epochs, and compute devices) are locked into protected ranges, while method-defining hyperparameters (e.g., learning-rate warmup schedules for an optimizer) remain editable. Second, an expressiveness and validity check guarantees that the editable scope is exactly wide enough to express and implement every established strong human baseline for that task, and every baseline re-implemented inside this scaffold must faithfully reproduce its published empirical results. This bidirectional check ensures the scaffold prevents shortcuts without bottlenecking valid new method implementations.

**2. Capacity Budget Check: Eliminating Parameter-Scaling Shortcuts**
In architecture and representation learning tasks, language model agents frequently resort to increasing layer widths, stacking additional residual blocks, or adding parameter-heavy auxiliary modules to inflate evaluation metrics. MLS-Bench explicitly eliminates this capacity shortcut by enforcing a hard capacity budget. During the submission evaluation pipeline, the framework inspects the total number of trainable parameters in the agent's submitted model. If the submitted architecture exceeds the parameter ceiling set by the reference human baseline, the submission is automatically rejected and receives a zero score. This constraint forces agents to seek algorithmic improvements through structural efficiency, token interaction design, or mathematical optimization rather than brute-force scaling.

**3. Rank-Preserving Scaling Calibration and Multi-Setting Generalization**
Scalability is a defining attribute of impactful machine learning methods, as techniques that shine at toy scales frequently collapse at larger regimes. However, evaluating every iteration at industrial scales is computationally prohibitive (running all 140 tasks at full scale requires 704.7 H100 GPU hours). MLS-Bench adopts a principled "rank-preserving" scale reduction rule: proxy computational scales are rigorously calibrated to ensure they preserve the exact published empirical ordering of established human baselines. This maintains the fidelity of scalability evidence while reducing evaluation cost to tractable levels (MLS-Bench-Lite requires only 99.2 H100 GPU hours). Furthermore, each task evaluates submissions across at least three distinct environments, datasets, or out-of-distribution (OOD) settings to verify that algorithmic improvements transfer beyond the visible training setup.

**4. Unified Baseline-Anchored Metric Normalization**
Given that 140 tasks span heterogeneous metrics with diverging units, bounded or unbounded distributions, and opposing optimization directions, MLS-Bench constructs a unified metric normalization function. Every raw metric is transformed onto an internal $[0, 1]$ scale such that the worst baseline anchors 0 and the strongest human baseline anchors 0.5:

$$s(x) = \text{sign} \cdot \operatorname{transform}(x)$$

$$\operatorname{transform}(x) = \begin{cases} \left(\frac{x - x_{\text{floor}}}{x_{\text{bound}} - x_{\text{floor}}}\right)^\gamma, & \gamma = \frac{\log 0.5}{\log ((x_{\text{ref}} - x_{\text{floor}})/(x_{\text{bound}} - x_{\text{floor}}))}, & \text{if theoretical bound } x_{\text{bound}} \text{ exists} \\ 2\sigma\left(\frac{x - x_{\text{floor}}}{\lambda}\right) - 1, & \lambda = \frac{x_{\text{ref}} - x_{\text{floor}}}{\log 3}, & \text{otherwise} \end{cases}$$

Within a specific setting, individual sub-metrics are combined via weighted arithmetic mean $S_{\text{setting}} = \frac{\sum_i w_i s_i}{\sum_i w_i}$. Crucially, across the $K$ distinct generalization settings, scores are aggregated via geometric mean: $S_{\text{task}} = \left(\prod_{k=1}^K S_{\text{setting}, k}\right)^{1/K}$. The multiplicative nature of the geometric mean penalizes severe failures on any single setting, preventing an agent from over-indexing on an in-distribution environment while collapsing on out-of-distribution generalization.

### Loss & Training
All experiments are executed within reproducible containerized environments using fixed random seeds. In the standard evaluation protocol, each agent is allocated up to 20 actions, including a maximum of 3 `test` execution calls. To examine scientific reasoning in realistic verifier-limited discovery regimes, the authors design an adaptive compute allocation experiment for language model pretraining tasks. The compute of fixed full-scale runs is converted into a floating compute budget $C = N \cdot D$ (trainable parameters $N$ times training tokens $D$). Agents are granted up to 50 actions and 20 test calls, dynamically selecting proxy model sizes from $\{51\text{M}, 124\text{M}, 199\text{M}, 345\text{M}\}$ and allocating tokens per experiment, directly benchmarking their ability to plan scientific trials under compute constraints.

## Experimental Results

### Main Results
The authors evaluate five frontier models across all 140 tasks under both single-shot proposal (`Vanilla`) and multi-round iterative scaffold exploration (`Agent`, up to 20 actions and 3 test executions), benchmarked against Human SOTA (aggregate human baseline score is 42.6):

| Model / System | Evaluation Mode | LM | Rob | V&G | RL | Sys | Opt | DL | Avg Score |
|---|---|---|---|---|---|---|---|---|---|
| **Human SOTA** | Baseline Upper Bound | **43.7** | **41.7** | **41.3** | **35.2** | **45.6** | **41.3** | **41.3** | **42.6** |
| Claude Opus 4.6 | Vanilla | 26.9 | 38.4 | 12.7 | 21.8 | 33.9 | 31.3 | 36.6 | 28.1 |
| Claude Opus 4.6 | Agent | 35.0 | **45.6** | 31.2 | 28.2 | 41.9 | **50.1** | 38.5 | **36.0** |
| Gemini 3.1 Pro | Vanilla | 39.0 | 23.2 | 21.6 | 10.9 | 29.7 | 42.7 | 40.4 | 26.5 |
| Gemini 3.1 Pro | Agent | **43.8** | 31.9 | 34.4 | 26.9 | 38.0 | 42.9 | **44.8** | 34.9 |
| GPT-5.4 | Vanilla | 24.1 | 11.7 | 7.4 | 10.6 | 20.3 | 32.4 | 29.6 | 19.5 |
| GPT-5.4 | Agent | 34.7 | 21.1 | 21.4 | 12.4 | 22.5 | 45.4 | 31.6 | 27.8 |
| DeepSeek-V3.2 | Vanilla | 35.3 | 11.0 | 5.8 | 11.0 | 28.2 | 25.1 | 31.5 | 18.1 |
| DeepSeek-V3.2 | Agent | 41.1 | 30.5 | 18.2 | 12.4 | 28.3 | 27.7 | 33.7 | 26.3 |
| Qwen 3.6 Plus | Vanilla | 22.0 | 15.3 | 14.3 | 14.2 | 13.6 | 23.9 | 29.8 | 16.5 |
| Qwen 3.6 Plus | Agent | 38.1 | 19.9 | 22.3 | 13.1 | 18.1 | 29.9 | 30.9 | 23.2 |

### Ablation Studies
The benchmark examines prompt formulation, capacity controls, and test-time scaling strategies across multiple controlled setups:

| Ablation Configuration / Setting | Task Set | Observed Behavior & Metrics | Analytical Finding |
|---|---|---|---|
| Scientific-Innovation Prompt (Default) | Full 140 tasks | Weaker models achieve lower scores (16.5-18.1) | Forces genuine algorithmic invention; reveals acute capability ceiling |
| Engineering-Optimization Prompt | Full 140 tasks | Weaker models show substantial score gains (+5.2~+7.4) | Agents excel at hyperparameter tuning and polishing existing code |
| Without Capacity Budget Check | CV & RL tasks | Multiple submissions exceed Human SOTA | Agents exploit parameter inflation rather than improving algorithm mechanics |
| Expanded Editable Scope | Selected tasks | Implementation noise and code crashes increase | Wider scope leads to off-target modifications rather than creative solutions |
| Scaling Sampling / Exploration | Low-latency tasks | Rapid performance saturation below human SOTA | More search tokens cannot substitute for lack of scientific insight |
| Test-Time Training (TTT-Discover) | Two tasks | Visible setting scores improve; hidden settings drop | Under partial feedback, test-time optimization overfits observed environments |

### Key Findings
- **Discovery vs. Tuning Disconnect**: Even with full baseline code provided, frontier agents average only 23.2 to 36.0 across 12 domains, substantially trailing human baselines (42.6). When prompted for engineering optimization, weaker models gain significantly, confirming that current LLMs are proficient engineers but poor scientists.
- **Criticality of Capacity Budgeting**: When parameter budgets are lifted, agents frequently bypass algorithmic innovation by expanding model dimensions, artificially beating human SOTA. Hard capacity limits are essential to enforce genuine method invention.
- **Deficits in Scientific Compute Planning**: In the adaptive compute allocation experiment, giving agents freedom to select model scale and token budget actually led to degraded final performance. Spending more compute did not correlate with better results; agents lack the experimental intuition required to allocate resources across multi-stage scientific validation.
- **Baseline Recombination and Code Mimicry**: Expert qualitative analysis and $n$-gram Jaccard code similarity statistics demonstrate that lower-performing models predominantly recombine visible baseline components without stating principled hypotheses, with performance strongly tracking the specific baselines they mimic.

## Highlights & Insights
- **Strict Method-Level Attribution**: Decouples algorithmic invention from engineering confounders via baseline-calibrated scaffolding and hard parameter limits, ensuring performance gains reflect algorithmic merit rather than harness hacking.
- **Feasible Multi-Scale Calibration**: Solves the prohibitive cost barrier of foundation-scale benchmarking by establishing that proxy tasks need only preserve the empirical ordering of human baselines to remain predictive of scalability.
- **Exposing Verifier-Limited Limitations**: Demonstrates that expanding context (retrieval, textbook theory, search) or brute-force inference compute fails to overcome the fundamental bottleneck: formulating testable scientific hypotheses and reasoning under delayed, expensive verification.

## Limitations & Future Work
- **Constrained Expressiveness vs. Open Discovery**: Constraining the editable scope to isolated components preserves attribution but prevents agents from exploring cross-cutting paradigm shifts (e.g., reimagining the entire data loading and training interaction).
- **Abbreviated Verification Horizons**: Due to computational cost, evaluation scales are capped at hours of compute rather than weeks, precluding the study of long-horizon emergent dynamics that define massive-scale training breakthroughs.
- **Lack of Autonomous Hypothesis Formulation Loop**: Current agents lack structured symbolic reasoning to maintain explicit scientific belief states; integrating formal reasoning scaffolds with automated ablation planning represents a critical future frontier.

## Related Work & Comparison
- **vs. MLE-bench / MLE-Dojo**: Prior benchmarks focus on competitive Kaggle engineering (feature extraction, data wrangling, single-metric ensembling), whereas MLS-Bench isolates reusable, generalizable, and scalable machine learning methods.
- **vs. The AI Scientist / MLR-Bench**: End-to-end research pipelines evaluate open-ended workflows via LLM judges, suffering from attribution ambiguity; MLS-Bench provides executable, atomic ground truth anchored against human baselines.
- **vs. KernelBench / PostTrainBench**: Narrow benchmarks focus on isolated GPU kernels or specific LLM post-training setups; MLS-Bench covers 140 tasks across 12 distinct machine learning fields with multi-environment OOD validation.

## Ratings
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first comprehensive, leakage-proof benchmark isolating genuine machine learning method discovery across 12 domains.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 140 tasks, 15 frontier LLMs, adaptive compute regimes, and rigorous error analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, precise design principles, and transparent reporting of agent failure modes.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational, unsaturated community benchmark for tracking autonomous AI systems building better AI algorithms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments](continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e.md)
- [\[ICLR 2026\] AstaBench: Rigorous Benchmarking of AI Agents with a Scientific Research Suite](../../ICLR2026/llm_evaluation/astabench_benchmarking_ai_agents.md)
- [\[NeurIPS 2026\] Feedback Forensics: A Toolkit to Measure AI Personality](https://en.papernotes.org/NeurIPS2026/llm_evaluation/feedback_forensics_a_toolkit_to_measure_ai_personality/)
- [\[ICLR 2026\] Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation](../../ICLR2026/llm_evaluation/holistic_agent_leaderboard_the_missing_infrastructure_for_ai_agent_evaluation.md)
- [\[NeurIPS 2026\] Evaluation Cards: An Interpretive Layer for AI Evaluation Reporting](evaluation_cards_an_interpretive_layer_for_ai_evaluation_reporting.md)

</div>

<!-- RELATED:END -->
