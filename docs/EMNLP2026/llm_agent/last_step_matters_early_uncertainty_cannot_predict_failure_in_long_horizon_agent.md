---
title: >-
  [Paper Note] Last Step Matters: Early Uncertainty Cannot Predict Failure in Long-Horizon Agent Tasks
description: >-
  [EMNLP 2026][llm_agent][Uncertainty Quantification] Investigating uncertainty signals across long-horizon agent trajectories reveals that path switching decouples early uncertainty from final failure, showing final-step verbal confidence achieves 0.85 AUROC while mid-trajectory signals fail to guide early intervention.
tags:
  - EMNLP 2026
  - llm_agent
  - Uncertainty Quantification
  - Long-Horizon Agents
  - Failure Prediction
date: 2026-11-08
content_hash: 64d49316792a0405
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/last_step_matters_early_uncertainty_cannot_predict_failure_in_long_horizon_agent/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/last_step_matters_early_uncertainty_cannot_predict_failure_in_long_horizon_agent/) for clean math rendering, diagrams, and cross-venue search.

# Last Step Matters: Early Uncertainty Cannot Predict Failure in Long-Horizon Agent Tasks

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.475/)  
**Area**: LLM Agent  
**Keywords**: LLM agents, Uncertainty quantification, Failure prediction, Path switching, Long-horizon reasoning  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/last_step_matters_early_uncertainty_cannot_predict_failure_in_long_horizon_agent/](https://en.papernotes.org/EMNLP2026/llm_agent/last_step_matters_early_uncertainty_cannot_predict_failure_in_long_horizon_agent/)  

## TL;DR
This paper systematically assesses uncertainty dynamics throughout long-horizon deep-research agent execution, demonstrating that frequent in-trajectory path switching decouples early uncertainty from final outcomes (mean AUROC < 0.60 at 50% progress), whereas final-step verbal confidence reliably predicts failure (mean AUROC 0.85), proving that post-completion retry Pareto-dominates in-trajectory intervention.

## Background & Motivation
As large language model (LLM) agents are increasingly tasked with solving complex, long-horizon problems requiring persistent internet browsing, multi-step navigation, and evidence synthesis, autonomous execution trajectories have grown substantially longer. However, these autonomous agents remain highly susceptible to execution failures, including repetitive action loops, exploratory dead-ends, hallucinations, and flawed deductions. In long-horizon regimes, each redundant action step and tool invocation accumulates substantial latency and financial inference costs. Intuitively, detecting early failure signals via uncertainty quantification (UQ) to abort unpromising trajectories or trigger in-flight corrections represents an appealing avenue for curbing computational waste.

Yet this foundational premise has largely escaped rigorous empirical scrutiny in multi-step agentic systems. Established uncertainty estimation techniques—ranging from verbalized confidence ratings to token probability statistics and multi-sample semantic consistency metrics—were predominantly formulated and validated in single-turn question-answering or short-horizon reasoning benchmarks. When extended to multi-step agents, prior evaluations have focused almost exclusively on detecting failures post-hoc at task completion. Whether intermediate uncertainty metrics retain discriminative fidelity during active execution, and exactly when they become informative about ultimate success or failure, has remained an open and critical question for agent architecture design.

This study conducts the first comprehensive investigation into this temporal question across five open-weight language models ranging from 27B to 1T parameters (Qwen3.5-27B, Qwen3.5-122B-A10B, GLM-4.7, DeepSeek-V3.2, and Kimi K2.6) across three demanding deep-research benchmarks: BrowseComp, BrowseComp-zh, and Humanity's Last Exam (HLE). Across 15 model-benchmark configurations, empirical findings reveal a striking temporal divergence: while uncertainty metrics at trajectory termination exhibit strong failure discriminability, all intermediate signals remain near chance level through the first half of execution. The underlying driver is that agents frequently undergo behavioral shifts mid-stream. **Core idea: by establishing a normalized backward truncation protocol and causal intervention framework, this work demonstrates that frequent path switching decouples early uncertainty from eventual outcomes, rendering intermediate uncertainty metrics ineffective for early intervention while establishing that final-step confidence-guided post-completion retry achieves Pareto-optimal efficiency and accuracy.**

## Method

### Overall Architecture
The investigation develops a unified diagnostic, causal validation, and harness intervention framework spanning the complete lifecycle of long-horizon agent execution. Given an open-ended research question, the agent navigates live web environments using Google Search and Jina-based deep webpage content extraction under an interaction budget of up to 80 steps. As the trajectory unfolds, the evaluation system monitors multiple uncertainty signal families at every discrete decision node and applies a time-normalized backward truncation analysis.

The overall workflow progresses systematically from multi-family signal probing to behavioral causal diagnosis and final harness policy optimization:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Horizon Agent Trajectory<br/>(Search, visit, and reasoning actions)"] --> B["Multi-Family Uncertainty Probing Across Trajectory Stages"]
    B --> C["Path Switching Mechanism Diagnosis and Causal Validation"]
    C --> D["Final-Step Confidence-Guided Post-Completion Retry Protocol"]
    D --> E["Outcome Delivery and Retry Decision<br/>(Pareto-superior accuracy and budget)"]
```

### Key Designs

**1. Multi-Family Uncertainty Probing Across Trajectory Stages: Lack of temporal dynamics tracking -> Backward truncation evaluation -> Pinpointing predictive phase transitions**
Prior research typically assesses uncertainty metrics only after task completion, failing to track how predictive power evolves mid-execution. To overcome this limitation, the framework incorporates three representative uncertainty families: verbalized confidence (where the agent outputs an explicit 0–100 integer confidence score during tool calling), token probability metrics computed from step-level log-probabilities (perplexity, Shannon entropy, maximum negative log-likelihood, and maximum token entropy), and multi-rollout consistency measures (semantic entropy, sampling diversity, and graph degree uncertainty). To account for variable trajectory lengths across diverse tasks, the authors formulate a backward truncation protocol that normalizes each trajectory of $\ge 11$ steps into 11 evenly spaced execution progress checkpoints (0%, 10%, ..., 100%). At each checkpoint, only historical information up to that step is utilized to predict the ultimate binary outcome via AUROC. The empirical findings show that at 50% trajectory progress, no uncertainty metric exceeds a mean AUROC of 0.60 across the 15 evaluation setups, and values remain below 0.70 even at 90% progress before sharply escalating to 0.85 at final completion. Furthermore, temporal aggregation operators (such as running minimum, running maximum, or moving averages) and machine learning classifiers combining all features (L1/L2 logistic regression and LightGBM) fail to meaningfully improve early predictive power.

**2. Path Switching Mechanism Diagnosis and Causal Validation: Unexplained early metric degradation -> Regex-based transition detection and step alignment -> Confirming causal decoupling by exploration shifts**
To uncover why intermediate uncertainty fails to predict final outcomes, the authors formulate and validate the path-switching behavioral hypothesis. In complex information-seeking environments, agents regularly encounter dead-ends and actively discard unpromising hypotheses to embark on entirely new search angles. Consequently, early confidence scores merely reflect confidence in transient hypotheses that are later abandoned, bearing no causal link to the final answer. The framework implements a high-precision path-switch detector using 24 curated regular expressions targeting explicit direction-change discourse (achieving 91.58% accuracy and 86.28% F1 score against 200 human-annotated trajectories). Aligning trajectories around the last detected switch step $t$, the absolute Spearman rank correlation $|\rho|$ between confidence and task success remains below 0.15 prior to the switch (steps $t-5$ to $t-1$), but climbs monotonically to 0.30–0.50 within five steps post-switch ($t+5$). Furthermore, a pronounced "confidence surge" occurs near completion: successful trajectories show a 15-percentage-point increase in final confidence relative to their first 70% trajectory average, whereas failing trajectories decline by 6 percentage points, directly confirming that exploratory path shifts cause the temporal decoupling.

**3. Final-Step Confidence-Guided Post-Completion Retry Protocol: In-flight interruption penalties -> Terminal verification with negative answer prompting -> Pareto-dominant harness design**
Because intermediate uncertainty cannot reliably identify true failures and agents frequently recover autonomously via path switching, in-trajectory interventions (such as AUQ, which pauses the agent to reflect whenever step confidence dips below a threshold) produce excessive false alarms and derail productive path shifts. This design contrasts in-trajectory reflection against post-completion retries (BrowseConf-Neg). Under the post-completion protocol, the agent runs uninterrupted to completion; if its final-step verbal confidence falls below a calibrated decision threshold $\tau$ (e.g., 0.90), the harness initiates a clean rollout informed that the previous low-confidence candidate answer was likely incorrect. Evaluated across varying interaction step budgets on BrowseComp, BrowseComp-zh, and HLE, post-completion retry consistently Pareto-dominates in-trajectory intervention across the entire accuracy-efficiency frontier, systematically converting extra compute into reliable accuracy gains.

### Uncertainty Modeling and Causal Intervention Protocol
Mathematically, the agentic process is modeled across environment states and action distributions. At the step level, given task query $x$, environment state $e_{t-1}$, and observation $o_{t-1}$, step-level uncertainty is defined as:
$$SLU_t(x) = U[P(a_t \mid e_{t-1}, o_{t-1})]$$
where $U(\cdot)$ denotes an uncertainty operator, corresponding to $100 - \text{conf}_t$ for verbal confidence or conditional entropy for token log-probabilities. Trajectory-level uncertainty aggregates step-level values via an operator $\mathcal{A}$:
$$TLU(\tau) = \mathcal{A}[SLU_1(x), SLU_2(x), \dots, SLU_T(x)]$$
The empirical analysis demonstrates that standard aggregators and multi-metric linear/tree classifiers over early prefixes cannot decouple true failures from exploratory lows.

For harness intervention, while in-trajectory reflection incurs non-trivial reflection overhead at intermediate steps, the terminal post-completion decision rule operates strictly at trajectory completion $T$:
$$\text{Decision}(\tau) = \begin{cases} \text{Accept}(a_T), & \text{if } \text{conf}_T \ge \tau \\ \text{Retry}(x, \neg a_T), & \text{if } \text{conf}_T < \tau \end{cases}$$
allowing up to $K$ total attempts. This concentrates additional computation exclusively on confirmed low-confidence failures, preserving intermediate exploratory freedom.

## Key Experimental Results

### Main Results
The table below reports the best AUROC values for single-trajectory uncertainty metrics across all 15 model-benchmark combinations from the paper's primary evaluation (Table 3), with optimal aggregation operators indicated (last step for verbal confidence and perplexity; running maximum for entropy-based metrics):

| Model | Uncertainty Metric | Best Aggregator | BrowseComp | BrowseComp-zh | HLE |
|---|---|---|---|---|---|
| Qwen3.5-27B | Verbal Confidence | last step | **0.921** | **0.867** | **0.801** |
| Qwen3.5-27B | Perplexity (PPL) | last step | 0.842 | 0.692 | 0.580 |
| Qwen3.5-27B | Shannon Entropy | max | 0.702 | 0.689 | 0.667 |
| Qwen3.5-27B | Max NLL | max | 0.692 | 0.672 | 0.681 |
| Qwen3.5-27B | Max Token Entropy | max | 0.717 | 0.668 | 0.706 |
| Qwen3.5-122B-A10B | Verbal Confidence | last step | **0.904** | **0.864** | **0.763** |
| Qwen3.5-122B-A10B | Perplexity (PPL) | last step | 0.853 | 0.752 | 0.601 |
| Qwen3.5-122B-A10B | Shannon Entropy | max | 0.736 | 0.705 | 0.695 |
| GLM-4.7 | Verbal Confidence | last step | **0.915** | **0.854** | **0.744** |
| GLM-4.7 | Perplexity (PPL) | last step | 0.816 | 0.790 | 0.692 |
| GLM-4.7 | Max Token Entropy | max | 0.741 | 0.733 | 0.690 |
| DeepSeek-V3.2 | Verbal Confidence | last step | **0.906** | **0.860** | **0.862** |
| DeepSeek-V3.2 | Max NLL | max | 0.757 | 0.631 | 0.565 |
| Kimi K2.6 | Verbal Confidence | last step | **0.794** | **0.816** | **0.790** |
| Kimi K2.6 | Max Token Entropy | max | 0.761 | 0.742 | 0.736 |

Final-step verbal confidence consistently outperforms token probability metrics across all 15 settings, achieving an overall mean AUROC of 0.85.

### Path Switching Prevalence and Cross-Domain Comparison
To validate the path-switching explanation and examine environment state-dependence, the table below synthesizes path-switch frequency statistics (Table 6) and comparative intermediate AUROC across deep research versus coding environments (Table 7 & Table 10):

| Benchmark / Setting | Trajectories with Switch (%) | Avg Switches / Trajectory | 50% Progress AUROC | 100% Progress AUROC |
|---|---|---|---|---|
| BrowseComp (Deep Research) | 86.8% | 8.50 | ~0.58 | 0.86–0.93 |
| BrowseComp-zh (Deep Research) | 69.7% | 4.70 | ~0.58 | 0.82–0.87 |
| HLE (Academic QA) | 36.9% | 1.30 | ~0.60 | 0.74–0.86 |
| TerminalBench 2.0 (GLM-4.7 Coding) | 50.0% | 2.13 | 0.717 | 0.789 |
| TerminalBench 2.0 (Qwen3.5-122B Coding) | - | - | 0.781 | 0.866 |
| TerminalBench 2.0 (Qwen3.5-27B Coding) | - | - | 0.655 | 0.851 |

### Key Findings
- **Universal collapse of intermediate predictive power**: Across all evaluated deep-research configurations, no individual metric or multi-metric classifier exceeds a mean AUROC of 0.60 at 50% progress, performing only marginally better than random guessing. Even at 90% progress, mean AUROC remains strictly under 0.70.
- **Environment state-dependence governs metric viability**: In coding tasks on TerminalBench 2.0, actions execute persistent state mutations (e.g., file writes, system package alterations), which constrain path switching (switch rate drops from 86.8% to 50.0%). As a result, intermediate confidence is substantially more predictive in coding environments (AUROC 0.655–0.781 at 50% progress) than in read-only web browsing.
- **Promise of external trajectory-aware monitors**: In preliminary appendix evaluations using an external monitor (GLM-5.1 auditing GLM-4.7 browsing trajectories), detecting behavioral failure patterns (such as repeated failed queries) yields an AUROC of 0.680 at 50% progress, markedly exceeding the agent's internal verbal confidence (0.560), highlighting external critique as a viable path forward for early intervention.

## Highlights & Insights
- **Debunking the early-intervention assumption in agent design**: While early stopping is standard practice for cost-effective inference in classical ML, this work rigorously shows that for long-horizon autonomous agents, intermediate uncertainty signals do not indicate eventual task failure.
- **Identifying path switching as the primary causal decoupler**: An agent's dip in intermediate confidence typically signifies that a specific hypothesis has proven unfruitful; once the agent pivots to an alternative angle, it frequently recovers. Mistaking transient exploratory hesitation for terminal failure causes early intervention mechanisms to stumble.
- **Establishing post-completion retry as the preferred architectural standard**: Because final-step verbal confidence provides a highly reliable discriminator (0.85 mean AUROC) and avoids penalizing beneficial intermediate exploration, terminal verification paired with prior-answer negation represents the most cost-effective harness strategy.

## Limitations & Future Work
- **Domain focus centered on read-only web navigation**: The core empirical conclusions are demonstrated primarily on web research benchmarks; environments with irreversible side-effects (e.g., robotics, financial trading, software deployment) inherently restrict recovery via path switching and may exhibit different dynamics.
- **Keyword-based switch detection heuristics**: Path-switching detection relies on 24 lexical regular expressions, which achieve high precision (99.93%) but moderate recall (75.91%), potentially omitting subtle, implicit semantic reorientations.
- **Lack of lightweight real-time external critic architectures**: While an external model proved superior at 50% progress, deploying dual-agent auditor frameworks in production incurs significant extra token overhead without optimized asynchronous scheduling.

## Related Work & Insights
- **vs. AUQ (Zhang et al., 2026a)**: AUQ monitors intermediate verbal confidence to prompt in-trajectory reflection. This paper demonstrates that intermediate confidence suffers from high false-positive rates due to path switching, causing in-trajectory reflection to be Pareto-dominated by post-completion retries.
- **vs. BrowseConf (Ou et al., 2026)**: BrowseConf pioneered confidence-guided test-time scaling; this work provides the foundational empirical and theoretical explanation for why terminal confidence succeeds while intermediate confidence fails.
- **vs. Classical Single-Turn UQ (Tian et al., 2023; Farquhar et al., 2024)**: Demonstrates that extending single-turn uncertainty quantification into autonomous multi-step reasoning fundamentally alters the temporal dynamics and reliability of the metrics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic refutation of early uncertainty prediction in long-horizon agents, accompanied by the path-switching behavioral explanation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 open-weight models (27B to 1T), 3 deep-research benchmarks, coding environments, and rigorous causal ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous structure, and transparent mapping from empirical anomalies to mechanistic explanations.
- Value: ⭐⭐⭐⭐⭐ Delivers actionable, evidence-based architectural design guidelines for production agent harnesses and test-time compute allocation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Automata from Agent Traces: Failure and Next-Step Prediction](../../NeurIPS2026/llm_agent/automata_from_agent_traces_failure_and_next_step_prediction.md)

</div>

<!-- RELATED:END -->
