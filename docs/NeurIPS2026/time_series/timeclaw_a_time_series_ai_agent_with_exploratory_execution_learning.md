---
title: >-
  [Paper Note] TimeClaw: A Time-Series AI Agent with Exploratory Execution Learning
description: >-
  [NeurIPS 2026][Time Series][AI Agent] Proposes TimeClaw, an exploratory execution learning framework for time series agents that turns candidate executions into hierarchical external experience via metric supervision, task-aware tool dropout, and inference-time reinjection under a frozen backbone.
tags:
  - NeurIPS 2026
  - Time Series
  - AI Agent
  - Exploratory Learning
  - Tool-Prior Collapse
  - Experience Distillation
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning/) for clean math rendering, diagrams, and cross-venue search.

# TimeClaw: A Time-Series AI Agent with Exploratory Execution Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10038](https://arxiv.org/abs/2605.10038)  
**OpenReview**: [https://openreview.net/forum?id=MK0e2fxdTl](https://openreview.net/forum?id=MK0e2fxdTl)  
**Area**: Time Series  
**Keywords**: Time Series Agent, Exploratory Execution Learning, Tool-Prior Collapse, Hierarchical Distilled Experience, Task-Aware Tool Dropout  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning/](https://en.papernotes.org/NeurIPS2026/time_series/timeclaw_a_time_series_ai_agent_with_exploratory_execution_learning/)  

## TL;DR
TimeClaw addresses the dual bottlenecks of completion-only supervision and tool-prior collapse in time series agents via an "Explore-Compare-Distill-Reinject" loop, leveraging verifiable metric supervision and hierarchical external experience to outperform strong baselines across 17 finance and weather tasks while keeping the base LLM frozen.

## Background & Motivation
Time series analysis underpins quantitative forecasting, anomaly monitoring, and operational decision-making across critical scientific and industrial domains such as meteorology and quantitative finance. Solving these tasks typically demands not only numerical precision over continuous sequences but also multi-step contextual reasoning grounded in textual information. While recent advances have transitioned from specialized neural predictors to LLM-driven agents augmented with external toolkits (such as TimeART, TS-Agent, TimeSeriesScientist, and Cast-R1), existing systems remain predominantly execution-centric: they focus on optimizing tool invocations for the immediate instance, yet largely fail to accumulate and reuse operational experience gathered from exploratory execution across future tasks.

This prevailing paradigm exhibits two major limitations when deployed on verifiable numerical tasks. First, **completion-only supervision fails in continuous numerical domains**. For forecasting and indicator estimation, multiple candidate execution trajectories may all satisfy the output syntax contract, yet differ drastically in quantitative accuracy under continuous metrics such as MAE or RMSE. A binary completion signal treats mediocre executions as equivalent to superior ones; moreover, because agents cannot backpropagate gradients through discrete tool-use graphs, quantitative superiority cannot be preserved without explicit quality-aware comparison. Second, **exploratory agent learning is prone to tool-prior collapse**. During exploration, agents frequently develop an early, premature bias toward a narrow subset of tools that succeeded in initial trials, causing the tool-usage entropy to drop prematurely. This premature concentration suppresses execution diversity, weakens comparative supervision, and severely degrades the informativeness of distilled experience.

To overcome these challenges, this paper presents TimeClaw, an exploratory execution learning framework tailored for time series agents. TimeClaw decouples offline exploratory learning from downstream online inference: during exploration, the agent generates diverse execution branches, evaluates them against verifiable ground-truth metrics, and distills the comparative evidence into structured hierarchical experience outside model weights; at test time, the base LLM remains completely frozen and solves tasks by retrieving relevant distilled experience via prompt injection. **Core idea: implement an Explore-Compare-Distill-Reinject loop that preserves execution diversity via task-aware tool dropout, evaluates candidate executions using quantitative metric supervision, and compresses high-value trajectories into hierarchical experience (Soul, Memory, Tools, Skills) for zero-shot reinjection at inference time without parameter updates.**

## Method

### Overall Architecture
TimeClaw formalizes exploratory execution learning into a closed four-stage loop (Explore → Compare → Distill → Reinject), dividing agent operation into offline exploration and downstream inference. During exploration, a constrained executor leverages specialized orchestration tools and task-aware tool dropout to dynamically suppress overused tools and generate structurally diverse execution candidates; task-valid executions are evaluated against ground truth under metric supervision to identify the winning trajectory and extract transferable execution evidence. Subsequently, a distillation module incrementally reconciles and commits this evidence into a 9-tuple structured hierarchical experience store. During inference, the base model remains entirely frozen, exploration-only tools are stripped away, and prompt-eligible experience layers are retrieved based on sample fingerprints to guide the runtime agent.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph S1["Stage 1: Offline Exploration & Comparison (Explore & Compare)"]
        direction TB
        A["Time series input x and task metadata"] --> B["Task-Aware Tool Dropout<br/>Dynamically suppress dominant tools to avert prior collapse"]
        B --> C["Metric-Supervised Exploratory Execution Learning<br/>Multi-branch tool execution, select winner via task loss"]
    end
    subgraph S2["Stage 2: Hierarchical Experience Distillation (Distill)"]
        direction TB
        C --> D["Hierarchical Distillation & Conflict-Aware Memory<br/>Scrub task leakage, incrementally update 9-tuple rule store"]
    end
    subgraph S3["Stage 3: Online Inference & Experience Reinjection (Reinject)"]
        direction TB
        E["New test instance x' with profiling fingerprint"] --> F["Inference-Time Zero-Shot Experience Reinjection<br/>Frozen base model, retrieve matching high-confidence rules"]
        D -.->|Inject structured experience| F
        F --> G["High-accuracy numerical prediction / reasoning output"]
    end
```

### Key Designs

**1. Metric-Supervised Exploratory Execution Learning: Moving Beyond Binary Completion**

Traditional agent benchmarks rely primarily on binary task completion signals, which overlook significant quantitative quality discrepancies in continuous numerical tasks. TimeClaw institutes a Constrained Exploratory Executor requiring the agent to generate at least $K \ge 2$ distinct, task-valid candidate executions $\Pi(x) = \{\pi_1, \dots, \pi_K\}$ for each training instance $x = (z, c, \tau, s)$. In exploration mode, the agent is granted exploration-only orchestration tools (`spawn_subagent`) and post-hoc evaluation tools (`evaluate_against_gt`). Execution quality is directly anchored to task-specific continuous losses (e.g., MAE, RMSE, MSE):

$$q(\pi_{k}; x) = -\mathcal{L}_{\tau}(\hat{y}_{k}, y^{\star}), \qquad \pi^{\star}(x) = \arg\max_{\pi_{k} \in \Pi_{\mathrm{valid}}(x)} q(\pi_{k}; x)$$

where $y^\star$ denotes the ground-truth target and $\Pi_{\mathrm{valid}}(x)$ is the set of syntactically valid executions. The winning path $\pi^\star(x)$ and comparative failure signals are summarized into a sample record $n_x = \mathrm{Summarize}(x, \Pi(x), \{q(\pi_k; x)\}, \pi^\star(x))$, which is subsequently cleaned via $e_x = \mathrm{Clean}(n_x)$ to eliminate ground-truth leakage and platform-specific control syntax. Furthermore, TimeClaw tracks all intermediate tool outputs as typed artifacts with coordinate provenance, ensuring derived windows, sliced series, and forecasts maintain correct temporal index alignment throughout multi-step workflows.

**2. Task-Aware Tool Dropout: Mitigating Tool-Prior Collapse to Preserve Diversity**

During autonomous exploration, agents tend to prematurely concentrate on a small subset of tools that yielded early successes, causing tool distribution entropy $\mathcal{H}(s) = -\sum_i p_i(s) \log p_i(s)$ to collapse. This tool-prior collapse eliminates branch diversity and weakens comparative supervision. TimeClaw introduces Task-Aware Tool Dropout during sub-agent generation. By tracking historical usage count $n_i(s)$ against the minimum count $n_{\min}(s)$ among competing non-protected tools, the keep probability for each non-protected tool is computed as:

$$p_{\mathrm{keep}}(i \mid s) = \left(\frac{1 + n_{\min}(s)}{1 + n_{i}(s)}\right)^{\alpha}, \qquad p_{\mathrm{keep}}(i \mid s) = 1 \quad \text{for } i \in \mathcal{T}_{\mathrm{protected}}(s)$$

where $\alpha > 0$ governs reweighting strength. Tools at the cold exploration boundary ($n_i(s) = n_{\min}(s)$) retain $p_{\mathrm{keep}} = 1$, whereas historically dominant tools are heavily suppressed. Core supporting tools bypass dropout via $\mathcal{T}_{\mathrm{protected}}(s)$. By the monotonicity property, $n_i(s) > n_j(s)$ strictly implies $p_{\mathrm{keep}}(i \mid s) < p_{\mathrm{keep}}(j \mid s)$, maintaining high entropy in tool selection and compelling the agent to discover viable alternative tool combinations.

**3. Hierarchical Distillation and Conflict-Aware Memory: Externalizing Knowledge into Structured Rules**

To avoid costly weight fine-tuning and catastrophic forgetting, TimeClaw externalizes operational knowledge into a five-layer distilled experience hierarchy: **Soul** (fixed identity and behavior anchor in system prompt), **Notes** (unmodified sample exploration traces stored on disk for distillation), **Memory** (structured reusable rules in system prompt), **Tools** (per-tool usage advice in user prompt), and **Skills** (standard operating procedures in user prompt). Memory entries are formalized as structured 9-tuples rather than free-form text:

$$r = (\kappa, \sigma, \chi, \mathcal{T}^{+}, \mathcal{T}^{-}, \rho, \mathcal{E}, c, \iota)$$

where $\kappa$ is the rule category, $\sigma$ is a concise summary, $\chi$ defines application conditions, $\mathcal{T}^+$ and $\mathcal{T}^-$ denote preferred and avoided tool sets, $\rho$ is the causal rationale, $\mathcal{E}$ points to supporting exploration traces, $c \in [0, 1]$ represents confidence, and $\iota \in \{0, 1\}$ indicates prompt-injection safety. When new evidence $e_x$ arrives, a distillation worker merges duplicates, reinforces evidence, or flags contradictions. Conflicting or unstable rules remain archived with $\iota = 0$, and active injected rules are strictly capped at 30 per task to ensure prompt compactness.

**4. Inference-Time Zero-Shot Experience Reinjection: Knowledge Transfer with Frozen Parameters**

During inference, exploration-only tools (`spawn_subagent`, `evaluate_*`) are removed, leaving only the task-facing tool set $\mathcal{T}(x')$. The base LLM remains fully frozen without any test-time online optimization. For a new test instance $x'$, the system computes statistical profile and time-series fingerprint $\phi(x')$, filtering the memory store for applicable rules:

$$\mathcal{R}_{s}(x^{\prime}) = \bigl\{ r \in \mathcal{M}_{s} : \iota(r) = 1, \; \mathrm{Match}(\chi(r), \phi(x^{\prime})) = 1 \bigr\}$$

Prompt assembly proceeds in a fixed sequence: official task description and contract boundaries, sample profiling signals, Soul, filtered Memory rules, and relevant Tools/Skills guidance. Enriched with distilled expert strategies, the agent navigates complex multi-step reasoning and avoids common forecasting pitfalls in a zero-shot manner.

### A Worked Example
Consider a financial forecasting task involving a post-shock MACD trajectory following a sharp price drop and negative news. An unexplored baseline agent directly maps the bearish news and downward price slope into a steep downward MACD forecast. In contrast, during exploration under tool dropout, TimeClaw explores alternative branches combining anomaly detection, volatility smoothing, and foundation predictors (Chronos/TimesFM). Ground-truth comparison reveals that treating news as temporary sentiment bias and forecasting price stabilization yields dramatically lower MSE. This insight is distilled into a condition-action rule: when a price crash co-occurs with negative news, first invoke volatility contraction tools to identify stabilization before deriving MACD curves. When evaluated on test samples displaying similar shocks, this rule is retrieved and injected, allowing the explored agent to accurately predict the rebound trajectory.

## Key Experimental Results

### Main Results
Evaluation was conducted on a fixed 17-task MTBench suite spanning finance and weather forecasting, indicator estimation, trend classification, and MCQA, summarized across 30 paper metrics. Key prediction results are reported below:

| Task Domain & Item | Metric | GPT-4o | GPT-5.4 (Strong Baseline) | TimeClaw (Ours) | Gain vs. Prev. Best |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Finance: Stock Forecast (7D) | MAE / MAPE ↓ | 1.596 / 2.544 | 1.660 / 1.843 | **1.341 / 1.835** | MAE -19.2% |
| Finance: Stock Forecast (30D) | MAE / MAPE ↓ | 2.338 / 3.520 | 3.570 / 3.021 | **2.032 / 2.977** | MAE -4.8% (vs 4o) |
| Finance: MACD (7D) | MSE ↓ | 0.365 | 0.411 | **0.201** | MSE -45.0% |
| Finance: MACD (30D) | MSE ↓ | 0.897 | 5.336 | 1.111 (Llama-3: 0.812) | Substantial vs. GPT-5.4 |
| Weather: Forecast (7D) | MSE / MAE ↓ | 17.550 / 3.110 | 14.197 / 2.774 | **10.719 / 2.442** | MSE -24.5% |
| Weather: Forecast (14D) | MSE / MAE ↓ | 40.430 / 4.490 | 20.984 / 3.470 | **13.525 / 2.744** | MSE -35.5% |
| Weather Indicator: Max | MSE / MAE ↓ | 26.030 / 3.020 | 13.669 / 2.858 | **10.898 / 2.371** | MSE -20.3% |
| Weather Indicator: Min | MSE / MAE ↓ | 15.390 / 2.760 | 10.530 / 2.386 | **10.507 / 2.292** | MSE edge / MAE -3.9% |
| Weather Indicator: Diff | MSE / MAE ↓ | 18.840 / 3.200 | 15.415 / 2.957 | **13.131 / 2.623** | MSE -14.8% |
| Finance Reasoning: Trend 7D | Acc.-5 / Acc.-3 ↑ | 0.365 / 0.428 | 0.569 / 0.601 | **0.696 / 0.704** | Acc-5 +12.7% |
| Finance Reasoning: Corr. 7D | Acc.-5 / Acc.-3 ↑ | 0.310 / 0.536 | 0.259 / 0.448 | **0.348 / 0.580** | Acc-3 +13.2% |
| Weather Reasoning: MCQA Long | Accuracy ↑ | 0.448 | 0.580 | **0.664** | Accuracy +8.4% |

Across all 30 evaluated metrics, TimeClaw **achieves the top performance on 27 metrics**, including 9 out of 10 core numerical prediction metrics, all 6 weather indicator metrics, and 12 out of 14 time series reasoning metrics.

### Ablation Study

To isolate the contributions of runtime tool execution and hierarchical distilled experience, component ablations were conducted across four tasks (`w/o Exp.` denotes tool-augmented agent execution without distilled experience):

| Task | Metric | GPT-5.4 | w/o Exp. (No Experience) | TimeClaw (Full) | Experience Contribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Weather Forecast Short | MSE ↓ | 14.197 | 13.058 | **10.719** | -17.9% MSE vs. w/o Exp. |
| Finance Correlation Short | Acc.-3 ↑ | 0.448 | 0.564 | **0.580** | +1.6% Acc. vs. w/o Exp. |
| Weather MCQA Long | Accuracy ↑ | 0.580 | 0.596 | **0.664** | +6.8% Acc. vs. w/o Exp. |
| Finance Trend Short | Accuracy ↑ | 0.569 | 0.663 | **0.696** | +3.3% Acc. vs. w/o Exp. |

In addition, paired comparisons on identical test instances further isolate the Memory layer:
- In long-horizon weather forecasting, removing structured Memory rules (`w/o Mem.`) causes RMSE to degrade from **3.753** to **3.973** (GPT-5.4: 4.581);
- In future weather trend classification, removing Memory drops accuracy from **0.479** to **0.437** (GPT-5.4: 0.423).

### Key Findings
- **Tool access provides the foundation, but distilled experience drives breakthroughs**: The consistent progression GPT-5.4 $\to$ `w/o Exp.` $\to$ TimeClaw demonstrates that while tool augmentation provides essential execution capabilities, externalized experience distillation yields substantial additive accuracy gains.
- **Tool-prior collapse is effectively averted**: Behavioral tracking reveals that without tool dropout, over 75% of invocations concentrate on the Top-5 tools. Task-aware tool dropout significantly flattens this distribution, encouraging the exploration and identification of specialized forecasting models (e.g., Moirai, Timer) for non-trivial series patterns.
- **Challenging long-horizon finance reasoning**: The few metrics where TimeClaw does not lead belong to 30-day financial news-price correlation, indicating that long-horizon tasks influenced by complex macroeconomic external events remain challenging to distill solely from historical pattern exploration.

## Highlights & Insights
- **Verifiable execution as a non-differentiable proxy**: Given that discrete tool invocations cannot be optimized via gradient descent, TimeClaw establishes a rigorous proxy loop using continuous metric losses and structured 9-tuple rules to convert execution comparisons into prompt-injectable knowledge.
- **Asymmetric tool dropout mechanism**: Grounding keep probabilities in the minimal historical usage count provides natural cold-start protection for under-explored tools while penalizing dominant tools, resolving exploration shrinkage with minimal overhead.
- **Decoupled storage and prompt injection**: By introducing confidence ratings and injection-ready flags ($\iota$), TimeClaw retains tentative or conflicting rules for internal tracking without cluttering the runtime prompt, capping active rules at 30 to respect prompt budget.

## Limitations & Future Work
- **High offline exploration compute and token costs**: The exploration phase explores 300 instances per task across multiple branches, requiring approximately 24 hours on two RTX 3090 GPUs and consuming substantial API tokens, creating linear scaling costs for larger tool libraries.
- **Static offline distillation without online adaptation**: The distilled memory remains frozen during inference and cannot dynamically adjust to sudden out-of-distribution regime shifts or non-stationary concept drifts.
- **Absence of statistical confidence intervals**: Reported benchmark scores lack formal error bars or statistical significance tests, warranting cautious interpretation for narrow performance deltas.

## Related Work & Insights
- **vs. TimeART / TS-Agent / TimeSeriesScientist**: Existing time-series agents optimize execution for individual problem instances; TimeClaw is the first to transform exploratory trajectories across instances into reusable, externalized hierarchical experience.
- **vs. MemSkill / ASDA / Skill-SD**: General agent memory and skill distillation methods focus on qualitative QA or code APIs; TimeClaw pioneers continuous metric-based execution comparison (MAE/RMSE) and tool dropout specifically for numerical scientific reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates exploratory execution learning for verifiable continuous time series and introduces an elegant task-aware tool dropout mechanism alongside structured 9-tuple memory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluated on 17 benchmark tasks and 30 metrics, backed by component ablations, paired memory ablations, and behavioral tool coverage analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, precise definitions of failure modes, and clear prose throughout.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for externalizing knowledge in scientific AI agents, highly relevant across quantitative and verifiable domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Counterfactual Explainable AI (XAI) Method for Deep Learning-Based Multivariate Time Series Classification](../../AAAI2026/time_series/counterfactual_explainable_ai_xai_method_for_deep_learning-based_multivariate_ti.md)
- [\[NeurIPS 2026\] STEP: Learning STructured Embeddings for Progressive Time Series](https://en.papernotes.org/NeurIPS2026/time_series/step_learning_structured_embeddings_for_progressive_time_series/)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[NeurIPS 2026\] TStruct: Learning Shared Temporal Structures for Long-term Time-Series Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/tstruct_learning_shared_temporal_structures_for_long_te/)
- [\[NeurIPS 2026\] Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters](https://en.papernotes.org/NeurIPS2026/time_series/does_synthetic_data_help_empirical_evidence_from_deep_learning_time_series_forec/)

</div>

<!-- RELATED:END -->
