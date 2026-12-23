---
title: >-
  [Paper Note] SePO: Self-Evolving Prompt Agent for System Prompt Optimization
description: >-
  [NeurIPS 2026][LLM Agent][Prompt Optimization] Proposes SePO, a self-referential evolutionary framework that optimizes both the prompt agent's and task agents' system prompts, turning prompt engineering into a generalizable, learnable skill.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Prompt Optimization
  - Self-Evolving Agent
  - Evolutionary Search
date: 2026-10-30
content_hash: 7d6c8b92e34a11f0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self_evolving_prompt_agent_for_system_prompt_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self_evolving_prompt_agent_for_system_prompt_optimization/) for clean math rendering, diagrams, and cross-venue search.

# SePO: Self-Evolving Prompt Agent for System Prompt Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2606.04465](https://arxiv.org/abs/2606.04465)  
**OpenReview**: [https://openreview.net/forum?id=cJX1IpMwgF](https://openreview.net/forum?id=cJX1IpMwgF)  
**Code**: [https://github.com/taowangcheng/SePO](https://github.com/taowangcheng/SePO)  
**Area**: LLM Agent  
**Keywords**: system prompt optimization, self-evolving agent, open-ended evolutionary search, self-referential closure, cross-task generalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self_evolving_prompt_agent_for_system_prompt_optimization/](https://en.papernotes.org/NeurIPS2026/llm_agent/sepo_self_evolving_prompt_agent_for_system_prompt_optimization/)  

## TL;DR
SePO breaks the performance ceiling of hand-crafted prompt optimizers by introducing a self-referential evolutionary framework that jointly optimizes the prompt agent's own system prompt alongside task agents' prompts across a two-stage pre-training and fine-tuning pipeline.

## Background & Motivation
Language model agents have become ubiquitous across complex reasoning, code generation, and multi-step decision-making pipelines. Without altering underlying model weights, system prompt optimization offers an interpretable, modular, and model-agnostic lever to steer agent behavior. Conventional automated optimization frameworks typically employ a dedicated prompt agent that examines evaluation feedback from a task agent on a validation split and proposes refined task prompts.

However, existing frameworks suffer from an asymmetric design limitation: the prompt agent's own system prompt remains hand-engineered and static. Prompt optimizers do not improve as they observe diverse failure cases and tasks. Even multi-level evolutionary frameworks like PromptBreeder maintain a hand-written hyper-mutation prompt at the apex of their meta-stack, leaving the loop unclosed. Similarly, cross-task meta-learning frameworks like MetaSPO keep their meta-optimizer fixed and only produce a single global system prompt, which cannot adapt to the diverse operational constraints of distinct target domains. Consequently, prompt optimization performance remains inherently bounded by human heuristics.

To overcome this structural asymmetry, this paper re-conceptualizes the prompt agent itself as a special task agent whose explicit objective is to refine system prompts. **Core idea: establish a self-referential evolutionary framework, SePO, that treats the prompt agent's own system prompt as an optimization target alongside task agent prompts, amortizing multi-task pre-training of the prompt agent across targeted task fine-tuning to transform prompt optimization from a static tool into an open-ended, generalizable skill.**

## Method

### Overall Architecture
SePO structures system prompt optimization into a two-stage evolutionary search pipeline. The pipeline consists of two stages: pre-training and fine-tuning. In the pre-training stage, the prompt agent operates under a self-referential evolutionary search on a multi-task pool (SePO-Generalist) or a single task (SePO-Specialist), evolving its initial hand-written seed prompt $\tilde{p}^{(0)}$ into a robust optimizer prompt $\tilde{p}^{\star}$. In the fine-tuning stage, the prompt agent fixes $\tilde{p}^{\star}$ as its operational prompt and guides the downstream task agent's system prompt from seed $p^{(0)}$ to an optimized domain-specific prompt $p^{\star}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph STAGE1["Stage 1: Multi-Task Pre-Training of Prompt Agent"]
        direction TB
        A1["Multi-Task Pre-Training Pool<br/>𝒟̃ (Greedy Relevance & Diversity)"] --> B1["Self-Referential Evolution Mechanism<br/>Prompt agent optimizes its own copy p̃"]
        B1 --> C1["Open-Ended Evolutionary Search Archive<br/>Tempered parent sampling + keep_better"]
        C1 --> D1["Evolved Generalist Optimizer Prompt p̃⋆"]
    end
    subgraph STAGE2["Stage 2: Target Task Agent Fine-Tuning"]
        direction TB
        D1 --> E2["Load Evolved Prompt p̃⋆<br/>Frozen as prompt agent system prompt"]
        E2 --> F2["Task Evaluation Batch Feedback<br/>Balanced failures & successes (~1:1)"]
        F2 --> G2["Task System Prompt Evolution<br/>Iterative mutation towards target p"]
        G2 --> H2["Final Optimized Task System Prompt p⋆"]
    end
```

### Key Designs

**1. Self-Referential Evolution Mechanism: Closing the Optimization Loop**
Prior methods leave the prompt agent's system prompt $\tilde{p}$ static while only updating the task prompt $p$. SePO formalizes a "prompt task" $\tilde{T}=(\tilde{\mathcal{D}}, \tilde{S})$. The dataset $\tilde{\mathcal{D}}$ aggregates prompt agent inputs $\tilde{x}=(T, A, E)$ consisting of the task definition $T$, the task agent configuration $A$, and an evaluation batch $E$ of test cases. The scoring function $\tilde{S}$ evaluates whether the proposed prompt $p'$ improves the task agent's accuracy over parent $p$ on $T$. Under this formulation, optimizing the prompt agent's system prompt is written as:
$$\tilde{p}^{\star} = \arg\max_{\tilde{p}} \mathbb{E}_{(T,A,E)\sim\tilde{\mathcal{D}}}\left[\tilde{S}\left(T, A, E, \tilde{A}_{(\tilde{p},\tilde{M},\tilde{W})}(T,A,E)\right)\right]$$
This objective mathematically mirrors standard task agent prompt optimization. During pre-training, the parent prompt $\tilde{p}$ sampled from the archive serves directly as the prompt agent's own operational instruction when generating child prompt $\tilde{p}'$. This self-referential design eliminates the need for an external meta-optimizer, closing the recursive meta-stack.

**2. Open-Ended Evolutionary Search Archive: Retaining Stepping Stones and Preventing Collapse**
To prevent greedy linear search from stagnating in local optima or suffering catastrophic regressions, SePO maintains an archive $\mathcal{A}$ of high-performing candidate prompts. Candidate selection samples parent prompts $a \in \mathcal{A}$ via a tempered, child-count-penalized softmax distribution:
$$\Pr(a) \propto \exp\left(\frac{s_{a} - \max_{b} s_{b}}{\tau}\right) \cdot \frac{1}{(1+c_{a})^{0.4}}, \quad \tau = \max\left(\frac{2}{3}(\max_{b} s_{b} - \min_{b} s_{b}),\, 0.05\right)$$
where $s_a$ represents the empirical accuracy gain of prompt $a$ over its baseline, $c_a$ tracks how many times $a$ has generated children, and the $0.4$ penalty exponent dampens over-sampling of dominant candidates. Temperature $\tau$ dynamically adjusts exploration breadth based on candidate score dispersion. For archive admission, a `keep_better` policy accepts a child into $\mathcal{A}$ only if its score matches or exceeds its parent's within evaluation leeway, ensuring monotonically improving stepping stones.

**3. Greedy Task Selection Strategy: Curating High-Transfer Pre-Training Mixtures**
In SePO-Generalist, the pre-training task mixture dictates the breadth and transferability of the evolved optimizer. SePO applies a greedy selection algorithm over candidate pool $\mathcal{P}$ guided by target suite $\mathcal{T}$ and proxy benchmark tasks $\mathcal{V}$ (AIME'25 and ARC-AGI-1). An LLM judge evaluates pairwise task similarity $\mathrm{TaskSim}$ and format similarity $\mathrm{FormatSim}$ to compute relevance $\mathrm{Rel}(d, t)$, while penalizing redundancy against currently selected tasks $M$:
$$\mathrm{Score}(d \mid M) = \lambda \sum_{t\in\mathcal{T}} \mathrm{Rel}(d, t) + (1-\lambda)\left(1 - \max_{d'\in M}\mathrm{Sim}(d, d')\right)$$
The mixture iteratively appends tasks with the highest marginal score. Evaluating across candidate mixture sizes $\{1, 2, 4, 8\}$ reveals that a size-4 mixture (STEM + ARC-AGI-1 + LIMO + MBPP) strikes the optimal trade-off between task diversity and optimization signal clarity.

### Loss & Training
Optimization operates directly over the discrete prompt space without parameter gradient backpropagation. Each evolution step supplies the prompt agent with an evaluation batch of 16 training examples, balanced at approximately a 1:1 ratio between failure and success cases (prioritizing failures). This balance prevents over-correction on edge cases while supplying concrete improvement signals. Both pre-training and fine-tuning execute for $G=5$ generations with $K=2$ parallel children per generation. The base model architecture decouples the task agent (DeepSeek-V3.2, temperature 0 for deterministic evaluation) from the prompt agent (Gemini 3.1 Pro Preview, high reasoning effort, temperature 1.0 for diverse candidate exploration).

## Key Experimental Results

### Main Results
SePO is evaluated against Manual-CoT, TextGrad (natural language gradient backpropagation), and MetaSPO (cross-task meta-learning) across five diverse benchmarks spanning competition mathematics (AIME'25), abstract reasoning (ARC-AGI-1), graduate-level science (GPQA), code synthesis (MBPP), and logic constraints (Sudoku). Task agents run on DeepSeek-V3.2, and prompt optimizers run on Gemini 3.1 Pro Preview.

| Dataset | Metric | SePO-Generalist (Ours) | SePO-Specialist | MetaSPO | TextGrad | Manual-CoT | Gain vs Manual-CoT |
|---|---|---|---|---|---|---|---|
| AIME'25 | pass@1 | **64.22** | 60.94 | 57.71 | 55.99 | 57.55 | +6.67 |
| ARC-AGI-1 | pass@3 | **43.39** | 37.46 | 37.27 | 34.75 | 37.30 | +6.09 |
| GPQA | pass@1 | **78.18** | 76.72 | 75.51 | 74.44 | 76.46 | +1.72 |
| MBPP | pass@1 | **96.20** | 95.55 | 89.30 | 90.15 | 91.20 | +5.00 |
| Sudoku | pass@1 | **99.90** | 99.80 | 96.80 | 96.60 | 96.95 | +2.95 |
| **Average (Avg.)** | - | **76.38** | 74.09 | 71.32 | 70.39 | 71.89 | **+4.49** |

### Ablation Study
Component ablations isolate the respective contributions of prompt agent self-improvement (pre-training) and archive-based open-ended evolutionary search within SePO-Generalist.

| Config | AIME'25 | ARC-AGI-1 | GPQA | MBPP | Sudoku | Average (Avg.) | Note |
|---|---|---|---|---|---|---|---|
| **SePO-Generalist (Full)** | **64.22** | **43.39** | **78.18** | **96.20** | **99.90** | **76.38** | Full model: multi-task pre-training + archive evolution |
| w/o Self-Improvement | 62.81 | 39.76 | 76.21 | 95.95 | 99.95 | 74.94 | Skips pre-training (uses hand-written prompt agent), -1.44 avg drop |
| w/o Open-Ended Evolution | 57.24 | 41.58 | 73.74 | 91.10 | 99.55 | 72.64 | Replaces archive with linear greedy search, -3.74 avg drop |
| Manual-CoT (Baseline) | 57.55 | 37.30 | 76.46 | 91.20 | 96.95 | 71.89 | Static hand-engineered initial prompts |

### Key Findings
- **Self-improvement expands prompt optimizer capability**: Removing pre-training self-improvement degrades performance notably on ARC-AGI-1 (-3.63 points). Evolving the prompt agent internalizes meta-engineering guidelines (protecting reasoning traces, avoiding superficial over-fitting, and calibrating domain rigor) that hand-written optimizer prompts lack.
- **Archive-based evolution prevents fatal optimization traps**: Replacing the evolutionary archive with a linear greedy search degrades AIME'25 by 6.98 points, falling even below unoptimized Manual-CoT (57.24 vs. 57.55). Greedy search cannot backtrack when encountering brittle candidates that overfit early evaluation batches.
- **Strong zero-shot transfer and model-agnostic robustness**: Sudoku is completely held out of all pre-training mixtures, yet SePO-Generalist improves it from 96.95 to 99.90. Swapping the base models (Gemini 3.1 Flash-Lite for task agent, Claude Opus 4.6 for prompt agent) maintains consistent gains across all five benchmarks, improving average accuracy by +2.13 points over Manual-CoT.

## Highlights & Insights
- **Self-referential closure resolves meta-optimization regress**: By formalizing the prompt agent as a specialized task agent, SePO breaks the infinite regress of needing an external meta-optimizer for the optimizer, creating a fully self-contained evolutionary cycle.
- **Amortized pre-training and fine-tuning economics**: Pre-training the prompt agent on a diverse multi-task pool requires a single $37 investment, which is amortized across downstream fine-tuning tasks ($2.41–$15.51 per task), achieving lower or comparable costs relative to TextGrad and SePO-Specialist while attaining superior accuracy.
- **Spontaneous emergence of defensive prompt heuristics**: The evolved prompt agent naturally develops sophisticated heuristics—such as defensive namespace isolation in Python, self-verification against tokenizer digit-dropping in Sudoku, and strict bans on guessing exam conventions in STEM.

## Limitations & Future Work
- **Diminishing returns with deeper search generations**: Scaling search depth beyond 5 generations exhibits logarithmic saturation, indicating that prompt optimization gains eventually hit the cognitive capacity ceiling of the underlying base models.
- **Benchmark task variety scope**: The evaluation focuses on single-turn reasoning, program synthesis, and puzzles. Broader domains involving long-horizon tool orchestration, multi-turn stateful dialogue, and open-ended embodied planning remain unexamined.
- **Extending self-referential evolution to full agent scaffolds**: Future iterations could extend self-referential evolutionary search from natural language prompts to executable tool definitions, memory retrieval policies, and multi-agent communication topologies.

## Related Work & Insights
- **vs TextGrad**: TextGrad simulates textual gradient descent across execution graphs but keeps its gradient-generation prompt static; SePO evolves the prompt agent itself, discovering adaptive prompt engineering tactics that outperform static gradient updates.
- **vs MetaSPO**: MetaSPO meta-learns a single static global prompt that struggles to capture disparate task needs; SePO learns a reusable prompt optimization skill that customizes targeted system prompts for each downstream task.
- **vs PromptBreeder**: PromptBreeder introduces a dual-level mutation stack but caps it with an un-evolved hyper-mutation prompt; SePO closes the loop via a unified self-referential architecture where the prompt agent optimizes its own copy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant, self-contained formulation of self-referential system prompt evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across five distinct reasoning benchmarks with ablations, cost analysis, and model-swap testing.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically formal, structured narrative with qualitative prompt comparisons.
- Value: ⭐⭐⭐⭐⭐ Demonstrates a practical and cost-effective pathway toward self-evolving autonomous LLM agent systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention-guided_prompt_optimization_for_multi_agent_systems/)
- [\[ACL 2026\] Agent-GWO: Collaborative Agents for Dynamic Prompt Optimization in Large Language Models](../../ACL2026/llm_agent/agent-gwo_collaborative_agents_for_dynamic_prompt_optimization_in_large_language.md)
- [\[ICML 2026\] MASPOB: Multi-Agent Prompt Optimization via GNN Surrogate + LinUCB + Coordinate Ascent](https://en.papernotes.org/ICML2026/llm_agent/maspob_bandit-based_prompt_optimization_for_multi-agent_systems_with_graph_neura/)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)

</div>

<!-- RELATED:END -->
