---
title: >-
  [Paper Note] Self-Compacting Language Model Agents
description: >-
  [NeurIPS 2026][LLM Agent][Context Compaction] Introduces SelfCompact, a training-free adaptive context compaction scaffold that pairs an inline summarization tool with a lightweight rubric probe, enabling models to autonomously identify closed reasoning units and compact trajectories, cutting token costs by 30–70% while improving reasoning accuracy.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Context Compaction"
  - "Agent Scaffold"
  - "Context Rot"
  - "Adaptive Summarization"
  - "KV Cache Reuse"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/self-compacting_language_model_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/self-compacting_language_model_agents/) for clean math rendering, diagrams, and cross-venue search.

# Self-Compacting Language Model Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2606.23525](https://arxiv.org/abs/2606.23525)  
**Paper**: [https://arxiv.org/abs/2606.23525](https://arxiv.org/abs/2606.23525)  
**Code**: [https://github.com/tianjianl/selfcompact](https://github.com/tianjianl/selfcompact)  
**Area**: LLM Agent  
**Keywords**: Context Compaction, Agent Scaffold, Context Rot, Adaptive Summarization, KV Cache Reuse  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/self-compacting_language_model_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/self-compacting_language_model_agents/)  

## TL;DR
Introduces SelfCompact, a training-free adaptive context compaction scaffold that pairs an inline summarization tool with a lightweight rubric probe, enabling models to autonomously identify closed reasoning units and compact trajectories, cutting token costs by 30–70% while improving reasoning accuracy.

## Background & Motivation
As frontier language model agents pursue increasingly complex tasks across expanding time horizons, the reasoning and interaction trajectories they generate have grown dramatically. In competition mathematical reasoning, deliberative models routinely produce tens of thousands of tokens within extended chains of thought. Similarly, in deep-research browsing and code agent benchmarks, trajectories routinely stretch across hundreds of interactive turns, aggregating search results, bash outputs, and intermediate scratchpads. However, maintaining this single rolling context carries an acute, hidden penalty: early false starts, abandoned search branches, and stale hypotheses linger in the prompt, exerting a severe cognitive anchoring effect (contextual drag) that derails subsequent generation—a failure mode broadly characterized as context rot.

Prevailing industrial and academic agent scaffolds counteract this degradation via rigid, content-agnostic heuristics. Most frameworks trigger trajectory summarization or truncation at predetermined fixed token thresholds (e.g., when usage exceeds 30% of the context window) or every fixed number of rounds. Because these triggers are entirely blind to the semantic structure of the agent's reasoning, they cannot distinguish an agent mid-derivation or deep in an exploratory search branch from one that has just resolved a sub-problem or converged on verified facts. The consequence is highly asymmetric: while a well-timed compression clears stale clutter, an ill-timed compression wipes out the partial results and premises necessary to continue, forcing the model into unguided guessing. Conversely, simply exposing an unguided summarization tool to open-weight models yields brittle behavior, as models lack the introspective awareness to reliably self-diagnose context decay.

To resolve this fundamental tension between context rot and indiscriminate context truncation, this paper restores the decision of when and how to compact to the language model agent itself while scaffolding it with explicit behavioral criteria. **Core idea: develop SelfCompact, a training-free inference-time scaffold that pairs an inline summarization tool with a lightweight rubric-based probe, empowering the model to autonomously identify closed reasoning units and trigger compression on cached KV prefixes without retraining or external verifiers.**

## Method

### Overall Architecture
SelfCompact structures the execution flow of long-horizon reasoning and search agents into a unified, semantics-aware cycle that replaces blind interval-based truncation with event-driven adaptive compaction. Operating on a single inference engine without external verifiers or parameter updates, the agent conducts standard generation (multi-round mathematical deliberation or tool-augmented ReAct loops). At predetermined probe intervals (measured in generated tokens for math or tool calls for agentic search), the scaffold appends a structured, lightweight Rubric Probe to the end of the context while preserving the existing KV cache of the trajectory.

The agent evaluates its own trace against the rubric to emit a binary verdict: if the current sub-problem remains unresolved or mid-derivation, it emits continue, prompting the scaffold to immediately pop the probe from the context and resume clean execution; if a sub-task has concluded or verified facts have crystallized, it emits compress. Upon a compress verdict, the scaffold appends a summarization prompt to distill the trajectory into a concise summary, performs a prefix hard-reset replacing the history with the condensed summary, and resumes generation from this lightweight prefix.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Input & Prompt"] --> B["Autoregressive Rollout & Tool Execution"]
    B --> C{"Probe Interval Reached?"}
    C -->|No / Within Window| B
    C -->|Yes| D["Lightweight Rubric Probe<br/>KV-reused Closed-Unit Evaluation"]
    D --> E{"Verdict rt"}
    E -->|continue Resume Search| F["Probe Revert & Seamless Rollout<br/>Pop probe tokens & continue"]
    F --> B
    E -->|compress Trigger Compaction| G["Inline Summarizer Execution<br/>Append prompt & distill summary"]
    G --> H["Prefix Hard Reset & History Update<br/>Re-anchor prompt with summary"]
    H --> B
```

### Key Designs

**1. Rubric-Gated Metacognitive Probing: Bridging the Introspective Gap**
Simply offering a `<summarize>` tool to open-weight models results in erratic tool invocation: models either invoke it indiscriminately during delicate reasoning steps or fail to invoke it entirely when context rots. SelfCompact addresses this metacognitive deficit by introducing a task-tailored rubric probe. The probe explicitly formalizes structural criteria, instructing the model to emit compress only when a distinct sub-problem is resolved or an agentic search trajectory has converged upon verifiable facts, while enforcing continue when mid-derivation or stuck in an unpromising branch. Crucially, the probe requires verbatim quotes from the trajectory as evidence before confirming compression, turning a vague self-diagnosis task into verifiable text matching that stabilizes compaction decisions across open-weight models.

**2. Probe Revert and Seamless Trajectory Preservation: Zero-Interference Rollout**
Because periodic probing occurs frequently across extended horizons, evaluation instructions must never pollute the agent's ongoing task context or bias subsequent tool calls. When the probe evaluates the trajectory and yields continue, the SelfCompact scaffold executes an exact state rollback via consecutive operations $\text{pop}(\mathcal{C}, r_t)$ and $\text{pop}(\mathcal{C}, P_R)$. This mechanism fully removes both the rubric prompt and the model's verdict from the rolling context $\mathcal{C}$, restoring the trajectory precisely to $(x, y_{1:t})$. The agent proceeds seamlessly along its original reasoning trajectory without residual prompt baggage or fragmented attention.

**3. Prefix Hard Reset and Cache-Aware Execution: Asymmetric Cost Savings**
Naive context summarization pipelines re-encode full trajectories or deploy auxiliary LLMs, incurring catastrophic $\mathcal{O}(L^2)$ prefill overheads. SelfCompact leverages the prefix-caching mechanics of modern autoregressive serving: both the rubric probe $P_R$ and summarizer prompt $P_S$ are appended as user messages to the live trajectory $(x, y_{1:t})$, reusing existing KV caches entirely. The rubric probe contributes only a minimal number of output tokens ($\sim 60$ tokens) at cached read rates. Only when a compress verdict fires does the model generate a concise summary $\tilde{y}$ of length $\ell \ll L$ and execute a hard context reset $\mathcal{C} \leftarrow x \circ \tilde{y}$. All subsequent generation rounds attend strictly to the compacted prefix, yielding a $20\times \sim 80\times$ prompt shrinkage that amortizes the minor probing overhead and slashes overall execution cost.

### Loss & Training
SelfCompact is an entirely training-free, inference-time scaffolding framework. It requires no supervised fine-tuning (SFT) on trajectory data and no reinforcement learning (RL) reward tuning. All evaluations on the four Qwen mathematical reasoning models and three deployed search agents (GLM, MiniMax, MiMo) were performed directly using frozen off-the-shelf checkpoints, highlighting its seamless, plug-and-play adaptability across diverse architectures.

## Key Experimental Results

### Main Results
The framework was evaluated across six demanding benchmarks spanning competition mathematics (IMO-Answerbench, HMMT Nov 2025, HMMT Feb 2026) and deep agentic search (BrowseComp, BrowseComp-Plus, DeepSearchQA) across seven open-weight foundation models.

On competition mathematics benchmarks, SelfCompact consistently outperformed both uncompressed baselines and budget-matched fixed-interval summarization across 11 out of 12 model-benchmark configurations:

| Model | Method | IMOBench | HMMT Nov 25 | HMMT Feb 26 | Avg. Acc. (%) |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct | No Compaction [16k] | 38.9 | 40.8 | 36.5 | 38.7 |
| Qwen3-4B-Instruct | Fixed Interval Summary [44k] | 41.4 | 44.0 | 39.2 | 41.5 |
| Qwen3-4B-Instruct | **SelfCompact (Ours)** [48k] | **45.5** | **47.8** | **42.1** | **45.1** |
| Qwen3-30B-A3B-Instruct | No Compaction [16k] | 45.2 | 54.7 | 51.9 | 50.6 |
| Qwen3-30B-A3B-Instruct | Fixed Interval Summary [26k] | 48.7 | 57.3 | **58.7** | 54.9 |
| Qwen3-30B-A3B-Instruct | **SelfCompact (Ours)** [29k] | **52.1** | **59.4** | 57.6 | **56.4** |
| Qwen3.5-9B (Thinking Disabled) | No Compaction [16k] | 25.0 | 38.2 | 34.2 | 32.5 |
| Qwen3.5-9B (Thinking Disabled) | Fixed Interval Summary [90k] | 33.4 | 42.1 | 44.9 | 40.1 |
| Qwen3.5-9B (Thinking Disabled) | **SelfCompact (Ours)** [93k] | **41.4** | **48.2** | **52.3** | **47.3** |
| Qwen3.5-4B (Thinking Disabled) | No Compaction [16k] | 16.9 | 26.4 | 22.5 | 21.9 |
| Qwen3.5-4B (Thinking Disabled) | Fixed Interval Summary [64k] | 27.4 | 35.5 | 29.1 | 30.7 |
| Qwen3.5-4B (Thinking Disabled) | **SelfCompact (Ours)** [67k] | **34.1** | **37.4** | **30.0** | **33.8** |

On agentic search benchmarks, SelfCompact unlocked substantial accuracy gains while slashing per-question dollar costs by 30% to 70%:

| Agent Model | Context Scaffold | BrowseComp Acc. / Cost | BrowseComp-Plus Acc. / Cost | DeepSearchQA Acc. / Cost | Overall Acc. / Cost |
|---|---|---|---|---|---|
| GLM-4.7-Flash | No Compaction | 30.1% / $0.14 | 45.6% / $0.12 | 34.2% / $0.13 | 36.6% / $0.13 |
| GLM-4.7-Flash | Fixed-interval (30% threshold) | 35.4% / $0.06 | 50.0% / $0.04 | 39.1% / $0.05 | 41.5% / $0.05 |
| GLM-4.7-Flash | Keep-last-N | 33.5% / $0.05 | 51.4% / $0.03 | 38.8% / $0.04 | 41.2% / $0.04 |
| GLM-4.7-Flash | **SelfCompact (Ours)** | **41.2%** / $0.10 | **54.1%** / $0.04 (-67%) | **44.0%** / $0.07 | **46.4%** / $0.07 (-46%) |
| MiniMax-M2.5 | No Compaction | 47.2% / $0.19 | 62.0% / $0.19 | 52.0% / $0.19 | 54.6% / $0.19 |
| MiniMax-M2.5 | Fixed-interval (30% threshold) | 55.3% / $0.07 | 65.9% / $0.04 | 56.7% / $0.06 | 59.3% / $0.06 |
| MiniMax-M2.5 | **SelfCompact (Ours)** | **59.3%** / $0.09 | **71.2%** / $0.07 (-63%) | **61.3%** / $0.08 | **63.9%** / $0.08 (-58%) |
| MiMo-V2-Flash | No Compaction | 42.7% / $0.27 | 57.6% / $0.24 | 46.5% / $0.25 | 48.9% / $0.25 |
| MiMo-V2-Flash | Fixed-interval (30% threshold) | 51.6% / $0.14 | 60.2% / $0.14 | 52.3% / $0.14 | 54.7% / $0.14 |
| MiMo-V2-Flash | **SelfCompact (Ours)** | **57.9%** / $0.11 | **62.9%** / $0.16 (-33%) | **56.8%** / $0.13 | **59.2%** / $0.13 (-48%) |

### Ablation Study
To isolate the exact contribution of the rubric versus autonomous tool availability, the authors ablated the rubric probe on agentic search and competition math:

| Model & Setting | BrowseComp | BrowseComp-Plus | DeepSearchQA | Avg. Acc. (%) | Note |
|---|---|---|---|---|---|
| GLM-4.7-Flash (No Compaction) | 30.1 | 45.6 | 34.2 | 36.6 | Baseline suffered from severe context rot |
| GLM-4.7-Flash (Fixed-interval) | 35.4 | 50.0 | 39.1 | 41.5 | Blind interval compaction degraded mid-steps |
| GLM-4.7-Flash (SelfCompact w/o rubrics) | 33.6 | 51.9 | 37.6 | 41.0 | Tool alone led to erratic, poorly-timed calls |
| **GLM-4.7-Flash (SelfCompact Full)** | **41.2** | **54.1** | **44.0** | **46.4** | Rubric guided compaction to closed reasoning units |

A parallel ablation on IMO-Answerbench with Qwen3-4B-Instruct demonstrated that removing the rubric lowered accuracy to 40.9%, trailing even the fixed-interval baseline (41.4%) and falling far short of full SelfCompact (45.5%).

### Key Findings
- **Rubrics Are Indispensable for Effective Compaction**: Providing models with the summarization tool alone causes performance to collapse by 5.4 percentage points on agentic search, matching or falling below naive periodic compaction. Off-the-shelf models cannot intrinsically evaluate when trajectories rot without explicit rubric guidance.
- **Fixed Compaction Incurs High Deleterious Transition Rates**: Tracking state transitions across 12 fixed-interval compaction calls on Qwen3-4B revealed that while 1,486 calls flipped answers from wrong to correct, 1,009 calls (40.4% of transitions) actively corrupted correct intermediate answers into wrong ones. An oracle policy suppressing summarization when answers are correct reaches 52.9% accuracy (+11.5% over fixed-interval), underscoring immense headroom for adaptive timing.
- **Outsized Dividends on Complex Long-Horizon Tasks**: Stratifying BrowseComp-Plus questions into five difficulty quintiles by baseline token consumption revealed that while all strategies perform comparably on simple queries, SelfCompact yields massive 5–20 percentage point gains on the hardest quintiles where trajectories accumulate extreme context.

## Highlights & Insights
- **Inference-Time Metacognition Without Retraining**: Rather than incurring heavy post-training costs via reinforcement learning to teach compaction policies, SelfCompact demonstrates that structured prompting rubrics reliably elicit metacognitive self-compaction from frozen open-weight models.
- **Asymmetric Prefix-Cached KV Architecture**: Formulating both probe verification and summarization as sequential user-role message appends ensures zero redundant prefill on existing trajectories, keeping decision overhead virtually negligible compared to downstream context savings.
- **Operationalizing Closed Reasoning Units**: Bridges the conceptual gap between raw token limits and semantic reasoning states, demonstrating that anchoring context compaction to task convergence points eliminates destructive forgetting.

## Limitations & Future Work
- **Untested Metacognitive Frontiers**: Evaluations were scoped entirely to open-weight model families; frontier proprietary models (e.g., Claude Opus 4.7, GPT-5.5) with advanced intrinsic introspection may exhibit different tool-invocation dynamics.
- **Absence of Reinforcement Learning Distillation**: The rubric currently acts as an external inference scaffold; amortizing the rubric probe via RL post-training to distill compaction triggers directly into weights represents a promising frontier.
- **Bottlenecks in Single-Pass Summarization**: For hyper-extended horizons spanning hundreds of turns, single-pass textual summaries may suffer from information density ceilings, suggesting integration with hierarchical memory or structured graphs.

## Related Work & Insights
- **vs ReasoningCache / InftyThink / ReSum**: Prior context compaction scaffolds enforce periodic summarization at fixed token thresholds, discarding partial derivations mid-search. SelfCompact gates summarization on semantic convergence, preventing destructive forgetting.
- **vs RL-Trained Compaction (Memento / Motif / LightThinker++)**: Existing self-summarizing agents mandate extensive post-training via SFT or RL. SelfCompact is entirely training-free and operates via inference-time scaffolding.
- **vs Low-Level KV Cache Eviction (SnapKV / StreamingLLM)**: Cache eviction methods drop attention keys and values non-transparently at the tensor level. SelfCompact produces interpretable, human-readable natural language summaries that preserve inspectability and reasoning continuity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant training-free rubric framework operationalizing semantic-aware context compaction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across seven models, six competitive benchmarks, and detailed token-cost accounting.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition with persuasive transition analyses demonstrating fixed-threshold failure modes.
- Value: ⭐⭐⭐⭐⭐ High-impact, plug-and-play architecture offering immediate cost reduction and accuracy gains for long-horizon agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PACE: Two-Timescale Self-Evolution for Small Language Model Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/pace_two-timescale_self-evolution_for_small_language_model_agents/)
- [\[NeurIPS 2026\] Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://en.papernotes.org/NeurIPS2026/llm_agent/democratizing_tool_learning_with_environments_fully_simulated_by_a_free_8b_langu/)
- [\[NeurIPS 2026\] Joint Optimization of Tool Creation and Use for Large Language Model Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/joint_optimization_of_tool_creation_and_use_for_large_language_model_agents/)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[AAAI 2026\] Time, Identity and Consciousness in Language Model Agents](../../AAAI2026/llm_agent/time_identity_and_consciousness_in_language_model_agents.md)

</div>

<!-- RELATED:END -->
