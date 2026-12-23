---
title: >-
  [Paper Note] The Era of Agentic Organization: Learning to Organize with Language Models
description: >-
  [NeurIPS 2026][Reasoning][Agentic Organization] This paper proposes an agentic organization paradigm and asynchronous thinking mechanism (AsyncThink), integrating Fork-Join actions directly into autoregressive text generation and training models via format SFT and concurrency-rewarded GRPO, achieving a 28% reduction in inference latency over parallel thinking while enhancing accuracy.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "Agentic Organization"
  - "Asynchronous Thinking"
  - "Reinforcement Learning"
  - "Fork-Join Protocol"
  - "Critical-Path Latency"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/) for clean math rendering, diagrams, and cross-venue search.

# The Era of Agentic Organization: Learning to Organize with Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.26658](https://arxiv.org/abs/2510.26658)  
**Code**: [https://aka.ms/GeneralAI](https://aka.ms/GeneralAI)  
**Area**: LLM Reasoning  
**Keywords**: Agentic Organization, Asynchronous Thinking, Reinforcement Learning, Fork-Join Protocol, Critical-Path Latency  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/)  

## TL;DR

This paper proposes an agentic organization paradigm and asynchronous thinking mechanism (AsyncThink), integrating Fork-Join actions directly into autoregressive text generation and training models via format SFT and concurrency-rewarded GRPO, achieving a 28% reduction in inference latency over parallel thinking while enhancing accuracy.

## Background & Motivation

Chain-of-thought prompting coupled with reinforcement learning has substantially pushed the frontiers of single-agent reasoning. However, when confronting deeply intricate problems, solitary inference chains inevitably hit ceiling effects imposed by single-model capacity and context degradation. Building collective agent organizations has emerged as a natural path to scale intelligence. Nevertheless, existing multi-path and parallel thinking approaches predominantly rely on independent sampling of complete reasoning trajectories followed by post-hoc majority voting or summary aggregation, which severely limits inference speed due to long-tail stragglers and aggregation overheads.

The fundamental tension in multi-agent and parallel reasoning lies in the conflict between adaptive flexibility and coordination latency: handcrafted pipelines follow rigid topologies that fail to match the varying needs of diverse queries—some requiring step-by-step sequential deduction while others benefit from exploratory divide-and-conquer. More crucially, manually optimizing coordination topologies across all reasoning paths is intractable, and learning organizational behaviors end-to-end has lacked a unified protocol and effective optimization framework.

The authors address this by drawing an explicit analogy to multiprocess concurrency in computer systems, unifying global task dispatching and local execution within native autoregressive text generation. **Core idea: introduce an asynchronous thinking (AsyncThink) paradigm with a text-based Fork-Join protocol between an organizer and workers, and train the model via a two-stage pipeline combining format cold-start with concurrency-rewarded non-sequential GRPO to learn dynamic reasoning organization.**

## Method

### Overall Architecture

AsyncThink structures an agent pool of capacity $c$ into a single coordinator (Organizer) and up to $c-1$ workers, all powered by identical underlying model weights. Inference begins with the organizer receiving the user prompt: the organizer emits regular reasoning thoughts alongside specialized action tags in autoregressive decoding. When an exploration branch is required, it emits a `Fork` tag assigning a sub-query to an available worker. While workers decode their individual reasoning chains concurrently, the organizer does not stall; it continues executing its primary thread or forking additional jobs. Only when intermediate findings become indispensable does the organizer emit a `Join` tag, synchronizing with the designated worker and merging the takeaways into its context, before ultimately yielding the final answer.

The pipeline spans textual protocol parsing, non-blocking concurrent decoding scheduling, two-stage policy training, and dynamic programming critical-path evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Query & System Prompt"] --> B["Organizer Main-Thread Decoding<br/>Generates thoughts & action tags"]
    B -->|Encounter Fork Action| C["Dynamic Job Dispatching<br/>Assigns sub-query ID to idle worker"]
    C --> D["Worker Concurrent Decoding<br/>Explores sub-task & returns concise takeaway"]
    B -->|Non-blocking Main Execution| E["Organizer Parallel Thinking & Scheduling"]
    E -->|Encounter Join Action| F["Asynchronous Synchronization & Context Merge<br/>Pauses if needed & appends worker takeaway"]
    D -.->|Complete Execution| F
    F --> G["Final Termination & Answer Generation"]
```

### Key Designs

**1. Pure-Text Organizer-Worker Thinking Protocol: Dynamic Scheduling Without Structural Modifications**

Conventional multi-agent frameworks introduce heavy external state machines or hard-coded message brokers that remain disjoint from the model's inner decoding process. AsyncThink encapsulates multiprocess operating system concepts into four primitive actions accessible directly within standard autoregressive text generation. The organizer can emit `Think` (advancing main-thread decoding), `Fork` (dispatching jobs via `⟨FORK-i⟩ sub-query ⟨/FORK-i⟩`), `Join` (requesting worker output via `⟨JOIN-i⟩` and appending the completed result `⟨JOIN-i⟩ returned text ⟨/JOIN-i⟩`), and `Answer` (concluding inference). Meanwhile, workers execute sub-queries independently and reply via `⟨RETURN⟩ takeaway ⟨/RETURN⟩`. This design allows arbitrary directed acyclic graph (DAG) reasoning topologies to be generated natively in token space, naturally subsuming sequential thinking and parallel voting as special boundary cases.

**2. Random-Topology Cold-Start Format Fine-Tuning: Escaping Mode Collapse to Enable Exploratory Plasticity**

Because standard pre-training corpora completely lack Fork-Join organizational traces, initializing policy learning directly from scratch causes immediate training instability. The authors observed that prompting strong proprietary models (like GPT-4o) naively yields severe topological collapse: traces degenerate either into strictly alternating Fork-Join pairs (a serialized chain) or an all-Fork-then-all-Join pattern (static batching), which eliminates any exploratory capacity. To preserve plasticity, the cold-start phase injects randomly sampled organizational action sequences into synthesis prompts, curating balanced synthetic trajectories spanning diverse concurrency topologies. Applying supervised fine-tuning (SFT) on these verified traces equips the base model with legal syntactic execution while keeping its organizational policy flexible for subsequent reinforcement learning.

**3. Concurrency-Rewarded Non-Sequential GRPO Optimization: Balancing Accuracy and Latency**

Supervised format tuning solely imparts syntactical compliance; the model still cannot dynamically decide when to fork sub-tasks versus reasoning sequentially. To learn optimal organization end-to-end, the framework adapts Group Relative Policy Optimization (GRPO) to non-sequential episodes comprising one organizer trace coupled with multiple worker traces. Advantage estimation is computed over the entire collective episode and distributed across all valid tokens generated by both roles, with worker-returned tokens in the organizer context masked out during loss calculation. Crucially, optimization is guided by a composite reward balancing final-answer accuracy $R_{\text{A}}$, format violation penalties $R_{\text{FE}}$, and a thinking concurrency reward $R_{\eta}$:

$$R_i = \begin{cases} R_{\text{FE}}, & \text{trace $i$ contains format errors} \\ R_{\text{A}} + \lambda R_{\eta}, & \text{otherwise} \end{cases}$$

Here the concurrency ratio $\eta = \frac{1}{T} \sum_{t=1}^T a_t$ measures active worker count $a_t$ across global decoding steps $t$ against the critical-path latency $T$, with $R_{\eta} = \min(\eta/c, \tau)/\tau$. The saturation threshold $\tau$ prevents the agent from reward-hacking excessive idle parallelism over actual solution correctness, compelling the model to discover compact, latency-efficient organizational graphs.

### A Worked Example

Consider solving a Multi-Solution Countdown problem with target 888 under an agent pool capacity $c=2$:
1. **Task Ingestion**: The organizer analyzes the candidate number set and determines that discovering multiple disparate routes requires splitting arithmetic strategies.
2. **Sub-Task Dispatch (Fork)**: The organizer issues `⟨FORK-1⟩ Explore arithmetic combinations heavily utilizing multiplication to approximate 888 ⟨/FORK-1⟩`.
3. **Concurrent Execution**: Worker 1 initiates decoding to test factorizations in parallel; concurrently, the organizer does not idle, continuing on its own thread to explore additive/subtractive compositions.
4. **Synchronization (Join)**: The organizer invokes `⟨JOIN-1⟩`, pausing briefly until Worker 1 delivers a verified solution `((12 * 74) ...)`, which is appended directly to the organizer prompt.
5. **Incremental Dispatch & Resolution**: Reviewing its coverage, the organizer notes the requirement for four distinct expressions, launches a targeted second Fork-Join phase for remaining combinations, and merges all findings to finalize four distinct correct formulas.

### Loss & Training

- **Backbone & SFT Configuration**: Built upon Qwen3-4B base. Trained for 11K steps on Multi-Solution Countdown ($10^{-6}$ learning rate, batch size 128) and 400 steps on DeepScaleR math synthesis ($2 \times 10^{-6}$ learning rate, batch size 128).
- **Reinforcement Learning Hyperparameters**: Optimized using GRPO with learning rate $10^{-6}$; 32 sampled trajectories per query for MCD ($c=2$) and 8 trajectories for math reasoning ($c=4$). Worker response limits are set to 512 or 2K tokens per sub-query, with organizer decoding budgets refreshed after each Join.
- **Evaluation Metric Formulation**: Evaluated using a rigorous dynamic programming formulation of Critical-Path Latency over the DAG, capturing the exact lower bound of sequential decoding steps with synchronization barriers rather than ungrounded raw token counts.

## Key Experimental Results

### Main Results

Primary evaluations on mathematical competition benchmarks (AIME-24, AMC-23) and Multi-Solution Countdown (MCD) measure final-answer accuracy alongside critical-path latency (decoding steps).

| Benchmark / Dataset | Metric | AsyncThink (Ours) | Sequential (L2K) | Parallel (L2K) | Relative Gain |
|---|---|---|---|---|---|
| AIME-24 | Accuracy (%) $\uparrow$ | **38.7** | 35.3 | **38.7** | Matches parallel, +3.4% over sequential |
| AIME-24 | Latency (steps) $\downarrow$ | **1468.0** | 2048.0 | 2048.0 | **-28.3%** vs. Parallel-L2K |
| AMC-23 | Accuracy (%) $\uparrow$ | **73.3** | 67.0 | 72.8 | +6.3% over sequential, +0.5% over parallel |
| AMC-23 | Latency (steps) $\downarrow$ | **1459.5** | 2001.1 | 2031.4 | **-28.2%** vs. Parallel-L2K |
| MCD (All Correct) | Accuracy (%) $\uparrow$ | **89.0** | 68.6 | 70.5 | +20.4% over sequential, +18.5% over parallel |

### Ablation Study

Ablation investigations on Multi-Solution Countdown and AMC-23 quantify the contributions of the concurrency reward $R_{\eta}$, format SFT, and the RL optimization stage:

| Configuration | MCD Acc (%) | MCD Concurrency $\eta$ | MCD Latency | AMC-23 Acc (%) | AMC-23 Concurrency $\eta$ | AMC-23 Latency | Notes |
|---|---|---|---|---|---|---|---|
| Full AsyncThink | **89.0** | **64.7** | 4525.4 | **73.3** | **44.8** | 1459.5 | Complete two-stage pipeline |
| w/o Concurrency Reward ($R_{\eta}$) | 85.3 | 61.3 | 6250.6 | 71.3 | 26.1 | 1933.3 | Severe latency inflation without concurrency incentives |
| w/o Format SFT | 64.8 | 50.0 | 3433.6 | 54.9 | 25.0 | 1007.7 | Collapses into rigid single-worker topology ($\eta=1/c$) |
| w/o Reinforcement Learning (RL) | 0.0 | 49.2 | 1987.6 | 3.6 | 33.3 | 1396.9 | Acquires syntax but lacks task execution policy |

### Key Findings

- **Superior Accuracy-Latency Pareto Frontier**: AsyncThink consistently achieves higher or matching reasoning accuracy while shortening critical-path latency by roughly 28% compared to parallel thinking, overcoming straggler delays inherent to independent voting pipelines.
- **Syntactic Pre-training Governs Structural Plasticity**: Skipping format SFT leads to severe policy collapse where the concurrency ratio locks at the trivial lower bound ($\eta = 1/c$), demonstrating that random topological exposure in cold-start is indispensable.
- **Out-of-Domain Organizational Transfer**: Trained exclusively on simple countdown tasks, AsyncThink successfully generalizes zero-shot to $4 \times 4$ Sudoku with 89.4% accuracy (outperforming sequential at 65.7% and parallel at 84.2%), while actively discovering coherent Fork-Join graphs on complex graph theory and genetics problems.

## Highlights & Insights

- **Systems-Inspired Architectural Framing**: Establishes an elegant correspondence between distributed computing paradigms (CPU cores, thread pools, multiprocess scheduling) and multi-agent reasoning, providing a principled foundation for future inference engines.
- **Zero Architectural Overhead**: Embeds asynchronous execution logic entirely within natural language tokens, retaining full interoperability with standard auto-regressive model architectures and inference runtimes.
- **Formalized Critical-Path Benchmark**: Avoids the prevalent pitfall in multi-agent evaluations of masking latency inflation, formalizing a DP-based critical-path metric for realistic concurrent reasoning benchmarking.

## Limitations & Future Work

- **Homogeneous Model Assumption**: The current framework instantiates workers and organizers using identical model weights, leaving heterogeneous agent pools (e.g., specialized coders, calculators, web searchers) unexplored.
- **Single-Tier Organization**: The interaction structure is restricted to flat organizer-worker hierarchies, lacking recursive mechanisms where workers can dynamically act as sub-organizers for deeper divide-and-conquer.
- **Textual Communication Bottleneck**: Information exchange between workers and organizers relies entirely on context window appending, which may cause context bloat and memory strain on extremely long-horizon tasks.

## Related Work & Insights

- **vs. Parallel Thinking / Self-Consistency (Yao et al., Wang et al.)**: Prior paradigms sample isolated, full-length trajectories and perform brute-force post-hoc voting, whereas AsyncThink executes dynamic, localized sub-query branching and on-demand merging to minimize wall-clock latency.
- **vs. Parallel-R1 (Zheng et al., 2025)**: Parallel-R1 learns to split parallel reasoning branches mid-generation, whereas AsyncThink establishes distinct Organizer-Worker role specialization and dynamic heterogeneous sub-problem dispatching.
- **vs. LLM Multi-Agent Frameworks (AutoGen / MetaGPT)**: Traditional multi-agent environments rely on handcrafted persona prompts and static communication graphs; AsyncThink demonstrates that organizational coordination policies can be learned end-to-end via reinforcement learning.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates the learning-to-organize paradigm, embedding multiprocess Fork-Join scheduling directly into autoregressive tokens optimized via non-sequential GRPO.
- Experimental Thoroughness: ⭐⭐⭐⭐ Evaluated across countdown, competition mathematics, Sudoku, and cross-domain reasoning, complemented by rigorous critical-path DP metrics and component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean conceptual analogies, unambiguous protocol specifications, rigorous mathematical formalisms, and highly informative diagrams.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational, latency-conscious framework for scaling test-time compute through learned agentic organizations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Scaling Agentic Reinforcement Learning for Tool-Integrated Reasoning in VLMs](../../CVPR2026/llm_reasoning/scaling_agentic_reinforcement_learning_for_tool-integrated_reasoning_in_vlms.md)
- [\[ICLR 2026\] Agentic Reinforcement Learning with Implicit Step Rewards](../../ICLR2026/llm_reasoning/agentic_reinforcement_learning_with_implicit_step_rewards.md)
- [\[AAAI 2026\] Small Language Models for Efficient Agentic Tool Calling: Outperforming Large Models with Targeted Fine-tuning](../../AAAI2026/llm_reasoning/small_language_models_for_efficient_agentic_tool_calling_outperforming_large_mod.md)
- [\[ICML 2026\] MOSAIC: Learning When to Act or Refuse — Guarding Agentic Reasoning Models for Safe Multi-step Tool Use](../../ICML2026/llm_reasoning/learning_when_to_act_or_refuse_guarding_agentic_reasoning_models_for_safe_multi-.md)
- [\[NeurIPS 2025\] The Ouroboros of Benchmarking: Reasoning Evaluation in an Era of Saturation](../../NeurIPS2025/llm_reasoning/the_ouroboros_of_benchmarking_reasoning_evaluation_in_an_era_of_saturation.md)

</div>

<!-- RELATED:END -->
