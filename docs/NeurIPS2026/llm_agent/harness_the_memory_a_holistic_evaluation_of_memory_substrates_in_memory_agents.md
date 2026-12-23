---
title: >-
  [Paper Note] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents
description: >-
  [NeurIPS 2026][Others][Agent Memory] Controlled evaluation of 11 memory substrates across 4 benchmarks and 26 metrics reveals opposing Pareto frontiers between dialogue QA and sequential decision-making.
tags:
  - NeurIPS 2026
  - Others
  - Agent Memory
  - Memory Substrates
  - Benchmark
date: 2026-10-30
content_hash: db05e9bfa8349b1a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents/) for clean math rendering, diagrams, and cross-venue search.

# Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2608.15008](https://arxiv.org/abs/2608.15008)  
**OpenReview**: [https://openreview.net/forum?id=tyh2XeFgOJ](https://openreview.net/forum?id=tyh2XeFgOJ)  
**Code**: [https://github.com/wc-huang/memory-harness](https://github.com/wc-huang/memory-harness)  
**Area**: LLM Agent  
**Keywords**: agent memory, memory substrates, memory routing, attention dilution, evaluation benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents/)  

## TL;DR
This paper establishes the first controlled harness evaluation isolating memory substrates across 11 methods in 7 families, demonstrating that long-context factual QA and sequential decision-making occupy disjoint Pareto frontiers and exhibit inverted retrieval-depth scaling due to attention dilution.

## Background & Motivation
Foundation model agents are rapidly progressing from single-turn assistants into long-horizon autonomous systems. Whether software engineering agents tracking context across pull requests, autonomous web agents learning navigation habits over repeated sessions, or companion assistants remembering evolving user preferences across hundreds of dialogues, all critically depend on persistent memory to store interaction history, query relevant context, and bound compute expenditures. Despite this universal need, prevailing practices commit to a single memory substrate—such as a vector index, a relational graph, or a key-value cache—at design time based on intuition rather than empirical principles.

The central obstacle preventing principled substrate selection is that existing agent memory evaluations suffer from severe benchmark concentration, shallow efficiency instrumentation, and homogeneous model backbones. An analysis of 52 memory-augmented LLM systems released between 2023 and 2026 reveals that 62% of evaluations concentrate exclusively on two dialogue-centric benchmarks (LoCoMo and LongMemEval), leaving sequential agentic decision-making almost entirely unexamined. Furthermore, 81% of systems evaluate only on GPT-family backbones, and merely 21% report any runtime or efficiency metrics, leaving management overhead, write latency, and memory bloat completely hidden.

To provide empirical foundations for universal, regime-aware agent memory systems, this work introduces a rigorous harness that isolates the memory substrate as the sole experimental variable while holding scaffolding, prompts, and auxiliary budgets fixed across user-centric factual QA and agent-centric sequential execution. **Core idea: partition memory substrates into external and internal design spaces across 7 families and 11 methods, evaluating them across 3 open backbones, 4 diverse benchmarks, and 26 hardware/software metrics to reveal the inverted impact of retrieval breadth on attention allocation and establish substrate routing as an indispensable architecture.**

## Method

### Overall Architecture
The evaluation harness standardizes the lifecycle of memory-augmented agents into three decoupled operational stages: Write (ingesting raw messages or trajectories into the substrate), Read (retrieving relevant context conditioned on the current query), and Management (performing background deduplication, graph updates, or cluster pruning). Across 3 open backbones (Qwen3-8B, Qwen3-32B-AWQ, and Gemma-4-26B-A4B-IT), 11 distinct memory substrate methods spanning 7 families are evaluated on identical interaction traces across 4 benchmarks encompassing both user-centric dialogue QA and agent-centric embodied planning and code generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Interaction Inputs<br/>Dialogue streams / Environment trajectories"] --> S1["Controlled Lifecycle Pipeline<br/>Decoupled Write, Read, and Management interfaces"]
    S1 --> S2["Substrate Space Coverage<br/>8 external + 3 internal memory substrates"]
    S2 --> S3["Multi-Backbone Multi-Benchmark Execution<br/>3 open LLM backbones across 4 diverse benchmarks"]
    S3 --> S4["Unified Metrics Instrumentation<br/>26 performance and efficiency metrics"]
    S4 --> Out["Regime-Aware Substrate Routing<br/>Trade read breadth for write depth"]
```

### Key Designs

**1. Controlled Lifecycle Pipeline: standardizing substrate operations across disparate scaffolds**
Existing memory systems bundle custom prompt engineering, agent loops, and varying auxiliary LLM budgets, confounding the underlying memory representation with external scaffolding. The harness standardizes all methods into three discrete phases: Write ingests input streams and builds indices; Read retrieves pertinent memory and formats context for generation; and Management performs asynchronous maintenance such as tree re-clustering, graph pruning, or adapter optimization. To eliminate auxiliary model bias, all components requiring secondary LLM calls (such as entity extraction or summary generation) strictly utilize gpt-4o-mini under identical prompting templates.

**2. Substrate Space Coverage: systematic mapping across external and internal taxonomy**
To delineate where each storage mechanism excels, the harness evaluates 11 representative methods across all 7 substrate families. External substrates include Flat Index (M1 Dense Vector, M2 Sparse BM25), Text Record (M3 Gist Index with page summaries and selective expansion), Structural stores (M4 Evolving Notes with semantic link evolution, M5 Dual-Level Graph with entity-relation graphs and vector fusion), Hierarchical trees (M6 Hierarchical Tree with multi-tier cluster summaries), and Refinement stores (M7 Distilled Strategies extracting reusable policies, M8 Skill Bundles clustering experiences into compact skills). Internal substrates span Weight updates (M9 Adapter Tuning with LoRA-FA fine-tuning) and Activation stores (M10 Full Context verbatim buffer, M11 Episode-Clustered Re-prefill with episodic KV re-prefilling).

**3. Multi-Regime Retrieval Probing: diagnosing attention reallocation under retrieval breadth**
To uncover why expanding retrieval depth produces diametrically opposed outcomes across tasks, the framework sweeps retrieval count $k$ alongside an attention probe deployed on the last prompt token across the upper layers of the backbone model. The probe aggregates attention probability mass across four semantic regions: System instructions, Retrieved context, task Context (environment observations, action candidates, and dialogue history), and Cue (immediate goal prompt). By tracking the attention mass shift ratio:
$$R_{\text{shift}} = \frac{\sum_{i \in \text{Retrieved}} A_i}{\sum_{j \in \text{Context}} A_j}$$
the harness measures the degree to which retrieved memories siphon attention away from action-critical observations, providing a mechanistic explanation for task-specific degradation.

**4. Unified Metrics Instrumentation: illuminating hidden efficiency bottlenecks**
The harness instruments 26 metrics across performance and efficiency on a unified 4×H200 GPU cluster. Performance metrics span exact match (EM), Token F1, BLEU-1, LLM-as-a-judge score (P4), and substring match (SubEM), alongside agentic metrics including task success rate (TSR), goal-condition success, step counts, and BigCodeBench Pass@1. Efficiency metrics isolate write latency (E3), retrieval latency (E4), end-to-end per-query latency (E15), persistent storage footprint (E1), and auxiliary LLM token consumption (E12) and API calls (E13), exposing the steep compute trade-offs of structural and full-context systems.

## Key Experimental Results

### Main Results
The primary evaluation evaluates substrates across dialogue question answering (LoCoMo, LME-S, MAB) and sequential agent decision-making (ALFWorld, BigCodeBench-Hard). The table below reports representative results on the Qwen3-32B-AWQ backbone.

| Regime | Benchmark / Task | Best Substrate | P4 / Primary Metric (Best) | Baseline Substrate (M2 BM25) | No-Memory Baseline (NoMem) | Key Takeaway |
|---|---|---|---|---|---|---|
| Dialogue QA | LoCoMo (P4 ↑) | M5 Dual-Level Graph | **0.683** (E15=29.2s) | 0.487 (E15=2.4s) | — | Structural graph links improve multi-hop retrieval (+19.6%) |
| Dialogue QA | LME-S (P4 ↑) | M5 Dual-Level Graph | **0.627** (E15=194.1s) | 0.497 (E15=7.3s) | — | Highest recall, but per-query latency is 26× that of BM25 |
| Dialogue QA | MAB LRU (P4 ↑) | M3 Gist Index | **0.775** (E15=478.0s) | 0.662 (E15=23.1s) | — | Less-lossy raw text page expansion beats compressed graphs |
| Dialogue QA | MAB TTL (P4 ↑) | M3 / M8 (Tied) | **0.850 / 0.810** | 0.780 (E15=1.2s) | — | Parametric LoRA (M9: 0.250) fails at test-time learning |
| Dialogue QA | MAB CR (P4 ↑) | M1 Dense Vector | **0.460** (E15=4.3s) | 0.410 (E15=4.0s) | — | Explicit recency updating resolves temporal contradictions |
| Embodied Agent| ALFWorld (TSR% ↑) | M7 Distilled Strategies | **32.1%** (E15=716s) | 21.6% (E15=1.09k s) | 22.4% | Abstracted strategies prevent distraction; raw BM25 hurts |
| Code Agent | BCB-Hard (Pass@1% ↑)| M2 Sparse Vector | **19.6%** (E15=5s) | 19.6% (E15=5s) | 17.6% | Similar code acts as scaffolding; M2 beats heavy graphs on speed |

### Ablation Study: Retrieval Breadth $k$ and Context Scalability
The ablation experiments examine the sensitivity of retrieval depth $k$ and assess scalability under context expansion from 6K to 262K tokens on MAB Conflict Resolution (CR).

| Ablation Axis | Setting Variation | Monitored Substrate | Accuracy / Metric Shift (P4 / TSR) | Latency Shift (E15) | Underlying Mechanism |
|---|---|---|---|---|---|
| Retrieval Depth $k$ | $k=1 \to 20$ (LoCoMo) | M1 Dense Vector | 0.38 $\to$ **0.54** (monotonically rises) | 0.4s $\to$ 1.8s | QA models easily ignore irrelevant text once evidence is surfaced |
| Retrieval Depth $k$ | $k=1 \to 5$ (ALFWorld) | M7 Distilled Strategies | **32.1%** $\to$ 24.8% (monotonically drops)| 620s $\to$ 850s | Excessive memories distract from current observations and actions |
| Retrieval Depth $k$ | $k=1 \to 5$ (ALFWorld) | M1 Dense Vector | 27.6% $\to$ 19.2% (falls below NoMem)| 1.0k s $\to$ 1.2k s | Raw noisy trajectories dilute policy focus and induce looping |
| Context Scalability | 6K $\to$ 262K (MAB CR) | M8 Skill Bundles | 0.32 $\to$ **0.51** (strong gain) | 1.0s $\to$ 10.2s (flat growth) | Compact skill bundles amortize write cost; read cost is length-invariant |
| Context Scalability | 6K $\to$ 262K (MAB CR) | M5 Dual-Level Graph | 0.28 $\to$ 0.48 (gain) | 9.0s $\to$ 330.0s (36× surge) | Entity extraction and graph rebuilding cost explode on long inputs |
| Context Scalability | 6K $\to$ 262K (MAB CR) | M10 Full Context | 0.27 $\to$ 0.47 (gain) | 3.5s $\to$ 28.0s (linear compute)| Retains raw resolution but hits quadratic attention / memory walls |

### Key Findings
- **Disjoint Pareto frontiers across regimes**: The Pareto optimal boundary for long-context dialogue QA is populated exclusively by structural graphs (M5) and hierarchical trees (M6). Conversely, the sequential decision-making frontier is occupied by flat sparse retrieval (M2) and refinement-based distillation (M7). No single substrate is universally optimal across both worlds.
- **Attention dilution explains the retrieval reversal**: Attention probing confirms that increasing $k$ consistently draws attention mass away from the Context block (dropping from ~0.34 to ~0.10) into the Retrieved block (climbing from ~0.05 to ~0.66). In QA, this shift is beneficial because the ground-truth fact resides within the retrieved block. In embodied planning, the ground-truth move depends on the current observation in Context; siphoning attention away starves action selection, causing agents to wander.
- **Heavy substrates often impose an unrewarded efficiency tax**: LoRA parameter adaptation (M9) requires expensive backward passes yet yields the lowest scores across benchmarks due to non-inspectable knowledge. Similarly, while M5 achieves top QA accuracy, its 10× to 100× latency penalty over flat retrieval makes it severely uncompetitive when latency is bounded.

## Highlights & Insights
- **The "trade read breadth for write depth" design rule**: For sequential decision-making agents, practitioners should restrict retrieval depth to minimal counts ($k=1$) and invest compute budget into write-time trajectory reflection, denoising, and skill distillation.
- **Unveiling the hidden costs of production memory stacks**: The paper quantifies the auxiliary LLM overhead of popular systems like Mem0, Zep, and MemGPT, which require 2,700 to 9,000 auxiliary API calls and 11 to 23 hours per LoCoMo run, demonstrating why academic evaluations must normalize auxiliary compute.
- **Empirical imperative for dynamic substrate routing**: Because substrate suitability depends on task type (extraction vs. action), history depth, and latency budget, long-horizon agents must adopt hybrid, regime-aware routing layers rather than homogeneous memory stores.

## Limitations & Future Work
- **Author-admitted limitations**: Full-context retention (M10) could not be evaluated on long-horizon agent benchmarks due to context length overflow; kernel incompatibility with hybrid sliding-window architectures required adapting EpiCache from in-place KV editing to utterance-level re-prefilling.
- **Methodological limitations**: The benchmarks focus primarily on injecting pre-collected memory banks; they do not fully assess long-term continuous agent self-evolution where corrupted memories accumulate and trigger cascading failures.
- **Promising future directions**: Developing learned, lightweight gating networks that inspect queries and ongoing trajectory entropy to dynamically route memory access across vector stores, skill bundles, and local graphs.

## Related Work & Insights
- **vs Mem0 / Zep / MemGPT**: Production systems bundle complex multi-stage LLM chains; this work decouples them into transparent, reproducible memory substrates under identical auxiliary compute budgets.
- **vs LoCoMo / LongMemEval**: Prior benchmarks equate memory evaluation with conversational question answering; this work extends the evaluation suite to embodied agents (ALFWorld) and code generation (BigCodeBench-Hard), exposing the opposite scaling laws.
- **vs RAPTOR / LightRAG**: Instead of evaluating hierarchical or graph-based retrieval in isolation, this paper maps their trade-offs alongside 9 other substrates, identifying their precise sweet spots and latency cliffs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified, controlled harness for memory substrates and identifies the attention dilution mechanism underlying retrieval failure in agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 11 substrates, 7 families, 3 backbones, 4 benchmarks, and 26 performance and efficiency metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual progression from macro landscape analysis to micro-level attention probes and actionable design rules.
- Value: ⭐⭐⭐⭐⭐ An indispensable reference and design guide for anyone engineering long-horizon, memory-augmented LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Mstar: Every Task Deserves Its Own Memory Harness](mstar_every_task_deserves_its_own_memory_harness.md)
- [\[NeurIPS 2026\] The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/the_compliance_trap_diagnosing_how_ai_agents_consume_conflicting_memory/)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] MEME: Multi-entity & Evolving Memory Evaluation](meme_multi_entity_evolving_memory_evaluation.md)

</div>

<!-- RELATED:END -->
