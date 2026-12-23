---
title: >-
  [Paper Note] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective
description: >-
  [NeurIPS 2026][Others][LLM Agent] Introduces EvoMemBench, an open benchmark evaluating 15 memory systems across in-episode/cross-episode and knowledge/execution axes.
tags:
  - NeurIPS 2026
  - Others
  - LLM Agent
  - Self-Evolving Memory
  - Benchmark
date: 2026-10-30
content_hash: b1ed9a0274d414b9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective/) for clean math rendering, diagrams, and cross-venue search.

# EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18421](https://arxiv.org/abs/2605.18421)  
**Code**: [https://github.com/DSAIL-Memory/EvoMemBench](https://github.com/DSAIL-Memory/EvoMemBench)  
**Area**: LLM Agent  
**Keywords**: LLM agents, self-evolving memory, benchmark, tool use, long-term memory  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective/](https://en.papernotes.org/NeurIPS2026/llm_agent/evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective/)  

## TL;DR
EvoMemBench establishes the first open benchmark to evaluate agent memory from a self-evolving perspective, decoupling memory evaluation along two orthogonal axes—scope (in-episode vs. cross-episode) and content (knowledge vs. execution)—across 15 representative memory systems and uncovering critical bottlenecks in memory revision, context competition, and cross-domain transfer.

## Background & Motivation
Autonomous agents driven by large language models have demonstrated rapid progress in multi-step reasoning, planning, and environmental interaction. However, underlying foundation LLMs remain fundamentally stateless: they condition exclusively on the active input context and do not natively maintain or update persistent internal states across extended interactions. A conventional workaround is to continually append historical interactions, observations, and tool returns to the prompt, but as interactive tasks extend in length, context lengths swell rapidly, quickly exhausting finite context window budgets. Consequently, equipping agents with dedicated external memory mechanisms capable of dynamically updating, structuring, and retrieving experience has become an indispensable requirement for lifelong adaptive agents.

Evaluating agent memory rigorously, however, remains hindered by significant fragmentation and narrow benchmarks. Conventional text-centric benchmarks—such as LoCoMo, LongMemEval, and MemoryAgentBench—focus almost entirely on conversational recall, document question answering, and incremental multi-turn retrieval, neglecting actionable tool use and decision-making feedback loops. Emerging agentic and continual memory benchmarks, including MemoryArena, StuLife, Evo-Memory, and MemoryBench, have begun incorporating interactive or multi-session settings, yet they fail to orthogonally separate memory scopes (in-episode state maintenance vs. cross-episode experience accumulation) from memory content dimensions (declarative knowledge vs. procedural execution). Furthermore, several relevant testbeds are not open-sourced, impeding standardized, reproducible comparisons across diverse memory paradigms.

To bridge these structural gaps, this paper approaches agent memory evaluation through the unifying lens of self-evolving memory. An effective memory mechanism must support both intra-task tracking of evolving observations and inter-task crystallization of generalizable decision routines. **Core idea: develop EvoMemBench, the first open benchmark that decouples memory evolution across two orthogonal axes—memory scope (in-episode vs. cross-episode) and memory content (knowledge-oriented vs. execution-oriented)—evaluating 15 representative memory systems alongside strong long-context baselines to characterize where memory thrives, where it degrades, and which memory architectures suit specific agent demands.**

## Method

### Overall Architecture
EvoMemBench formulates agent memory dynamics as a discrete sequential decision process. At time step $t$ within episode $e$, the agent observes $o_t^e$, accesses preceding interaction history $h_{t-1}^e$, and queries an explicit memory state $m_t^e$ to sample an action $a_t^e \sim \pi(\cdot \mid h_{t-1}^e, o_t^e, m_t^e)$. Upon receiving environmental feedback $y_t^e$, the memory state is updated via an update operator $m_{t+1}^e = \mathcal{U}(m_t^e, o_t^e, a_t^e, y_t^e)$. Based on evolution scope and content, the benchmark organizes evaluation into four quadrants realized across six core datasets: In-Episode Knowledge Evolution (InEp-Know), In-Episode Execution Evolution (InEp-Exec), Cross-Episode Knowledge Evolution (CrossEp-Know), and Cross-Episode Execution Evolution (divided into CrossEp-Tool, CrossEp-Web, and CrossEp-Emb).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph S1["Dual-Axis Problem Formulation"]
        direction TB
        A["Agent Interaction & Environment Feedback"] --> B["Self-Evolving Dimensions<br/>Scope: In-Episode vs. Cross-Episode<br/>Content: Knowledge vs. Execution"]
    end
    subgraph S2["Six Reconstructed Benchmark Datasets"]
        direction TB
        B --> C["Knowledge Evolution Tasks<br/>InEp-Know: Retention & Selective Forgetting<br/>CrossEp-Know: In-Context Learning & Transfer"]
        B --> D["Execution Evolution Tasks<br/>InEp-Exec: Implicit Tool Dependency Tracking<br/>CrossEp-Tool/Web/Emb: Cross-Domain Experience"]
    end
    subgraph S3["Diverse Memory Architectures Integration"]
        direction TB
        E["15 Representative Memory Systems<br/>Retrieval / Short-Term / Long-Term / Procedural / Meta"]
    end
    subgraph S4["Standardized Multi-Metric Evaluation"]
        direction TB
        C & D & E --> F["Standardized Evaluation Protocol<br/>Accuracy / Success Rate / Progress Score / Token Cost"]
    end
```

### Key Designs

**1. Dual-Axis Orthogonal Formulation: Decoupling Scope from Content**
Prior benchmarks frequently conflate intra-turn conversation state tracking with inter-task policy learning. EvoMemBench establishes a formal dual-axis taxonomy. Along the scope axis, **in-episode memory** represents a task-level compact state that tracks intra-episode observations and intermediate tool outputs, initialized at task onset, updated online, and flushed upon termination; conversely, **cross-episode memory** constitutes an experience-level compact state that distills cross-task invariants, workflows, and domain rules while pruning instance-specific noise. Along the content axis, **knowledge evolution** oversees semantic facts, user preferences, and domain constraints, focusing heavily on resolving fact updates and contradictions; **execution evolution** tracks action histories, unresolved sub-goals, API specifications, and reusable execution procedures.

**2. Implicit Reference and Sequential Action Decomposition: Elevating State-Tracking Rigor**
In existing tool-use benchmarks such as BFCL, user prompts frequently reveal explicit entity identifiers, parameter values, or intermediate query returns, allowing stateless models to execute tools via shallow text matching without truly maintaining state. EvoMemBench rectifies this via a two-fold data reconstruction protocol: first, explicit mentions of entities, parameters, or outcomes are programmatically substituted with natural language implicit references (e.g., replacing concrete folder paths or stock tickers with "the directory you created" or "the stock we just checked"), forcing agents to retrieve grounding states from memory; second, composite turns comprising multiple dependent actions are decomposed into sequential sub-turns while strictly preserving chronological execution dependencies. The resulting datasets are verified manually to ensure rigorous isolation of execution-state tracking.

**3. Cross-Environment Transfer Protocol: Probing Procedural Generalization Boundaries**
Cross-episode execution memory is only valuable if distilled experience transfers effectively rather than merely memorizing fixed environment topologies. EvoMemBench establishes three heterogeneous interactive testbeds: multi-turn API calling (CrossEp-Tool across file systems, vehicle control, trading, and travel booking), multi-hop web retrieval (CrossEp-Web on xbench-DeepSearch and WebWalkerQA), and embodied household navigation (CrossEp-Emb on ALFWorld). The benchmark introduces a dedicated cross-environment transfer protocol: memory representations are populated on a source sub-domain (e.g., vehicle control) and frozen, before deploying the agent in a target sub-domain (e.g., travel booking). This isolates whether the stored memory encodes generic procedural scaffolding (such as result verification loops) or domain-locked parameters.

**4. Comprehensive Memory Baseline Spectrum: 15 Methods Across Context Budgets**
To ensure fair and exhaustive benchmarking, EvoMemBench integrates 15 prominent memory methods across five major paradigms under a unified DeepSeek-V3.2 backbone: retrieval-augmented memory (BM25, Qwen3-Emb-4B, GraphRAG), short-term buffer memory (MemAgent, MemoBrain), general long-term memory (Mem0, A-MEM, MemOS, MemoryOS), procedural long-term memory (AWM, SkillWeaver, AgentKB, ACE, ReasoningBank), and meta-evolution memory (MemEvolve). Furthermore, acknowledging that long-context LLMs serve as strong competitors to external memory, the benchmark evaluates performance across multiple context budgets (16K, 32K, 64K, and 128K) to characterize the scaling efficiency and token footprint of explicit memory systems.

## Key Experimental Results

### Main Results
The primary experimental results across InEp-Know (retention vs. revision) and cross-episode execution domains (tool use, web navigation, embodied AI) are summarized below:

| Method Category | Concrete Method | InEp-Know Retention Avg. (Rank) | InEp-Know Revision Avg. (Rank) | InEp-Know Overall Rank | CrossEp-Tool SR (%) | CrossEp-Web SR (%) | CrossEp-Emb SR (%) | Cross-Ep Exec Overall Rank |
|-----------------|-----------------|--------------------------------|--------------------------------|------------------------|---------------------|--------------------|--------------------|----------------------------|
| **Long-Context Baseline** | Gemini-3-Flash | 88.05 (1.00) | 77.00 (1.00) | 1.00 | 69.5 | 74.2 | 56.4 | 7.8 |
| Long-Context Baseline | GPT-5-mini | 75.23 (3.50) | 50.50 (2.00) | 3.00 | 54.0 | 71.9 | 43.8 | 12.7 |
| Long-Context Baseline | DeepSeek-V3.2 | 55.33 (6.75) | 37.50 (3.00) | 5.50 | 45.0 | 67.6 | 66.4 | 11.8 |
| **Retrieval-Augmented** | BM25 | 66.78 (4.25) | 30.50 (4.00) | 4.17 | 64.0 | 72.4 | 72.5 | 6.9 |
| Retrieval-Augmented | Qwen3-Emb-4B | 45.23 (8.50) | 17.00 (7.50) | 8.17 | 65.5 | 71.6 | 74.5 | 5.7 |
| Retrieval-Augmented | GraphRAG | 39.55 (10.50) | 11.00 (9.50) | 10.17 | 61.5 | 71.5 | 72.8 | 6.9 |
| **General Long-Term** | Mem0 | 68.55 (4.50) | 28.00 (4.50) | 4.50 | 53.0 | 76.3 | 74.2 | 7.9 |
| General Long-Term | A-MEM | 62.05 (4.25) | 20.00 (6.00) | 4.83 | 56.5 | 73.9 | **84.3** | **5.2** |
| General Long-Term | MemOS | 59.93 (5.50) | 19.00 (7.50) | 6.17 | 49.0 | 74.6 | 73.0 | 8.4 |
| General Long-Term | MemoryOS | 50.37 (7.50) | 16.00 (9.50) | 8.17 | 59.0 | 73.7 | 71.2 | 6.5 |
| **Procedural Long-Term** | AWM | - | - | - | 54.5 | 74.2 | 75.9 | 7.2 |
| Procedural Long-Term | ReasoningBank | - | - | - | **68.5** | **75.6** | 74.7 | 5.4 |
| Procedural Long-Term | ACE | - | - | - | 43.0 | 71.2 | 69.6 | 8.2 |
| Procedural Long-Term | AgentKB | - | - | - | 59.3 | 73.9 | 79.0 | 6.5 |
| **Meta-Evolution** | MemEvolve | - | - | - | 57.5 | 69.2 | 73.7 | 8.8 |

### Ablation & Context Budget Analysis
On the InEp-Exec benchmark (multi-turn tool execution with implicit state dependencies), the ablation of context budget constraints (16K, 32K, 64K, 128K) illustrates the shifting utility of memory mechanisms using DeepSeek-V3.2 as backbone:

| Context Budget / Method | Gorilla File Sys. | Vehicle Control | Trading Bots | Travel Booking | Overall SR (%) | Relative Gain vs. Base |
|-------------------------|-------------------|-----------------|--------------|----------------|----------------|------------------------|
| **16K Budget** | | | | | | |
| DeepSeek-V3.2 (No-Memory) | 52.0 | 38.0 | 8.0 | 16.0 | 28.5 | - |
| + ReasoningBank (Best Procedural) | 62.0 | 60.0 | 16.0 | 34.0 | **43.0** | **+14.5** |
| + A-MEM (Best Long-Term) | 52.0 | 48.0 | 34.0 | 16.0 | 37.5 | +9.0 |
| + BM25 (Best Retrieval) | 50.0 | 50.0 | 20.0 | 26.0 | 36.5 | +8.0 |
| + MemoBrain (Short-Term Compression) | 40.0 | 40.0 | 4.0 | 16.0 | 25.0 | -3.5 (Degradation) |
| **32K Budget** | | | | | | |
| DeepSeek-V3.2 (No-Memory) | 46.0 | 40.0 | 40.0 | 16.0 | 35.5 | - |
| + ReasoningBank | 52.0 | 52.0 | 44.0 | 50.0 | **49.5** | **+14.0** |
| + BM25 | 56.0 | 46.0 | 54.0 | 22.0 | 44.5 | +9.0 |
| **64K Budget** | | | | | | |
| DeepSeek-V3.2 (No-Memory) | 46.0 | 73.2 | 46.0 | 16.0 | 45.3 | - |
| + AWM (Best Procedural) | 48.0 | 78.3 | 72.0 | 14.0 | **53.1** | **+7.8** |
| + GraphRAG | 54.0 | 80.2 | 46.0 | 28.0 | 52.0 | +6.7 |
| **128K Budget** | | | | | | |
| DeepSeek-V3.2 (No-Memory) | 48.0 | 44.0 | 46.0 | 20.0 | 39.5 | - |
| + ReasoningBank | 54.0 | 54.0 | 48.0 | 36.0 | **48.0** | **+8.5** |
| + MemoryOS | 44.0 | 40.0 | 20.0 | 26.0 | 32.5 | -7.0 (Degradation) |

### Key Findings
- **Memory Revision is Far More Fragile than Retention**: On InEp-Know, while external memory methods improve retrieval retention, their performance drops precipitously on multi-hop revision tasks (FactConsolidation Multi-Hop drops below 10% accuracy for nearly all memory baselines). Existing methods fail to invalidate, suppress, or overwrite outdated memories when contradictory evidence emerges.
- **Memory Utility Inversely Correlates with Context Sufficiency**: Under tight context budgets (16K/32K), memory modules yield substantial gains (up to +14.5% overall SR via ReasoningBank). However, as context expands to 128K, marginal gains taper off, and several long-term memory methods actively degrade performance below the stateless baseline by injecting irrelevant tokens into the prompt.
- **Aggressive Short-Term Compression Discards Critical Execution Tokens**: Compression-centric short-term architectures (MemAgent and MemoBrain) underperform raw truncation at 16K (25.0% vs. 28.5%). Execution tracking strictly requires uncorrupted entity names and exact arguments; heuristic summarization introduces catastrophic information loss.
- **Cross-Domain Transfer Hinges on Procedural Isomorphism**: In cross-environment experiments, tool-using environments display robust positive transfer because high-level debugging and parameter verification routines generalize well; in contrast, ALFWorld embodied tasks experience neutral or negative transfer due to stark differences in room layouts and object affordances.

## Highlights & Insights
- **Dual-Axis Orthogonal Decoupling**: Disentangling in-episode from cross-episode evolution and knowledge from execution offers the first principled taxonomic foundation for agent memory research, ending the conflation of dialogue chat logs with interactive tool state tracking.
- **Implicit Dependency Reconstruction**: Re-engineering tool-use benchmarks to force implicit coreference resolution provides a faithful test of agent working memory, eliminating spurious shortcuts enabled by prompt copy-pasting.
- **Refutation of a Universal Memory Architecture**: Empirical findings prove that no monolithic memory system dominates all domains. Tool-use thrives on instance retrieval, web search demands structured long-term fact storage, and embodied AI requires procedural workflows.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Due to compute overhead and API costs, cross-episode execution was assessed primarily via frozen offline transfer rather than long-horizon, lifelong online self-evolution spanning dozens of continuous episodes.
- **Domain Coverage**: Execution evaluations are currently restricted to simulated APIs (BFCL), web search, and text-embodied household games, leaving real-world software engineering repositories and multimodal physical robotics open for exploration.
- **Future Directions**: Developing neuro-symbolic hybrid architectures that combine explicit working-memory registers with self-reflective pruning to support robust memory contradiction detection and active forgetting.

## Related Work & Insights
- **vs MemoryAgentBench / LoCoMo**: Prior memory benchmarks examine text-only QA dialogues without environmental agency; EvoMemBench expands into tool execution, interactive state maintenance, and embodied task progress.
- **vs Evo-Memory / MemoryArena**: Unlike partially closed-source or single-session predecessors, EvoMemBench provides a fully open-source, dual-axis four-quadrant benchmark covering 15 memory systems, 3 foundation LLMs, and 4 context budget tiers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a foundational dual-axis evaluation framework for self-evolving agent memory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 memory baselines, 3 LLM backbones, and 4 context budgets across 6 diverse datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear taxonomic prose, and insightful empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable benchmark and practical design guidance for developing next-generation autonomous agent memory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations](groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)
- [\[NeurIPS 2026\] SePO: Self-Evolving Prompt Agent for System Prompt Optimization](sepo_self_evolving_prompt_agent_for_system_prompt_optimization.md)
- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)

</div>

<!-- RELATED:END -->
