---
title: >-
  [Paper Note] WorldMemArena: Evaluating Multimodal Agent Memory Through Action–World Interaction
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Agent Memory] Introduces WorldMemArena, a benchmark that formulates multimodal agent memory as an Action–World Interaction Loop with an observable four-stage lifecycle (Write, Maintain, Retrieve, and Use), enabling the first fine-grained diagnostic comparison across long-context, manually designed, and harness-based memory paradigms on 461 multi-session tasks.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Multimodal Agent Memory"
  - "Action-World Interaction Loop"
  - "Lifecycle Diagnosis"
  - "Lifelong Evolution"
  - "Agentic Execution"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/worldmemarena_evaluating_multimodal_agent_memory_through_actionworld_interaction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/worldmemarena_evaluating_multimodal_agent_memory_through_actionworld_interaction/) for clean math rendering, diagrams, and cross-venue search.

# WorldMemArena: Evaluating Multimodal Agent Memory Through Action–World Interaction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.29341](https://arxiv.org/abs/2605.29341)  
**OpenReview**: [https://openreview.net/forum?id=o06F424mDf](https://openreview.net/forum?id=o06F424mDf)  
**Paper**: [https://arxiv.org/abs/2605.29341](https://arxiv.org/abs/2605.29341)  
**Code**: [https://github.com/WorldMemArena/WorldMemArena](https://github.com/WorldMemArena/WorldMemArena)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Agent Memory, Action-World Interaction Loop, Lifecycle Diagnosis, Lifelong Evolution, Agentic Execution  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/worldmemarena_evaluating_multimodal_agent_memory_through_actionworld_interaction/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/worldmemarena_evaluating_multimodal_agent_memory_through_actionworld_interaction/)  

## TL;DR
Introduces WorldMemArena, a benchmark that formulates multimodal agent memory as an Action–World Interaction Loop with an observable four-stage lifecycle (Write, Maintain, Retrieve, and Use), enabling the first fine-grained diagnostic comparison across long-context, manually designed, and harness-based memory paradigms on 461 multi-session tasks.

## Background & Motivation
Multimodal large language models are rapidly shifting from single-turn conversational assistants into autonomous agents operating in dynamic environments across long horizons. In this long-horizon regime, memory cannot merely function as a static text cache of historical interactions; it must serve as the central cognitive engine that tracks evolving task states, distills reusable lessons from action outcomes and environment feedback, and surfaces the right evidence at critical decision moments. However, current memory benchmarks suffer from three fundamental deficiencies: first, existing tests are predominantly structured around extended text-only dialogues or synthetic documents, evaluating passive recall rather than the agent's ability to turn past experience into action-guiding knowledge; second, evaluation pipelines rely almost exclusively on a single downstream question-answering accuracy, rendering it impossible to localize failures to information writing, state maintenance, retrieval ranking, or downstream evidence use; third, existing datasets remain overwhelmingly text-centric, frequently reducing rich visual observations to pre-computed textual captions and failing to impose real interactive pressure on multimodal evidence grounding.

Furthermore, the emergence of modern agent harnesses—such as OpenClaw and Codex—enables agents to author, index, and restructure their own memories autonomously during execution, blurring the traditional division between a fixed memory module and the policy executing actions. In the spirit of Sutton's Bitter Lesson, this shift raises a pressing question: do hand-crafted, modular memory architectures outperform general-purpose models equipped with autonomous memory harnesses in realistic interactive worlds? Existing benchmarks cannot address this question because they lack realistic multi-session trajectories with continuous causal state evolution and provide no stage-level diagnostic annotations.

To systematically close these gaps, this work reformulates multimodal agent memory as an Action–World Interaction Loop spanning multiple sessions and introduces the WorldMemArena benchmark comprising 461 complex interaction tasks. **Core idea: decompose multimodal agent memory into an observable four-stage lifecycle (writing, maintenance, retrieval, and use), and establish a dual-regime benchmark spanning lifelong evolution and agentic execution with gold evidence chain annotations to enable stage-level diagnostic comparison across long-context, manually designed, and harness-based memory paradigms.**

## Method

### Overall Architecture
WorldMemArena formalizes each instance as a long-horizon agent–world interaction process. At step $t$, the world maintains a latent state $z_t$, from which the agent receives a partial observation $o_t = \Omega(z_t)$. Conditioning on this observation and its internal memory state $m_t$, the agent policy executes action $a_t = \pi(o_t, m_t)$, triggering environment state transition and feedback $(z_{t+1}, f_t) = \mathcal{E}(z_t, a_t)$. Trajectories are segmented into temporal sessions $\tau = \tau^{(1)} \circ \cdots \circ \tau^{(S)}$. While the agent only observes local context within each session, the latent world state evolves continuously across sessions, requiring subsequent actions to retrieve past evidence preserved in memory.

The unified evaluation pipeline spans two complementary task regimes (Lifelong Evolution and Agentic Execution) and tracks memory health across four observable lifecycle stages, as illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Session Multimodal Input<br/>Lifelong Evolution / Agentic Execution Traces"] --> B["Stage 1: Observe to Write<br/>Memory delta extraction & importance weighting"]
    B --> C["Stage 2: Update & Consolidate<br/>Stale fact overwriting & conflict resolution"]
    C --> D["Stage 3: Retrieve for Decision<br/>Decision-oriented multimodal ranking"]
    D --> E["Stage 4: Use & Act<br/>Multi-axis capability evaluation & evidence faithfulness"]
    E --> F["Output: Decomposed Lifecycle Diagnosis & Paradigm Leaderboard"]
```

### Key Designs

**1. Four-Stage Observable Memory Lifecycle: Decomposed Failure Attribution**

Conventional benchmarks measure only the terminal success or failure of a task, making it impossible to determine whether a failure stemmed from missing ingestion, outdated state retention, retrieval omission, or reasoning failure. WorldMemArena introduces an architecture-agnostic diagnostic model across four stages:
- **Observe to Write**: Evaluates the agent's ability to selectively identify and extract future-useful evidence from the current session trajectory $\tau^{(s)}$, outputting a memory delta $\Delta_s = \text{Write}(m_{s-1}, \tau^{(s)})$ rather than dumping the entire transcript.
- **Update and Consolidate**: Evaluates how new evidence is integrated into existing memory $m_{s-1}$, updating state $m_s = \text{Maintain}(m_{s-1}, \Delta_s)$. Long-horizon interaction requires explicit revision, conflict resolution, and invalidation of stale facts when user preferences or environment states evolve.
- **Retrieve for Decision**: Evaluates whether the system accesses the necessary evidence $R_{s,q} = \text{Retrieve}(m_s, q)$ when facing query $q$. The criterion extends beyond surface semantic similarity to decision relevance and ranked precision (NDCG).
- **Use and Act**: Measures whether the retrieved evidence is faithfully leveraged in the final response $\hat{y}_{s,q} = \text{Answer}(q, R_{s,q})$, auditing whether the model hallucinated, ignored valid context, or relied on superseded facts.

**2. Dual Regimes of Lifelong Evolution and Agentic Execution: Capturing Interactive Dynamics**

To support comprehensive interaction, the benchmark establishes two complementary regimes:
- **Lifelong Evolution**: Focuses on continuous tracking of personal and project states that evolve across sessions. Covers 6 professional vertical domains (academic, software, healthcare, finance, education, startup with 18 trajectories) and holistic life course trajectories (20 trajectories). Here, dialogue is the surface medium, while underlying project milestones, constraints, and multimodal attachments (forms, documents, screenshots) change over time.
- **Agentic Execution**: Sourced directly from embodied and GUI execution trajectories (from EmbodiedBench, VisualAgentBench, Agent-Arena, etc.). Spans 6 desktop GUI categories and 4 embodied manipulation/navigation categories, preserving raw actions, tool execution feedback, and visual state shifts. The agent must convert trial-and-error experience, failure logs, and step-by-step visual transitions into reusable knowledge for future action choices.

**3. Comprehensive Stage-Level Gold Annotations and Cross-Paradigm Protocol**

Each session is densely annotated with four types of structured ground-truth labels: Gold Memory Points (weighted key facts that must be preserved), State Updates (marking previously valid facts that are superseded), Interference Points (distractors, jokes, and temporary corrections to test distractor rejection), and Evidence Points (ground-truth textual/visual items required to answer each checkpoint question). The evaluation defines rigorous metrics:
- Memory Quality Metrics: Weighted Memory Recall (Recall), Memory Correctness/Hallucination/Irrelevance (Corr, Hallu, Irrel), Update Handling score (Update: 1.0 for updated, 0.5 for coexisting both, 0.0 for outdated), and Interference Rejection rate (IntRej).
- Retrieval and QA Metrics: Retrieval Coverage (RC), Recall@K, NDCG@K, along with QA Correctness (QA-C), QA Hallucination (QA-H), and QA Omission (QA-O), balanced by F1 and BLEU-1. The evaluation uniformly benchmarks long-context foundation models, manually designed memory systems (RAG and external memory agents), and harness-based autonomous memory agents.

## Key Experimental Results

### Main Results
The main benchmark evaluated diverse memory architectures under a unified base model setup (GPT-5.4-nano for external memory systems and RAG pipelines; GPT-5.4-mini as the standardized LLM-as-a-Judge):

| Method Category | Model / System | Memory Recall (Recall↑) | Memory Correctness (Corr↑) | Update Handling (Update↑) | Interference Rejection (IntRej↑) | Retrieval Coverage (RC↑) | QA Correct (QA-C↑) | QA Hallucination (QA-H↓) | QA Omission (QA-O↓) | F1↑ | BLEU-1↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **RAG** | Qwen3-VL-Embedding-8B | 86.22% | 98.15% | 59.02% | 28.21% | 73.44% | 51.86% | 28.02% | 20.12% | 32.21 | 17.84 |
| **RAG** | UniversalRAG | 84.56% | 96.90% | 57.98% | 27.34% | 60.93% | 39.62% | 31.67% | 28.70% | 27.06 | 14.16 |
| **External Memory** | A-Mem | 52.54% | 96.60% | 58.86% | **58.94%** | 74.19% | 54.63% | 22.94% | 22.43% | 34.40 | **19.86** |
| **External Memory** | MemGPT | 85.20% | 96.98% | 58.18% | 25.44% | **84.99%** | **57.81%** | 22.05% | 20.14% | 33.21 | 18.33 |
| **External Memory** | SimpleMem | 78.84% | 96.96% | 53.43% | 24.79% | 48.03% | 42.93% | 25.60% | 31.47% | 26.00 | 12.30 |
| **External Memory** | Omni-SimpleMem | 58.48% | 72.92% | 52.65% | 43.22% | 62.55% | 43.03% | 32.24% | 24.72% | 25.86 | 12.52 |
| **External Memory** | M2A | **86.83%** | 97.47% | 56.41% | 23.42% | 64.62% | 50.14% | 29.29% | 20.57% | 31.77 | 17.54 |
| **External Memory** | ViLoMem | 85.96% | 81.61% | 55.73% | 24.93% | 70.71% | 49.77% | 25.20% | 25.02% | 29.51 | 15.63 |
| **External Memory** | MIRIX | 64.79% | 73.50% | 56.97% | 31.42% | 61.90% | 44.46% | **20.79%** | 34.75% | 24.90 | 12.65 |
| **External Memory** | AUGUSTUS | 84.63% | 96.66% | 57.42% | 28.85% | 57.33% | 42.01% | 32.38% | 25.61% | 27.24 | 13.87 |

### Base Models vs. Harness-Based Agents Comparison
The benchmark also evaluated full-context foundation models alongside execution-harness agents managing memory autonomously:

| Paradigm | Model / Harness Setup | QA Correct (QA-C↑) | QA Hallucination (QA-H↓) | QA Omission (QA-O↓) | F1 Score↑ | BLEU-1 Score↑ |
|---|---|---|---|---|---|---|
| **Long-Context Base** | DeepSeek V4 | **69.13%** | **11.46%** | 19.41% | 28.18 | 13.61 |
| **Long-Context Base** | GPT-5.4-mini | 58.27% | 27.86% | **13.87%** | 21.31 | 8.76 |
| **Long-Context Base** | Gemini 3 Flash | 51.69% | 23.69% | 24.62% | 22.93 | 10.32 |
| **Long-Context Base** | Qwen3.5 plus | 51.05% | 16.90% | 32.05% | 21.04 | 8.68 |
| **Long-Context Base** | Claude Haiku 4.5 | 36.71% | 25.47% | 37.83% | 22.05 | 10.79 |
| **Harness Agent** | Codex (GPT-5.4-nano) | 53.62% | 20.76% | 25.62% | **32.56** | 10.12 |
| **Harness Agent** | OpenClaw (DeepSeek V4) | 50.29% | 15.57% | 34.14% | 28.38 | **18.16** |
| **Harness Agent** | OpenClaw (GPT-5.4-nano) | 48.31% | 19.55% | 32.13% | 30.32 | 15.71 |

### Key Findings
- **Storage quality is decoupled from downstream decision accuracy**: Systems like M2A and Qwen3-VL-Embedding-8B achieve over 86% memory recall and over 97% storage correctness, yet their downstream QA accuracy hovers around 50%-51%. High ingestion recall does not guarantee that the right evidence will be effectively surfaced and properly utilized when generating an answer.
- **Multimodal memory remains a major bottleneck**: Despite having direct access to image frames and visual embeddings, multimodal memory architectures like ViLoMem and MIRIX do not outperform text-centric pipelines like MemGPT or A-Mem. Visual evidence is frequently compressed into surface-level text captions or noisy embeddings, losing spatial, temporal, and procedural details necessary for fine-grained reasoning.
- **Systems suffer from append-only accumulation**: Across all manually designed memory baselines, Update Handling scores remain stagnant between 52% and 59%, while Interference Rejection is below 30% for almost all models (with A-Mem being an outlier at 58.94%). Systems overwhelmingly rely on append operations, failing to invalidate obsolete facts and leading to severe memory conflict and hallucination.
- **Harness memory is flexible but incurs high latency and cost**: Autonomous memory agents built on harnesses (OpenClaw, Codex) demonstrate remarkable adaptability on dynamic workflows, but their multi-turn reflection and self-indexing incur substantial wall-clock latency and token costs, while exhibiting high sensitivity to the underlying harness design.

## Highlights & Insights
- **From static transcript storage to an Action–World Interaction Loop**: Reconceptualizes agent memory from passive document recall to an active loop of acting upon an environment, reading feedback, and revising world models.
- **Observable four-stage lifecycle diagnosis**: Provides a principled diagnostic methodology that dissects memory failures into specific stages (Write, Maintain, Retrieve, and Use), turning black-box agent evaluations into actionable architectural insights.
- **Empirical confrontation with the Bitter Lesson**: Delivers a rigorous empirical comparison between modular, human-engineered memory systems and general-purpose harness agents, demonstrating that rigid pipelines struggle to adapt to open-ended environment transitions.

## Limitations & Future Work
- **Downstream evaluation relies primarily on checkpoint QA**: While tasks originate from dynamic interactive traces, the ultimate evaluation relies on QA probes rather than fully closed-loop task re-execution scored by downstream execution success rates (SR).
- **High multimodal computational and context overhead**: Long-horizon visual interaction generates massive visual redundancies; benchmark queries cap visual attachments to stay within budget, highlighting the need for efficient native multimodal state abstraction.
- **Absence of principled active forgetting mechanisms**: Most memory frameworks lack active memory garbage collection, conflict resolution, or reinforcement learning objectives to continuously optimize memory policies end-to-end.

## Related Work & Insights
- **vs. LoCoMo / LongMemEval / MemoryAgentBench**: Prior benchmarks focus on long dialogue or static textual documents and report only final QA scores; WorldMemArena provides an action-grounded multimodal interactive environment and decouples evaluation across the four lifecycle stages.
- **vs. Mem-Gallery / MMRC**: Existing multimodal memory benchmarks are limited to conversational image/video understanding with minimal task feedback pressure; WorldMemArena tests long-horizon causal experience reuse across GUI, embodied control, and lifelong project management.
- **vs. MemGPT / A-Mem / M2A**: Empirical evaluation reveals that external memory architectures are highly brittle when handling dynamic state updates and distractor rejection, indicating that future memory systems must prioritize mutable state consistency over mere recall volume.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering four-stage lifecycle formulation of multimodal agent memory in interactive loops]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [461 multi-session tasks, 24k+ QA pairs, 15k+ images, benchmarking 10+ representative systems across 3 paradigms]
- Writing Quality: ⭐⭐⭐⭐⭐ [Extremely rigorous formulation, clear lifecycle taxonomy, and thorough analytical depth]
- Value: ⭐⭐⭐⭐⭐ [Addresses the critical gap between memory storage and real-world decision utility, offering a foundational benchmark]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SMMBench: A Benchmark for Source-Distributed Multimodal Agent Memory](smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory.md)
- [\[NeurIPS 2026\] MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/memleak_diagnosing_information_leaks_in_multimodal_agent_memory/)
- [\[NeurIPS 2026\] VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visualworldbench_a_fine-grained_multi-task_benchmark_for_evaluating_visual_world/)
- [\[NeurIPS 2026\] MMA-SafetyBench: A Benchmark for Multimodal Agent Safety Evaluation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mma_safetybench_a_benchmark_for_multimodal_agent_safety_evaluation/)
- [\[ACL 2026\] MONETA: Multimodal Industry Classification through Geographic Information with Multi Agent Systems](../../ACL2026/multimodal_vlm/moneta_multimodal_industry_classification_through_geographic_information_with_mu.md)

</div>

<!-- RELATED:END -->
