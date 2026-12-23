---
title: >-
  [Paper Note] SMMBench: A Benchmark for Source-Distributed Multimodal Agent Memory
description: >-
  [NeurIPS 2026][Multimodal VLM][Multimodal Agent Memory] SMMBench introduces a benchmark evaluating whether multimodal agents can retrieve, align, and compose distributed evidence across independent sources.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multimodal Agent Memory
  - Cross-Source Reasoning
  - Agent Benchmark
date: 2026-10-30
content_hash: 260515710smmbench
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory/) for clean math rendering, diagrams, and cross-venue search.

# SMMBench: A Benchmark for Source-Distributed Multimodal Agent Memory

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15710](https://arxiv.org/abs/2605.15710)  
**Paper**: [https://arxiv.org/abs/2605.15710](https://arxiv.org/abs/2605.15710)  
**Code**: [https://huggingface.co/datasets/HuacanChai/SMMBench](https://huggingface.co/datasets/HuacanChai/SMMBench)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Agent Memory, Source-Distributed Memory, Cross-Source Reasoning, Conflict Resolution, Agent Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/smmbench_a_benchmark_for_source-distributed_multimodal_agent_memory/)  

## TL;DR
Addressing the limitation of existing benchmarks confined to pre-assembled single contexts, SMMBench establishes the first source-distributed multimodal agent memory benchmark across 264 independent sources and 1,877 instances, evaluating cross-source evidence composition, conflict resolution, and action generation while revealing major bottlenecks in current systems.

## Background & Motivation
Multimodal agents are increasingly envisioned as persistent digital assistants in productivity, desktop, and enterprise settings. In authentic real-world workflows, the facts required to answer user requests or execute downstream tasks are rarely pre-assembled into a single, curated context. Instead, critical information accumulates incrementally over time across diverse, independently originated artifacts such as group and private chats, profile summaries, spreadsheets, screenshots, and attached documents. Prior multimodal long-context benchmarks like MILEBench and Mementos, alongside conversational memory suites like Mem-Gallery, have made substantial strides in evaluating long-sequence modeling and conversational tracking, yet they primarily evaluate reasoning over a single pre-stitched context or a homogeneous retrieval corpus.

This convention masks a critical and under-evaluated bottleneck in agent memory: the primary difficulty in persistent environments is often not simply reading an extended context window, but retrieving and composing evidence scattered across independent "source objects." Each independent source is created at a distinct time for its own local communication objective, compartmentalizing partial clues within its own conversational or structural boundary. Because no single source alone is sufficient to solve the problem, and evidence across sources frequently exhibits temporal updates or conflicting authority, agents that merely excel at isolated recall in unified contexts struggle when required to cross these contextual boundaries.

To bridge this crucial gap, multimodal agent benchmarking must shift from single-context needle retrieval to source-distributed evidence composition. **The core idea of this paper is to establish SMMBench, the first benchmark dedicated to source-distributed multimodal agent memory, enforcing that necessary evidence must span at least two distinct independent sources with neither being individually sufficient, systematically assessing agent capabilities in cross-source reasoning, conflict resolution, preference reasoning, and memory-grounded action prediction.**

## Method

### Overall Architecture
The objective of SMMBench is to construct a rigorous and realistic environment simulating persistent multi-source agent interactions. The benchmark defines an environment as a collection of independently originated source objects $\mathcal{S} = \{S_1, S_2, \dots, S_m\}$, where each source $S_i$ comprises observation items $o_{i,j} = \langle x_{i,j}, s_i, \tau_{i,j} \rangle$ characterized by multimodal content $x_{i,j}$, a shared source identifier $s_i$, and an explicit timestamp $\tau_{i,j}$. An agent sequentially ingests the global chronological stream $\mathcal{O}$ to update its external memory state $M_t$. When presented with a task query $q$, the system must retrieve pertinent units from $M_T$ and either generate a natural language response or synthesize an exact executable function invocation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multimodal Data Collection<br/>QA, charts, documents, and dialogues"] --> B["QA Normalization & Evidence Verification<br/>Modality ablation and necessity filtering"]
    B --> C["Multi-Source Conversation Simulation<br/>Parallel group and private interaction streams"]
    C --> D["Source-Aware Chronological Evidence Insertion<br/>Local scaffold synthesis and temporal constraints"]
    D --> E["Source-Distributed Memory Construction<br/>264 independent sources and 55 task sub-types"]
    E --> F["Agent Evaluation & Failure Diagnosis<br/>Cross-source QA, conflict, preference, and tool call"]
```

The construction pipeline follows three staged phases governed by strict quality-control funnels, ensuring high realism, organic context transitions, and guaranteed multi-source necessity.

### Key Designs

**1. QA Normalization & Modality Necessity Verification: Eliminating Single-Source and Unimodal Shortcuts**
To guarantee that the benchmark strictly measures multi-source integration rather than superficial pattern matching, candidate instances are curated from diverse public multimodal benchmarks (including ChartQA_Pro, SlideVQA, MMDocRAG, MMCV, MLLMKC, MMKE, MMPB, LifeSim, and M3Bench). Each sample is converted into a structured representation with discrete multimodal evidence units. To prevent models from exploiting unimodal shortcuts or common-sense priors, the authors apply an automated ablation test: every evidence item is masked iteratively, and a strong verifier model (GPT-4.1) confirms that removing any single evidence unit renders the gold answer unverifiable. Out of 17,115 initial candidates, only 1,877 instances strictly satisfying the multi-source minimal necessary evidence set $\mathcal{E}^*(q)$ survive the correctness and necessity filters.

**2. Multi-Source Conversation Simulation & Profile Consistency: Replicating Parallel Interaction Streams**
In practical team and workplace settings, separate communication channels maintain distinct goals and member circles. SMMBench constructs multi-source host environments by instantiating agents with predefined demographic and behavioral profiles, distributing them across parallel group channels and direct message threads. High-level conversation themes derived from semantic metadata guide multi-turn dialogues with diverse discourse acts (such as clarifying, debating, expanding, and topic shifting) without exposing any gold evidence. This separation ensures the generated dialogue history retains natural conversational pacing, topical transitions, and authentic background chatter.

**3. Source-Aware Chronological Evidence Insertion: Enforcing Source Dispersion and Temporal Dependencies**
During evidence placement, complementary or conflicting gold evidence items are deliberately routed across distinct source objects (averaging 2.82 sources per QA pair). To prevent evidence from appearing as an abrupt patch, the pipeline synthesizes a localized multi-turn dialogue scaffold around each artifact, seamlessly blending it into the surrounding channel context. For conflict resolution samples, strict chronological rules ensure that superseding or authoritative evidence is scheduled at a guaranteed turn offset after the outdated information, preserving genuine temporal causality and enabling proper belief updating.

**4. Core Capabilities & Five-Dimensional Task Matrix: From Factual Retrieval to Action Grounding**
SMMBench evaluates agent memory across five concrete task families reflecting four foundational capabilities:
- Single-Hop (S.H.) & Multi-Hop QA (M.H.): Assessing cross-source reasoning where models extract complementary multimodal facts from separate sources to perform direct or chained inference.
- Conflict Resolution (C.R.): Presenting stale or contradictory statements alongside updated records, requiring models to prioritize the latest authoritative information based on timestamps and source reliability.
- Preference Reasoning (P.R.): Requiring models to synthesize implicit and explicit user habits scattered across interactions into coherent preference profiles.
- Function Calling (F.C.): Challenging the model to recover fine-grained, exact parameter arguments from distributed multimodal contexts and assemble valid tool invocation schemas.

### A Worked Example
Consider a representative cross-source scheduling workflow:
1. **Source A (Department Channel)**: A team lead writes: "The venue city for Workshop A has been confirmed in the shared schedule sheet; please verify your flight plans."
2. **Source B (Document Spreadsheet)**: A table attachment lists: "Workshop A — Location: New York Center; Date: Nov 13, 2026."
3. **Source C (Personal Calendar Screenshot)**: A mobile calendar screenshot shows John has a reserved flight block specifically on Nov 13 for Workshop A.
4. **Target Query & Action Generation**: The user asks: "When and where is John traveling for Workshop A?" and instructs the agent to invoke the booking tool `book_flight(passenger, destination, date)`. No single source contains all required fields; the agent must integrate Source A's pointer, extract the location from Source B, align it with John's identity in Source C, and precisely emit `book_flight("John", "New York", "2026-11-13")`.

## Key Experimental Results

### Main Results
Thirteen representative baselines spanning memory-style and retrieval-augmented (RAG) paradigms were evaluated under Text+Caption (T+C) and native Multimodal (MM) configurations using `qwen3-vl-235b-instruct` with retrieval budget $K=20$. Multiple-choice tasks report accuracy, while Function Calling reports Exact Match.

| Modality Setting | System Family | Baseline Model | S.H. | M.H. | C.R. | P.R. | F.C. | Overall |
|---|---|---|---|---|---|---|---|---|
| Reference Upper Bound | Gold Support | Golden Evidence Baseline | 0.8753 | 0.7768 | 0.8365 | 0.9699 | 0.2778 | 0.7473 |
| Lower Anchor | Chance Level | Random Baseline | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.0000 | 0.2000 |
| Text + Caption | Memory-Style | Short-Term Mem. | 0.2990 | 0.2292 | 0.2246 | 0.2702 | 0.0093 | 0.2064 |
| Text + Caption | Memory-Style | Reflexion Mem. | 0.5385 | 0.4861 | 0.3962 | 0.3064 | 0.0278 | 0.3510 |
| Text + Caption | Memory-Style | MemGPT | 0.5734 | 0.4722 | 0.3326 | 0.4389 | 0.0370 | 0.3708 |
| Text + Caption | Memory-Style | Mem0 | 0.7430 | 0.5903 | 0.3665 | 0.2909 | 0.0398 | 0.4061 |
| Text + Caption | RAG-Style | Native RAG | 0.7797 | 0.6667 | 0.4068 | 0.3683 | 0.0741 | 0.4591 |
| Text + Caption | RAG-Style | HMRAG | 0.8129 | 0.7153 | 0.5191 | 0.3081 | 0.1111 | 0.4933 |
| Native MM | Memory-Style | MemGPT | 0.3497 | 0.5139 | 0.2691 | 0.1997 | 0.0241 | 0.2713 |
| Native MM | Memory-Style | MIRIX | 0.5507 | 0.3472 | 0.4025 | 0.2031 | 0.0769 | 0.3161 |
| Native MM | RAG-Style | VRAG | 0.4913 | 0.4514 | 0.3919 | 0.1842 | 0.0463 | 0.3130 |

### Ablation Study

**1. Source-Concentrated vs. Source-Distributed Evidence Placement**
To isolate whether performance drops stem from overall context length or the cross-source dispersion itself, an ablation swapped evidence blocks to consolidate all gold clues into a single source while holding the question, gold content, and overall context length matched:

| Evaluated System | Source-Concentrated (Overall) | Source-Distributed (Overall) | Absolute Delta (Relative Drop) | Core Observation |
|---|---|---|---|---|
| Mem0 | 0.5215 | 0.4061 | -0.1154 (-22.1%) | Performance surges when concentrated; cross-source retrieval drops essential clues |
| MemGPT | 0.4480 | 0.3708 | -0.0772 (-17.2%) | Dispersing evidence disrupts contextual coherence and breaks multi-hop chains |
| MIRIX | 0.3120 | 0.2496 | -0.0624 (-20.0%) | Multi-agent summarization struggles to integrate clues fragmented across sources |

**2. Modality Ablation on Supporting Evidence**
Exploring performance upper bounds when gold evidence subsets are provided directly to the backbone:

| Evidence Input Configuration | Qwen3-VL-235B Overall | GPT-4.1 Overall | Analysis & Insights |
|---|---|---|---|
| Full Multimodal Support (Full) | 0.7473 | 0.7812 | Unconstrained reference upper bound with all raw inputs |
| Text + Generated Caption (Caption) | 0.6934 | 0.7305 | Captions retain core semantics but suffer ~5% visual fidelity loss |
| Text Only, Multimodal Removed (w/o MM) | 0.6380 | 0.6842 | Confirms visual and document elements harbor irreplaceable evidence |
| Multimodal Only, Text Removed (w/o Text) | 0.3210 | 0.3850 | Text remains the critical backbone for coordinating logic and temporal context |

### Key Findings
- **Source Dispersion Constitutes an Independent Bottleneck**: Holding context length and factual content constant, merely distributing evidence across separate sources causes a severe 17%–22% degradation across all baseline architectures, proving cross-source fragmentation is distinct from standard long-context reasoning.
- **Divergent Specialization in Retrieval vs. Memory Architectures**: Hierarchical retrieval methods (HMRAG) excel at factual localization (S.H. 0.8129, M.H. 0.7153), whereas memory systems (MemGPT) prove more adept at capturing diffuse user habits in preference tasks. However, both paradigms fail on precise function argument synthesis.
- **Native Multimodal Access Is Not an Automatic Fix**: Directly providing raw visual and document tokens does not guarantee gains (e.g., MemGPT falls from 0.3708 to 0.2713). Unaligned multimodal representations introduce noise into retrieval pools unless paired with robust cross-modal grounding mechanisms.
- **Layered Failure Modes in Error Diagnostics**: LLM-judge analysis on 600 failure instances reveals that 61.8% of errors stem from Distributed Evidence Missing (access failure), 16.5% from Cross-Source Composition Error (utilization failure), 8.2% from Function Execution Error (action failure), and 6.8% from Outdated/Conflicting Evidence Misuse. Agents first fail to find all clues, then fail to reconcile their dependencies.

## Highlights & Insights
- **Targeting an Authentic Agent Memory Blind Spot**: The benchmark demonstrates that persistent agent memory in enterprise and personal productivity involves fragmented multi-source ecosystems rather than clean, monolithic context streams.
- **Rigorous Minimal-Sufficient Evidence Construction**: The combination of staged conversation synthesis with dual-stage ablation filtering guarantees that every evaluation sample strictly requires multi-source composition, preventing heuristic shortcuts.
- **Bridge from Memory to Executable Action**: Incorporating function calling exposes a massive drop between conversational recall and structured tool invocation, offering an essential benchmark for production-grade agent memory systems.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Current evaluation remains primarily a passive chronological playback, lacking dynamic, interactive environments where agents iteratively query tools, navigate directories, or actively refine their memory state.
- **Identified Limitations**: Although 264 sources provide rich conversational variety, non-dialogue artifacts (PDFs, images) are largely embedded as passive attachments rather than living in an active filesystem or separate application boundaries with native access controls.
- **Future Directions**: Extending SMMBench into an interactive sandbox where agents execute active OS-level operations (e.g., searching folder trees, querying relational databases, filtering communication channels) under explicit search budget constraints.

## Related Work & Insights
- **vs. MILEBench / Mementos / Mem-Gallery**: Standard long-context and conversational memory suites concatenate extended dialogues or visual feeds into single linear contexts; SMMBench enforces independent source identities and compartmentalized local contexts requiring cross-source synthesis.
- **vs. MultiHaystack / M2RAG**: Multimodal RAG benchmarks primarily focus on large-scale candidate retrieval from shared document corpora under noise; SMMBench focuses on persistent personal memory ecosystems with strong temporal updates, contradictions, and action grounding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Formulates and formalizes the source-distributed multimodal memory challenge, moving beyond single-context evaluation paradigms.)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluates 13 memory and retrieval systems, including modality ablations, source-concentration controls, retrieval budget trade-offs, and fine-grained error diagnoses.)
- Writing Quality: ⭐⭐⭐⭐⭐ (Rigorous problem formulation, highly structured methodology, and clear experimental exposition.)
- Value: ⭐⭐⭐⭐⭐ (Provides an indispensable benchmark and clear design guidelines for building robust long-term memory in real-world multimodal agents.)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] WorldMemArena: Evaluating Multimodal Agent Memory Through Action–World Interaction](worldmemarena_evaluating_multimodal_agent_memory_through_actionworld_interaction.md)
- [\[NeurIPS 2026\] MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/memleak_diagnosing_information_leaks_in_multimodal_agent_memory/)
- [\[NeurIPS 2026\] MMA-SafetyBench: A Benchmark for Multimodal Agent Safety Evaluation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mma_safetybench_a_benchmark_for_multimodal_agent_safety_evaluation/)
- [\[AAAI 2026\] MAVIS: A Benchmark for Multimodal Source Attribution in Long-form Visual Question Answering](../../AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question.md)
- [\[NeurIPS 2026\] THEIA: A Multimodal Dataset and Benchmark for Vision-Language Analysis of Layout](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/theia_a_multimodal_dataset_and_benchmark_for_vision-language_analysis_of_layout/)

</div>

<!-- RELATED:END -->
