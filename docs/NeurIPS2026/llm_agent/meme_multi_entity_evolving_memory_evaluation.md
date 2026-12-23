---
title: >-
  [Paper Note] MEME: Multi-entity & Evolving Memory Evaluation
description: >-
  [NeurIPS 2026][Others][Memory Evaluation] Introduces MEME, a multi-session benchmark across entity scope and temporal dynamics axes spanning six tasks including cascade updates and absence reasoning, revealing systemic collapse of existing memory architectures on dependency reasoning.
tags:
  - NeurIPS 2026
  - Others
  - Memory Evaluation
  - Dependency Reasoning
  - Cascade Updates
  - Absence Reasoning
  - LLM Agents
date: 2026-10-30
content_hash: e991e5a98e5e3ef6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/meme_multi_entity_evolving_memory_evaluation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/meme_multi_entity_evolving_memory_evaluation/) for clean math rendering, diagrams, and cross-venue search.

# MEME: Multi-entity & Evolving Memory Evaluation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12477](https://arxiv.org/abs/2605.12477)  
**Code**: [https://github.com/seokwonjung-jay/meme-eval](https://github.com/seokwonjung-jay/meme-eval)  
**Area**: LLM Agent  
**Keywords**: Memory Benchmark, Dependency Reasoning, Cascade Updates, Absence Reasoning, LLM Agent Memory  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/meme_multi_entity_evolving_memory_evaluation/](https://en.papernotes.org/NeurIPS2026/llm_agent/meme_multi_entity_evolving_memory_evaluation/)  

## TL;DR

The paper introduces MEME, a memory benchmark organized along entity scope (single vs. multi-entity) and temporal dynamics (static vs. evolving) axes across six tasks, formalizing explicit dependency chains and conditional rules to evaluate cascade updates, absence uncertainty, and post-deletion states, revealing a systemic failure across mainstream memory architectures on dependency reasoning.

## Background & Motivation

Large language model (LLM) agents are increasingly deployed in persistent, multi-session environments where they must store, update, and reason over information across extended interactions. However, existing long-context and agent memory benchmarks remain largely confined to static fact retention or isolated single-entity updates. For instance, synthetic long-context probes like RULER and NoLiMa test direct retrieval within single-input attention windows, while multi-session benchmarks such as LoCoMo, LongMemEval, MemBench, and MemoryAgentBench introduce knowledge updates and historical tracking exclusively on decoupled, independent entities.

This evaluation paradigm diverges sharply from real-world agent interactions, where human knowledge is inherently structured as an interdependent causal network. When a user reports moving to a new city, an intelligent agent must not only update the residence entity, but also recognize that upstream-dependent facts—such as commute duration, neighborhood facilities, and transportation routines—are invalidated or require downstream cascade revisions. Furthermore, if no replacement rule is specified, the agent should acknowledge uncertainty rather than continuing to surface stale information. Prior benchmarks lack any systematic measurement of how dependent facts evolve after an upstream change (Cascade), how previously valid facts become untrustworthy (Absence), or how explicitly deleted facts cease to be reported (Deletion), leaving a critical blind spot in assessing stateful, interdependent knowledge representation.

To bridge this gap, this paper synthesizes the ripple-effect challenge in knowledge editing with multi-hop entity reasoning into a unified two-dimensional evaluation space. **The core idea is to build MEME from a DAG-based knowledge graph with explicit conditional rules and verifiable gold answers, spanning six representative memory tasks to systematically diagnose where and why current memory paradigms collapse on dependency reasoning.**

## Method

### Overall Architecture

MEME structures memory evaluation along two orthogonal dimensions: entity scope (single vs. multi-entity) and temporal dynamics (static vs. evolving). It maps these quadrants to six representative memory-intensive tasks and synthesizes conversational episodes with provable causal propagation gold answers using domain-specific Directed Acyclic Graphs (DAGs). The end-to-end evaluation pipeline encompasses structured knowledge graph formulation, topological task assignment, hybrid natural dialogue verbalization, conflict-filtered haystack assembly, multi-paradigm memory system ingestion and retrieval, and rigorous evaluation with trivial-pass filtering.

Each evaluation episode comprises a chronological sequence of conversational sessions interleaving fact introductions, conditional dependency rules, state updates, and deletion events with domain-matched filler sessions scrubbed of semantic conflicts. Memory systems ingest these sessions incrementally and generate responses to post-change probe queries. The dataflow and evaluation stages proceed as follows:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Structured Input<br/>Domain Knowledge DAG + Conditional Rules"] --> B["DAG Topological Task Assignment & State Propagation"]
    B --> C["Layered Dialogue Verbalization & Two-Stage Semantic Audit"]
    C --> D["Conflict-Filtered Haystack Assembly & Session Interleaving"]
    D --> E["Multi-Paradigm Memory System Ingestion & Retrieval Execution"]
    E --> F["Causal Dependency Evaluation with Trivial-Pass Filtering"]
```

### Key Designs

**1. DAG Topological Task Assignment & State Propagation: Formalizing Dependency and Uncertainty via Recursive Causal Rules**

To guarantee unambiguous, verifiable, and solvable ground truth by construction, MEME builds hand-crafted Directed Acyclic Graphs $G=(V, E, \mathcal{P}, \Phi)$ across two domains: Personal Life (39 entities, 34 dependency edges) and Software Project (51 entities, 27 dependency edges). Each node represents a distinct entity, directed edges denote causal dependencies, $\mathcal{P}(v)$ provides mutually disjoint fictitious entity value pools to prevent pre-training parametric contamination, and $\Phi$ defines explicit conditional rules. When a parent entity $v_i$ is updated in the dialogue sequence, the resolved state of dependent descendant $v$ obeys the recursive propagation formula:

$$v^* = \begin{cases} \phi_v(v_i^*) & \text{if } \phi_v \in \Phi \quad (\text{Cascade}) \\ \bot & \text{if } \phi_v \notin \Phi \quad (\text{Absence}) \end{cases}$$

Under this formulation, the Cascade task evaluates multi-hop recursive propagation $r \to v_1 \to v_2$ yielding $v^* = \phi_{v_2}(\phi_{v_1}(r^*))$ without the final value ever being explicitly stated in the dialogue context. The Absence task evaluates scenarios where an upstream root changes without an applicable replacement rule, designating $\bot$ (Uncertain) as the unique gold target to test whether systems incorrectly default to stale pre-change facts. Entities outside the cascade chain are assigned to Exact Recall (ER), multi-session Aggregation (Agg), chronological multi-revision Tracking (Tr), and explicit Deletion (Del).

**2. Layered Dialogue Verbalization & Two-Stage Semantic Audit: Balancing Conversational Naturalness with Precise Rule Grounding**

Directly verbalizing structured entities using static templates yields repetitive and unrealistic dialogues, whereas unconstrained LLM generation risks factual drifting and rule distortion. MEME adopts a hybrid verbalization strategy: base background facts are first converted into third-person statements to eliminate first-person bias, and then fed into a two-agent self-chat pipeline (User LLM and Assistant LLM powered by gpt-4o) that alternates turns to construct fluent multi-turn interactions. Conversely, critical conditional dependency rules (e.g., "if health condition changes to high blood pressure, switch medication to Thrynexol") and verbatim exact recall targets are injected using precise template-direct phrasing to eliminate semantic distortion. Following self-chat generation, a two-layer verification pipeline inspects the transcripts: Layer 1 uses an LLM to annotate exact turn-level fact occurrences, and Layer 2 deploys Gemini 2.5 Flash to perform a rigorous five-point semantic audit, discarding any sessions displaying hallucinations or logical inconsistencies.

**3. Conflict-Filtered Haystack Assembly & Session Interleaving: Constructing Multi-Session Long-Context Environments Free of Semantic Interference**

To evaluate memory systems under realistic distractors where evidence is submerged beneath unrelated daily discussions, MEME interleaves evidence sessions (5 per episode) with filler sessions (15–20 per episode, totaling ~32K tokens). To prevent public conversational corpora from inadvertently contradicting or confusing the fictitious gold entities, the authors developed a four-stage filtering pipeline: first, all potential gold-fact statements are expanded using entity value pools; second, BM25 and text-embedding-3-small retrieve top candidate filler passages; third, GPT-4o-mini judges and removes fillers triggering Contradiction (Type A), Alternative (Type B), or Entity Confusion (Type C); finally, an episode-level keyword blocklist filters out remaining colliding terms during assembly.

**4. Causal Dependency Evaluation with Trivial-Pass Filtering: Eliminating False Positives from Unencoded Memories**

In tasks involving dynamic transitions and post-event state evaluation (Cascade, Absence, and Deletion), scoring only post-change responses allows degenerate systems that never stored the entity to score spuriously (e.g., an unencoded entity returning "I don't know" falsely matching Absence's Uncertain target). MEME enforces a strict two-stage "Trivial-Pass Filtering" protocol: the evaluated memory system must accurately recall the pre-change baseline state prior to the update event, and also correctly infer the propagated value, report uncertainty, or stop reporting deleted information after the event. A sample receives credit if and only if both stages pass. Automated scoring is conducted via a GPT-4o judge validated against author annotations on 144 samples, achieving 98.6% agreement and a Cohen's $\kappa$ of 0.965.

## Key Experimental Results

### Main Results

The main evaluation benchmarks six representative memory systems spanning three paradigms: raw retrieval (BM25, text-embedding-3-small), LLM-processed memory (Mem0, Graphiti), and file-based agents (MD-flat, Karpathy Wiki). All systems run end-to-end with gpt-4.1-mini serving uniformly as internal memory operator and external answer generator across 100 controlled episodes (~35K tokens each).

| Paradigm | System | Exact Recall (ER) | Aggregation (Agg) | Tracking (Tr) | Deletion (Del) | Cascade (Cas) | Absence (Abs) | Overall | Ingest Cost ($/ep) | Inference Cost ($/ep) |
|---|---|---|---|---|---|---|---|---|---|---|
| In-context (No Memory) | gpt-4.1-mini | **1.00** | 0.27 | 0.69 | 0.45 | 0.03 | 0.04 | 0.36 | - | $0.16 |
| In-context (No Memory) | Sonnet 4.6 | 0.50 | 0.21 | 0.58 | 0.39 | 0.05 | 0.35 | 0.32 | - | $1.50 |
| Raw Retrieval | BM25 | **1.00** | 0.05 | 0.16 | **0.27** | 0.02 | 0.00 | 0.25 | - | $0.04 |
| Raw Retrieval | text-embedding-3-small | 0.96 | 0.33 | 0.46 | 0.17 | 0.04 | 0.00 | 0.33 | - | $0.03 |
| LLM-Processed Memory | Mem0 | 0.67 | 0.35 | 0.43 | 0.21 | 0.03 | 0.00 | 0.28 | $0.10 | **$0.01** |
| LLM-Processed Memory | Graphiti | 0.03 | 0.01 | 0.04 | 0.09 | 0.02 | 0.01 | 0.03 | $0.55 | **$0.00** |
| File-Based Agent | MD-flat | 0.94 | **0.45** | **0.77** | 0.25 | **0.06** | **0.05** | **0.42** | $0.04 | **$0.01** |
| File-Based Agent | Karpathy Wiki | 0.11 | 0.18 | 0.27 | 0.03 | 0.01 | 0.02 | 0.10 | $1.17 | $0.22 |
| **Memory System Average** | - | 0.62 | 0.23 | 0.35 | 0.17 | 0.03 | 0.01 | 0.24 | - | - |

### Ablation Study

To diagnose failure mechanisms and determine whether the dependency gap can be resolved without redesigning memory architectures, the authors examined five interventions: top-$k$ retrieval depth, answering-LLM capacity, noise reduction, DSPy SIMBA prompt optimization, and internal-LLM capacity. Below are the internal-LLM ablation results on a 20-episode subset across three systems with internal LLMs (answering LLM held at Sonnet 4):

| Memory System | Internal LLM | Cascade (Cas) | Absence (Abs) | Overall | Ingest Cost ($/ep) | Cost vs Base |
|---|---|---|---|---|---|---|
| Mem0 | gpt-4.1-mini | 0.00 | 0.00 | 0.23 | $0.10 | $1.0\times$ |
| Mem0 | gpt-5 | 0.00 | 0.00 | 0.37 | $0.34 | $2.7\times$ |
| Mem0 | GLM-5.1 | 0.07 | 0.00 | 0.34 | $0.12 | $1.1\times$ |
| Mem0 | Claude Opus 4.7 | 0.03 | 0.00 | 0.33 | $6.00 | $42.0\times$ |
| Graphiti | gpt-4.1-mini | 0.03 | 0.00 | 0.02 | $0.55 | $1.0\times$ |
| Graphiti | gpt-5 | 0.00 | 0.00 | 0.01 | $1.66 | $2.9\times$ |
| Graphiti | GLM-5.1 | 0.03 | 0.00 | 0.03 | $0.65 | $1.2\times$ |
| Graphiti | Claude Opus 4.7 | 0.00 | 0.04 | 0.02 | $37.12 | $65.2\times$ |
| MD-flat | gpt-4.1-mini | 0.00 | 0.07 | 0.45 | $0.04 | $1.0\times$ |
| MD-flat | gpt-5 | 0.00 | 0.30 | 0.21 | $0.23 | $3.9\times$ |
| MD-flat | GLM-5.1 | 0.13 | 0.11 | 0.42 | $0.09 | $1.8\times$ |
| **MD-flat** | **Claude Opus 4.7** | **0.32** | **0.59** | **0.55** | **$3.87** | **$70.1\times$** |

### Key Findings

- **Systemic Collapse on Dependency Reasoning**: Under default configurations, all six memory systems completely break down on Cascade and Absence tasks, averaging only 3% and 1% accuracy, even when static exact recall exceeds 90%. Crossing the multi-entity and temporal dynamics axes drives accuracy to an absolute floor of 2%.
- **Information Choke Point at the Retrieval Stage**: Detailed execution traces reveal that nearly all memory architectures successfully ingest and preserve both conditional dependency rules and update events. However, at query time, vector search out-ranks change events behind pre-change values, while sparse, graph, and tool-use retrievers fail to surface change sessions altogether, starving answering models of necessary propagation evidence.
- **Superficial Interventions Fail**: Deepening retrieval window size (top-$k$ up to 40) and removing all 32K filler noise fail to salvage Cascade accuracy ($\le 2\%$). DSPy SIMBA prompt optimization with targeted dependency guidelines yields zero significant gains, proving that the gap is structural within the retrieval pipeline rather than an instruction-following deficit.
- **Prohibitive Cost of Partial Closure**: Partial closure of the dependency gap emerges exclusively when MD-flat utilizes frontier model Claude Opus 4.7 as its internal ingest engine (Cascade 0.32, Absence 0.59). Opus actively recognizes conditional rules during ingestion and writes pre-computed propagated states directly into the markdown file, enabling direct retrieval. However, this incurs a ~70.1$\times$ operational cost surge and compromises historical tracking and exact recall, rendering it impractical for real-world deployments.

## Highlights & Insights

- Formalizes the causal dependency evaluation dimension in persistent memory, pinpointing the fundamental blind spot of entity-centric retrieval architectures when faced with knowledge ripple effects.
- Introduces a rigorous trivial-pass filtering protocol, eliminating false-positive scoring artifacts where degenerate unencoded states falsely match uncertainty targets.
- Illuminates the critical cost-accuracy trade-off between direct in-context processing and persistent external memory: in-context processing delivers superior zero-shot accuracy, while memory systems offer order-of-magnitude cheaper per-query economics that can only be unlocked if dependency propagation is handled natively.

## Limitations & Future Work

- **Knowledge Graphs Constrained to Hand-Crafted DAGs**: Experiments are restricted to two author-designed DAG structures (Personal Life and Software Project) featuring explicit if-then rules, leaving implicit causal relations and cyclic dependencies unexamined.
- **Synthetic Multi-Turn Dialogue Modality**: Interaction transcripts rely on LLM self-chat simulation, omitting human pragmatic nuances such as conversational ambiguity, topic drift, and self-contradictory phrasing.
- **Need for Architectural Ingestion Innovations**: Since upgrading answering-side models fails to repair missing retrieval context, future long-term agent memory architectures must incorporate lightweight, native knowledge dependency propagation and automated invalidation mechanisms during the maintenance phase.

## Related Work & Insights

- **vs LoCoMo / LongMemEval / MemBench**: Prior multi-session memory benchmarks focus primarily on static user profile retention or isolated single-entity update histories; MEME bridges knowledge editing ripple effects with multi-entity evaluation, scoring multi-hop cascade propagation and unresolvable absence states.
- **vs RULER / NoLiMa**: RULER and NoLiMa test in-context retrieval limits within single-turn attention spans, whereas MEME targets persistent cross-session memory architectures operating over stateful external knowledge stores.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneers causal dependency propagation and absence reasoning evaluation in agent memory systems]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates six systems across three paradigms, five diagnostic interventions, and granular per-stage token/cost metrics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear two-dimensional taxonomy, transparent formal definitions, and rigorous execution trace analysis]
- Value: ⭐⭐⭐⭐⭐ [Provides an essential diagnostic benchmark for developing the next generation of state-aware, causal agent memory architectures]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] CLAW-Eval: Towards Trustworthy Evaluation of Autonomous Agents](claw_eval_towards_trustworthy_evaluation_of_autonomous_agents.md)
- [\[NeurIPS 2026\] Multi-Head Recurrent Memory Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/multi_head_recurrent_memory_agents/)

</div>

<!-- RELATED:END -->
