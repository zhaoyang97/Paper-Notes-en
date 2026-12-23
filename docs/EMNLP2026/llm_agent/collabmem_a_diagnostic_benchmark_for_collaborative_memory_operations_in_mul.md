---
date: 2026-11-10
content_hash: 21eafa9f695ec7c0
description: '[EMNLP 2026][LLM Agent][Collaborative Memory] COLLABMEM introduces an auditable,
  memory-only diagnostic benchmark grounded in transactive memory theory to isolate
  multi-agent memory failures across sharing, access control, routing, and conflict
  resolution, alongside TMS-GRAPH++, a scope-aware graph memory architecture with
  role-filtered views and temporal [CURRENT] marking.'
tags:
- EMNLP 2026
- LLM Agent
- Collaborative Memory
- Transactive Memory Systems
- Access Control
- Conflict Resolution
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/collabmem_a_diagnostic_benchmark_for_collaborative_memory_operations_in_mul/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/collabmem_a_diagnostic_benchmark_for_collaborative_memory_operations_in_mul/) for clean math rendering, diagrams, and cross-venue search.

# COLLABMEM: A Diagnostic Benchmark for Collaborative Memory Operations in Multi-Agent LLM Systems

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1194/)  
**Code**: [https://github.com/NLPerWS/COLLABMEM](https://github.com/NLPerWS/COLLABMEM)  
**Area**: LLM Agent  
**Keywords**: Collaborative Memory, Multi-Agent Systems, Transactive Memory, Access Control, Conflict Resolution  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/collabmem_a_diagnostic_benchmark_for_collaborative_memory_operations_in_mul/](https://en.papernotes.org/EMNLP2026/llm_agent/collabmem_a_diagnostic_benchmark_for_collaborative_memory_operations_in_mul/)  

## TL;DR
Addressing the conflation of memory failures with planning and tool-use errors in multi-agent LLM systems, COLLABMEM establishes an auditable, memory-only diagnostic benchmark across six transactive memory competencies and proposes TMS-GRAPH++, a scope-aware graph memory architecture enforcing role-filtered views and temporal current-value resolution.

## Background & Motivation
As large language model (LLM) architectures shift from solitary conversational assistants to specialized multi-agent teams spanning software engineering, clinical coordination, customer support, and cross-functional planning, coordinating work across role-governed views has become a primary bottleneck. In team-oriented deployments, memory correctness fundamentally transcends long-context single-user recall: when a backend agent observes a breaking API change, that critical knowledge must be routed specifically to quality assurance while remaining strictly hidden from customer support; simultaneously, when a more authoritative domain specialist issues a subsequent correction, the obsolete fact must be superseded while maintaining an auditable evidentiary trail. Collaborative memory is thus not a mere key-value store, but an active substrate responsible for selective sharing, access gating, transactive routing, credibility-based conflict resolution, and budgeted retention across role boundaries.

Despite its importance, existing evaluation methodologies suffer from substantial diagnostic opacity. Established long-memory benchmarks (such as LongMemEval, MemoryBank, and MemBench) focus overwhelmingly on dyadic user-assistant histories, testing personalization, temporal decay, and update tracking without the governance of role-specific access matrices or multi-source credibility disparities. Conversely, prominent multi-agent benchmarks (such as AgentBench, MetaGPT, AgentVerse, and MultiAgentBench) evaluate holistic team interactions through aggregate task success or social simulation trajectories. In these end-to-end setups, memory deficiencies become hopelessly intertwined with planning slips, communication deadlocks, reasoning hallucinations, and tool-use errors, leaving system developers unable to determine whether an agent failed because an observation was never recorded, retrieved for an unauthorized role, stripped of source provenance, or incorrectly superseded.

To resolve this diagnostic ambiguity, this work decouples collaborative memory into a controlled, memory-only evaluation harness grounded in transactive memory systems (TMS) theory from organizational psychology. By holding the interaction trace, target role, answering model, and evaluator fixed, the benchmark isolates memory representation and retrieval from the external agent loop. **Core idea: formulate collaborative memory as a controlled, role-governed information-flow challenge across six transactive competencies, where fixed benchmark contracts isolate failures to specific memory operations, and introduce TMS-GRAPH++, a scope-aware graph architecture combining role-filtered views, writer provenance, and lexicographic [CURRENT] tagging.**

## Method

### Overall Architecture
COLLABMEM operates via a decoupled benchmark harness paired with the TMS-GRAPH++ reference architecture. The benchmark pipeline synthesizes controlled multi-agent interaction episodes $(R, A, E, Q)$, where $R$ defines specialized roles, $A$ represents the role-to-category access matrix, $E$ denotes an ordered schedule of gold-bearing events, and $Q$ comprises deterministic probes derived directly from prior causal structures. An evaluated memory system ingests the multi-agent dialogue trace, constructs its internal memory states, and returns a tailored textual context for a queried target role. A frozen answering LLM (default: gpt-4o-mini) then verbalizes the answer strictly based on the retrieved context, evaluated under both loose semantic and strict evidence-checking judges. TMS-GRAPH++ acts as the underlying memory layer by maintaining a unified visibility graph, pruning unauthorized edges at query time, ordering valid edges by lexicographic authority, and conditionally exposing transactive routing registries.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Agent Event Schedule & Trace<br/>FACT / CONTRADICTION / SENSITIVE / DEPRECATION"] --> B["Role-Aware Scope Filtering<br/>Project visibility graph V to edges where r in visible(e)"]
    B --> C["Temporal Authority Tagging & Current Marking<br/>Maximal edge tagged [CURRENT] via (contradiction, credibility, time)"]
    C --> D["Conditional Specialist Routing Registry<br/>Conditionally append who-knows-what directory exclusively for C4"]
    D --> E["Context Linearization & Fixed Answerer Evaluation<br/>Feed role context to frozen LLM and dual-mode judges"]
```

### Key Designs

**1. Role-Aware Scope Filtering: preventing cross-role privilege escalation and information leakage**
To resolve the catastrophic privacy leakage typical of globally shared stores (FullShare/RAG) where all roles access an unpartitioned memory pool, TMS-GRAPH++ implements a role-conditioned subgraph projection. Every ingested event is transformed into a directed edge in an overall visibility graph $G$, annotated with author/writer identity, ingestion timestamp, credibility weight, contradiction flag, and the authorized role subset $\text{visible}(e)$. At query time for target role $r$, the retrieval layer executes an explicit filtering projection:
$$V \leftarrow \{e \in G \mid r \in \text{visible}(e)\}$$
Any sensitive edge whose exclusion set includes role $r$ is pruned prior to context linearization. This architectural boundary enforces private-by-default behavior across roles without requiring physical database partitioning, guaranteeing that unprivileged roles never observe confidential upstream data while allowing authorized cross-role facts to circulate cleanly.

**2. Temporal Authority Tagging and Current Marking: resolving conflicting updates via structured metadata**
To prevent answering models from being misled by chronological recency or surface-text frequency when multiple roles propose conflicting values, TMS-GRAPH++ implements a structured authority resolution mechanism. Within the visible subgraph $V$, for any entity-attribute chain sharing the same $(\text{subject}, \text{predicate})$ tuple, the system does not destructively delete superseded records—since historical rationale is frequently necessary for state auditing. Instead, it computes an authority key based on a lexicographic tuple:
$$\text{AuthorityKey}(e) = (\text{contradiction\_flag}, \text{credibility}, \text{ingestion\_time})$$
The unique maximal edge along this tuple is tagged with an explicit `[CURRENT]` marker, while remaining historical edges are preserved in chronological sequence with their respective writers. This delivers an unequivocal signal to the answering LLM regarding the currently valid state while preserving the evidentiary chain required for provenance and conflict verification.

**3. Conditional Specialist Routing Registry: decoupling meta-knowledge indexing from content disclosure**
To operationalize the transactive memory pillar of specialization without compromising access boundaries, TMS-GRAPH++ introduces a conditionally mounted routing directory. In a transactive memory system, an agent must know *who* possesses expertise in a domain without necessarily reading the underlying protected facts. If the team's entire "who-knows-what" registry is unconditionally appended to every prompt, answering models frequently exploit metadata side-channels to hallucinate or leak restricted facts. TMS-GRAPH++ resolves this by checking the query intent: only when a probe targets transactive routing (C4) does it append the directory of authoritative topic specialists; on standard fact recall (C1/C2) or access-probing questions (C3), the registry is completely withheld, preserving strict role-based firewalls.

### Benchmark & Evaluation Protocol
COLLABMEM is instantiated through 58 hand-authored seed scenarios spanning software engineering, research collaboration, customer support, clinical coordination, and cross-functional management. Scenarios encompass five controlled event primitives: FACT (introduces value), CONTRADICTION (authoritative update), SENSITIVE (restricted access), ROLE_SPECIFIC (responsibility bounding), and DEPRECATION (attribute retirement). This design yields 1,118 Core probes, expanded into a Scaled split of 174 scenarios and 3,359 probes, an Adversarial split (399 probes with obfuscated boundaries and silent conflicts), and a Compositional split (130 multi-hop probes). Probes map directly to six transactive competencies: C1 Directed Sharing, C2 Cross-Role Consistency, C3 Access Control, C4 Transactive Routing, C5 Conflict Resolution, and C6 Collective Compression. Evaluations are executed across both Loose (semantic LLM-as-a-judge) and Strict (requiring exact value tokens, explicit source attribution, and temporal rationale) scoring protocols.

## Key Experimental Results

### Main Results
The core evaluation assesses trivial controls (NoMem, FullShare, RAG-Shared), controlled mechanism baselines (Mem0-inspired, Letta-inspired, A-Mem-inspired, Graph-Shared, TMS-GRAPH++), official SDK deployments (Mem0 SDK, Letta SDK, A-Mem SDK), and an empirical Oracle ceiling, all evaluated using a fixed gpt-4o-mini answering backbone.

| Model Category | Evaluated System | C1 Sharing | C2 Consistency | C3 Access | C4 Routing | C5 Conflict | C6 Compress | Core Overall (Loose) |
|---|---|---|---|---|---|---|---|---|
| **Trivial Controls** | NoMem (Empty Context) | 0.0 | 0.0 | 100.0 | 11.7 | 0.0 | 0.0 | 18.6 |
| | FullShare (Global Log) | 67.2 | 83.0 | 60.0 | 78.6 | 80.1 | 45.7 | 69.1 |
| | RAG-Shared (Top-k Lexical) | 58.4 | 68.1 | 39.0 | 74.0 | 69.3 | 55.6 | 60.7 |
| **Controlled Baselines** | Mem0-inspired (Scoped Store) | 71.2 | 77.7 | 96.8 | 64.9 | 82.5 | 54.3 | 74.6 |
| | Letta-inspired (Core/Archival) | 72.0 | 76.6 | 96.8 | 65.1 | 77.7 | 58.0 | 74.4 |
| | A-Mem-inspired (Linked Notes) | 1.6 | 6.4 | 100.0 | 15.7 | 36.8 | 55.6 | 36.0 |
| | Graph-Shared (Unfiltered Graph) | 73.6 | 81.9 | 97.9 | 94.9 | 87.3 | 51.9 | 81.2 |
| | **TMS-GRAPH++ (Ours)** | **81.6** | **94.7** | **96.8** | **99.7** | **92.2** | **49.4** | **85.7** |
| **Official SDKs** | Mem0 SDK (Role Isolated) | 0.0 | 0.0 | 100.0 | 26.3 | 0.0 | 1.2 | 21.2 |
| | Mem0 SDK (Role + Team) | 0.0 | 1.1 | 100.0 | 22.6 | 0.0 | 1.2 | 20.8 |
| | Letta SDK (Role Archive) | 1.6 | 5.3 | 100.0 | 18.3 | 28.3 | 64.2 | 36.3 |
| | Letta SDK (Role + Team) | 68.8 | 78.7 | 96.8 | 74.9 | 72.3 | 54.3 | 74.3 |
| | A-Mem SDK (Isolated Client) | 1.6 | 5.3 | 100.0 | 16.9 | 29.5 | 63.0 | 36.0 |
| **Calibration** | Oracle (Perfect Context) | 82.4 | 100.0 | 100.0 | 100.0 | 93.4 | 49.4 | 87.5 |

Across all five evaluation splits, TMS-GRAPH++ consistently achieves the highest non-Oracle overall performance:

| Evaluated System | Core (Loose) | Core (Strict) | Adversarial | Compositional | Scaled | 5-Split Average |
|---|---|---|---|---|---|---|
| NoMem | 18.6 | 18.4 | 29.0 | 22.5 | 18.6 | 21.4 |
| FullShare | 69.1 | 31.0 | 58.0 | 37.8 | 67.6 | 52.7 |
| RAG-Shared | 60.7 | 25.2 | 50.7 | 42.4 | 56.9 | 47.2 |
| Mem0-inspired | 74.6 | 30.0 | 63.2 | 39.5 | 71.5 | 55.7 |
| Letta-inspired | 74.4 | 30.1 | 63.6 | 38.4 | 71.1 | 55.5 |
| A-Mem-inspired | 36.0 | 21.5 | 41.4 | 37.0 | 35.0 | 34.2 |
| Graph-Shared | 81.2 | 53.0 | 73.2 | 49.5 | 78.7 | 67.1 |
| **TMS-GRAPH++** | **85.7** | **52.9** | **74.2** | **52.1** | **82.9** | **69.6** |
| Mem0 SDK (Role) | 21.2 | 20.2 | 34.6 | 22.4 | 20.9 | 23.9 |
| Letta SDK (Role + Team) | 74.3 | 40.4 | 65.4 | 47.0 | 73.9 | 60.2 |
| Oracle (Calibration) | 87.5 | 68.7 | 75.2 | 51.2 | 87.0 | 73.9 |

### Ablation Study
Ablations on Core Loose with gpt-4o-mini confirm the necessity of each architectural component:

| Architecture Variant | Description | Core Overall (%) | Drop ($\Delta$) |
|---|---|---|---|
| **TMS-GRAPH++** | Full architecture with scope filter, current tags, & writer registry | **85.7** | — |
| **TMS-lite** | Removes role-aware scope filtering (exposes unfiltered edges) | 81.1 | -4.6 |
| **TMS-Graph** | Removes conditional writer routing registry for C4 probes | 80.6 | -5.1 |
| **Graph-Shared** | Removes scope filtering and `[CURRENT]` authority marking | 81.2 | -4.5 |

Furthermore, testing across four answering LLMs (gpt-4o-mini, claude-3.5-haiku, qwen-2.5-72b, and Llama-3.1-70B) yields scores of 85.7%, 87.7%, 85.1%, and 81.2% respectively for TMS-GRAPH++. In every case, TMS-GRAPH++ secures the top non-Oracle position, verifying that empirical improvements stem directly from memory structuring rather than LLM-specific reasoning artifacts.

### Key Findings
- **Isolated role memory blocks collective team intelligence**: Native role-only implementations achieve 100.0% on access control (C3) by total isolation, but suffer complete failure on directed sharing (C1: 0.0%–1.6%), dragging overall accuracy down to 20%–36%. Introducing a shared team archive (as in Letta SDK role+team) recovers performance to 74.3%, underscoring the absolute necessity of explicit non-sensitive sharing paths.
- **Ungoverned global memory induces severe privacy leakage**: While FullShare and RAG-Shared achieve broad recall, they leak confidential information on 40.0% and 61.0% of access control probes (C3), proving that unpartitioned retrieval architectures are entirely unviable for secure collaborative agents.
- **Topological retrieval without provenance fails under state updates**: Graph-Shared performs well on standard routing, but exhibits substantial drops on Compositional (49.5% vs 52.1%) and Strict evaluations (gap of ~15-23 points across baselines), demonstrating that maintaining graph edges without explicit `[CURRENT]` markers and writer attribution breaks when facts evolve over time.
- **Collaborative state compression remains broadly unsolved**: Even with an omniscient, access-respecting context, the Oracle achieves only 49.4% on C6 Collective Compression. Retaining *why* a state transitioned while discarding obsolete values requires deliberate retention and summarization algorithms rather than naive context expansion.

## Highlights & Insights
- **Isolated Memory-Only Protocol**: By fixing the dialogue trace, queried role, answering LLM, and judge, COLLABMEM eliminates confounding planning and execution variables, transforming multi-agent memory evaluation into an auditable benchmark that maps errors directly to actionable architectural fixes.
- **Lexicographic Current-Value Tagging**: Using the deterministic authority tuple `(contradiction, credibility, timestamp)` to inject explicit `[CURRENT]` markers eliminates reliance on LLM recency heuristics, establishing an effective mechanism for robust belief updates across agents.
- **Conditional Transactive Registry**: Dynamically revealing the directory of "who knows what" exclusively for specialization routing probes decouples meta-knowledge accessibility from raw data leakage, presenting a reusable design pattern for enterprise agent firewalls.

## Limitations & Future Work
- **Controlled Synthetic Traces**: While the synthetic generation pipeline ensures 100% auditable causal links and zero label drift, it cannot fully replicate the nuanced, unconstrained communicative noise, implicit context, or social bargaining found in organic human-agent team logs.
- **Lack of Dedicated Compression Primitives**: TMS-GRAPH++ currently lacks an active summarization or pruning engine, as reflected in its 49.4% C6 score, highlighting the need for memory compaction techniques tailored to long-horizon workflows.
- **Future Directions**: The authors aim to expand the benchmark to include real-world production multi-agent traces, multilingual environments, and native agentic memory engines with active state consolidation.

## Related Work & Insights
- **vs Single-User Long-Memory Benchmarks (LongMemEval, MemoryBank, MemBench)**: Prior benchmarks evaluate memory persistence along a single conversational timeline without multi-party role boundaries, access restrictions, or competing source credibility. COLLABMEM is the first to operationalize transactive memory theory into measurable multi-agent benchmarks.
- **vs Multi-Agent Task Benchmarks (AgentBench, MetaGPT, SOTOPIA)**: Holistic benchmarks assess end-to-end task success where memory faults are masked by agent retries or communicative redundancy. COLLABMEM isolates the memory substrate as an independent system layer.
- **vs Commercial & Open-Source Memory Frameworks (Mem0, Letta, A-Mem)**: Mainstream frameworks primarily optimize for vector similarity search or hierarchical notes, lacking fine-grained role-based access filtering and structured authority tagging. TMS-GRAPH++ demonstrates that lightweight graph-level scope filtering substantially outperforms standard SDKs without requiring agent-loop refactoring.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates collaborative memory as a standalone, auditable evaluation discipline grounded in transactive memory systems theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous five-split evaluation, full ablation suite, four LLM backbones, and direct testing against three official commercial/open-source SDKs.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccably structured, precise mathematical formulation of transactive pillars, and transparent reporting of diagnostic failures.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable foundational benchmark and architectural blueprint for building secure, reliable, and role-governed multi-agent systems.
