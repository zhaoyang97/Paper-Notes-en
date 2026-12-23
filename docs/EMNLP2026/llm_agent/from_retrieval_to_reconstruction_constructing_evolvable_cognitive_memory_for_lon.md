---
title: >-
  [Paper Note] From Retrieval to Reconstruction: Constructing Evolvable Cognitive Memory for Long-term Dialogue
description: >-
  [EMNLP 2026][LLM Agent][Cognitive Memory Graph] To tackle Semantic Collapse in long-term dialogue where vector retrieval conflates subjective opinions with factual records, CogMem introduces an evolvable PEC2F cognitive graph and an agentic active reconstruction framework inspired by Complementary Learning Systems.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "Cognitive Memory Graph"
  - "Semantic Collapse"
  - "Active Reconstruction"
  - "Theory of Mind"
  - "Memory Consolidation"
content_hash: 6286d36f051c29e9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/from_retrieval_to_reconstruction_constructing_evolvable_cognitive_memory_for_lon/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/from_retrieval_to_reconstruction_constructing_evolvable_cognitive_memory_for_lon/) for clean math rendering, diagrams, and cross-venue search.

# From Retrieval to Reconstruction: Constructing Evolvable Cognitive Memory for Long-term Dialogue

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1014/)  
**Code**: [https://github.com/Silent-Rain02/CogMem](https://github.com/Silent-Rain02/CogMem)  
**Area**: LLM Agent  
**Keywords**: Cognitive Memory Graph, Semantic Collapse, Active Reconstruction, Theory of Mind, Memory Consolidation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/from_retrieval_to_reconstruction_constructing_evolvable_cognitive_memory_for_lon/](https://en.papernotes.org/EMNLP2026/llm_agent/from_retrieval_to_reconstruction_constructing_evolvable_cognitive_memory_for_lon/)  

## TL;DR
To tackle Semantic Collapse in long-term dialogue where vector retrieval conflates subjective opinions with factual records, CogMem introduces an evolvable PEC2F cognitive graph and an agentic active reconstruction framework inspired by Complementary Learning Systems.

## Background & Motivation
As Large Language Models evolve from stateless text processors into autonomous agents capable of sustained social interactions, equipping them with reliable, evolvable long-term memory has become essential. Existing systems predominantly rely on flat vector-based Retrieval-Augmented Generation (RAG) or heuristic key-value stores. However, human episodic and semantic intelligence is not a passive buffer of chunked strings; it relies on dynamic consolidation across experiences and the ability to maintain distinct epistemic perspectives across different speakers over time.

Standard dense retrieval architectures suffer from an inherent failure mode termed **Semantic Collapse**. In continuous embedding spaces, an objective event record (e.g., "Jon lost his job") and a subjective claim regarding that event (e.g., "Gina thinks Jon's job loss is a mistake") exhibit massive lexical and semantic overlap. Their cosine similarity often exceeds 0.82, causing standard retrievers to misattribute a personal opinion as an established fact in 42.7% of probed cases. This contamination severely cripples an agent's Theory-of-Mind (ToM) reasoning. Moreover, static multi-hop expansion lacks intentionality, making it unable to dynamically branch, intersect, or verify evidence dispersed across distant dialogue sessions.

Inspired by the Complementary Learning Systems (CLS) theory from cognitive neuroscience, CogMem transitions dialogue memory from passive chunk matching to active, provenance-aware graph reconstruction. **Core idea: construct an explicit PEC2F cognitive graph separating source-attributed Claims from objective Events and Facts, consolidate episodic traces into semantic summaries via additive evidence mounting, and steer deterministic graph operators through an intent-driven agentic loop.**

## Method

### Overall Architecture
CogMem operates across two primary tiers: Memory Generation & Evolution (offline/incremental) and Cognitive Reasoning & Application (online). During dialogue ingestion, incoming turns are incrementally parsed into the PEC2F schema, isolating personal opinions from factual assertions. A background consolidation engine synthesizes high-level Fact nodes from recurring Event clusters while maintaining source links, and reconciles temporal updates. When a query arrives, a Cognitive Search Agent identifies the user intent and coordinates four deterministic graph operators (Anchoring, Traversal, Intersection, Evidence Grounding) in a ReAct loop to reconstruct the necessary context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-turn Dialogue Stream<br/>Utterance + Timestamp + Speaker"] --> B["PEC2F Schema Ingestion<br/>Explicit Person/Event/Concept/Claim/Fact"]
    B --> C["Memory Consolidation & Evolution<br/>Episodic-to-Semantic Synthesis & Reconciliation"]
    C --> D["Cognitive Search Agent<br/>Intent Parsing & ReAct Controller Loop"]
    D --> E["Active Graph Operators<br/>Anchoring / Traversal / Intersection / Grounding"]
    E --> F["Evidence-Grounded Generation<br/>Strict Epistemic Attribution & Context Reconstruction"]
```

### Key Designs

**1. PEC2F Cognitive Schema: Structural Immune System Against Semantic Collapse**

To prevent semantic conflation between objective records and personal perspectives, CogMem structures the memory space as a typed graph $G=(V, E)$ containing five node categories: Person nodes $V_P$, Event nodes $V_E$, Concept nodes $V_C$, Fact nodes $V_F$, and Claim nodes $V_{\text{Claim}}$. The structural breakthrough lies in decoupling subjective beliefs through an intermediate two-hop path:

$$(p_{\text{source}}, \text{CLAIMS}, n_{\text{claim}}) \in E \quad \wedge \quad (n_{\text{claim}}, \text{ABOUT}, p_{\text{target}}) \in E$$

Here, $n_{\text{claim}} \in V_{\text{Claim}}$ encapsulates the claim content, timestamp, and polarity. During retrieval for factual queries, $V_{\text{Claim}}$ nodes are filtered out by type constraints, guaranteeing that subjective assertions never contaminate objective history. For opinion queries, the agent navigates specifically through `CLAIMS` edges. During incremental ingestion, an Atomic Extraction Engine categorizes time-bounded actions into Events, stable self-reported traits into Facts, and relational assertions into Claims, attaching turn identifiers to every element.

**2. Additive Evidence Mounting: CLS-Inspired Hierarchical Consolidation**

Continuous dialogue leads to combinatorial graph growth and reasoning slowdown. CogMem introduces an offline rewriting mechanism that mirrors the hippocampal-to-neocortical transfer in human memory. When an individual $p$ interacts with a concept $c$ across a sliding window $\Delta t_{\text{max}} = 30$ days with event cluster size $|S_{p,c}| \ge \tau = 3$, an abstraction function $\Psi$ generates a unified Fact node:

$$f_{\text{new}}, T_{\text{env}} \leftarrow \Psi(S_{p,c})$$

where $T_{\text{env}} = [t_{\text{start}}, t_{\text{end}}]$ defines its Temporal Envelope. Crucially, CogMem enforces an **Additive Evidence Mounting** strategy: original Event nodes are strictly preserved and linked via $E_{\text{prov}} = \{(f_{\text{new}}, \text{SUPPORTED\_BY}, e_i) \mid \forall e_i \in S_{p,c}\}$. Furthermore, Claim reconciliation orders conflicting statements from the same speaker chronologically into `CURRENT`, `SUPERSEDED`, or `CONFLICTING` views without merging claims across different speakers, preserving authentic social disagreement.

**3. Cognitive Graph Operators & Intent-Driven Active Recall**

Rather than relying on unguided k-hop neighborhood expansion, CogMem defines four deterministic graph operators orchestrated by an LLM-driven intent controller (bounded by $D_{\text{step}}=5$ steps):
- **Anchoring Operator ($O_{\text{anchor}}$)**: Combines fuzzy lexical matching $I_{\text{lex}}$ and dense BGE-M3 embedding similarity $\cos(\Phi(v), \Phi(q))$ into a hybrid score $S(v, q) = \alpha I_{\text{lex}}(v, q) + (1-\alpha) \cos(\Phi(v), \Phi(q))$ with $\alpha=0.3$, returning the top-15 entry nodes;
- **Spatiotemporal Traversal Operator ($O_{\text{traverse}}$)**: Filters structural neighbors within edge type subset $R$ and temporal window $T$ (max depth 2, max 15 neighbors per hop);
- **Intersection Operator ($O_{\text{intersect}}$)**: Computes the topological intersection $G_{\text{common}} = \bigcap_{i=1}^n \bigcup_{r \in R_{\text{sem}}} N_r(p_i)$ to resolve commonality queries across multiple individuals directly;
- **Evidence Grounding Operator ($O_{\text{ground}}$)**: Leverages stored turn IDs to fetch raw textual spans from the interaction history for final hallucination checking and generation.

When the initial observation contains conclusive evidence, a Direct Hit strategy terminates retrieval immediately, minimizing unnecessary latency.

### A Worked Example
Consider the multi-hop comparison query: *"What activities do Caroline and Melanie both enjoy?"*
1. **Anchoring**: The intent parser classifies the query as `COMMON`. The agent invokes $O_{\text{anchor}}(\text{"Caroline"})$ and $O_{\text{anchor}}(\text{"Melanie"})$, anchoring directly onto Person nodes `p_caroline` and `p_melanie`.
2. **Intersection**: Instead of blindly expanding both neighborhoods, the controller triggers $O_{\text{intersect}}([\text{p\_caroline}, \text{p\_melanie}], \text{type}=[\text{CONCEPT}])$. The operator computes the structural overlap between their respective semantic neighborhoods, identifying `{Concept: Camping, Concept: Art}`.
3. **Traversal & Verification**: To confirm polarity, the agent executes $O_{\text{traverse}}$ restricted to `LIKES` edges, verifying that both individuals hold positive valence toward Camping and Art.
4. **Answer Synthesis**: With precise, non-redundant evidence gathered in just 3 deterministic steps, the system outputs: *"They both enjoy Camping and Art."*

## Key Experimental Results

### Main Results
CogMem is evaluated on two comprehensive long-term dialogue benchmarks: LoCoMo (1,542 questions evaluating Single-Hop, Multi-Hop, Temporal, and Open Domain reasoning) and LongMemEval (500 multi-session consistency and knowledge update tasks).

Performance on the LoCoMo benchmark (F1 / BLEU-1):

| Backbone | Method | Single Hop F1 / B-1 | Multi Hop F1 / B-1 | Temporal F1 / B-1 | Open Domain F1 / B-1 |
|---|---|---|---|---|---|
| **GPT-4o-mini** | Naive RAG | 52.45 / 47.94 | 27.50 / 20.13 | 46.07 / 40.35 | 23.23 / 17.94 |
| | LightRAG | 42.57 / 33.82 | 28.46 / 23.75 | 22.85 / 16.18 | 54.33 / 49.61 |
| | HippoRAG | 39.81 / 31.19 | 39.79 / 37.40 | 26.74 / 22.31 | 51.41 / 50.15 |
| | RoG (Learned) | 55.30 / 50.20 | 44.15 / 35.80 | 32.40 / 26.50 | 35.60 / 30.10 |
| | Mem0 | 47.65 / 38.72 | 38.72 / 27.13 | 48.93 / 40.51 | 28.64 / 21.58 |
| | LightMem | 41.79 / 37.83 | 29.78 / 24.80 | 43.71 / 39.72 | 16.89 / 13.92 |
| | GAM | 57.75 / 52.10 | 42.29 / 34.44 | 59.45 / 53.11 | 33.30 / 26.97 |
| | **CogMem (Ours)** | **59.20** / **56.40** | **50.70** / **46.10** | **63.80** / **57.90** | **56.10** / **51.20** |
| **Qwen2.5-14B** | Naive RAG | 47.87 / 42.79 | 26.38 / 19.54 | 30.78 / 25.97 | 14.16 / 10.52 |
| | GAM | 58.93 / 53.74 | 42.96 / 34.48 | 51.52 / 44.43 | 30.63 / 26.04 |
| | **CogMem (Ours)** | **60.40** / **55.80** | **48.42** / **44.65** | **56.20** / **49.10** | **55.80** / **50.10** |

Overall Accuracy on LongMemEval (LLM-as-a-judge %):

| Method | GPT-4o-mini Acc (%) | Qwen2.5-14B Acc (%) |
|---|---|---|
| Naive RAG | 61.00 | 60.80 |
| LightRAG | 52.93 | 47.63 |
| HippoRAG | 54.34 | 51.61 |
| RoG | 56.10 | 53.40 |
| A-MEM | 62.60 | 65.20 |
| Mem0 | 53.61 | 39.51 |
| LightMem | 64.29 | 61.95 |
| GAM | 63.82 | 58.71 |
| **CogMem (Ours)** | **68.40** | **66.50** |

### Ablation Study
Component ablation evaluated with Qwen2.5-14B on LoCoMo Multi-Hop F1 and LongMemEval Knowledge Update Accuracy:

| Config | Multi-Hop F1 (%) | Knowledge Update Acc (%) | Note |
|---|---|---|---|
| **CogMem (Full)** | **48.42** | **73.08** | Full cognitive architecture |
| w/o Consolidation | 43.56 | 66.67 | -4.86% F1; searches across raw episodic traces |
| w/o Claim (Flat) | 41.20 | 56.67 | -16.41% Acc; flattens claims into unattributed attributes |
| w/o Agent (Fixed) | 22.81 | 48.10 | -25.61% F1; replaces ReAct with fixed 3-step pipeline |

Key quantitative impacts of memory consolidation:
- **Accuracy & Efficiency Gains**: Consolidation improves Multi-Hop F1 by 4.86 percentage points while reducing average reasoning steps from 3.42 to 2.67 (a 21.9% reduction in tool invocations).
- **Semantic Collapse Mitigation**: On 150 synthetic fact-claim pairs, flat RAG suffers 42.7% misattribution (64/150), whereas CogMem reduces error to 6.0% (9/150).
- **Human Evaluation**: In a double-blind preference study over 50 LoCoMo Multi-Hop and Temporal queries against GAM, CogMem achieved 68% wins, 20% ties, and 12% losses.

### Key Findings
- **The Agentic Loop is Indispensable**: Replacing the adaptive ReAct agent with a fixed 3-step heuristic pipeline (Anchoring $\to$ 2-hop Traversal $\to$ Grounding) causes a catastrophic drop in Multi-Hop F1 from 48.42% to 22.81% (-65.4% relative), showing that static pipelines fail on varied conversational questions.
- **Claim Nodes Protect Knowledge Updating**: Removing Claim nodes drops Knowledge Update accuracy by 16.41 points (73.08% $\to$ 56.67%), proving that structural separation of source-attributed perspectives is essential for maintaining dynamic state consistency.
- **Consolidation Creates Effective Semantic Shortcuts**: Grouping sparse episodic traces into Fact nodes provides high-level shortcuts, decreasing inference hops by 21.9% while preventing evidence omission.

## Highlights & Insights
- **Topological Solution to Semantic Collapse**: By representing subjective beliefs as two-hop structures (`p_source -> CLAIMS -> n_claim -> ABOUT -> p_target`), the system provides an inductive structural bias that dense embedding models fundamentally lack.
- **Multi-Resolution Dual-Layer Retrieval**: Additive evidence mounting allows the agent to retrieve abstract Fact nodes for high-level questions and seamlessly step down to underlying Event nodes via `SUPPORTED_BY` edges for fine-grained verification.
- **Compositional Graph Operators**: Replacing monolithic similarity search with modular graph primitives (like set intersection) drastically trims token budgets and delivers precise answers for multi-entity comparison queries.

## Limitations & Future Work
- **Relative Temporal Normalization**: 44% of temporal errors stem from relative expressions (e.g., "last year") recorded verbatim with session timestamps rather than normalized to absolute dates during ingestion.
- **Storage Footprint Expansion**: Additive consolidation increases total nodes by 14.8% and edges by 47.4%, highlighting the need for future work on principled forgetting curves and graph pruning.
- **Vector Semantic Drift**: Open-domain queries still experience a 32% error rate due to BGE-M3 embedding drift, indicating that combining sparse lexical guards with dense graph retrieval remains necessary.

## Related Work & Insights
- **vs Naive RAG**: Standard RAG relies on unstructured text chunks, which suffer from semantic collapse when opinions mirror factual phrasing; CogMem enforces typed node schemas with strict epistemic boundaries.
- **vs LightRAG / HippoRAG**: General GraphRAG models extract untyped entity-relation graphs or run Personalized PageRank, failing to distinguish who said what; CogMem explicitly operationalizes Theory of Mind.
- **vs Mem0 / GAM / LightMem**: While existing agentic memories use iterative research or flat key-value stores, CogMem's two-tier CLS-inspired architecture provides transparent, auditable graph navigation with explicit set operations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking conceptual shift from passive retrieval to active reconstruction, introducing the PEC2F schema to systematically eliminate semantic collapse in dialogue memory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across LoCoMo and LongMemEval, complemented by controlled semantic-collapse probes, error breakdowns, step-efficiency tracking, and blind human evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition connecting cognitive neuroscience (CLS theory) to formal graph theory and concrete agent tool design.
- Value: ⭐⭐⭐⭐⭐ Highly impactful blueprint for personal AI assistants, long-term companions, and multi-agent systems requiring robust Theory of Mind.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MultiSessionCollab: Learning User Preferences with Memory to Improve Long-Term Collaboration](multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co.md)

</div>

<!-- RELATED:END -->
