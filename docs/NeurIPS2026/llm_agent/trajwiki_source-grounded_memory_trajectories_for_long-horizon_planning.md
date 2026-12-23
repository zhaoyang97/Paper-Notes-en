---
title: >-
  [Paper Note] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents
description: >-
  [NeurIPS 2026][Dialogue Systems][Long-Horizon Conversational Agents] Addressing memory fragmentation and irreversible overwriting in long-horizon dialogue agents, TrajWiki models dialogue history as immutable episodic snapshots with claim-level edit operations and compiles them into a persistent Memory Wiki layer for hierarchical retrieval and evidence-grounded generation.
tags:
  - "NeurIPS 2026"
  - "Dialogue Systems"
  - "Long-Horizon Conversational Agents"
  - "Memory Trajectories"
  - "Memory Wiki"
  - "Traceability"
  - "Hierarchical Retrieval"
date: 2026-10-30
content_hash: 7c5d4f1092a18840
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_planning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_planning/) for clean math rendering, diagrams, and cross-venue search.

# TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2608.00967](https://arxiv.org/abs/2608.00967)  
**Area**: Dialogue Systems  
**Keywords**: Long-Horizon Conversational Agents, Memory Evolution Trajectories, Memory Wiki, Evidence-Grounded Retrieval, Claim Lifecycle Management  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_planning/](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_planning/)  

## TL;DR
TrajWiki addresses memory fragmentation and non-traceable overwriting in long-horizon conversational agents by representing dialogue history as source-grounded memory evolution trajectories with claim-level update operations, and compiling them into an interlinked Memory Wiki for hierarchical routing and provenance-verified response generation.

## Background & Motivation
Developing large language model (LLM) agents capable of sustaining coherent, long-horizon interactions across weeks or months is critical for reliable personal assistants, professional advisors, and autonomous multi-step planners. However, underlying models are bounded by finite context windows, preventing them from simply concatenating unbounded historical dialogues into prompts. While external memory systems have emerged as a viable solution, existing memory-augmented dialogue agents predominantly adhere to a simplistic read/write paradigm: dialogue turns are compressed into isolated facts, profile entries, or discrete notes, with newer observations overwriting or superseding older records.

This prevailing design suffers from two fundamental limitations. First, existing architectures preserve only the latest consolidated state without maintaining an auditable update history. A retrieved memory indicates what the agent currently believes, but obscures how that belief originated, which assertions were revised or deprecated, and which original dialogue utterances justify each update. When user preferences evolve or conflicting statements arise, the system cannot verify belief validity or diagnose grounding errors. Second, as fine-grained memory units accumulate over time, flat retrieval over unorganized memory items becomes heavily fragmented, especially for cross-session multi-hop synthesis, temporal reasoning, or list aggregation. Conventional passage retrieval struggles to navigate evolving, interdependent claims across distant conversation sessions.

This paper tackles the challenge by decoupling fine-grained provenance tracking from high-level semantic navigation. **Core idea: TrajWiki structures long-term memory as source-grounded evolution trajectories maintained through immutable episodic snapshots and explicit claim-level edit operations (ADD, REVISE, DEPRECATE), and incrementally compiles them into a persistent, interlinked Memory Wiki layer to enable hierarchical, provenance-constrained retrieval and answer synthesis.**

## Method

### Overall Architecture
TrajWiki formalizes the lifecycle of long-horizon conversational memory into three interconnected layers: the raw dialogue history $\mathcal{D}$, the provenance-aware episodic snapshots $\Sigma$ and evolution trajectories $\mathcal{T}$, and a persistent knowledge compilation layer, the Memory Wiki $\mathcal{W}$. The end-to-end execution pipeline proceeds as:
$$\mathcal{D} \rightarrow \Sigma \rightarrow \mathcal{T} \rightarrow \mathcal{W} \rightarrow \mathcal{E}_q \rightarrow a_q$$
1. **Memory Construction and Trajectory Evolution**: Incoming raw dialogue exchanges are converted into immutable episodic snapshots $\sigma$ containing extracted atomic claims, timestamps, and explicit links to source message IDs. Snapshots are matched to the most compatible memory trajectory $T \in \mathcal{T}$ via continuity scoring or used to spawn a new trajectory. Within each trajectory, claim states evolve via explicit lifecycle operators ($\texttt{ADD}, \texttt{REVISE}, \texttt{DEPRECATE}$), preserving deprecated claims for auditability rather than deleting them.
2. **Persistent Memory Wiki Compilation**: To alleviate query-time fragmentation, TrajWiki compiles trajectories into four types of persistent wiki pages $p \in \mathcal{W}$ (index, entity, topic, and inventory). Each page condenses core facts and maintains bi-directional links to underlying trajectories $L_p \subseteq \mathcal{T}$.
3. **Hierarchical Retrieval and Evidence-Grounded Synthesis**: At inference time, an incoming query $q$ is routed to relevant wiki pages to construct a focused candidate trajectory universe $\mathcal{C}_q$. TrajWiki then executes a coverage-aware greedy selection over trajectories, expands chosen trajectories into source-grounded evidence tuples $\mathcal{E}_q$, and generates answers under strict provenance constraints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Dialogue History D<br/>Message content / Speaker / Timestamp / Message ID"] --> B["Episodic Snapshot & Claim Extraction<br/>Immutable snapshots σ with atomic claims"]
    B --> C["1. Memory Trajectory Continuity Matching<br/>Compatibility g(σ, T) assigns or spawns trajectories"]
    C --> D["2. Fine-Grained Claim Evolution Management<br/>Apply ADD / REVISE / DEPRECATE operations"]
    D --> E["3. Persistent Memory Wiki Compilation<br/>Generate Index / Entity / Topic / Inventory wiki pages"]
    E --> F["4. Hierarchical Candidate Routing & Coverage-Aware Selection<br/>Wiki routing prunes search space → Greedy trajectory selection"]
    F --> G["5. Evidence Expansion & Provenance-Constrained Synthesis<br/>Unpack source messages & snapshots with strict ref validation"]
```

### Key Designs

**1. Memory Trajectory Continuity Matching: Balancing Entity Continuity and Avoiding Over-Aggregation**

Directly pooling all conversational updates into a single monolithic timeline induces severe contextual interference, whereas keeping all turns isolated fragments related narrative threads. TrajWiki extracts a deterministic feature bundle for each snapshot $\sigma$, including lexical keywords $K_\sigma$, entity mentions $E_\sigma$, exact source-backed terms $X_\sigma$, and relation/value facets $F_\sigma$ (e.g., event type, activity location). A deterministic compatibility score against candidate trajectories is evaluated:
$$g_{\mathrm{det}}(\sigma, T) = 0.60 \cos(e_\sigma, e_T^{\mathrm{sum}}) + 0.20 \cos(e_\sigma, e_T^{\mathrm{latest}}) + 0.20 J(K_\sigma, K_T) + b_{\mathrm{entity}} + b_{\mathrm{facet}} + b_{\mathrm{cont}} - p_{\mathrm{mismatch}}$$
where $J$ is keyword Jaccard overlap; bonuses are awarded for normalized entity matches ($b_{\mathrm{entity}}=0.08$), facet overlaps ($b_{\mathrm{facet}}\in [0.03, 0.06]$), and specific continuity overlaps ($b_{\mathrm{cont}} = \min(0.14, 0.04|\mathrm{specific}(\sigma) \cap \mathrm{specific}(T)|)$). Crucially, a mismatch penalty $p_{\mathrm{mismatch}}=0.10$ is imposed when a candidate shares only a broad entity name without specific continuity terms. The top-3 candidates under $g_{\mathrm{det}}$ are judged by an LLM module to either continue an existing thread ($\texttt{CONTINUE}$) or instantiate a new trajectory ($\texttt{NEW}$), preventing unrelated events from collapsing into overly generalized trajectories.

**2. Fine-Grained Claim Evolution Management: Preserving Traceable Belief Lifecycles**

To eliminate irreversible information loss caused by blind memory overwrites, TrajWiki manages claim updates within an append-only state transition model:
$$C_{j,t} = \operatorname{Apply}(C_{j,t-1}, \mathcal{O}_{j,t}), \qquad \mathcal{O}_{j,t} \subseteq \{\texttt{ADD}, \texttt{REVISE}, \texttt{DEPRECATE}\}$$
When an extracted claim matches an existing record textually but indicates a status shift, an explicit $\texttt{DEPRECATE}$ or $\texttt{REVISE}$ operation is triggered. For novel assertions, the system shortlists up to 3 candidate previous claims via keyword overlap, prompting a structured transition judge to decide whether to append as co-existing evidence ($\texttt{ADD}$) or supersede a prior belief ($\texttt{REVISE}$). Superseded assertions are marked as deprecated but remain permanently anchored to their originating snapshots, timestamps, and message IDs. This ensures that outdated facts are shielded from active generation context while remaining fully transparent for retrospective auditing.

**3. Persistent Memory Wiki Compilation: Compiling Evolution Logs into Navigable Knowledge Pages**

Retrieving directly over an expanding universe of fine-grained trajectories becomes noisy as conversation turns grow. TrajWiki compiles the trajectory store into a persistent Memory Wiki $\mathcal{W}$ after conversational replay. Pages are partitioned into four specialized types: global directory pages ($\texttt{index}$), recurring subject pages ($\texttt{entity}$), thematic event pages ($\texttt{topic}$), and list/count aggregator pages ($\texttt{inventory}$). To prevent trajectories from being accessible solely through the root index, compilation enforces non-index coverage: $\bigcup_{p \in \mathcal{W}_{\mathrm{non\text{-}index}}} L_p \approx \mathcal{T}$. Whenever an entity page clusters more than 6 trajectories, the compiler automatically shards it into medium-granularity sub-pages using trajectory-summary embeddings (target shard size is 4). Each wiki page is compiled into standardized Markdown featuring overview sections, core facts, item/count registries, linked trajectory IDs, and conflict/uncertainty notes.

**4. Hierarchical Candidate Routing & Coverage-Aware Selection: Efficient Pruning with Complementary Recall**

During query retrieval, TrajWiki first computes dense and sparse scores against compiled wiki pages, down-weighting generic index pages to route queries directly to relevant entity and inventory pages. This prunes the candidate search space from hundreds of trajectories to a compact subset $\mathcal{C}_q = \bigcup_{p \in \mathcal{P}_q} L_p$. To solve complex multi-hop, counting, and comparative queries without redundant retrieval, TrajWiki employs a coverage-aware greedy selector: the first trajectory is picked based on raw relevance, and subsequent slots maximize a marginal coverage objective:
$$S(T) = s_{\mathrm{rank}}(T) + 0.90\Delta_{\mathrm{entity}} + 0.65\Delta_{\mathrm{facet}} + 0.30\Delta_{\mathrm{item}} + 0.12\Delta_{\mathrm{term}} + 0.18\mathbb{I}_{\mathrm{inventory}} + 0.18\mathbb{I}_{\mathrm{count}} + 0.75s_{\mathrm{family}} - p_{\mathrm{red}}$$
This rewards trajectories that introduce complementary entities, new facet attributes, or additional countable items, while penalizing repetitive content clusters via $p_{\mathrm{red}}$, effectively gathering disparate multi-hop clues scattered across sessions.

**5. Evidence Expansion & Provenance-Constrained Synthesis: Traceable Grounding and Diagnostic Insulation**

Selected Top-$k$ trajectories are expanded into an evidence set $\mathcal{E}_q$ composed of source dialogue messages, snapshots, and active claims. The answering LLM outputs structured responses following a rigorous evidence synthesis schema containing final answers, supporting source references, enumerated items, and explicit uncertainty indicators. Deterministic post-validation guarantees that all cited source IDs belong strictly to the contextually visible evidence: $\operatorname{refs}(a_q) \subseteq \operatorname{refs}(\mathcal{E}_q)$. Unsupported assertions or fabricated count items trigger typed retries or safe abstentions, isolating reasoning failures from retrieval availability.

### Loss & Training
TrajWiki is an entirely training-free, non-parametric memory framework compatible with both proprietary and open-source instruction-tuned LLMs. In empirical benchmarks, embedding operations leverage open-source Qwen3-Embedding-8B; structured generation steps (claim extraction, wiki compilation, and answer synthesis) enforce JSON schemas. Robustness is bolstered by deterministic fallbacks: if an LLM fails to output valid JSON or drops critical named entities, regex-driven preservation extractors and template-based Markdown builders activate automatically, preventing silent runtime failures.

## Key Experimental Results

### Main Results
TrajWiki is evaluated on the open-domain conversational memory benchmark LoCoMo (assessing single-hop, cross-session multi-hop, and temporal reasoning QA) and the domain-specific medical multi-turn benchmark MedMT-Bench (testing Long-Context Memory and Understanding [LCMU], Resistance to Contextual Interference [RCI], and Information Contradiction [IC]). Baselines include Full Context, Naive RAG, and state-of-the-art memory systems LangMem, A-MEM, and Mem0. Evaluation uses normalized slot-matching F1, BLEU-1, and strict LLM-as-a-Judge accuracy for LoCoMo, and rubric-based pass rates for MedMT-Bench.

| Dataset / Dimension | Metric | Full Context | Naive RAG | LangMem | A-MEM | Mem0 | **TrajWiki (Ours)** |
|---|---|---|---|---|---|---|---|
| **LoCoMo** (gpt-4o-mini) | F1 | 28.4 | 22.1 | 27.6 | 29.5 | 31.8 | **35.2** |
| | BLEU-1 | 24.1 | 18.9 | 23.5 | 25.0 | 27.3 | **30.6** |
| | Multi-Hop Acc (%) | 41.2 | 32.5 | 39.8 | 43.1 | 46.5 | **54.2** |
| | Temporal Acc (%) | 38.6 | 29.4 | 36.2 | 39.0 | 41.3 | **44.8** |
| | Overall Acc (%) | 43.5 | 35.2 | 41.9 | 45.4 | 48.7 | **53.9** |
| **MedMT-Bench** (gpt-4o-mini) | LCMU Pass (%) | 52.3 | 41.0 | 49.5 | 53.0 | 56.4 | **63.8** |
| | RCI Pass (%) | 48.1 | 37.6 | 45.2 | 49.8 | 52.1 | **61.5** |
| | Contradiction IC (%) | 34.5 | 26.2 | 31.8 | 36.4 | 39.2 | **52.7** |

### Ablation Study
A comprehensive offline counterfactual ablation is conducted on the LoCoMo Multi-Hop split under a 32K context budget and $k=15$ trajectory cutoff. Metrics include candidate universe size (Cand. Univ.), gold source-reference coverage (Gold Ref Cov.), Top-15 gold trajectory recall (Gold Traj. R@15), full gold evidence recovery rate (All Ref Rate), estimated context tokens (Ctx. Tokens), and unsupported evidence risk proxy (Unsup. Risk):

| Config / Variant | Cand. Univ. | Gold Ref Cov. | Gold Traj. R@15 | All Ref Rate | Ctx. Tokens | Unsup. Risk |
|---|---|---|---|---|---|---|
| **Full TrajWiki** | **55.6** | **0.610** | 0.610 | **0.355** | 2.7K | **0.645** |
| Direct Trajectory Retrieval (w/o Wiki routing) | 130.4 | 0.356 | 0.346 | 0.128 | 25.6K | 0.872 |
| Wiki Summaries Only (w/o trajectory expansion) | 41.2 | 0.000 | **0.807** | 0.000 | 25.3K | 1.000 |
| Flat Raw-Memory Retrieval (Raw RAG) | 594.7 | 0.237 | 0.457 | 0.082 | **0.7K** | 0.918 |
| Latest Snapshot Only | 15.0 | 0.613 | 0.610 | 0.351 | 6.4K | 0.649 |
| Latest Two Snapshots | 22.5 | 0.564 | 0.558 | 0.287 | 6.8K | 0.713 |
| Source-Linked Claims Only | 347.0 | 0.088 | 0.136 | 0.011 | 0.2K | 0.989 |

### Key Findings
- **Dominance in Multi-Hop Reasoning and Contradiction Scenarios**: On LoCoMo, TrajWiki achieves its largest performance margin on multi-hop questions requiring cross-session evidence synthesis (+7.7% over Mem0). On MedMT-Bench, TrajWiki demonstrates a +13.5% gain on the Information Contradiction subset, proving that explicit deprecation markers prevent hallucinated reliance on obsolete clinical observations.
- **Memory Wiki Functions as an Essential Semantic Funnel**: Removing wiki routing inflates the candidate trajectory search space by 2.35x (from 55.6 to 130.4) while causing gold reference coverage to drop precipitously from 0.610 to 0.356. Conversely, relying solely on wiki summaries without trajectory expansion yields 0.000 gold source coverage, establishing the necessity of the multi-tier hierarchy.
- **Trajectories Maintain High Temporal Stability**: Semantic drift analyses confirm that head-tail cosine similarity across snapshots remains solidly in non-drift regimes, with consecutive snapshot updates exhibiting stable local continuity.
- **Computation is Front-Loaded into Amortizable Memory Construction**: Profiling token expenditure (43.28M deployment tokens) reveals that 54.3% is invested in upfront trajectory and wiki compilation, while query-time retrieval and generation account for only 24.8% and 15.8%, enabling favorable amortized latency in lifelong assistant deployment.

## Highlights & Insights
- **From Volatile Memory States to Immutable Provenance Trajectories**: TrajWiki moves beyond flat overwritable vector stores, tracking the entire history of belief revisions via immutable snapshots and explicit claim operations.
- **Persistent Wiki Compilation Overcomes Flat Retrieval Fragmentation**: Compiling scattered interaction fragments into interlinked Markdown pages creates a compact, human-readable routing layer that guides dense search towards multi-hop connections.
- **Transparent White-Box Auditability**: By packaging evidence into compact audit packets (reducing token inspection volume from 20.33K to 11.34K), TrajWiki allows developers to pinpoint whether an error stemmed from routing misses, trajectory ranking, or generator overgeneration.

## Limitations & Future Work
- **Dependence on Structured LLM Outputs**: Extraction, update judging, and wiki compilation rely heavily on strict structured schema adherence; parsing failures incur token overhead through deterministic repair and retry routines.
- **Summary-Mediated Information Attenuation**: Repeated layers of semantic abstraction in wiki pages can occasionally diminish the salience of minor details (e.g., specific hobby mentions), causing the generator to overlook fine-grained facts.
- **Future Directions**: Future efforts could distill LLM-based claim extraction and wiki compilation into lightweight, specialized models to slash upfront construction costs and latency.

## Related Work & Insights
- **vs Mem0 / LangMem**: Prior systems rely on flat key-value or vector stores where updates discretely overwrite previous memories; TrajWiki maintains an append-only evolution path with explicit claim lifecycle states.
- **vs A-MEM**: A-MEM structures memory notes with dynamic links but lacks an organized, hierarchical knowledge routing layer; TrajWiki introduces compiled Memory Wiki pages to eliminate graph traversal bottlenecks.
- **vs GraphRAG / RAPTOR**: GraphRAG and RAPTOR construct recursive summaries over static document corpora; TrajWiki is explicitly designed for dynamic conversational streams where facts evolve, supersede, and conflict over time.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of immutable episodic trajectories and persistent wiki-style knowledge compilation for dialogue memory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking across open-domain and specialized medical datasets, coupled with detailed offline counterfactual ablations and cost breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation, modular pipeline descriptions, and transparent reporting of failure modes.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, auditable blueprint for building production-grade, long-horizon conversational agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_suspicious_steps_ontological_trust_in_long_horizon_agents/)
- [\[NeurIPS 2026\] Searching Videos as Trees: Self-Correcting Agents for Grounded Long Video QA](https://en.papernotes.org/NeurIPS2026/llm_agent/searching_videos_as_trees_self_correcting_agents_for_grounded_long_video_qa/)

</div>

<!-- RELATED:END -->
