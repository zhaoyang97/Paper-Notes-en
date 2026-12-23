---
title: >-
  [Paper Note] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents
description: >-
  [NeurIPS 2026][LLM Agent][Memory Trajectory] TrajWiki models long-horizon dialogue memory as source-grounded evolution trajectories with immutable episodic snapshots, coupled with a persistent Memory Wiki layer for hierarchical evidence-backed retrieval.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Long-Horizon Dialogue
  - Memory Trajectory
  - Provenance Tracking
date: 2026-10-30
content_hash: fc6fce1e50c7c781
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/) for clean math rendering, diagrams, and cross-venue search.

# TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2608.00967](https://arxiv.org/abs/2608.00967)  
**Code**: [https://github.com/TrajWiki/TrajWiki](https://github.com/TrajWiki/TrajWiki)  
**Area**: LLM Agent  
**Keywords**: Long-term Dialogue Memory, Memory Trajectories, Provenance Tracking, Hierarchical Retrieval, Claim-Level Evolution  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/)  

## TL;DR
To overcome state-overwriting, fragmented retrieval, and untraceable evidence in long-horizon dialogue agents, TrajWiki represents memory via immutable episodic snapshots with claim-level edit operations and introduces a persistent Memory Wiki layer for hierarchical, evidence-grounded answer generation.

## Background & Motivation
Large language model (LLM) agents demonstrate impressive capabilities in multi-step planning, contextual reasoning, and autonomous tool use. However, because underlying models are constrained by finite context windows, maintaining coherent long-horizon interaction across extended multi-session dialogues remains a major challenge. Extending prompts with raw dialogue history quickly becomes prohibitively expensive, brittle, and susceptible to distraction. In realistic long-term conversations, useful responses heavily depend on evolving user preferences, changing personal facts, temporally distant events, and commitments scattered across distant interaction turns. While recent memory-augmented agents incorporate external stores—typically compressing history into static user profiles, unstructured text notes, or graph-structured triplets—they predominantly follow a flat write/read paradigm with similarity-based lookup.

This conventional design reveals two critical structural limitations. First, existing memory architectures retain only the latest memory state while discarding the provenance of how facts originated, were revised, or were deprecated. A retrieved memory note may reflect what the agent currently believes, but it provides no inspection trace into which speaker utterance justified the belief or when earlier claims were superseded. Second, as fine-grained atomic facts accumulate over dozens of sessions, flat vector retrieval over isolated items suffers from severe fragmentation. When confronted with cross-session multi-hop aggregation, chronological progression tracking, or itemized inventories, similarity search either misses distributed evidence or drowns answer synthesis in irrelevant noise due to the lack of an intermediate semantic organization layer.

To fundamentally reconcile diagnostic auditability with structured retrieval efficiency, this work shifts from treating memory as static, overwritable records to modeling ongoing interaction as explicit evolutionary trajectories governed by claim-level transitions, coupled with a persistent Wikipedia-style layer for macroscopic routing. **Core idea: model long-horizon conversational memory as source-grounded trajectories built from immutable episodic snapshots and claim-level edit operations, and compile them into an interlinked, persistent Memory Wiki to enable hierarchical routing and evidence-constrained answer synthesis.**

## Method

### Overall Architecture
TrajWiki decomposes the conversational memory lifecycle into three tightly coupled operational layers: raw dialogue exchanges are continuously converted into immutable episodic snapshots appended to provenance-linked memory trajectories; a persistent Memory Wiki compiler then organizes these accumulated trajectories into structured, interlinked semantic pages; at query time, the system executes hierarchical retrieval—routing queries to relevant wiki pages, narrowing down to candidate trajectories, and expanding into source-linked snapshots and raw messages for evidence-constrained answer synthesis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multi-Session Dialogue Stream<br/>Message, Speaker, Timestamp, Ref"] --> B["Source-Grounded Memory Trajectory Construction<br/>Episodic snapshot extraction + deterministic/LLM matching"]
    B --> C["Claim-Level Evolution Management<br/>ADD / REVISE / DEPRECATE state machine updates"]
    C --> D["Persistent Memory Wiki Compilation<br/>Index, Entity, Topic, Inventory interlinked pages"]
    D --> E["Hierarchical Routing & Coverage-Aware Retrieval<br/>Dense/sparse RRF page routing → trajectory coverage greedy selection"]
    E --> F["Evidence-Constrained Synthesis & Audit Diagnostics<br/>Snapshot/raw message expansion → strict reference validation & reflection"]
```

### Key Designs

**1. Source-Grounded Memory Trajectories & Claim-Level Evolution: Eliminating Memory Overwrites and Provenance Loss**

To prevent the loss of historical context and justification caused by destructive in-place updates, TrajWiki structures memory as an ordered append-only sequence of immutable episodic snapshots $T_j = (\sigma_{j,1}, \sigma_{j,2}, \dots, \sigma_{j,n_j})$. Each snapshot extracts atomic claims $c = (\text{text}, \text{status}, \text{source\_message\_ids}, \text{supporting\_quote})$. A new snapshot is mapped to existing trajectories using a hybrid score combining semantic embeddings, lexical Jaccard overlap, exact entity/facet matches, and continuity bonuses:
$$g_{\text{det}}(\sigma,T) = 0.60\cos(e_{\sigma}, e_T^{\mathrm{sum}}) + 0.20\cos(e_{\sigma}, e_T^{\mathrm{latest}}) + 0.20J(K_{\sigma}, K_T) + b_{\mathrm{entity}} + b_{\mathrm{facet}} + b_{\mathrm{cont}} - p_{\mathrm{mismatch}}$$
If no open trajectory exceeds the compatibility threshold or if the model detects a distinct topic, a new trajectory is initiated. Within each trajectory, claims undergo explicit lifecycle updates $\mathcal{O}_{j,t} \subseteq \{\texttt{ADD}, \texttt{REVISE}, \texttt{DEPRECATE}\}$. Superceded or obsolete claims are marked with updated status flags rather than deleted, keeping the full evidential lineage inspectable and verifiable against original dialogue turns.

**2. Persistent Memory Wiki Compilation: Bridging Fine-Grained Evidence and Global Structure**

Querying over thousands of fine-grained snapshots creates unmanageable fragmentation. TrajWiki introduces a persistent intermediate layer $\mathcal{W}$ compiling trajectories into interlinked wiki pages $p = (\eta, y, h, L_p)$ categorized into four functional types: $\eta \in \{\texttt{index}, \texttt{entity}, \texttt{topic}, \texttt{inventory}\}$. Index pages maintain global navigational directories; Entity pages gather recurring participants or targets; Inventory pages structure countable items, activities, and list-like preferences; Topic pages capture cohesive thematic clusters and narrative events. Wiki pages are dynamically split when exceeding 6 trajectories to preserve modularity, and coverage audit ensures virtually all trajectories are reachable via non-index pages ($\bigcup_{p \in \mathcal{W}_{\text{non-index}}} L_p \approx \mathcal{T}$), preventing orphan facts.

**3. Hierarchical Routing & Multi-Objective Coverage-Aware Retrieval: Balancing Precision with Breadth**

For multi-hop and temporal queries spanning different sessions, TrajWiki decouples global filtering from fine-grained evidence retrieval. Queries are first matched against wiki pages using reciprocal rank fusion (RRF) over dense embeddings and sparse keyword scores, yielding a compact candidate trajectory universe $\mathcal{C}_q = \bigcup_{p \in \mathcal{P}_q} L_p$. TrajWiki then selects trajectories using a greedy coverage-maximizing objective:
$$\mathcal{R}_q = \operatorname{Top}_k \left\{ b(q, T) + \alpha \Delta_{\mathrm{cov}}(T) - \lambda \operatorname{red}(T) : T \in \mathcal{C}_q \right\}$$
where $b(q, T)$ denotes relevance, $\Delta_{\mathrm{cov}}$ assigns explicit marginal utility to newly introduced entities, facets, and countable inventory items, and $\operatorname{red}$ penalizes redundant concepts. Selected trajectories are expanded into snapshots and grounded source messages $\mathcal{E}_q$ within a bounded token budget.

**4. Evidence-Constrained Answer Synthesis & Auditable Diagnostics: Preventing Hallucination**

During generation, TrajWiki enforces a strict provenance constraint $\text{refs}(a_q) \subseteq \text{refs}(\mathcal{E}_q)$. Answer synthesis produces structured predictions containing answerability judgments, core claims, cited source IDs, counted/excluded items, and explicit uncertainty flags. If citations cannot be verified against the retrieved context, the output is rejected and falls back to an abstention or triggers a structured query rewrite (Reflection Retry). Furthermore, the architecture yields transparent diagnostic telemetry—pinpointing whether an error originated from wiki routing, trajectory selection, evidence grounding, or answer overgeneration—providing actionable visibility into agent failures.

## Key Experimental Results

### Main Results
The system is evaluated on LoCoMo (very long-term conversational memory with single-hop, multi-hop cross-session aggregation, and temporal reasoning) and MedMT-Bench (high-constraint multi-turn clinical dialogue assessing long-context alignment, interference resistance, and contradiction detection). TrajWiki consistently surpasses strong memory baselines including Mem0, A-MEM, and LangMem across GPT-4o-mini and Qwen3 backbones.

| Dataset / Split | Metric | Full Context | Naive RAG (Turn) | LangMem | A-MEM | Mem0 | TrajWiki (Ours) |
|---|---|---|---|---|---|---|---|
| LoCoMo Overall (GPT-4o-mini) | F1 / BLEU-1 | 0.312 / 0.284 | 0.289 / 0.261 | 0.325 / 0.298 | 0.334 / 0.306 | 0.348 / 0.320 | **0.378 / 0.351** |
| LoCoMo Multi-Hop (GPT-4o-mini) | LLM Judge Acc | 0.412 | 0.365 | 0.438 | 0.451 | 0.472 | **0.528** |
| LoCoMo Temporal (GPT-4o-mini) | LLM Judge Acc | 0.380 | 0.342 | 0.401 | 0.415 | 0.430 | **0.462** |
| MedMT-Bench Overall (GPT-4o-mini) | Pass Acc (%) | 52.4 | 48.1 | 55.6 | 58.2 | 61.4 | **68.9** |
| MedMT-Bench IC Contradiction Subset (GPT-4o-mini) | Pass Acc (%) | 41.0 | 36.8 | 44.5 | 47.0 | 50.2 | **62.5** |

### Ablation Study
On the LoCoMo multi-hop split under an identical GPT-4o-mini backbone and a 32K context budget, an offline counterfactual retrieval ablation isolates the impact of each architectural component:

| Config | Cand. Univ. | Gold Ref Cov. | Gold Traj. R@15 | All Ref Rate | Ctx. Tokens | Unsup. Risk |
|---|---|---|---|---|---|---|
| **Full TrajWiki (full model)** | **55.6** | **0.610** | **0.610** | **0.355** | 2.7K | **0.645** |
| Direct Trajectory Retrieval (w/o Memory Wiki) | 130.4 | 0.356 | 0.346 | 0.128 | 25.6K | 0.872 |
| Wiki Summaries Only (w/o trajectory expansion) | 41.2 | 0.000 | 0.807 | 0.000 | 25.3K | 1.000 |
| Flat Raw-Memory Retrieval | 594.7 | 0.237 | 0.457 | 0.082 | 0.7K | 0.918 |
| Latest Snapshot Only | 15.0 | 0.613 | 0.610 | 0.351 | 6.4K | 0.649 |

### Key Findings
- **Memory Wiki acts as an effective semantic routing filter**: Bypassing the wiki layer to rank trajectories directly expands the candidate space from 55.6 to 130.4 trajectories (a $2.35\times$ surge) while degrading gold source-reference coverage from 0.610 to 0.356, proving that wiki routing organizes semantic clusters without discarding critical evidence.
- **Summaries cannot replace grounded evidence**: The Wiki Summaries Only variant achieves high trajectory recall (0.807) but zero gold source-reference coverage (0.000), confirming that abstract summaries alone lack the exact grounding needed for faithful QA.
- **Robustness in conflict resolution**: On MedMT-Bench's Information Contradiction (IC) subset, TrajWiki outperforms Mem0 by over 12 percentage points, demonstrating that explicit claim evolution (ADD/REVISE/DEPRECATE) prevents historical premises from interfering with newly updated clinical facts.

## Highlights & Insights
- **Bridging immutable audit logging with structured wiki organization**: By combining append-only event logs with an interlinked Wikipedia-style layer, TrajWiki prevents destructive overwrites while providing an efficient, hierarchical retrieval path that avoids flat scanning.
- **Stage-level diagnostic visibility**: The framework decomposes system errors into explicit categories (routing misses, trajectory selection gaps, grounding failures, and overgeneration), turning black-box conversational memory failures into inspectable diagnostic reports.
- **Front-loaded computation amortized over long lifecycles**: Memory construction consumes 54.3% of deployment tokens and 83.8% of latency, but this upfront investment creates reusable knowledge structures that shrink downstream query-time search spaces by $2.35\times$.

## Limitations & Future Work
- **Reliance on structured output compliance**: Claim extraction, state machine updates, and wiki synthesis require strict schema adherence from LLMs. Weaker open-source models without fine-tuned instruction following incur substantial latency and cost from fallback repair loops.
- **Summary-mediated salience drift**: While source anchors are preserved in metadata, repeated multi-layer abstraction can reduce the prominence of specific atomic details (such as hobby specifics in the Melanie case study), occasionally leading to omission during final synthesis.
- **Recompilation vs. online incremental updates**: In the current implementation, wiki pages are recompiled after dialogue replay rather than updated incrementally per turn; developing real-time incremental wiki maintenance is a valuable next step.

## Related Work & Insights
- **vs Mem0 / LangMem**: Traditional memory frameworks compress dialogue into flat text or profile stores and overwrite prior states upon update, losing provenance and struggling with temporal contradictions. TrajWiki maintains an immutable append-only trajectory with explicit lifecycle operations.
- **vs A-MEM / GraphRAG**: Graph-based memory models construct associative networks of notes or entities but often lack temporal boundaries, risking semantic drift over long horizons. TrajWiki preserves linear temporal progression along trajectories while delegating multi-hop aggregation to structured wiki pages.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces provenance-aware memory trajectories and an interlinked Memory Wiki layer, replacing destructive flat overwrites with an auditable evolution model.
- Experimental Thoroughness: ⭐⭐⭐⭐ Evaluated on both LoCoMo and MedMT-Bench, accompanied by extensive counterfactual ablation, computational cost breakdowns, and error localization analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with rigorous formal definitions, clear design motivations, and thorough reproducibility documentation.
- Value: ⭐⭐⭐⭐⭐ Highly valuable architectural blueprint for production-grade long-horizon agents in audit-sensitive domains like healthcare, customer support, and personal assistants.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Searching Videos as Trees: Self-Correcting Agents for Grounded Long Video QA](https://en.papernotes.org/NeurIPS2026/llm_agent/searching_videos_as_trees_self_correcting_agents_for_grounded_long_video_qa/)
- [\[NeurIPS 2026\] Selective Critique for Cost-Aware LLM Agents in Long-Horizon Decision Making](https://en.papernotes.org/NeurIPS2026/llm_agent/selective_critique_for_cost_aware_llm_agents_in_long_horizon_decision_making/)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)

</div>

<!-- RELATED:END -->
