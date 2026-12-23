---
title: >-
  [Paper Note] Mstar: Every Task Deserves Its Own Memory Harness
description: >-
  [NeurIPS 2026][Others][Agent Memory] Mstar formalizes LLM agent memory harnesses as executable Python programs jointly defining Schema, Logic, and Instruction, using reflective code evolution and population-based search to discover task-specialized memory architectures that outperform generalist baselines across conversation, embodied planning, and expert reasoning.
tags:
  - NeurIPS 2026
  - Others
  - Agent Memory
  - Program Search
  - Code Evolution
  - Embodied Planning
date: 2026-10-30
content_hash: 98a546d58ef5a260
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/mstar_every_task_deserves_its_own_memory_harness/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/mstar_every_task_deserves_its_own_memory_harness/) for clean math rendering, diagrams, and cross-venue search.

<!-- English edition / 英文版: Glossary-aligned, reviewed, and audited -->

# Mstar: Every Task Deserves Its Own Memory Harness

**Conference**: NeurIPS 2026  
**arXiv**: [2604.11811](https://arxiv.org/abs/2604.11811)  
**OpenReview**: [https://openreview.net/forum?id=5rRtvbWTuR](https://openreview.net/forum?id=5rRtvbWTuR)  
**Code**: [https://github.com/wbopan/mstar](https://github.com/wbopan/mstar)  
**Area**: LLM Agent  
**Keywords**: agent memory system, program search, reflective code evolution, long-term memory, embodied planning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/mstar_every_task_deserves_its_own_memory_harness/](https://en.papernotes.org/NeurIPS2026/llm_agent/mstar_every_task_deserves_its_own_memory_harness/)  

## TL;DR
Addressing the poor cross-task generalization of static memory systems, Mstar represents an LLM agent's memory harness as an executable Python module jointly defining Schema, Logic, and Instruction, automatically discovering task-specialized optimal memory architectures via reflective code evolution and population-based program search.

## Background & Motivation
Agentic systems powered by large language models (LLMs) rely on a memory harness to write, organize, retrieve, and reuse past experience across interactive tasks. However, distinct task domains impose fundamentally different structural demands on knowledge storage and retrieval: conversational agents require semantic maps of people, events, and personal preferences to recall user-specific facts; embodied AI agents require reusable operational patterns and transition dynamics distilled from past trajectories to guide sequential decisions in unseen environments; and specialized professional reasoning domains (such as law, finance, and clinical medicine) necessitate relational databases governed by strict schemas and rubric-targeted evidentiary chains.

Most existing agent memory architectures commit to a fixed set of design assumptions (e.g., standard vector similarity retrieval over raw chunks, or hand-crafted heuristic atomic fact extraction pipelines). Such universalist designs transfer poorly across tasks—a system that excels at open-domain conversation often deteriorates sharply when deployed in embodied planning or legal analysis. The core tension lies in the fact that manually hand-crafting tailored schemas, retrieval operators, and interaction prompts for every distinct task incurs prohibitive engineering overhead and remains constrained by human designer heuristics. Meanwhile, prior memory optimization frameworks are confined either to narrow hyperparameter tuning or pure natural-language prompt mutation, incapable of synthesizing novel underlying data structures and algorithmic retrieval logic.

To overcome these barriers, this paper reframes the design of agent memory harnesses as an automated program discovery problem over executable Python code. **Core idea: represent the memory harness as an executable Python program that jointly specifies Schema, Logic, and Instruction, and discover task-specialized memory architectures through reflective code evolution and population-based search driven by validation feedback.**

## Method

### Overall Architecture
Mstar abstracts an agent's memory harness into an executable Python module conforming to a standardized interface comprising three tightly coupled components: Schema (data contract), Logic (read/write backend implementation), and Instruction (agent interaction protocols). The memory program operates within a sandboxed environment equipped with a standard Toolkit (providing in-memory SQLite, ephemeral ChromaDB vector collections, standard data structures, and a single-call LLM endpoint). The end-to-end framework evolves task-optimized memory programs through an iterative lifecycle: maintaining a candidate population pool, sampling representative validation splits for evaluation, diagnosing execution trajectories via a reflector coding agent, enforcing runtime constraint checks with automated repair, and updating the population.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Diverse Seed Memory Program Pool"] --> B["Population Sampling & Representative Validation Eval"]
    B --> C["1. Unified Component Formalization<br/>Standardize Schema/Logic/Instruction Interfaces"]
    C --> D["2. Diagnostic Feedback-Driven Reflective Mutation<br/>Analyze Failure Trajectories & Generate V4A Code Patches"]
    D --> E["3. Constraint Checking & Compile-Time Repair Loop<br/>Enforce Type/Runtime/LLM Budget Verification"]
    E -->|Checks Pass| F["4. Temperature-Scaled Population Update & Selection<br/>Balance Exploration & Exploitation in Program Pool"]
    E -->|Repair Exceeds Budget| G["Discard Invalid Candidate Program"]
    F --> H["Output Task-Optimized Memory Program"]
```

### Key Designs

**1. Unified Component Formalization: Representing Schema, Logic, and Instruction as Executable Code**

Prior memory optimization approaches typically decouple prompt engineering from backend storage mechanisms, resulting in mismatched representations and retrieval strategies. Mstar integrates the memory harness into a self-contained Python module jointly specifying three core elements:
1. **Schema**: Defined via standard Python `@dataclass` classes (`KnowledgeItem` for memory write ingestion and `Query` for read retrieval parameters). An external task agent populates instances by producing lightweight JSON matching these schemas, eliminating weak-typing parsing exceptions;
2. **Logic**: Implemented as the `KnowledgeBase` class exposing `write(item, raw_text)` and `read(query)` methods. Inside Logic, the program can freely orchestrate whitelisted operators from the Toolkit, including SQLite relational tables, ChromaDB dense semantic retrieval, priority heaps/lists, and secondary neural synthesis via an LLM endpoint;
3. **Instruction**: Governed by module-level string constants (`INSTRUCTION_KNOWLEDGE_ITEM`, `INSTRUCTION_QUERY`, `INSTRUCTION_RESPONSE`, and persistent context `ALWAYS_ON_KNOWLEDGE`), which steer how the task agent extracts structured knowledge from raw trajectories, formulates targeted retrieval queries, and contextualizes retrieved evidence into final answers.

Jointly defining these three components enables the code evolution agent to concurrently restructure data schemas and retrieval heuristics, establishing full end-to-end alignment between representation and policy.

**2. Diagnostic Feedback-Driven Reflective Mutation: Steering Evolution via Dual Validation Splits**

Searching an unconstrained, open-ended program space without fine-grained guidance frequently causes search algorithms to stall in local optima or synthesize degenerate programs. Mstar addresses this through a reflector-guided code mutation mechanism grounded in trajectory-level diagnostic feedback. During each iteration, the validation queries are partitioned into a fixed static set and a rotating dynamic set: the static validation set serves as an invariant benchmark to compute an objective fitness metric $\mathcal{J}(P)$, while the rotating set acts analogously to mini-batches, dynamically re-clustered each iteration to provide execution traces and diagnostic failure cases $\mathcal{F}=\{(q, y, \hat{y}, c, s) \mid s < \theta\}$.

The reflector coding agent receives the current program source, historical mutation logs, and concrete failing trajectories (including original inputs, intermediate retrieval contexts, and incorrect model completions). It diagnoses root causes—such as whether write extraction missed critical attributes, whether similarity scoring retrieved confounding distractors, or whether instructions allowed hallucinatory action loops—and produces a structured V4A-format code patch. This patch simultaneously updates storage and retrieval logic (e.g., adding lexical overlap reweighting, canonical state normalization, or source diversity caps) and refines agent instructions.

**3. Constraint Checking & Compile-Time Repair Loop: Ensuring Runtime Robustness**

LLM-generated code inevitably risks syntax bugs, unhandled exceptions, schema type violations, and resource overruns. To prevent erroneous programs from wasting expensive downstream validation compute, Mstar incorporates an automated constraint validation and repair pipeline.

Upon generating a patch, candidate programs must satisfy strict interface constraints: defining exactly three classes (`KnowledgeItem`, `Query`, `KnowledgeBase`) and four instruction constants; restricting `KnowledgeItem` attributes strictly to JSON-compatible primitive types; ensuring `read()` returns at most 3,000 characters; respecting a 60-second per-invocation timeout; and adhering strictly to a hard budget of at most 1 Toolkit LLM invocation per `write()` or `read()` call. If any check fails, the complete traceback is fed back to the coding agent for targeted repair (allowing up to $k=3$ attempts). Candidates that remain invalid after three attempts are discarded, guaranteeing that all candidates admitted to the active population are fully functional and computationally bounded.

**4. Temperature-Scaled Population Update & Selection: Balancing Exploration and Exploitation**

Evaluating an agent memory harness requires re-ingesting interaction episodes and executing multi-step agent trajectories, making fitness evaluation far more costly than conventional prompt tuning. Greedy single-trajectory mutation easily traps the search in early suboptimal designs. Mstar maintains a diverse candidate population $\mathcal{P}$, initialized with three structurally distinct seed programs (Vector Search with ChromaDB cosine similarity, LLM Summarizer with in-memory text concatenation and neural synthesis, and Experience Learner with dual-track lesson/fact extraction).

In each evolution cycle, parent programs are sampled from $\mathcal{P}$ via a temperature-scaled Softmax distribution over their static validation scores $\mathcal{J}(P_i)$:
$$
\Pr(P_{i}) = \frac{\exp(\mathcal{J}(P_{i}) / \tau)}{\sum_{j} \exp(\mathcal{J}(P_{j}) / \tau)}
$$
This sampling mechanism assigns higher mutation priority to top-performing candidates while preserving non-zero exploration probabilities for lower-scoring architectures that contain promising structural traits. Paired with greedy facility-location subset selection to pick maximally representative evaluation episodes, Mstar converges efficiently within a compact budget of 20 evolution iterations.

## Key Experimental Results

### Main Results
Evaluated across four diverse benchmark families spanning seven domain configurations—long-term conversational memory (LoCoMo), embodied planning (ALFWorld), clinical healthcare reasoning (HealthBench), and professional legal/financial analysis (PRBench)—using GPT-5.4 Mini as the task agent and GPT-5.3-Codex as the reflector. Mstar is compared against 9 competitive baselines representing no-memory control, retrieval-based memory, self-evolving memory, and prompt optimization paradigms.

| Benchmark / Domain | Metric | Mstar (Ours) | Prev. SOTA Baseline | Gain |
|---|---|---|---|---|
| LoCoMo (Conversation) | Token F1 / LLM-Judge | **0.459 / 0.610** | 0.373 / 0.540 (Mem0) | +23.1% (F1) / +13.0% (L-J) |
| ALFWorld Unseen (Embodied) | Success Rate | **0.881** | 0.857 (GEPA) | +2.8% (relative) |
| ALFWorld Seen (Embodied) | Success Rate | 0.700 | **0.820** (GEPA + Vector Search) | -14.6% (runner-up) |
| HealthBench Data (Medical) | Rubric Score | **0.390** | 0.327 (GEPA + Vector Search) | +19.3% (relative) |
| HealthBench Emerg. (Medical) | Rubric Score | **0.493** | 0.487 (Dynamic Cheatsheet) | +1.2% (relative) |
| PRBench Legal (Professional) | Rubric Score | **0.660** | 0.568 (GEPA) | +16.2% (relative) |
| PRBench Finance (Professional) | Rubric Score | **0.586** | 0.449 (GEPA) | +30.5% (relative) |

### Ablation Study
A systematic ablation on the LoCoMo conversational memory benchmark isolates the individual contributions of Mstar's core algorithmic and architectural choices.

| Config Variant | Token F1 | Delta $\Delta$ | Description & Analysis |
|---|---|---|---|
| **Mstar Full System** | **0.459** | — | Joint evolution of Logic code & Instruction prompts with Softmax population sampling |
| − Instruction (Code Only) | 0.353 | -0.106 | Keeps instruction constants fixed; evolves only backend code and schema |
| − Code (Prompts Only) | 0.256 | -0.203 | Freezes code at the Vector Search seed; evolves only prompt constants |
| Max parent selection (Greedy) | 0.381 | -0.078 | Deterministically selects the single highest-scoring parent program |
| − Diversity (Linear Search) | 0.318 | -0.141 | Discards population pool; mutates solely the current best program linearly |

### Key Findings
- **Code Evolution Provides Greater Leverage Than Prompt Tuning**: Ablating code evolution ($- \text{Code}$) induces a catastrophic drop of 0.203 in Token F1 (-44.2%), indicating that structural storage transformations (e.g., migrating unstructured chunks into relational SQLite schemas with relational triple extraction) serve as the fundamental enabler of long-context memory. Concurrently, freezing prompt evolution ($- \text{Instruction}$) causes a 0.106 drop, underscoring that joint policy-structure co-adaptation is essential.
- **Distinct Tasks Induce Structurally Heterogeneous Memory Programs**: Dimensionality reduction and structural clustering of evolved codebases reveal clear domain divergence: ALFWorld converges to a deterministic SQLite action cache (completely discarding ChromaDB vector search and relying instead on canonical state normalization, exact-match keyword bonuses, and a single read-time synthesis call); LoCoMo discovers a 425-line hybrid engine fusing 7-field metadata in SQLite with ChromaDB semantic search under a strict 2-chunk source diversity cap; while PRBench legal and finance systems synthesize deep domain-specific schemas (spanning 10 to 22 structured attributes) combining structured legal/financial rules with dense retrieval.
- **Cross-Task Program Transfer Degrades Severely, Validating Specialization**: Transferring optimal memory programs evolved on one source task to different target tasks consistently underperforms the target task's native program. In 5 out of 6 transfer settings, transferred programs perform worse than the unoptimized universal seed baseline, empirically proving that universal one-size-fits-all memory harnesses are fundamentally suboptimal.

## Highlights & Insights
- **Memory Harness Design as Executable Program Synthesis**: Transcends fixed heuristic taxonomies and pure text prompt search by granting the agent a Turing-complete programmatic space to invent task-tailored indexing schemas, scoring formulas, and data structures.
- **Decoupled Static and Rotating Validation Feedback**: Uses a static representative subset as an invariant scalar fitness ruler while cycling dynamic rotating subsets to supply diverse failure traces, balancing evaluation fidelity with exploratory diversity.
- **Automated Compile-and-Repair Sandbox Guardrails**: Integrates runtime contract verification, timeout enforcement, and token call quotas into a closed-loop self-repair cycle, guaranteeing that all candidate code in the population executes reliably without human intervention.

## Limitations & Future Work
- **Admitted Limitations**: Mstar relies on explicit, quantifiable performance metrics (such as token F1, task binary success, or structured rubric criteria) to drive the evolutionary search; deploying it in unlabelled, open-ended environments without clear fitness signals remains non-trivial. Moreover, trajectory-based validation across iterations incurs moderate compute and wall-clock costs ($12–$90 per benchmark, dominated by LLM judge calls).
- **Independent Observations**: In the main evaluation, Mstar places second on ALFWorld Seen (0.700 vs. 0.820 for GEPA + Vector Search), and fine-grained error analysis on LoCoMo shows that while Mstar substantially boosts open-domain questions, it slightly lags Mem0 on temporal and causal multi-hop queries, suggesting that scalar aggregate fitness objectives can occasionally overlook hard minority query categories.
- **Future Directions**: Extending the framework to multi-objective Pareto optimization that explicitly penalizes retrieval latency and token footprint; incorporating lightweight surrogate evaluators to filter candidate patches offline before running full environment evaluations.

## Related Work & Insights
- **vs Mem0 / G-Memory / MemoryBank**: Traditional retrieval-based memory systems employ rigid vector databases or hand-crafted graph structures with fixed storage abstractions; Mstar treats the memory system as an evolving executable program, dynamically inventing task-tailored relational schemas, normalization logic, and hybrid ranking algorithms.
- **vs GEPA / Prompt Optimization**: GEPA optimizes prompt templates via reflective natural language mutations without altering backend data structures or retrieval algorithms; Mstar extends the reflective evolutionary paradigm into executable Python code, introducing compile-time verification loops to resolve code generation syntax and runtime exceptions.
- **vs ExpeL / Reflexion / ADAS**: Prior self-evolving agents evolve natural language insights or interaction graphs, which require the LLM to interpret unstructured text at runtime with noticeable variance; Mstar outputs deterministic, compiled Python code, drastically reducing runtime interpretation ambiguity and inference token overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates agent memory harness discovery as an executable program search problem over Schema, Logic, and Instruction, presenting an original and compelling conceptual leap.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated across 4 task families and 7 configurations with comprehensive ablations, multi-seed stability evaluations, program embedding visualizations, and cross-task transfer experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, modular architecture diagrams, and complete appendix documentation detailing prompt templates, seed programs, and computational expenses.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly generalizable paradigm for engineering next-generation self-evolving LLM agents and memory architectures, bridging software engineering principles with agentic autonomy.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/the_compliance_trap_diagnosing_how_ai_agents_consume_conflicting_memory/)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Improving the Efficiency of Language Agent Teams with Adaptive Task Graphs](improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs.md)

</div>

<!-- RELATED:END -->
