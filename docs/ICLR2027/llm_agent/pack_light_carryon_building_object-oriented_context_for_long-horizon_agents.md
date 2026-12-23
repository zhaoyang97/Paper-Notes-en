---
title: >-
  [Paper Note] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents
description: >-
  [ICLR 2027][LLM Agent][Object-Oriented Context] CarryOn organizes long-horizon agent context around reusable task objects (continuation carriers), complementary execution context, and a live tail, lifting OSWorld 2.0 by +5.8% and BrowseComp-Plus by +7.0% while cutting token usage by 51.9% and 22.9%.
tags:
  - ICLR 2027
  - LLM Agent
  - Long-Horizon Agents
  - Object-Oriented Context
  - Context Folding
date: 2026-12-19
content_hash: 1f2940cfc66665c0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/) for clean math rendering, diagrams, and cross-venue search.

# Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.18784](https://arxiv.org/abs/2610.18784)  
**OpenReview**: [https://openreview.net/forum?id=ld4BYzroVP](https://openreview.net/forum?id=ld4BYzroVP)  
**Paper**: [Project Page](https://ethannju.github.io/carryon)  
**Area**: LLM Agent  
**Keywords**: Long-Horizon Agents, Object-Oriented Context, Context Folding, Continuation Carriers, Execution Context  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/](https://en.papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/)  

## TL;DR
This paper introduces CarryOn, an object-oriented context runtime for long-horizon agents that centers continuation on reusable task objects (continuation carriers), complementary execution context, and a live tail, improving task scores on OSWorld 2.0 (+5.8%) and BrowseComp-Plus (+7.0%) while reducing total token usage by 51.9% and 22.9%, respectively.

## Background & Motivation
Long-horizon LLM agents accumulate progress in two places simultaneously: persistent task state, which embodies what has already been achieved (such as images inserted into a slide deck or measurements written into a report), and interaction history, which records step by step how that progress was produced. Over hundreds of steps, this duality creates severe redundancy as agents repeatedly re-process verbose narratives describing how results already inspectable in the environment were generated. Existing context management approaches tackle context growth either by compressing, pruning, summarizing, or retrieving past interactions (e.g., LLMLingua, MemGPT, ReSum, ACON, AgentFold), or by translating history into structured memory and state records (e.g., StructAgent, AgentProg).

Although these approaches shrink prompt length, they share a core tension: continuation still depends on a compressed history or reconstructed account of progress rather than the reusable task objects themselves. Such selective summaries can easily drift from the actual state the agent inspects and modifies. Conversely, simply retiring interaction history once progress is made raises three concrete problems: identifying which pieces of progress are genuinely reusable beyond their surrounding history and under what conditions; maintaining those records incrementally across folds without full reconstruction or silent staleness; and preserving active goals, constraints, and unresolved obligations that task objects themselves do not encode.

Taking inspiration from object-oriented design, this paper reframes long-horizon context around reusable task objects rather than procedural history. **Core idea: build CarryOn, a context runtime that structures active context into versioned continuation carriers bound to conditions of use, a complementary execution context for unresolved goals and constraints, and a live tail of recent interactions, maintained through candidate tracking, read-only environment grounding, joint compilation, and atomic validation and commitment.**

## Method

### Overall Architecture
CarryOn runs alongside the host agent through a benchmark-specific adapter while keeping the raw interaction log append-only. Whenever accumulated interactions in the live tail cross a trigger threshold, the runtime runs a four-stage update pipeline: a Tracker identifies ready reusable progress candidates, an evidence preparation stage and Grounder bind supporting sources and run read-only environment checks, a Compiler jointly proposes carrier updates and a revised execution context, and a validation-and-commit gate atomically applies verified updates to fold away the covered live tail.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Host Agent Interaction Loop<br/>Append-only log + live tail"] --> B["Tripartite Context View<br/>Carriers + Execution Context + Live Tail"]
    B -->|Fold trigger threshold met| C["Candidate Tracking & Read-Only Grounding<br/>Tracker readiness + Grounder checks"]
    C -->|Supported candidates only| D["Joint Compilation<br/>Compiler updates carriers & revises EC"]
    D --> E["Atomic Validation & Commitment<br/>Version/source checks + safe rollback"]
    E -->|Valid: retire covered tail| B
    E -->|Rejected: keep current view| A
```

### Key Designs

**1. Tripartite Context View and Three Continuation Carrier Types: replacing history replay with reusable task objects**

To break reliance on linear history summaries, CarryOn defines the active context view at step $t$ (following fold $k$, which covers up to step $b_k$) as a tripartite tuple $V_t = (A_k, E_k, L_t)$, consisting of maintained continuation carrier records $A_k$, execution context $E_k$, and the live tail $L_t = (h_{b_k+1}, \dots, h_t)$ of raw interactions since the last fold. Each carrier holds a stable identity, version lineage, provenance, and explicit conditions of use. When an object evolves, CarryOn creates a successor version under the same identity while carrying unaffected carriers forward verbatim, avoiding full-representation reconstruction at every fold.

Depending on where usable value resides, CarryOn supports three complementary carrier forms: External Objects represent independently addressable work products in the environment (files, documents, spreadsheets) keyed by normalized location, storing progress summaries and reuse conditions rather than duplicating file contents; Information Products store synthesized findings or troubleshooting conclusions directly as structured claims with IDs, propositions, optional values, and source pointers, allowing incremental addition, revision, or retraction without requiring an external file; Situated State captures progress tied to a specific application, login session, or unsaved workflow, recording the environment anchor, established state, and reuse scope. Complementing $A_k$, the Execution Context $E_k$ retains what objects do not capture: current focus, continuity state, open obligations (capped at 8, with source steps), active constraints, and immediate next actions.

**2. Candidate Tracking and Read-Only Environment Grounding: judging readiness and anchoring claims to real state**

Intermediate tool calls are not always ready for reuse, and trusting an agent's self-reported completion risks propagating hallucinations into long-term context. CarryOn addresses both issues through a Tracker and a Grounder prior to compilation. The Tracker inspects recent interactions under two duties: maintaining a sparse candidate ledger where work in progress can accumulate across scans, and judging readiness to emit `compile_request` proposals (up to 4 per scan) specifying the target candidate and required evidence. It also proposes closing open obligations when the live tail shows them fulfilled.

Before compilation, the runtime assembles an authorized input package $U_t$ that fixes record versions and evidence. For information products, it verifies source-reference and excerpt consistency. For external objects and situated state, the Grounder executes scoped, read-only environment checks (six checks in OSWorld 2.0: file existence, content-hash change relative to the initial snapshot, non-empty file size, valid docx/pptx/xlsx document container structure, document text diffs and placeholder detection, and instruction text matching). Each check yields a verdict of supported, contradicted, or unknown; an object-bound request proceeds only when all declared conditions are supported, keeping unverified or contradicted candidates out of the compiled carrier set.

**3. Joint Compilation of Carriers and Execution Context: coupled updates that eliminate duplication and preserve obligations**

Updating progress records and task reminders independently risks either duplicating completed facts in the execution context or dropping unfinished requirements merely because a related file exists. CarryOn therefore couples both updates inside a single Compiler invocation:

$$(\Delta A_t, \widehat{E}_{k+1}) = \operatorname{Compile}(U_t, E_k, \Pi(L_t))$$

where $\Pi(L_t)$ is a chronological text projection of the live tail. This is bounded semantic compilation rather than free-form summarization: the Compiler may propose carrier edits $\Delta A_t$ only for authorized candidates and only from evidence inside $U_t$, without inventing environment facts, verification results, or extra candidates. In parallel, it revises the execution context $\widehat{E}_{k+1}$ against the entire live tail, removing items absorbed by carriers while retaining unresolved obligations, conflicts, active constraints, and in-flight work outside the selected candidates. If an honest, compact replacement cannot be constructed from authorized evidence, the Compiler explicitly abstains rather than forcing a lossy fold.

**4. Atomic Validation, Commitment, and Fold Triggering: enforcing runtime consistency and long-horizon savings**

Before any Compiler output alters active context, CarryOn enforces strict validation checks: identity and reference closure, source authorization, compare-and-swap (CAS) version currency against the input package, output schema constraints, and a mandatory requirement that a fold introduces at least one actual carrier change (revising execution context alone never retires history). Upon passing, carrier edits and the revised execution context commit atomically, advancing the fold boundary across the entire live tail; upon failure, the existing view and live tail remain untouched. To decouple internal commitment from host installation, the adapter snapshots the agent's message state before installing the new checkpoint and rolls back with verification if installation fails.

Trigger scheduling is tailored to each domain to balance overhead and savings. On OSWorld 2.0, the Tracker wakes when newly accumulated interaction text (excluding thinking summaries, estimated as character count divided by four) exceeds 6,000 tokens, while preserving the contiguous suffix of message groups needed to keep the native image filter's 10 most recent screenshots intact. On BrowseComp-Plus, scans trigger when recorded prompt size grows by 120,000 tokens plus a 1,024-token margin with newly ingested search results; consecutive non-folding scans exponentially double the threshold up to six times and reset upon a successful fold.

### A Worked Example
Two OSWorld 2.0 trajectories illustrate how object-oriented continuation operates across a fold. In Task 009 (a publication submission form), the agent enters four external authors and conference metadata at steps 203–205. At fold F4 (after step 240), those earlier entry steps are retired from active context; the carrier records the populated authors and metadata, while execution context retains only the unresolved obligation to verify author affiliation classifications. At steps 247–250, the agent checks the guidelines and returns directly to the still-populated form to click Save & Submit without re-entering any authors. By contrast, in Task 013 (prize distribution), full CarryOn retains the 15-item price mapping and tier plan in its carrier after fold F2 (step 57) and seamlessly enters the third-prize total (125) and participation items at steps 58–60. When carriers are masked, the agent doubts its own prior work at step 55 ("I don't actually have the item prices confirmed") and reopens a terminal to re-run `pdftotext`, `pdftoppm`, and `xdg-open` to reconstruct the PDF catalogue mapping from scratch.

## Key Experimental Results

### Main Results
CarryOn is evaluated on the full OSWorld 2.0 benchmark (500-step budget) and a randomly sampled 100-question subset of BrowseComp-Plus (BM25 retrieval, 60-turn budget, Qwen3-32B grading). Claude Opus 4.7 serves as the host agent, Tracker, and Compiler without additional training. Reported tokens and nominal API costs include both host agent calls and CarryOn runtime calls.

| Benchmark | Model / Method | Task Performance | Total Tokens (M) | Cost / Task ($) |
|---|---|---|---|---|
| OSWorld 2.0 | GPT-5.5 (xhigh) | Binary 13.0% / Partial 49.5% | – | 25.50 |
| OSWorld 2.0 | Claude Opus 4.8 (max) | Binary 18.5% / Partial 49.3% | – | 76.10 |
| OSWorld 2.0 | Claude Opus 4.7 (max) Baseline | Binary 15.7% / Partial 43.9% | 40.10 | 36.83 |
| OSWorld 2.0 | **Claude Opus 4.7 (max) + CarryOn** | **Binary 19.4% (+3.7%) / Partial 49.7% (+5.8%)** | **19.30 (-51.9%)** | **23.62 (-35.9%)** |
| BrowseComp-Plus | OpenAI GPT-5 (BM25) | Accuracy 52.0% | – | – |
| BrowseComp-Plus | OpenAI o3 (BM25) | Accuracy 50.0% | – | – |
| BrowseComp-Plus | Claude Opus 4.7 Baseline (BM25) | Accuracy 49.0% | 1.56 | 1.89 |
| BrowseComp-Plus | **Claude Opus 4.7 + CarryOn (BM25)** | **Accuracy 56.0% (+7.0%)** | **1.20 (-22.9%)** | **1.76 (-7.1%)** |

Breaking down resource usage, CarryOn's runtime adds only 0.69M tokens ($3.11) per task on OSWorld 2.0 while cutting host agent consumption from 40.10M ($36.83) down to 18.61M ($20.51). On BrowseComp-Plus, runtime overhead is 0.03M tokens ($0.14) while host agent usage drops from 1.56M ($1.89) to 1.17M ($1.62).

### Ablation Study
On a shared 40-task subset of OSWorld 2.0, the authors compare context management strategies (first table) and ablate the two main folded view components by hiding each from the host agent (second table).

| Context Management Strategy (40-task subset) | Post-Fold Text (k chars) | Binary (%) | Partial (%) | Note |
|---|---|---|---|---|
| Baseline (no compression) | – | 22.50 | 50.32 | full history retained |
| Sliding Window | 12.08 | 15.00 | 37.41 | FIFO truncation hurts accuracy severely |
| Generic Summary (GS) | 17.60 | 15.00 | 44.94 | generic summarization still trails baseline |
| CarryOn-Guided Summary (CGS) | 23.94 | 20.00 | 50.93 | object-oriented principles in text summary |
| **CarryOn (ours)** | **21.54** | **22.50** | **55.93** | +5.00% Partial over CGS with ~10% less text |

| Context-View Ablation (40-task subset) | Agent Calls | Cost ($) | Binary (%) | Partial (%) | Note |
|---|---|---|---|---|---|
| **CarryOn (full)** | 282.25 | 20.55 | 22.50 | **55.93** | full model |
| w/o Execution Context | 274.33 | 18.33 | 17.50 | 44.00 | loses goals/constraints (-11.93% Partial) |
| w/o Continuation Carriers | 349.45 (+23.8%) | 25.14 (+22.3%) | 25.00 | 44.62 | forces redundant recovery (-11.31% Partial) |

### Key Findings
- **History compression alone degrades performance; both object-oriented organization and explicit state management matter**: Sliding Window and Generic Summary produce the shortest post-fold text yet drop Partial score by 12.91% and 5.38% below the baseline. Applying CarryOn's organizing principles inside a replacement summary (CGS) recovers Partial score to 50.93%, and the full CarryOn runtime pushes it further to 55.93% while keeping post-fold text ~10% shorter (21.54k vs. 23.94k chars).
- **Continuation carriers and execution context are strictly complementary**: Hiding execution context barely changes call count but drops Binary to 17.50% and Partial to 44.00% because the agent loses sight of unresolved requirements. Hiding continuation carriers drops Partial to 44.62% while inflating agent calls by 23.8% and cost by 22.3% as the agent repeatedly re-acquires earlier results.
- **Active context plateaus while cost savings widen with horizon**: On OSWorld 2.0, baseline mean input context grows steadily past 200K tokens, whereas CarryOn stabilizes around ~65K tokens. Cumulative cost curves cross before turn 200, reaching a 34.1% cumulative cost reduction (including runtime overhead) by turn 500.
- **Carriers evolve incrementally across folds rather than being rebuilt**: Across 494 committed folds on OSWorld 2.0 (813 carrier observations), 278 are retained unchanged, 372 are updated to successor versions, and only 163 are newly added—meaning ~80% (650/813) persist or evolve across folds.

## Highlights & Insights
- **Sharp reframing from text compression to object-oriented continuation**: Rather than treating long-horizon context management as a lossy compression trade-off, CarryOn exploits the structural redundancy between persistent task state and interaction history, improving accuracy and slashing cost simultaneously.
- **Transactional rigor for LLM context updates**: Combining read-only environment grounding, frozen evidence packages $U_t$, bounded compilation with explicit abstention, CAS version checks, and atomic commit/rollback brings database-style consistency safeguards to agent memory management.
- **High transferability across agent domains**: The three carrier abstractions—External Objects, Information Products, and Situated State—map cleanly to coding agents (repo diffs and test artifacts as external objects, root-cause diagnoses as information products, debugger or container sessions as situated state) with only lightweight domain-specific read-only Grounder checks needed.

## Limitations & Future Work
- **Dependence on a frontier model for auxiliary calls and unmeasured latency**: The experiments run Claude Opus 4.7 for the host agent, Tracker, and Compiler alike. The paper does not evaluate whether smaller, cheaper models can reliably serve as Tracker/Compiler, nor does it report wall-clock latency added by synchronous scanning and compilation.
- **Coarse fold granularity and limited grounding scope**: Each successful fold currently retires the entire live tail rather than supporting partial folds for independently completed subtasks. Moreover, Grounder checks verify structural and surface consistency (existence, hash change, valid document containers) rather than semantic task correctness, and remain harder to apply in pure GUI environments lacking structured file interfaces.
- **Horizon-dependent cost payoff**: On shorter-horizon benchmarks like BrowseComp-Plus (60-turn cap), CarryOn still delivers a strong +7.0% accuracy gain, but total cost savings narrow to 7.1% (vs. 35.9% on OSWorld 2.0). Adaptive trigger policies and lightweight dedicated compilers could improve efficiency on medium-horizon workloads.

## Related Work & Insights
- **vs Context Compression & Summarization (LLMLingua / ReSum / ACON / AgentFold)**: Prior compression and summarization methods still treat interaction history as the primary unit of continuation. CarryOn organizes continuation around versioned task objects and residual execution context, outperforming both Generic Summary (55.93% vs. 44.94%) and CarryOn-Guided Summary (50.93%) on OSWorld 2.0.
- **vs State Externalization & Programmatic Context (MemGPT / StructAgent / AgentProg)**: External memory and workspace systems maintain structured state outside the prompt, yet often still rely on replaying or retrieving historical narratives to reconstruct progress. CarryOn unifies object references, claim-level provenance, read-only grounding, and residual obligations inside a single atomic context view.
- **vs Execution-Validated Compaction (Slipstream)**: Slipstream validates compressed representations retrospectively against subsequent execution, whereas CarryOn enforces pre-commit consistency via read-only Grounder checks, authorized evidence closure, and CAS validation before retiring history.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean object-oriented paradigm for long-horizon agent context, combining continuation carriers, read-only grounding, and transactional joint compilation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong evaluation across computer-use and deep-browsing benchmarks with strategy comparisons, component ablations, cost dynamics, and trajectory case studies; adding smaller-model Tracker/Compiler ablations and latency metrics would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation and highly transparent appendix covering grounding checks, resource accounting, and full prompt templates.
- Value: ⭐⭐⭐⭐⭐ Delivers simultaneous accuracy gains (+5.8% / +7.0%) and major token savings (-51.9% / -22.9%) without model fine-tuning, making it immediately practical for production long-horizon agent runtimes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles](longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles.md)
- [\[ICLR 2026\] AgentFold: Long-Horizon Web Agents with Proactive Context Folding](../../ICLR2026/llm_agent/agentfold_long-horizon_web_agents_with_proactive_context_folding.md)
- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks](long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi.md)

</div>

<!-- RELATED:END -->
