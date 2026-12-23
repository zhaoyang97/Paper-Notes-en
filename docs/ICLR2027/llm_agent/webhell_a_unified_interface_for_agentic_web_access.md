---
title: >-
  [Paper Note] Web$hell: A Unified Interface for Agentic Web Access
description: >-
  [ICLR 2027][LLM Agent][Web Agent] Web$hell unifies web search, navigation, and persistent workspace access by deterministically compiling live webpages into addressable information and action objects with contextual associations.
tags:
  - ICLR 2027
  - LLM Agent
  - Web Agent
  - Unified Interface
  - Agent-Computer Interface
date: 2026-12-19
content_hash: 686bec8f31f051b7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/) for clean math rendering, diagrams, and cross-venue search.

# Web$hell: A Unified Interface for Agentic Web Access

**Conference**: ICLR 2027  
**arXiv**: [2610.13416](https://arxiv.org/abs/2610.13416)  
**OpenReview**: [https://openreview.net/forum?id=CByAJ2zQdl](https://openreview.net/forum?id=CByAJ2zQdl)  
**Area**: LLM Agent  
**Keywords**: Web Agent, Unified Interface, Addressable Objects, Stateful Cache, Webpage Compilation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/](https://en.papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/)  

## TL;DR
This paper introduces Web$hell, a unified web access interface that deterministically compiles live webpages into addressable, context-linked information and action objects via WebContract, WebCompiler, and WebCache, outperforming strong baselines across six web search, navigation, and deep research benchmarks at lower cost.

## Background & Motivation
Large language model (LLM) agents are increasingly acting as direct users of the open web, yet existing web access models remain fragmented when tackling long-horizon, end-to-end tasks. Search-augmented agents (e.g., Search-o1, WebThinker) and filesystem-based agents (e.g., Fetch-then-Explore) rely on search APIs and cleaned text; they excel at broad multi-source synthesis, but text extraction strips away the structure and attributes of interactive controls such as buttons and inputs, crippling multi-step browser interaction. Conversely, browser-based agents (e.g., Agent-E, AgentOccam, BrowserUse) operate over accessibility trees (AXTrees) to support webpage interaction, yet their lengthy, noisy observations quickly bloat context during broad information gathering. The authors' preliminary analysis confirms that both families drop well below the opposite group's average when evaluated outside their primary setting.

The deeper tension is that naively combining existing access models fails to merge their strengths cleanly. Directly pairing search and browser access (HybridSB) covers both task types, but inflates per-call input tokens by 290% on WideSearch and 626% on WebArena-Verified because agents repeatedly cross-check the same page across clean text and AXTrees. Adding a filesystem workspace with shell operations (HybridSBF) lowers search costs, yet introduces a new tradeoff on navigation: selective inspection via `grep` often surfaces relevant text while hiding surrounding control context, causing agents to exhaust their turn budget hunting for actionable elements.

These observations point to three design requirements for general agentic web access: **operability** to support both efficient retrieval and reliable control execution, **consistency** to eliminate redundant page reinterpretation, and **persistence** to retain retrieved pages for selective revisit without losing control semantics. **Core idea: introduce Web$hell as a standardized intermediary between agents and the live web that deterministically compiles webpages using HTML semantics into addressable information and action objects (combining address, value, and associations), maintained in a stateful persistent cache and operated through a shared request-response protocol.**

## Method

### Overall Architecture
Web$hell serves as a unified intermediary between the LLM agent and live webpages, driven by a standardized request-response loop. At each turn, the agent selects a shared operation (such as `retrieve`, `grep`, `read`, `lookup`, or `execute`) with target page or object addresses; on the interface side, **WebCompiler** deterministically transforms fetched live DOMs into structured information and action objects according to **WebContract**, and **WebCache** persists these compiled pages while tracking versioned state snapshots across browser interactions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Query & Agent Context"] --> B["WebContract Unified Request<br/>retrieve / grep / read / lookup / execute"]
    B -->|retrieve / page load| C["WebCompiler Deterministic Compilation<br/>HTML Semantics→Info & Action Objects"]
    C --> D["WebCache Persistent & Stateful Cache<br/>File Tree + Read-Only History Snapshots"]
    B -->|grep / read / lookup / resolve| D
    B -->|execute / focus| E["Live Browser Control Execution"]
    E -->|recompile on page change| C
    D --> F["Return Content, Object Addresses & State Diff"]
    F -->|next request or final answer| A
```

### Key Designs

**1. WebContract: Unifying Information, Page Layout, and Operations via Address-Value-Association**

As shown in the preliminary analysis, clean text drops controls, AXTrees inject noise, and selective `grep` loses surrounding context because webpage content and controls live in separate representations. WebContract standardizes web access across three schemas. At the object level, every unit of content or interaction is an object defined by three properties: a stable **address** combining a page address with a local identifier (file paths and line numbers for text/table entries, and compact IDs like `L0000`, `I0000`, `R0000`, and `A0000` for links, images, resources, and actions), a **value** encoding the content or action specification, and **associations** capturing interpretive context and references to related objects (for instance, a table cell links to its row/column headers and its clickable action address).

At the page level, every compiled webpage follows a common file tree: `_map.md` provides a table of contents for quick orientation; `content/` and `boilerplate/` organize heading-structured prose and surrounding navigation; `tables/` stores cells with explicit row and column labels; and `links.tsv`, `images.tsv`, `actions.tsv`, `facts.kv`, and `resources.tsv` archive structured records. At the operation level, eight shared primitives—`retrieve`, `list`, `grep`, `read`, `lookup`, `resolve`, `execute`, and `focus`—allow agents to move seamlessly from cross-site evidence search to structured table lookup and live control execution within one address space.

**2. WebCompiler: Deterministic HTML-Semantic Compilation Without Model Inference**

Prior page-enhancement approaches often rely on extra LLM inference or costly offline site traversal, making them impractical for open-web access. WebCompiler instead implements a finite set of deterministic constructors grounded in HTML and ARIA semantics, traversing the captured DOM tree in document order with zero model inference and modest latency (0.46–2.79 seconds per page on average across benchmarks).

During traversal, constructors recursively preserve structural nesting and cross-element references. Headings segment body text while inline formatting fragments are merged into coherent text objects, and table constructors resolve multi-row/column spans while binding every cell to its headers. For interactive controls such as dropdowns, inputs, and forms, WebCompiler combines `<label>` tags and ARIA annotations with options, current values, and constraints into self-contained action objects (grouping related form fields and their submission control into a single action). The compiler also extracts embedded structured data and same-origin text responses captured during loading, and externalizes oversized values exceeding 2,000 characters into `long-values/` with address and length metadata so single massive fields (up to 1,767,349 characters in an observed car-review page) never overwhelm the agent's context.

**3. WebCache: Persistent Prefetching and Stateful Versioned Access**

Long-horizon web tasks require avoiding redundant fetches and full-page reads while still tracking dynamic page mutations and revisiting earlier evidence. During `retrieve`, WebCache prefetches and compiles top-ranked search results upfront and immediately reports access failures such as 404 errors or CAPTCHAs, saving wasted agent turns. Paired with `_map.md` and compact addresses, agents can survey multiple sources and selectively inspect or revisit cached pages without repeatedly listing an entire workspace.

Crucially, WebCache supports stateful interaction history. When the agent issues an `execute` request, the interface operates the corresponding control on the live page via the browser connection retained at compile time. Whenever the action navigates to a new URL or mutates the compiled content at the same URL, WebCache compiles the new state under a fresh page address and reports the previous state, executed action, and changed/added/removed files (reusing an existing address if the state is unchanged or previously visited). Prior states remain read-only for later inspection, while `list` distinguishes live tabs via `[active]` and `[live]` markers, preserving historical evidence without allowing invalid actions on stale states.

### A Worked Example

Consider the clothing product-options page from the paper's appendix, where the agent checks measurements and selects a size:

1. After `retrieve` fetches the page, WebCompiler compiles the size table into `tables/options.cells` and the clickable "Medium" control into action object `A0000`. Information object `tables/options.cells:12` stores value `Medium` with association `Column: Size. Related action: A0000.`, while `A0000` stores `Click to select Medium.` linked back to that table row and column.
2. To verify chest width without reading the whole page, the agent calls `lookup` with row `Medium` and column `Chest (cm)`, directly receiving `96` along with its row context.
3. Ready to select the option, the agent follows the associated action address and calls `execute(page=N0000, action=A0000, size=m)` without switching representations. Web$hell triggers the live control, compiles the updated page state under a new page address, and keeps `N0000` read-only for future reference.

## Key Experimental Results

All main experiments use `gpt-5.6-luna` (`reasoning: high`) as the main-agent backbone, with turn budgets of 100, 50, and 200 for Web Search, Web Navigation, and Deep Research across six benchmarks (WideSearch 200 queries, SealQA Seal-Hard 254 questions, WebArena-Verified 789 tasks, WebWalkerQA 420 questions, DeepResearchBench 100 tasks, and DeepWeb-Bench 100 tasks).

### Main Results

Table 1: Task performance across six benchmarks (higher is better).

| Agent | WideSearch (Item F1) | SealQA (Acc.) | WA-Verified (SR) | WebWalker (Acc.) | DR-Bench (RACE) | DW-Bench (Overall) |
|-------|----------------------|---------------|------------------|------------------|-----------------|--------------------|
| HybridSBF | 0.738 | 0.646 | 0.578 | 0.590 | 0.528 | 28.37 |
| Fetch-then-Explore | 0.745 | 0.665 | 0.264 | 0.636 | 0.527 | 28.27 |
| CLI-Any-Browser | 0.660 | 0.650 | 0.575 | 0.588 | 0.528 | 26.59 |
| **Web$hell (ours)** | **0.782** | **0.720** | **0.679** | **0.671** | **0.534** | **31.11** |

Table 2: Average efficiency per task across the three benchmark categories (Turns / Total Tokens in M / Cost in USD; lower is better).

| Agent | Web Search (Turns / Tok. M / Cost $) | Web Navigation (Turns / Tok. M / Cost $) | Deep Research (Turns / Tok. M / Cost $) |
|-------|--------------------------------------|------------------------------------------|-----------------------------------------|
| HybridSBF | 28.3 / 1.84 / 0.070 | 24.1 / 0.58 / 0.024 | 30.9 / 2.75 / 0.111 |
| Fetch-then-Explore | 26.3 / 1.24 / 0.063 | 27.3 / 0.60 / 0.027 | 27.8 / 2.20 / 0.097 |
| CLI-Any-Browser | 47.4 / 3.08 / 0.102 | 25.6 / 1.15 / 0.044 | 52.4 / 4.03 / 0.137 |
| **Web$hell (ours)** | **20.8** / 1.51 / **0.062** | **15.0** / **0.47** / **0.022** | **17.6** / **1.87** / **0.096** |

### Ablation Study

The paper analyzes key interface properties through association ablation, distractor-page stress testing, prefetch scaling, prompt-cache token breakdown, and compilation overhead measurement (note that the association ablation on 100 WebArena-Verified and 100 WebWalkerQA tasks and distractor curves are presented as plots in Figures 6–8).

| Analysis Dimension | Comparison Config | Key Observation & Data | Note |
|--------------------|-------------------|------------------------|------|
| Info-Action Association Ablation | Full Web$hell vs. w/o action references | Performance drops and LLM cost rises on both WA-Verified and WebWalkerQA (Figure 6) | Removing inline references forces separate control listings, severing reading from execution |
| Distractor Robustness (SealQA) | Injecting 50 / 100 / 200 / 400 distractor pages | Accuracy stays stable and cost stays flat, while FtE cost more than doubles and HybridSBF rises steadily (Figure 7) | Compact addresses prevent path reproduction errors and fallback to full workspace listings |
| Prefetch Scaling (WideSearch) | $k \in \{5, 7, 10\}$ pages prefetched per search | Inference cost remains nearly unchanged; inspected cache fraction drops from 14.7% ($k=5$) to 10.4% ($k=10$), while 9.5% of gold evidence at $k=10$ remains unread in cache | Decouples information availability from immediate context consumption |
| Token Breakdown (Web Search) | Web$hell vs. Fetch-then-Explore | Cached input 1,410.3k vs. 1,120.5k; uncached input **87.2k** vs. 110.5k; output **9.1k** vs. 10.0k; cost **$0.0623** vs. $0.0626 | Prompt caching (10% price) and fewer turns offset interface instruction overhead |
| Compilation Overhead | Mean compile time per page across 6 benchmarks | WebWalkerQA 0.46s, WA-Verified 0.98s, DR-Bench 1.38s, WideSearch 1.62s, SealQA 2.02s, DW-Bench 2.79s | Deterministic rule-based compilation adds modest per-page latency with zero LLM calls |

### Key Findings
- **Consistent gains with far fewer turns**: Web$hell ranks first across all six benchmarks, beating HybridSBF by 10.1 points on WebArena-Verified (0.679 vs. 0.578) and Fetch-then-Explore by 5.5 points on SealQA (0.720 vs. 0.665), while using roughly one-third the turns of CLI-Anything Browser on Deep Research (17.6 vs. 52.4).
- **Associations drive both evidence recall and control grounding**: Case studies show that object associations guide agents from a league entity directly to season tables on WideSearch (yielding the highest gold evidence coverage), whereas in archive navigation, self-contained action objects preserving `<label>` and query parameters let Web$hell use site search directly instead of exhausting turns clicking `load more` like HybridSBF.
- **Compact addressing enables scalable selective access**: As up to 400 irrelevant pages accumulate in the workspace, Fetch-then-Explore repeatedly lists all filenames and doubles its cost, and HybridSBF suffers path-tracking errors that trigger full listings; Web$hell's short page and object IDs (`N0000`, `A0000`) keep selective search overhead nearly constant.
- **Balanced cross-domain robustness**: Domain breakdowns on WebWalkerQA show that while Fetch-then-Explore edges ahead on Education, it drops to 52.3% on Game, whereas Web$hell stays consistently between 63.5% and 69.7% across all four categories.

## Highlights & Insights
- **Interface-level compilation over ad-hoc tool stacking**: Rather than coordinating multiple specialized sub-agents or feeding dual representations, Web$hell unifies the underlying data model through WebContract and deterministic WebCompiler. This eliminates cross-representation verification waste and highlights how much leverage lies in clean agent-computer interface design.
- **The address-value-association triad preserves context under selective reads**: Filesystem agents save tokens but routinely sever text snippets from surrounding page structure. By binding row/column headers, section provenance, and executable action IDs directly to objects, Web$hell lets a single `grep` hit transition cleanly into targeted table queries or live clicks.
- **Read-only history snapshots with state-diff feedback**: Keeping prior states read-only while assigning fresh addresses and returning file-level diffs after every mutation satisfies both retrospective evidence synthesis and immediate action verification. This versioned workspace pattern transfers naturally to desktop GUI agents, IDE coding harnesses, and stateful database exploration.
- **Externalizing oversized fields for range-based reading**: Moving fields longer than 2,000 characters into `long-values/` while retaining address and length pointers protects context windows from pathological million-character payloads without discarding data—a practical context-engineering trick for real-world web scraping.

## Limitations & Future Work
- **Reliance on semantic HTML and ARIA annotations**: Because WebCompiler's deterministic constructors depend on standard HTML tags and ARIA roles, websites built heavily on Canvas/WebGL rendering, non-standard custom widgets, or unlabeled visual controls may yield incomplete action objects; hybridizing deterministic compilation with lightweight visual grounding is a clear next step.
- **Unexploited gold evidence inside prefetched caches**: The scaling analysis reveals that at $k=10$ prefetched pages per search, 9.5% of gold evidence present in WebCache never enters the agent's context. Better cache-level indexing, lightweight reranking, or proactive hint surfacing could recover this gap without inflating context.
- **Single proprietary backbone and plot-only ablations**: All experiments run on one high-reasoning frontier model (`gpt-5.6-luna`), leaving open how well smaller or open-weight models follow the eight WebContract operations and file-tree schema; additionally, key ablations such as action-reference removal and distractor stress tests are reported only as figures without exact tabular numbers.

## Related Work & Insights
- **vs Fetch-then-Explore (Liu et al., 2026)**: Both persist fetched pages in a workspace for selective `grep`/`read`, but Fetch-then-Explore stores only cleaned text, failing badly on interactive navigation (0.264 on WA-Verified) and suffering rising listing costs under distractor pages; Web$hell adds structured object compilation, inline action associations, and compact addresses to outperform it on both search and navigation.
- **vs AgentOccam (Yang et al., 2025) / BrowserUse / CLI-Anything Browser**: These methods operate over pruned or shell-exposed AXTrees, supporting page interaction at the cost of noisy observations and high multi-source overhead (CLI-Anything Browser averages 52.4 turns and 4.03M tokens on Deep Research); Web$hell compiles pages into clean semantic object trees with prefetched caching, improving navigation success while sharply cutting turns and tokens.
- **vs WebMCP / NLWeb (Steiner et al., 2026)**: WebMCP and NLWeb shift interface encapsulation onto website providers, limiting coverage to adopting sites; Web$hell operates purely on the client side via deterministic compilation, generalizing immediately across the open web without site cooperation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Framing agentic web access as a unified compilation and caching interface cleanly bridges search, browsing, and filesystem paradigms.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough evaluation across six diverse benchmarks with preliminary motivation, association ablation, noise stress tests, and token-cost analysis; testing smaller open models would strengthen generality.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative from empirical bottleneck analysis to three explicit design requirements and matching system components, supported by concrete examples and detailed appendix schemas.
- Value: ⭐⭐⭐⭐⭐ Zero-inference deterministic compilation with strong accuracy-cost tradeoffs makes Web$hell directly actionable for building general-purpose web agent harnesses.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Web-Shepherd: Advancing PRMs for Reinforcing Web Agents](../../NeurIPS2025/llm_agent/web-shepherd_advancing_prms_for_reinforcing_web_agents.md)
- [\[ICLR 2026\] Web-CogReasoner: Towards Multimodal Knowledge-Induced Cognitive Reasoning for Web Agents](../../ICLR2026/llm_agent/web-cogreasoner_towards_multimodal_knowledge-induced_cognitive_reasoning_for_web.md)
- [\[ACL 2025\] Explorer: Scaling Exploration-Driven Web Trajectory Synthesis for Multimodal Web Agents](../../ACL2025/llm_agent/explorer_scaling_exploration-driven_web_trajectory_synthesis_for_multimodal_web_.md)
- [\[NeurIPS 2026\] TIMEWARP: Evaluating Web Agents by Revisiting the Past](../../NeurIPS2026/llm_agent/timewarp_evaluating_web_agents_by_revisiting_the_past.md)
- [\[ICLR 2026\] WALT: Web Agents that Learn Tools](../../ICLR2026/llm_agent/walt_web_agents_that_learn_tools.md)

</div>

<!-- RELATED:END -->
