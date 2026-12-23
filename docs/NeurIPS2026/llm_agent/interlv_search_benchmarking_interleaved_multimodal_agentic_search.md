---
title: >-
  [Paper Note] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search
description: >-
  [NeurIPS 2026][LLM Agent][Multimodal Agentic Search] Introduces InterLV-Search, the first benchmark for interleaved language-vision agentic search across three progressive levels (active visual evidence seeking, controlled offline interleaved search, and open-web multi-branch search), along with the standardized InterLV-Agent framework, revealing that even top-tier multimodal agents struggle with visual search control and evidence integration, remaining below 50% accuracy.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Multimodal Agentic Search"
  - "Interleaved Multimodal Retrieval"
  - "Visual Search Pivot"
  - "Multi-Branch Search"
  - "Benchmark Evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv_search_benchmarking_interleaved_multimodal_agentic_search/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv_search_benchmarking_interleaved_multimodal_agentic_search/) for clean math rendering, diagrams, and cross-venue search.

# InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07510](https://arxiv.org/abs/2605.07510)  
**OpenReview**: [https://openreview.net/forum?id=f8reCCiMzH](https://openreview.net/forum?id=f8reCCiMzH)  
**Code**: [https://github.com/hbhalpha/InterLV-Search-Bench](https://github.com/hbhalpha/InterLV-Search-Bench)  
**Area**: LLM Agent  
**Keywords**: Multimodal Agentic Search, Interleaved Multimodal Retrieval, Visual Search Pivot, Multi-Branch Search, Benchmark Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/interlv_search_benchmarking_interleaved_multimodal_agentic_search/](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv_search_benchmarking_interleaved_multimodal_agentic_search/)  

## TL;DR
Introduces InterLV-Search, the first benchmark for interleaved language-vision agentic search across three progressive levels (active visual evidence seeking, controlled offline interleaved search, and open-web multi-branch search), along with the standardized InterLV-Agent framework, revealing that even top-tier multimodal agents struggle with visual search control and evidence integration, remaining below 50% accuracy.

## Background & Motivation
Multimodal large language models (MLLMs) have demonstrated impressive capabilities in closed-book multimodal understanding and in-context reasoning when all required information is provided within the input context. However, realistic open-world applications—such as open-domain question answering, complex fact verification, and deep research—cannot be resolved solely from static observations. In these scenarios, necessary evidence lies outside the immediate context, compelling autonomous agents to actively plan, invoke external tools, browse webpages, retrieve images, and synthesize heterogeneous findings. Early multimodal search benchmarks (such as MMSearch, BrowseComp-VL, and VDR-Bench) primarily focused on textual evidence acquisition, confining visual information to the user's initial input. While recent visual browsing benchmarks like VisBrowse and BrowseComp-V3 introduced active image retrieval, they consistently treat retrieved visual evidence as an answer-bearing endpoint—merely inspecting a found image to answer a localized visual question, count objects, or read text.

This endpoint-oriented formulation overlooks a fundamental, non-linear mechanism in real-world information seeking: visual evidence frequently serves as a search-controlling pivot rather than a passive terminus. In realistic browsing and research workflows, intermediate visual observations—such as architectural skylines, historical inscriptions, album cover palettes, posters, or actor appearances—provide crucial cues that disambiguate current uncertainties and dictate the subsequent search direction, determining the next textual query, entity lookup, or branch exploration. Existing benchmarks lack systematic evaluations for recurring "vision-to-text-to-vision" interleaved retrieval cycles where intermediate visual discoveries actively steer subsequent search policies.

To bridge this critical gap, this paper formally defines and operationalizes interleaved multimodal agentic search. **Core idea: reconstruct multimodal agentic search around visual evidence acting not merely as an answer endpoint but as a dynamic search-controlling pivot, establishing a three-level capability progression (active visual evidence seeking, controlled offline interleaved search, and open-web multi-branch search) paired with the standardized InterLV-Agent framework to benchmark multimodal agents in non-linear information environments.**

## Method

### Overall Architecture
InterLV-Search structures interleaved multimodal search into three progressively challenging settings: Level 1 (Active Visual Evidence Seeking), Level 2 (Controlled Offline Interleaved Search), and Level 3 (Open-Web Interleaved Multimodal Search). The evaluation operates within InterLV-Agent, a unified reference framework executing a reason-act-observe loop. The framework integrates both offline multimodal dense retrieval (powered by Qwen3-VL-Embedding-2B over 14,943 entities) and online open-web search tools (SerpAPI for text/image search and Playwright for screenshot browsing and inspection), backed by a two-level memory mechanism that tracks long-horizon search trajectories under strict interaction budgets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph L1["Level 1: Active Visual Evidence Seeking Pipeline"]
        direction TB
        A1["MMKG-W Entity & Metadata"] --> B1["VQA Subquery Generation<br/>Target image-grounded attributes"]
        B1 --> C1["Implicit Search Subquery Generation<br/>Obfuscate entity name & cues"]
        C1 --> D1["Composition & Anti-Leakage Filtering<br/>Ensure search + visual dependency"]
    end

    subgraph L2["Level 2: Controlled Offline Interleaved Search Pipeline"]
        direction TB
        A2["MMKG-W Knowledge Graph Multi-Hop Paths"] --> B2["Initial-Visual-Probed Construction<br/>Composed Image Retrieval CIR framing"]
        A2 --> C2["Intermediate-Visual-Probed Construction<br/>Breakpoint selection + visual bridge anchor"]
        B2 --> D2["Graph Re-expansion & Adversarial Validation"]
        C2 --> D2
    end

    subgraph L3["Level 3: Open-Web Interleaved & Multi-Branch Pipeline"]
        direction TB
        A3["GPT-5.4-Thinking Generation<br/>Single-chain and multi-branch exploration"] --> B3["Multi-Model Direct-Answering Prior Filter<br/>CP-SAT constraint optimization"]
        B3 --> C3["PhD-Level Human-in-the-Loop Verification<br/>Fix drift and evidence chain ruptures"]
    end

    subgraph Runtime["InterLV-Agent Evaluation Runtime Framework"]
        direction TB
        E["User Information Need"] --> F["Two-Level Memory Update<br/>Short-term log + Long-term state"]
        F --> G["Multimodal Tool Execution<br/>Image/web search, browsing, cropping"]
        G --> H["Interleaved Observation Feedback & Next Action"]
        H --> I["Terminal Attribute Answer & Semantic Equivalence Judge"]
    end

    L1 --> Runtime
    L2 --> Runtime
    L3 --> Runtime
```

### Key Designs

**1. Level 1 Search-to-VQA Decoupled Construction: Evaluating Active Visual Acquisition**  
This module targets the primitive inability of agents to autonomously deduce the necessity of external visual evidence when prompted with high-level textual needs. To prevent models from circumventing search via superficial keyword matching, the pipeline leverages MMKG-W (a Wikimedia-derived multimodal knowledge graph of ~15k entities). The generation separates each instance into two decoupled components: first, an MLLM constructs a fine-grained VQA subquery centered on attributes (e.g., color, material, counts, or spatial relations) strictly unsolvable without the image; second, the MLLM creates an implicit target-search subquery summarizing the entity's semantic role without exposing its canonical name. Finally, both subqueries are naturally composed into a coherent query. Rigorous filtering discards samples solvable via commonsense guessing or metadata lookups, establishing that correct resolution strictly mandates text-to-image retrieval followed by grounded visual attribute extraction.

**2. Level 2 Knowledge-Graph Intermediate Breakpoint and Bridge Mining: Enforcing Multi-Hop Interleaving**  
Addressing the absence of visual pivots in prior benchmarks, Level 2 mines non-adjacent multi-hop paths $P: e_0 \xrightarrow{r_1} e_1 \xrightarrow{r_2} \cdots \xrightarrow{r_k} e_k$ from MMKG-W to construct multi-hop interleaved trajectories. Two complementary paradigms are introduced: initial-visual-probed samples, inspired by Composed Image Retrieval (CIR), where the initial entity $e_0$ is obfuscated into an implicit visual cue requiring grounding before relational traversing; and intermediate-visual-probed samples, where an intermediate entity $e_j$ with distinctive visual features is chosen as a visual breakpoint. The original path downstream of $e_j$ is severed; instead, a bridge entity $e_j'$ visually similar to $e_j$ is retrieved from the KG and semantically validated by an MLLM. Traversal then re-expands from $e_j'$ to a new terminal entity $e_k$. Solving Level 2 queries strictly necessitates executing text-to-image retrieval, recognizing visual cues to invoke image-to-image/entity bridging, and traversing the new textual graph path to the final visual answer.

**3. Level 3 Open-Web Multi-Branch Search Topology and Anti-Memorization Optimization: Testing Non-Linear Web Control**  
Real-world web research requires exploring parallel candidate routes, comparing noisy evidence, and pursuing selected paths. Level 3 pioneers multi-branch agentic search (accounting for 39.5% of Level 3): agents must explore multiple entity branches in parallel (e.g., analyzing multiple candidate movies or exhibitions), collect intermediate visual and textual evidence, execute cross-branch comparisons (e.g., comparing runtime, release year, or architectural features), and prune invalid branches before performing terminal visual inspection on the surviving entity. To eliminate parametric memorization shortcuts, candidate questions are screened through zero-search baseline tests across multiple frontier models (Gemini, GPT, Claude, Qwen). The final dataset selection is solved via a CP-SAT constraint satisfaction optimizer that minimizes parametric accuracy across model families while balancing topic distributions and retention sizes, supplemented by expert PhD validation.

**4. InterLV-Agent Two-Level Memory and Standardized Multimodal Action Space: Regulating Long-Horizon Trajectories**  
To benchmark models impartially across extensive search steps, InterLV-Agent implements a standardized Reason-Act-Observe interface. To mitigate context dilution and state forgetting across long trajectories, a lightweight two-level memory system is deployed. Short-term memory records raw, verbatim tool calls and observation outputs from the most recent interaction rounds to preserve immediate local details; long-term memory compresses historical trajectories into concise natural language summaries capturing discovered entities, visual clues, and active subgoals. The memory update is formalized as:
$$M_t = \mathrm{Update}(M_{t-1}, q_t, o_t)$$
where $M_{t-1}$ is the prior memory state, $q_t$ is the proposed tool query, and $o_t$ is the observation returned from the environment. The environment incorporates offline vector search over 14,943 entities for Level 1/2 and live SerpAPI/Playwright browsing for Level 3, bounded by fixed interaction budgets (3, 7, and 10 steps for Levels 1, 2, and 3, respectively).

## Key Experimental Results

### Main Results
The benchmark evaluates proprietary frontier MLLMs (Gemini-3.1-Pro, GPT-5.4, Claude-Sonnet-4.6, GPT-5, Qwen3.6-Plus) and open-source search-centric agents (SenseNova-MARS-32B, VDR-8B, MMSearch-R1-7B) comparing direct answering (Direct) against tool-augmented execution (+Tool) under InterLV-Agent. All figures denote final-answer accuracy (%).

| Model Class / Model | Level 1: Direct | Level 1: +Tool ($\Delta$) | Level 2: Direct | Level 2: +Tool ($\Delta$) | Level 3: Direct | Level 3: +Tool Avg. ($\Delta$) | Level 3: Single-Chain | Level 3: Multi-Branch |
|---|---|---|---|---|---|---|---|---|
| **Proprietary MLLMs** | | | | | | | | |
| Gemini-3.1-Pro | 41.29 | 46.05 (+4.76) | 28.52 | 41.33 (+12.81) | 17.20 | 46.46 (+29.26) | 52.02 | 37.94 |
| GPT-5.4 | 35.96 | 45.64 (+9.68) | 27.44 | 38.22 (+10.78) | 20.00 | 44.25 (+24.25) | 51.06 | 33.82 |
| Claude-Sonnet-4.6 | 28.51 | 37.13 (+8.62) | 30.89 | 34.22 (+3.33) | 10.50 | 40.65 (+30.15) | 46.83 | 33.18 |
| GPT-5 | 32.14 | 39.54 (+7.40) | 20.00 | 35.11 (+15.11) | 8.60 | 35.19 (+26.59) | 40.12 | 27.65 |
| Qwen3.6-Plus | 22.44 | 29.27 (+6.83) | 22.44 | 27.56 (+5.11) | 10.76 | 37.51 (+26.75) | 42.80 | 29.41 |
| **Open-Source Search MLLMs** | | | | | | | | |
| SenseNova-MARS-32B | 19.28 | 15.69 (-3.59) | 15.56 | 10.67 (-4.89) | 6.56 | 29.73 (+23.17) | 34.93 | 21.76 |
| Vision-DeepResearch-8B | 2.77 | 3.13 (+0.36) | 8.00 | 6.90 (-1.10) | 5.46 | 15.56 (+10.10) | 18.04 | 11.76 |
| MMSearch-R1-7B | 5.94 | 4.10 (-1.85) | 7.11 | 5.33 (-1.78) | 4.77 | 11.96 (+7.19) | 7.60 | 14.77 |

### Ablation Study
Component ablations evaluate the contribution of specific tool-use capabilities and memory modules on Level 2 (controlled offline) and Level 3 (open-web) across the three leading models (final-answer accuracy %).

| Experimental Setting | Level 2: GPT-5.4 | Level 2: Gemini-3.1-Pro | Level 2: Claude-Sonnet-4.6 | Level 3: GPT-5.4 | Level 3: Gemini-3.1-Pro | Level 3: Claude-Sonnet-4.6 | Note |
|---|---|---|---|---|---|---|---|
| **Full Model** | **38.22** | **41.33** | **34.22** | **44.25** | **46.46** | **40.65** | Full multimodal toolset with two-level memory |
| w/o Memory | 36.89 | 40.00 | 35.55 | 40.42 | 44.48 | 37.63 | Removes long-term state summarization |
| w/o Image Search | 28.89 | 27.22 | 24.00 | 36.12 | 38.91 | 35.20 | Disables all visual search/retrieval tools |
| Direct (No Tools) | 27.44 | 28.52 | 30.89 | 20.00 | 17.20 | 10.50 | Parametric answering baseline |

### Key Findings
- **Visual search tools are indispensable for breaking search bottlenecks**: Disabling image search on Level 2 causes accuracy to collapse sharply across all models (Gemini-3.1-Pro plunges from 41.33% to 27.22%, falling below the direct guessing baseline of 28.52%). In sparse, controlled offline graphs, omitting image search permanently breaks intermediate visual pivots, causing agents to enter unrecoverable text hallucination loops. On Level 3, despite the presence of redundant web text, removing image search still incurs a consistent 5%–8% performance penalty.
- **Open-source search models exhibit severe trajectory degeneration**: Specialized open-source models (e.g., MMSearch-R1-7B and SenseNova-MARS-32B) suffer negative gains ($\Delta < 0$) when using tools on Levels 1 and 2. Lacking robust long-horizon visual grounding and planning, they become distracted by multimodal observations and deviate from valid evidence paths.
- **Multi-branch search control presents a steep challenge**: Across all evaluated models in Level 3, accuracy on multi-branch samples drops precipitously compared to single-chain queries (e.g., Gemini-3.1-Pro drops from 52.02% on single-chain to 37.94% on multi-branch, a gap of >14%). Current agents struggle to maintain parallel entity states, execute comparative verifications, and prune branches effectively.
- **Target entity retrieval remains the primary bottleneck**: Target entity retrieval-answer decomposition (Table 3) shows that when target entities are successfully retrieved in the top-5 (Ret. R@5), answer accuracy surges to 60%–74% (reaching 73.75% for Gemini-3.1-Pro on Level 2). However, top-5 retrieval recall ranges only between 35% and 54%, confirming that localizing intermediate and terminal evidence is the dominant failure mode.

## Highlights & Insights
- **Repositioning Visual Evidence as an Active Search Pivot**: Redefines the role of vision in agentic workflows from a passive initial prompt or terminal QA target to a dynamic, search-controlling pivot that actively dictates subsequent retrieval queries and branching decisions.
- **Complementary Dual-Track Benchmark Architecture**: Integrates noise-free, controlled offline knowledge-graph traversal (Levels 1 and 2) with realistic, unconstrained open-web multi-branch search (Level 3), enabling both precise failure diagnostics and real-world evaluation.
- **CP-SAT Guided Anti-Memorization Curation**: Formulates data filtering as a constraint satisfaction problem to minimize direct-answering shortcuts across multiple proprietary model families, guaranteeing high empirical rigor and benchmark longevity.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The open-web nature of Level 3 exposes the benchmark to temporal answer drift caused by website redesigns, dynamic content updates, or broken links; strict interaction budgets (10 rounds in Level 3) cap the exploration depth for highly complex multi-branch questions.
- **Methodological Gaps**: The evaluation relies on greedy, sequential tool-use loops without tree-search exploration (such as Monte Carlo Tree Search) or explicit backtracking mechanisms; open-source models severely lack dedicated instruction-tuning data for interleaved multimodal search.
- **Future Directions**: Developing multimodal reinforcement learning with process rewards for visual pivot discovery; designing tree-search planning agents capable of parallel branch verification, visual backtracking, and state pruning.

## Related Work & Insights
- **vs MMSearch / BrowseComp-VL**: Traditional multimodal browsing benchmarks treat images strictly as static query inputs, evaluating text-based browsing over static visual context; InterLV-Search requires agents to actively discover visual evidence from textual queries and iterate between modalities.
- **vs VisBrowse / BrowseComp-V3**: Although recent benchmarks introduced visual search, they treat retrieved images solely as terminal endpoints for local attribute extraction; InterLV-Search pioneeres intermediate visual pivots that determine subsequent retrieval goals.
- **vs WebSearch / DeepResearch**: Prior deep research agents predominantly operate in text-centric web environments; InterLV-Search demonstrates that open-world research inherently requires multimodal navigation across posters, diagrams, and physical artifacts, driving the transition toward true multimodal deep research.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates visual evidence as an active search-controlling pivot in agentic search, establishing a pioneer paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation covering 8 frontier models, 2,061 samples across three difficulty tiers, entity decomposition, and tool ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid conceptual framing, well-structured methodology, precise definitions, and comprehensive ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Sets a critical foundation and standard benchmark for the development and post-training of next-generation multimodal agentic search systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[ICLR 2026\] MC-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains](../../ICLR2026/llm_agent/mc-search_evaluating_and_enhancing_multimodal_agentic_search_with_structured_lon.md)
- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome_aligned_search_evaluation_co_training_for_agentic_search.md)
- [\[ICLR 2026\] MMSearch-Plus: Benchmarking Provenance-Aware Search for Multimodal Browsing Agents](../../ICLR2026/llm_agent/mmsearch-plus_benchmarking_provenance-aware_search_for_multimodal_browsing_agent.md)
- [\[NeurIPS 2026\] PACEvolve++: Improving Test-time Learning for Evolutionary Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/pacevolve_improving_test-time_learning_for_evolutionary_search_agents/)

</div>

<!-- RELATED:END -->
