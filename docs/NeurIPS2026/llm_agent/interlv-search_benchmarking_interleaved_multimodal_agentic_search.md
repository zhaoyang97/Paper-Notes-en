---
title: >-
  [Paper Note] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search
description: >-
  [NeurIPS 2026][LLM Agent][Interleaved Multimodal Search] Proposes InterLV-Search, the first benchmark defining intermediate visual evidence as search-controlling pivots across active seeking, offline multi-hop, and open-web multi-branch search.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Interleaved Multimodal Search
  - Multimodal Agents
  - Open-Web Search
date: 2026-11-30
content_hash: 7f3b8c4d2e1a9056
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv-search_benchmarking_interleaved_multimodal_agentic_search/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv-search_benchmarking_interleaved_multimodal_agentic_search/) for clean math rendering, diagrams, and cross-venue search.

# InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07510](https://arxiv.org/abs/2605.07510)  
**Code**: [https://github.com/hbhalpha/InterLV-Search-Bench](https://github.com/hbhalpha/InterLV-Search-Bench)  
**Area**: LLM Agent  
**Keywords**: Multimodal Agentic Search, Interleaved Multimodal Search, Visual Evidence Seeking, Agent Benchmark, Open-Web Search  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/interlv-search_benchmarking_interleaved_multimodal_agentic_search/](https://en.papernotes.org/NeurIPS2026/llm_agent/interlv-search_benchmarking_interleaved_multimodal_agentic_search/)  

## TL;DR
Introduces InterLV-Search, the first benchmark for interleaved language-vision agentic search that redefines intermediate visual evidence from an answer endpoint to a search-controlling pivot, encompassing 2,061 examples across active seeking, controlled offline multi-hop, and open-web single-chain/multi-branch exploration.

## Background & Motivation
Multimodal Large Language Models (MLLMs) demonstrate impressive multimodal reasoning when all relevant context is presented within the input context. However, real-world tasks such as open-domain question answering and deep research inherently require external information seeking because necessary evidence lies far beyond the observed prompt. This has prompted surging interest in multimodal agentic search, where systems actively plan, invoke external tools, browse webpages and images, and synthesize heterogeneous sources. Nevertheless, early benchmarks such as MMSearch and BrowseComp-VL predominantly confine visual signals to the initial user prompt and focus almost exclusively on textual evidence retrieval. Even recent benchmarks that incorporate active visual retrieval, such as VisBrowse and BrowseComp-V3, still treat acquired visual evidence as an answer-bearing endpoint—where an image is located simply to resolve a local visual question and conclude the reasoning process.

The core tension in this status quo is that treating images merely as terminal evidence ignores their critical search-controlling role in realistic search trajectories. In authentic open-world information seeking, fine-grained visual cues—such as building facades, logos, inscriptions, actor ensembles, poster details, or spatial relations—serve as essential disambiguation pivots that determine what the agent must search for next. These visual clues directly dictate the subsequent text query, entity transition, webpage exploration, tool invocation, or multi-candidate branching decision. Existing benchmarks neither examine recurrent vision-text interleaving nor assess non-linear multi-branch comparative exploration across diverse entities.

To bridge this fundamental gap, this paper introduces InterLV-Search to evaluate agentic systems on interleaved multimodal search. The core idea is to **redefine intermediate visual evidence as a search-controlling pivot that actively conditions subsequent retrieval actions, establishing a three-level progressive benchmark—active visual evidence seeking, controlled offline multi-hop search, and open-web single-chain/multi-branch exploration—alongside a standardized reference framework, InterLV-Agent, to reveal the frontiers and bottlenecks of multimodal agents.**

## Method

### Overall Architecture
InterLV-Search structures a progressive three-level benchmark assessing interleaved language-vision search capabilities. The pipeline accepts complex user multimodal or textual queries, requiring agents to engage in multi-round environment interactions and ultimately output precise, image-grounded factual attributes.

The suite is complemented by InterLV-Agent, a standardized reference architecture operating on a reason-act-observe loop. It integrates a diverse multimodal toolset (online text/image search, reverse image search, Playwright-based webpage and screenshot browsing, image cropping, code execution, and offline dense multimodal retrievers) coupled with a lightweight two-level memory mechanism (recent short-term interactions and long-term state summaries) to track complete trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Complex Multimodal/Text Query Input"] --> B["Level 1: Active Visual Evidence Seeking<br/>Search-to-VQA / Implicit Entity Retrieval & Fine-grained Inspection"]
    B --> C["Level 2: Controlled Offline Interleaved Search<br/>Initial & Intermediate Visual Pivots / Multi-hop KG Re-anchoring"]
    C --> D["Level 3: Open-Web Interleaved Search<br/>Single-Chain Trajectories & Multi-Branch Parallel Exploration"]
    D --> E["InterLV-Agent Standardized Execution<br/>Two-Level Memory Management + Multimodal Tool Loop"]
    E --> F["Final Image-Grounded Attribute Output"]
```

### Key Designs

**1. Level 1 Active Visual Evidence Seeking: Decoupled Implicit Entity Retrieval and Grounded Attribute Verification**
To resolve the limitation where images are trivially given as context, Level 1 isolates the primitive capability of seeking visual evidence from text-only information needs (formulated as Search-to-VQA). Built upon MMKG-W (a Wikimedia multimodal knowledge graph of ~15K entities with Wikidata IDs, descriptions, and paired images), the construction decouples the question into two components: an MLLM first drafts a fine-grained VQA subquery that cannot be solved via textual commonsense (e.g., color, material, pattern, or spatial relations); then, the model creates an implicit search subquery describing the target entity without naming it or leaking the visual answer. These subqueries are synthesized into a coherent natural language question and passed through attacker-style filtering to discard samples solvable via pure search, commonsense guessing, or metadata lookup. The agent must first infer and retrieve the hidden entity image and then extract the visual attribute.

**2. Level 2 Controlled Offline Interleaved Search: Multi-Hop Knowledge Graph Re-anchoring with Initial and Intermediate Visual Pivots**
To evaluate multi-hop vision-text transitions in a noise-free, controlled offline environment without web stochasticity, Level 2 requires at least two rounds of visual evidence retrieval where intermediate visual findings dictate subsequent search targets. Traversing non-adjacent entity paths $P: e_0 \xrightarrow{r_1} \dots \xrightarrow{r_k} e_k$ in MMKG-W, the pipeline constructs two complementary settings: (1) Initial-visual-probed samples, inspired by Composed Image Retrieval (CIR), where the starting entity $e_0$ is obfuscated into an implicit visual query that requires immediate visual grounding before traversing text relations; and (2) Intermediate-visual-probed samples, where an MLLM selects an intermediate visually distinct entity $e_j$ as a visual breakpoint, discards the downstream path, and retrieves a visually similar bridge entity $e_j'$ from the graph. After secondary semantic validation confirms a plausible relation between $e_j$ and $e_j'$, graph traversal resumes from $e_j'$ to a terminal entity $e_k$. The agent must execute a text-to-image search, perform image-to-image visual bridging, continue textual multi-hop retrieval, and finally inspect the terminal image.

**3. Level 3 Open-Web Interleaved Search: Single-Chain Trajectories and Multi-Branch Parallel Exploration**
To evaluate agents in open-world environments characterized by dynamic and heterogeneous webpages, Level 3 employs a machine-led, PhD-supervised pipeline powered by GPT-5.4-Thinking. Beyond conventional single-chain trajectories (521 questions), Level 3 pioneers multi-branch search (340 questions, 39.5%). In multi-branch scenarios, queries involve comparisons across multiple parallel entity routes (e.g., films across eras or artworks across galleries). The agent must explore parallel candidate branches, gather multimodal evidence, evaluate comparison constraints (e.g., runtime or actor overlap), prune non-viable branches, and continue searching along the surviving branch. Candidate questions undergo multi-model no-search answering checks (across GPT, Gemini, Claude, and Qwen) and are filtered via a CP-SAT constraint satisfaction optimizer to ensure balanced difficulty and eliminate memorization shortcuts.

**4. InterLV-Agent Framework: Standardized Multimodal Tool Integration and Two-Level State Memory**
To ensure fair and reproducible benchmarking across proprietary and open-source models, InterLV-Agent implements a standardized reason-act-observe harness. For Levels 1 and 2, it deploys a local multimodal retriever powered by Qwen3-VL-Embedding-2B (supporting text search, text-to-image search, and image-to-image search over the benchmark corpus). For Level 3, it provides SerpAPI search, Playwright viewport capture, image cropping, and Python execution. To alleviate context bloating and track long-horizon goals, InterLV-Agent maintains a two-level memory: short-term memory retains raw observations from recent steps, while long-term memory dynamically condenses state updates at step $t$:
$$M_t = \mathrm{Update}(M_{t-1}, q_t, o_t)$$
where $M_{t-1}$ is the accumulated state summary, $q_t$ is the current action query, and $o_t$ is the tool observation. This ensures the agent maintains coherent tracking across up to 10 interaction steps in complex branching topologies.

### A Worked Example
Consider a Level 3 multi-branch movie query asking for the color of the vehicle featured in the official poster background of the longest movie among three visually described film releases:
1. **Parallel Branch Exploration**: The agent issues text and visual search calls to ground Branch A, Branch B, and Branch C, retrieving the candidate movie titles and their official posters.
2. **Multimodal Evidence Comparison**: By fetching webpage metadata and verifying casting screenshots, the agent gathers runtimes (118 min, 142 min, and 125 min). Identifying Branch B as the longest qualifying movie (142 min), the agent prunes Branches A and C.
3. **Terminal Visual Verification**: Focusing on Branch B, the agent invokes the image crop and inspect tool to examine the background vehicle details on the high-resolution poster, identifying its color as blue to produce the final answer.

## Key Experimental Results

### Main Results
Evaluated on InterLV-Agent across proprietary general MLLMs (GPT-5, GPT-5.4, Claude-Sonnet-4.6, Gemini-3.1-Pro, Qwen3.6-Plus) and open-source search agents (SenseNova-MARS-32B, VDR-8B, MMSearch-R1-7B) under level interaction budgets of 3, 7, and 10 steps. Semantic equivalence is judged by GPT-5.4-mini against ground-truth attributes.

| Model | Level 1 Direct | Level 1 +Tool (Δ) | Level 2 Direct | Level 2 +Tool (Δ) | Level 3 Direct | Level 3 +Tool Avg (Δ) | Level 3 Single (+Tool) | Level 3 Multi (+Tool) |
|---|---|---|---|---|---|---|---|---|
| **GPT-5** | 32.14 | 39.54 (+7.40) | 20.00 | 35.11 (+15.11) | 8.60 | 35.19 (+26.59) | 40.12 | 27.65 |
| **GPT-5.4** | 35.96 | 45.64 (+9.68) | 27.44 | 38.22 (+10.78) | 20.00 | 44.25 (+24.25) | 51.06 | 33.82 |
| **Claude-Sonnet-4.6** | 28.51 | 37.13 (+8.62) | 30.89 | 34.22 (+3.33) | 10.50 | 40.65 (+30.15) | 46.83 | 33.18 |
| **Gemini-3.1-Pro** | 41.29 | **46.05** (+4.76) | 28.52 | **41.33** (+12.81) | 17.20 | **46.46** (+29.26) | **52.02** | **37.94** |
| **Qwen3.6-Plus** | 22.44 | 29.27 (+6.83) | 22.44 | 27.56 (+5.11) | 10.76 | 37.51 (+26.75) | 42.80 | 29.41 |
| **SenseNova-MARS-32B** | 19.28 | 15.69 (-3.59) | 15.56 | 10.67 (-4.89) | 6.56 | 29.73 (+23.17) | 34.93 | 21.76 |
| **VDR-8B** | 2.77 | 3.13 (+0.36) | 8.00 | 6.90 (-1.10) | 5.46 | 15.56 (+10.10) | 18.04 | 11.76 |
| **MMSearch-R1-7B** | 5.94 | 4.10 (-1.85) | 7.11 | 5.33 (-1.78) | 4.77 | 11.96 (+7.19) | 7.60 | 14.77 |

### Ablation Study
Component ablations on image search tools and two-level memory on Level 2 and Level 3:

| Configuration | Level 2 (GPT-5.4) | Level 2 (Gemini-3.1-Pro) | Level 2 (Claude-4.6) | Level 3 (GPT-5.4) | Level 3 (Gemini-3.1-Pro) | Level 3 (Claude-4.6) |
|---|---|---|---|---|---|---|
| **Direct (No Tools)** | 27.44 | 28.52 | 30.89 | 20.00 | 17.20 | 10.50 |
| **w/o Image Search** | 28.89 | 27.22 | 24.00 | 36.12 | 38.91 | 35.20 |
| **w/o Memory** | 36.89 | 40.00 | 35.55 | 40.42 | 44.48 | 37.63 |
| **Full Model** | **38.22** | **41.33** | **34.22** | **44.25** | **46.46** | **40.65** |

### Target Retrieval–Answer Decomposition Analysis (Level 1 & Level 2)
Tracking whether the top-5 retrieved entities contain the ground-truth target entity (Ret. R@5) decouples the bottleneck of retrieval localization from final visual reasoning:

| Model | Level 1: Ret. R@5 (%) | Level 1: Acc.\|Ret. (%) | Level 1: Acc.\|UnRet. (%) | Level 2: Ret. R@5 (%) | Level 2: Acc.\|Ret. (%) | Level 2: Acc.\|UnRet. (%) |
|---|---|---|---|---|---|---|
| **Gemini-3.1-Pro** | 46.36 | 59.51 | 34.42 | 35.56 | 73.75 | 23.45 |
| **GPT-5.4** | 53.95 | 58.17 | 30.96 | 31.56 | 64.79 | 25.97 |
| **Claude-Sonnet-4.6** | 35.59 | 56.77 | 26.27 | 21.33 | 72.92 | 23.73 |

### Key Findings
- **Interleaved Multimodal Search Remains Unsolved**: Even with full tool integration and generous interaction budgets, the top-performing model (Gemini-3.1-Pro) peaks at only 46.46% on Level 3, with all models remaining below 50% overall accuracy across the benchmark.
- **Multi-Branch Search Exposes Substantial Fragility**: Across all models on Level 3, accuracy drops sharply from single-chain to multi-branch tasks (e.g., GPT-5.4 falls from 51.06% to 33.82%), demonstrating that non-linear search control, parallel branch tracking, and comparative pruning represent major bottlenecks for current agents.
- **Open-Source Search Models Exhibit Negative Tool Transfer**: Open-source models (such as SenseNova and MMSearch-R1) often suffer degraded accuracy when tool use is enabled on Levels 1 and 2 compared to direct answering, indicating that smaller models struggle to maintain focus and get trapped in misleading retrieval trajectories.
- **Target Evidence Localization is the Critical Bottleneck**: Decomposition analysis reveals that when target visual entities are successfully localized in top-5 retrieval (Acc.|Ret.), accuracy reaches 60%–74%. However, actual retrieval recall (Ret. R@5) remains severely constrained (21%–35% on Level 2), confirming that multi-hop multimodal evidence localization is the primary failure mode.

## Highlights & Insights
- **From Terminal Endpoint to Controlling Pivot**: The paper provides a conceptual leap by redefining intermediate visual evidence as a search pivot rather than merely an answer-bearing terminal step, aligning benchmarks with authentic multi-step web exploration.
- **Parametric Knowledge Shielding via CP-SAT Optimization**: By applying multi-model no-search answering filters and CP-SAT constraint solvers, the benchmark rigorously guarantees that problems cannot be solved via parametric memorization alone.
- **Complementary Controlled Offline and Wild Open-Web Design**: The dual formulation of controlled KG multi-hop (Level 2) and in-the-wild web exploration (Level 3) enables both clean diagnostic capability attribution and realistic end-to-end stress testing.

## Limitations & Future Work
- **Temporal Semantic Drift in Open-Web Sources**: Despite stability filtering for Level 3 web sources, live web dynamics (page updates, link rot, and search ranking updates) pose challenges for long-term evaluation stability over time.
- **Fine-Grained Interactive Visual Tools**: Tool integration currently centers on retrieval, browsing, and cropping; incorporating active 3D viewpoint manipulation or interactive spatial exploration could further expand benchmark coverage.
- **Tree-Based Search Planning**: Given the dramatic performance drop in multi-branch tasks, future agent frameworks could integrate explicit tree-search planning (such as MCTS or beam search) to maintain parallel branch coherence.

## Related Work & Insights
- **vs MMSearch / BrowseComp-VL**: Early multimodal search benchmarks restrict images to the initial user prompt, relying on subsequent text-only web navigation. InterLV-Search requires models to actively seek visual evidence mid-trajectory to drive subsequent actions.
- **vs BrowseComp-V3 / VisBrowse**: While recent visual browsing benchmarks incorporate active image search, they treat retrieved images as terminal VQA endpoints. InterLV-Search enforces recurrent vision-text interleaving where visual evidence serves as an intermediate pivot for multi-hop transitions and multi-branch comparisons.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first interleaved multimodal search benchmark treating visual evidence as intermediate search-controlling pivots.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 8 leading proprietary and open-source models with extensive ablations, decomposition analysis, and trajectory audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear taxonomy, and well-structured empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly challenging testbed and diagnostic harness for the next generation of multimodal deep research agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and.md)
- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)
- [\[NeurIPS 2026\] HierFlow: Hierarchical Coupled Dual-Space Search for Automatic Agentic Workflow Generation](https://en.papernotes.org/NeurIPS2026/llm_agent/hierflow_hierarchical_coupled_dual_space_search_for_automatic_agentic_workflow_g/)
- [\[NeurIPS 2026\] AVO: Agentic Variation Operators for Autonomous Evolutionary Search](avo_agentic_variation_operators_for_autonomous_evolutionary_search.md)
- [\[NeurIPS 2026\] PACEvolve++: Improving Test-time Learning for Evolutionary Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/pacevolve_improving_test-time_learning_for_evolutionary_search_agents/)

</div>

<!-- RELATED:END -->
