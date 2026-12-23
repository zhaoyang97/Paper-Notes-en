---
title: >-
  [Paper Note] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization
description: >-
  [NeurIPS 2026][LLM Agent][Parallel Search] Replaces sequential reasoning with parallel evidence acquisition and dynamic re-planning, cutting reasoning steps by 70.7% while boosting BrowseComp accuracy.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agentic Search
  - Parallel Execution
  - Long-Horizon Reasoning
date: 2026-10-30
content_hash: d2162ae01ebd1cb9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/) for clean math rendering, diagrams, and cross-venue search.

# Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization

**Conference**: NeurIPS 2026  
**arXiv**: [2602.22675](https://arxiv.org/abs/2602.22675)  
**OpenReview**: [https://openreview.net/forum?id=K5rru6CDQC](https://openreview.net/forum?id=K5rru6CDQC)  
**Area**: LLM Agent  
**Keywords**: Long-Horizon Agentic Search, Parallel Evidence Acquisition, Dynamic Re-planning, Context Management, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/)  

## TL;DR
Addressing the computational bottleneck and latency issues caused by sequential reasoning in long-horizon deep research agents, SMTL substitutes linear reasoning with parallel subtask execution and dynamic re-planning, achieving state-of-the-art performance across BrowseComp and DeepResearch Bench while slashing reasoning steps by 70.7%.

## Background & Motivation
Recent deep research agents have achieved dramatic breakthroughs on web-scale information discovery benchmarks by scaling test-time reasoning depth and chaining extensive tool-use trajectories. However, conventional agent workflows invariably operate within a strictly sequential interaction loop: the model engages in step-by-step chain-of-thought internal deliberation, executes a single tool call, receives intermediate feedback, and repeats. As the exploration horizon expands, agents squander vast computational budgets and context window capacity on repetitive model-side reflection and incremental query reformulations. Because search-intensive problems are fundamentally constrained by external evidence acquisition rather than purely internal deductive reasoning, relying solely on deeper sequential thought yields diminishing returns and introduces severe inference latency.

Compounding this efficiency bottleneck is a structural generalization divide across agentic evaluation benchmarks. The field is currently split between deterministic deep search tasks (e.g., BrowseComp, GAIA) where success requires locating a single ground-truth entity across multi-hop relations evaluated via Pass@1, and open-ended deep research scenarios (e.g., DeepResearch Bench) that demand exhaustive thematic exploration, cross-source synthesis, and long-form report drafting. Because their optimization targets and supervision signals diverge drastically, existing models typically specialize in one domain at the expense of the other, precluding a single foundation agent from generalizing across diverse research objectives.

This paper tackles these challenges by restructuring search execution from a sequential chain into a directed, concurrent workflow. **Core idea: SMTL (Search More, Think Less) replaces sequential internal reasoning with plan-driven parallel evidence acquisition and overflow-triggered context compression, trained end-to-end via cross-paradigm knowledge-graph data synthesis and token-level RLOO reinforcement learning to simultaneously optimize long-horizon search efficiency and cross-task generalization.**

## Method

### Overall Architecture
The foundational premise of SMTL is maximizing the external information throughput per interaction round. Given a composite research query, the agent first decomposes the objective into an initial directed task plan representing interrelated yet partially decoupled subtasks. At each timestep, the system selects all ready-to-execute subtasks, concurrently invokes lightweight external tools, and aggregates the multi-stream observations into an updated global reasoning state. Periodically—or whenever the history threatens to exceed the context budget—the agent triggers dynamic re-planning to prune invalidated branches and reset working memory, culminating in an exact answer or an analytical research report.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Composite Search Task Input"] --> B["Initial Plan Construction<br/>Decompose into subtask graph G_plan^0"]
    B --> C["Parallel Execution & Tool Coordination<br/>Concurrent web_search / crawl_page"]
    C --> D["Reasoning State Aggregation<br/>s_{t+1} = F(s_t, {a_t^(k)}, {o_t^(k)})"]
    D --> E{"Re-planning Interval Reached<br/>or Context Overflow?"}
    E -->|Yes| F["Dynamic Re-planning & Context Compression<br/>G_plan^(t+Δ) = R(...) & History Pruning"]
    E -->|No| G{"Subtask Set Empty?"}
    F --> G
    G -->|Pending tasks remain| C
    G -->|All tasks completed| H["Final Answer / Structured Report Output"]
```

### Key Designs

**1. Initial Plan Construction: Exposing Parallel Execution Paths Early**
Standard search agents incrementally guess the next query within a single reasoning thread, making them prone to early compounding errors. SMTL initiates execution by passing composite task $T$ through a task decomposition operator $\mathcal{D}(T)$ to generate an initial directed task plan $G_{\text{plan}}^{0} = (\mathcal{V}_{\text{sub}}, \mathcal{E}_{\text{dep}})$. Each node represents a concrete information-retrieval or hypothesis-validation objective (e.g., retrieving an entity's background, verifying relational constraints, or extracting timelines), while edges encode cross-task dependencies. By laying bare parallelizable branches before invoking any external tool, the agent establishes a structured exploration scaffold that prevents sequential bottlenecks from the outset.

**2. Parallel Execution and Tool Coordination: High-Density Concurrent Information Gathering**
At each interaction step $t$, the scheduler extracts executable subtasks $\mathcal{E}_t \subseteq \mathcal{P}_t$ whose dependencies have been satisfied, dispatching them simultaneously to external tools. The tool interface is intentionally minimal yet expressive: `web_search` leverages Serper (Google Search API) to retrieve top candidate URLs, while `crawl_page` utilizes Jina Reader paired with DeepSeek-V3.2 for goal-conditioned page summarization. The resulting actions $\{a_t^{(k)}\}_{k=1}^m$ and observations $\{o_t^{(k)}\}_{k=1}^m$ are aggregated into the global reasoning state:
$$s_{t+1} = \mathcal{F}(s_t, \{a_t^{(k)}\}_{k=1}^m, \{o_t^{(k)}\}_{k=1}^m)$$
This mechanism raises the average tool invocations to 3.5 calls per interaction step, multiplying the information density gathered within each reasoning turn.

**3. Dynamic Plan Refinement and Context Management: Self-Healing and Overflow-Triggered Compression**
To counteract intermediate failures and prevent context explosion over prolonged trajectories, SMTL introduces a dual-track control mechanism. First, every $\Delta = 5$ steps, a refinement operator $\mathcal{R}$ inspects completed tasks $\mathcal{C}_t$, pending tasks $\mathcal{P}_t$, and current state $s_t$ to produce an updated plan $G_{\text{plan}}^{t+\Delta} = \mathcal{R}(G_{\text{plan}}^t, \mathcal{C}_t, \mathcal{P}_t, s_t)$, pruning dead ends and dynamically generating follow-up subtasks. Second, when token consumption nears the 128K context window boundary without reaching a final answer, SMTL executes an overflow-triggered compression: it forces an immediate plan refinement summarizing verified evidence into a refreshed plan, discards all prior raw observation turns, and resumes execution strictly from the refreshed plan. This reset mechanism preserves structured intent while allowing the agent to sustain arbitrarily long exploration horizons under a fixed memory budget.

**4. Graph-Based Cross-Paradigm Data Synthesis: Unifying Deterministic and Open-Ended Research**
To break the generalization barrier between Deep Search and Deep Research, SMTL devises an automated graph-driven synthesis pipeline. Starting from real multi-hop web trajectories in TaskCraft spanning 12 diverse domains, LightRAG extracts entity-attribute networks to construct a coherent knowledge graph. Using controlled random walks and BFS, task-specific subgraphs with cyclic topological dependencies are extracted to mandate multi-source cross-validation. On top of these subgraphs, two complementary datasets are synthesized: (1) Deep Search data: multi-layer hierarchical question-answer pairs with obfuscated shortcut prevention; (2) Deep Research data: open-ended synthesis topics demanding broad subgraph exploration, filtered through strict structural checks and LLM-as-a-judge multi-dimensional quality scoring.

### Loss & Training
SMTL employs a two-stage post-training pipeline:
- **Supervised Fine-Tuning (SFT)**: Built upon the Qwen3-30B-A3B-Instruct-2507 backbone. Trajectories for Deep Search are distilled from DeepSeek-V3.2, while Deep Research traces are distilled from GPT-5. The training data strictly enforces a maximum trajectory length of 64K tokens, $\ge 3$ average tool calls per step, and retains only the shortest successful trajectories. Optimization is performed using AdamW with an initial learning rate of $1.4 \times 10^{-5}$ under a cosine decay schedule across 3.5 epochs.
- **Reinforcement Learning (RL)**: Optimization utilizes an enhanced REINFORCE Leave-One-Out (RLOO) framework featuring an unbiased advantage estimator. Token-level loss formulation is integrated alongside sequence-level importance sampling to neutralize log-probability discrepancies between training and inference engines. Rollouts are evaluated with an outcome-based reward: an LLM judge assigns 1 for factual accuracy and 0 otherwise, with immediate termination and zero reward for format violations. Spurious negative trajectories caused by environmental timeouts or context cutoffs are discarded to stabilize gradient updates. RL is conducted with a learning rate of $1 \times 10^{-6}$, generating 8 on-policy rollouts per prompt with a maximum sequence limit of 128K tokens over 60 training steps.

## Key Experimental Results

### Main Results
SMTL was evaluated comprehensively across major deterministic Deep Search benchmarks (BrowseComp, GAIA, Xbench-DeepSearch, WebWalker-QA, FRAMES, SEAL-0) and the open-ended Deep Research Bench RACE against closed-source foundation models, specialized research systems, and open-source agentic models:

| System Category | Model / System | BrowseComp | GAIA | Xbench-DS | WebWalker | DR-Bench (Overall) | DR-Bench (Depth) |
|---|---|---|---|---|---|---|---|
| Foundation Model + Tools | GPT-5 | 54.9 | 59.4 | – | 73.0 | 46.8 | 44.5 |
| Foundation Model + Tools | Claude-4.5-Sonnet | 19.6 | 71.2 | 66.0 | – | 39.9 | – |
| Proprietary Deep Research | OpenAI DeepResearch | 51.5 | 67.4 | 26.6 | – | 47.0 | 45.3 |
| Proprietary Deep Research | MiroFlow (GPT-5) | 33.2 | 82.4 | 72.0 | 52.6 | 44.9 | 49.3 |
| Open-Source Agent Model | WebSailor-32B | 10.5 | 53.2 | 53.3 | 60.5 | 32.4 | 22.7 |
| Open-Source Agent Model | WebDancer-QwQ | 3.8 | 51.5 | 40.0 | 47.9 | 35.9 | 28.5 |
| Open-Source Agent Model | Tongyi-DeepResearch-30B | 43.4 | 70.9 | 75.0 | 72.2 | 45.7 | 44.2 |
| Open-Source Agent Model | MiroThinker-v1.0-30B | 41.2 | 73.5 | 70.6 | 61.0 | – | – |
| **Ours** | **SMTL-100** | **43.6** | **74.8** | **80.0** | **74.9** | **45.9** | **45.6** |
| **Ours** | **SMTL-300** | **48.6** | **75.7** | **82.0** | **76.5** | **–** | **–** |

### Ablation Study
Interaction efficiency on the long-horizon BrowseComp benchmark (assistant steps, tool calls per step, and accuracy):

| Model | Avg. Steps | Avg. Tool Calls/Step | BrowseComp Acc. (%) | Step Reduction |
|---|---|---|---|---|
| MiroThinker-v1.0-30B | 206.0 | 1.0 | 41.2 | Baseline (0%) |
| Tongyi-DeepResearch-30B | 75.2 | 1.0 | 43.4 | -63.5% |
| **SMTL-100 (Ours)** | **60.4** | **3.5** | **44.6** | **-70.7%** |
| **SMTL-300 (Ours)** | **150.7** | **3.7** | **48.6** | **-26.8%** |

Impact of retrieval breadth (Top-k URLs returned per search query) on BrowseComp performance:

| Config | Top-k = 4 | Top-k = 8 | Top-k = 20 | Analysis |
|---|---|---|---|---|
| SMTL-100 | 36.6 | 41.8 | 43.6 | Narrow retrieval limits evidence coverage; jumps sharply at k=8 |
| SMTL-300 | 43.8 | 47.0 | 48.6 | Widening retrieval breadth scales better than deepening reasoning |

### Key Findings
- **Pareto Dominance in Trajectory Length vs. Accuracy**: SMTL-100 surpasses MiroThinker-v1.0's accuracy (44.6% vs. 41.2%) while requiring less than one-third of the interaction turns (60.4 vs. 206.0 steps), cutting end-to-end inference latency by up to 2.6×. Qualitative tracking reveals that the median step count for successful cases remains essentially flat across different step caps, indicating that parallel search converges rapidly once valid paths are exposed.
- **Search Breadth as an Efficient Scaling Axis**: Ablating Top-k search results shows substantial gains when expanding the retrieval width from 4 to 8 and 20. Packing denser candidate signals into each interaction round provides far higher marginal utility than forcing the agent through prolonged chains of sequential introspection.

## Highlights & Insights
- **From Sequential Chains to Parallel Topology**: The paper challenges the dogma that test-time scaling for agents must mean deeper CoT reasoning. In information-seeking tasks, external retrieval throughput is the true bottleneck; decomposing goals into concurrent subtasks allows models to think less and retrieve more.
- **Overflow-Triggered Plan Resets for Long Horizons**: Rather than relying on naive sliding windows or lossy summarization, SMTL leverages its plan-centric state representation to drop raw interaction history whenever the 128K budget is exhausted, resuming cleanly from the refreshed plan without loss of structured intent.
- **Cross-Paradigm Data Synthesis via Structured Knowledge Graphs**: By generating both multi-hop deterministic QA and multi-source research tasks from common topological subgraphs, SMTL enables a single 30B agent to excel across both answer-precision and report-synthesis benchmarks.

## Limitations & Future Work
- **Constrained Atomic Toolset**: The agent relies exclusively on `web_search` and `crawl_page`, lacking native code execution, spreadsheet parsing, or multi-modal visual interaction tools necessary for technical audit tasks.
- **Sensitivity to Initial Plan Quality**: In rare cases where initial decomposition deviates significantly from real-world web structures, early parallel queries may produce noisy observations before the first re-planning cycle at $\Delta = 5$.
- **Future Directions**: Decoupling the system into a hierarchical multi-agent framework (macro-planner orchestrating lightweight concurrent search workers) and incorporating vision-based web browsing to handle dynamic visual layouts.

## Related Work & Insights
- **vs. MiroThinker-v1.0**: MiroThinker scales test-time compute through deep sequential turns (often exceeding 200 steps on BrowseComp); SMTL shifts the scaling axis to parallel evidence gathering, outperforming MiroThinker with 70.7% fewer steps.
- **vs. Tongyi-DeepResearch-30B**: While Tongyi emphasizes sequential context scaling, SMTL introduces concurrent DAG execution and overflow-triggered compression, reaching 48.6% on BrowseComp under 300 steps and delivering superior analytical depth on DeepResearch Bench.
- **vs. Flash-Searcher**: Flash-Searcher pioneered DAG-based parallel execution for web search; SMTL expands this into an end-to-end foundation model recipe incorporating cross-paradigm knowledge graph data generation, overflow context management, and token-level RLOO reinforcement learning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reframes long-horizon agentic search from sequential reasoning depth to parallel information density.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 Deep Search and open-ended Deep Research benchmarks with extensive efficiency ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp articulation of the efficiency bottleneck, robust algorithmic formulation, and lucid case study analysis.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, highly efficient blueprint for training open-source deep research agents without incurring runaway inference latency.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv_search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome_aligned_search_evaluation_co_training_for_agentic_search.md)
- [\[ACL 2026\] Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems](../../ACL2026/llm_agent/rethinking_reasoning-intensive_retrieval_evaluating_and_advancing_retrievers_in_.md)
- [\[ICLR 2026\] MC-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains](../../ICLR2026/llm_agent/mc-search_evaluating_and_enhancing_multimodal_agentic_search_with_structured_lon.md)
- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)

</div>

<!-- RELATED:END -->
