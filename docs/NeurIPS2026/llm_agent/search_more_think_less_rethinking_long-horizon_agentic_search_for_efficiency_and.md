---
title: >-
  [Paper Note] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization
description: >-
  [NeurIPS 2026][LLM Agent][Agentic Search] SMTL replaces sequential reasoning with parallel evidence acquisition, plan-driven context resets, and unified subgraph-based data synthesis, cutting interaction steps by 70.7% while achieving SOTA on BrowseComp and DeepResearch Bench.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Deep Research
  - Parallel Search
  - Reinforcement Learning
date: 2026-12-01
content_hash: 52f954fca1de4d62
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/) for clean math rendering, diagrams, and cross-venue search.

# Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization

**Conference**: NeurIPS 2026  
**arXiv**: [2602.22675](https://arxiv.org/abs/2602.22675)  
**Code**: [https://github.com/WoooooGen/SMTL](https://github.com/WoooooGen/SMTL)  
**Area**: LLM Agent  
**Keywords**: Deep Research Agents, Search Efficiency, Parallel Agentic Workflow, Subgraph Data Synthesis, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/](https://en.papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/)  

## TL;DR
SMTL addresses the inference latency and generalization bottlenecks of deep research agents by replacing linear sequential reasoning with parallel evidence acquisition and plan-centric context resets, combined with unified subgraph data synthesis and RLOO training to set new SOTA results with 70.7% fewer steps on BrowseComp.

## Background & Motivation
Recent deep research agents have achieved impressive gains on multi-hop information retrieval and reasoning benchmarks by scaling test-time compute. The prevailing paradigm primarily improves task completion by deepening sequential reasoning chains, extending interaction horizons, and iteratively invoking tools over tens or hundreds of conversational rounds. However, this reliance on linear "deep thinking" incurs severe inference latency and computational overhead. In realistic, open-ended environments requiring multi-entity exploration, models squander extensive compute budgets on sequential query reformulations and local trail-and-error corrections, resulting in interaction trajectories with remarkably low information density.

A parallel critical hurdle lies in cross-paradigm generalization across heterogeneous research settings. Existing agentic tasks fall into two fundamentally distinct classes: deterministic deep search problems characterized by unique ground-truth answers (e.g., BrowseComp, GAIA, WebWalker), where success is strictly evaluated via accuracy; and open-ended deep research problems devoid of a single target (e.g., DeepResearch Bench), where performance hinges upon topic coverage, analytical depth, and report coherence. Prior synthetic data generation efforts rely on static graphs or simple easy-to-hard tree expansions geared toward single-target question answering, failing to provide structural supervision for open-ended synthesis. Consequently, specialized agents trained on one objective struggle when evaluated on the other.

This paper challenges the conventional wisdom that long-horizon agentic search requires progressively deeper model-side reasoning chains. **Core idea: introduce Search More, Think Less (SMTL), a unified agentic framework that substitutes sequential reasoning with concurrent subtask execution and overflow-triggered plan-centric context resets, driven by a topological subgraph synthesis pipeline and RLOO reinforcement learning to achieve high information density and strong generalization across both deterministic QA and open-ended research.**

## Method

### Overall Architecture
The SMTL framework integrates a concurrent execution workflow, a plan-anchored dynamic context management protocol, an automated topological data synthesis engine, and a two-stage training recipe. At test time, given a composite search problem, the agent first decomposes the objective into an initial directed task plan without prior tool execution, exposing independent subtasks early. At each time step, available subtasks are executed concurrently via external tools, and the resulting observations are merged into an updated reasoning state. The agent dynamically refines the task plan every fixed interval and triggers a forced plan-centric context wipe upon hitting window limits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Composite Search / Research Task T"] --> B["Initial Task Plan Construction<br/>Decompose into concurrent subtasks"]
    B --> C["Parallel Execution & Tool Coordination<br/>Concurrent web_search / crawl_page calls"]
    C --> D["Observation Aggregation & State Update<br/>s_t+1 = F(s_t, {a_t^(k)}, {o_t^(k)})"]
    D --> E{"Refinement Interval or Context Overflow?"}
    E -->|Periodic interval Δ=5| F["Dynamic Plan Refinement<br/>Prune finished subtasks, update dependencies"]
    E -->|Context hits 128K ceiling| G["Overflow-Triggered Forced Reset<br/>Compress history into latest plan, drop old tokens"]
    E -->|Continue execution| C
    F --> C
    G --> C
    C -->|Termination condition met| H["Structured Final Answer / Comprehensive Report"]
```

### Key Designs

**1. Parallel Execution and Tool Coordination: Breaking Sequential Bottlenecks via Concurrent Evidence Gathering**

Unlike conventional agents restricted to a single tool invocation per step, SMTL structures multi-hop search as a dynamically updated plan graph $G_{\text{plan}}^t$. In each interaction cycle, the system identifies all ready-to-execute subtasks $\mathcal{E}_t \subseteq \mathcal{P}_t$ from the pending pool whose dependencies have been satisfied. For each active subtask, external tools are executed in parallel: broad candidate URLs are retrieved via `web_search` (interfacing with Serper / Google Search), and fine-grained evidence is gathered via `crawl_page` (leveraging Jina Reader paired with goal-conditioned summarization by DeepSeek-V3.2 to excise extraneous page clutter). The multi-source actions $\{a_t^{(k)}\}_{k=1}^m$ and observations $\{o_t^{(k)}\}_{k=1}^m$ are then unified into the collective reasoning state:
$$s_{t+1} = \mathcal{F}(s_t, \{a_t^{(k)}\}_{k=1}^m, \{o_t^{(k)}\}_{k=1}^m)$$
Averaging 3.5 to 3.7 tool calls per step, this concurrent acquisition boosts step-wise information gain, allowing the model to localize critical entities in fewer than half the steps required by linear search baselines.

**2. Dynamic Refinement and Overflow-Triggered Forced Reset: Robust Context Management under Fixed Budgets**

While parallel tool execution drastically reduces interaction turns, the surge of incoming observations rapidly exhausts LLM context windows on long-horizon tasks. To overcome this without loss of structured state, SMTL deploys a two-tier context management strategy: under regular conditions, the plan is updated every $\Delta=5$ interaction steps to prune finished subtasks $\mathcal{C}_t$ and re-index unresolved dependencies via $G_{\text{plan}}^{t+\Delta} = \mathcal{R}(G_{\text{plan}}^t, \mathcal{C}_t, \mathcal{P}_t, s_t)$. Whenever the conversation length hits the 128K token capacity before resolving the task, SMTL triggers a forced plan refinement summarizing the accumulated history, discards all interaction tokens prior to the refreshed plan, and resumes execution strictly from this renewed state. This plan-anchored compression eliminates dead loops and context overflow while preserving the global execution hierarchy.

**3. Topological Subgraph Data Synthesis: Unifying Deterministic Search and Open-Ended Research**

To empower a single agent with dual-track generalization, SMTL constructs a high-density, multi-type synthesis pipeline grounded in real-world web trajectories from TaskCraft across 12+ domains. Content extracted via Jina Reader is converted into an entity knowledge network using LightRAG. Multi-hop subgraphs are sampled via bounded-depth BFS centered on target entities. Crucially, SMTL introduces non-degenerate cyclic dependencies (e.g., pairs of $(N+1)$-hop nodes sharing an $N$-hop parent that cross-reference each other), preventing shortcuts. For Deep Search, questions are built via hierarchical, outside-in iterative aggregation with LLM-based obfuscation to enforce multi-hop traversal. For Deep Research, open-ended research queries are derived from the entire subgraph to demand comprehensive cross-source synthesis, filtered via rule-based rejection and multi-attribute LLM-as-a-judge scoring.

**4. End-to-End Two-Stage Post-Training: Constrained Trajectory SFT and Unbiased RLOO Reinforcement Learning**

The training pipeline uses Qwen3-30B-A3B-Instruct as the base backbone. In the SFT phase, Deep Search trajectories are distilled from DeepSeek-V3.2, while open-ended Deep Research trajectories are distilled from GPT-5, filtered under strict constraints ($\le 64\text{K}$ tokens, $\ge 3$ average tool calls per step, and shortest successful path selection). In the RL phase, SMTL adopts REINFORCE Leave-One-Out (RLOO) to secure unbiased advantage estimation over GRPO, paired with a token-level loss and sequence-level importance sampling to neutralize rollout-versus-training log-probability mismatches. Environmental failures (timeouts, network dropouts) are actively screened out, and any tool formatting violation triggers immediate termination with zero reward, stabilizing policy exploration toward compliant and compact search behavior.

## Key Experimental Results

### Main Results
SMTL is evaluated across standard Deep Search benchmarks (pass@1) and open-ended Deep Research Bench RACE (multi-attribute evaluation) against proprietary frontier systems, specialized research workflows, and open-source agentic models.

| Model | Category / Scale | BrowseComp (BC) | GAIA | Xbench-DS | WebWalker (WW) | DR-Bench RACE (Overall) |
|---|---|---|---|---|---|---|
| Claude-4.5-Sonnet | Closed-source | 19.6 | 71.2 | 66.0 | – | 39.9 |
| GPT-5 | Closed-source | 54.9 | 59.4 | – | 73.0 | 46.8 |
| OpenAI DeepResearch | Closed System | 51.5 | 67.4 | 26.6 | – | 47.0 |
| MiroFlow (GPT-5) | Research Workflow | 33.2 | 82.4 | 72.0 | 52.6 | 44.9 |
| WebSailor-32B | 32B Open Agent | 10.5 | 53.2 | 53.3 | 60.5 | 32.4 |
| WebShaper-32B | 32B Open Agent | 9.0 | 52.4 | 54.6 | 51.4 | 34.9 |
| MiroThinker-v1.0-30B | 30B Open Agent | 41.2 | 73.5 | 70.6 | 61.0 | – |
| Tongyi-DeepResearch-30B | 30B Open Agent | 43.4 | 70.9 | 75.0 | 72.2 | 45.7 |
| **SMTL-100 (Ours)** | 30B Open Agent | **43.6** | 74.8 | 80.0 | 74.9 | **45.9** |
| **SMTL-300 (Ours)** | 30B Open Agent | **48.6** | **75.7** | **82.0** | **76.5** | – |

### Ablation Study
On the long-horizon BrowseComp benchmark, interaction efficiency, step budget scaling, and retrieval breadth (Top-$k$) were systematically analyzed.

| Configuration / Model | Avg. Assistant Steps | Avg. Tool Calls / Step | Task Accuracy (BC Acc. %) | Step Reduction vs. MiroThinker |
|---|---|---|---|---|
| MiroThinker-v1.0-30B | 206.0 | 1.0 | 41.2 | Baseline (0.0%) |
| Tongyi-DeepResearch-30B | 75.2 | 1.0 | 43.4 | -63.5% |
| SMTL-100 (Top-5) | 60.4 | 3.5 | 44.6 | **-70.7%** |
| SMTL-300 (Top-5) | 150.7 | 3.7 | 48.6 | -26.8% |
| SMTL-100 (Top-4 Retrieval) | ~60 | 3.5 | 36.6 | — |
| SMTL-100 (Top-8 Retrieval) | ~60 | 3.5 | 41.8 | — |
| SMTL-300 (Top-8 Retrieval) | ~150 | 3.7 | 47.0 | — |
| SMTL-300 (Top-20 Retrieval) | ~150 | 3.7 | 48.6 | — |

### Key Findings
- **Pareto Dominance in Interaction Efficiency**: SMTL-100 achieves 44.6% accuracy on BrowseComp with only 60.4 average steps, slashing interaction steps by 70.7% compared to MiroThinker-v1.0-30B (206.0 steps, 41.2%) and yielding up to a 2.6× reduction in inference latency. Across all budget settings (50–300 steps), SMTL firmly defines the Pareto frontier of accuracy versus step count.
- **Budget Ceiling vs. Premature Failure**: Analyzing step distributions across budgets shows that successful cases converge early regardless of whether the step limit is 100 or 300, whereas failed trajectories cluster directly at the budget ceiling ($y=x$). This indicates that failures stem from exhausted interaction budgets on hard multi-hop queries rather than premature misdirected hallucinations, validating the model's exploratory resilience.
- **Retrieval Breadth as an Efficient Scaling Dimension**: Expanding retrieval Top-$k$ from 4 to 8 induces a steep performance leap (36.6% to 41.8% on SMTL-100), demonstrating that packing higher candidate density into each retrieval action is computationally far more economical than extending sequential reasoning depth.

## Highlights & Insights
- **Parallel Evidence over Sequential Pondering**: SMTL proves that replacing linear CoT rollouts with concurrent subtask retrieval shifts test-time compute to high-yield external evidence gathering, cutting latency without degrading verification accuracy.
- **Plan-Centric Context Resets**: Utilizing an explicit, dynamically updated plan graph as a stateful checkpoint allows shedding conversation bloat under 128K token budgets without needing complex external memory databases.
- **Cross-Regime Subgraph Synthesis**: By infusing knowledge subgraphs with cyclic cross-validation requirements and dual-track question templates, the data pipeline seamlessly bridges factual question answering and long-form research synthesis.

## Limitations & Future Work
- **Reliance on Third-Party Search Throughput**: High-frequency concurrent tool calls require stable, high-concurrency access to search and reader APIs (Serper, Jina); harsh rate limiting or latency spikes can bottleneck execution speed.
- **Restricted Tool Diversity**: The current agent focuses exclusively on web search and page crawling/summarization, lacking integration with code execution sandboxes or multimodal visual layout parsers for complex multi-modal web environments.
- **Future Directions**: Extending concurrent subtask planning to multi-modal document parsing and code-assisted data analysis, alongside adaptive dynamic budget allocation during RLOO exploration.

## Related Work & Insights
- **vs MiroThinker-v1.0 / Tongyi-DeepResearch**: MiroThinker and Tongyi rely on single-tool sequential interactions that accumulate deep reasoning chains; SMTL demonstrates that averaging ~3.5 concurrent calls per step drastically compresses interaction turns and unlocks superior latency-accuracy Pareto curves.
- **vs WebSailor / WebShaper**: Prior synthetic pipelines generate tree-like or easy-to-hard trajectories tailored strictly for single-target QA; SMTL introduces cyclic subgraphs and dual-track question generation to concurrently master open-ended research reports.
- **vs Flash-Searcher**: SMTL builds on the concept of DAG-based concurrent execution, but expands it into an end-to-end post-training regime integrating SFT and unbiased RLOO reinforcement learning across diverse benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐ [Reevaluates compute scaling in search agents; combines parallel execution, plan resets, and topological data synthesis]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 6 deep search and research benchmarks with in-depth step and retrieval ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, structured narrative, and rigorous empirical analysis]
- Value: ⭐⭐⭐⭐⭐ [Delivers a practical, latency-conscious blueprint for deploying long-horizon deep research agents in production]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents.md)
- [\[NeurIPS 2026\] PatternBloom: Empowering Agentic RAG with Externalized RL-Distilled Graph Patterns](https://en.papernotes.org/NeurIPS2026/llm_agent/patternbloom_empowering_agentic_rag_with_externalized_rl_distilled_graph_pattern/)

</div>

<!-- RELATED:END -->
