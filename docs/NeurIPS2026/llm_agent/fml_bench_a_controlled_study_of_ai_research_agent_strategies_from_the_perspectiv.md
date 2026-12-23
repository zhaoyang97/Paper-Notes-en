---
title: "FML-bench: A Controlled Study of AI Research Agent Strategies from the Perspective of Search Dynamics"
description: "FML-bench decouples AI research agent strategies from execution infrastructure across 18 fundamental ML tasks spanning 10 domains, defining 12 process-level behavioral metrics to reveal why greedy search matches tree search and how opportunity density governs exploration."
tags: [AI Research Agent, Search Dynamics, Benchmark, AutoML, NeurIPS 2026]
date: 2026-10-30
content_hash: 4077e106c5717b36
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/fml_bench_a_controlled_study_of_ai_research_agent_strategies_from_the_perspectiv/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/fml_bench_a_controlled_study_of_ai_research_agent_strategies_from_the_perspectiv/) for clean math rendering, diagrams, and cross-venue search.

# FML-bench: A Controlled Study of AI Research Agent Strategies from the Perspective of Search Dynamics

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17373](https://arxiv.org/abs/2605.17373)  
**Code**: [https://github.com/qrzou/FML-bench](https://github.com/qrzou/FML-bench)  
**Area**: LLM Agent  
**Keywords**: AI research agents, search dynamics, benchmark, greedy hill-climbing, process-level diagnostics  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/fml_bench_a_controlled_study_of_ai_research_agent_strategies_from_the_perspectiv/](https://en.papernotes.org/NeurIPS2026/llm_agent/fml_bench_a_controlled_study_of_ai_research_agent_strategies_from_the_perspectiv/)  

## TL;DR
FML-bench introduces an 18-task benchmark spanning 10 ML domains that decouples agent search strategies from execution infrastructure and tracks 12 process-level behavioral metrics, revealing that strategy complexity does not guarantee performance, greedy search suits opportunity-dense tasks while multi-branch exploration suits opportunity-sparse ones, and validating an adaptive switching agent that outperforms both.

## Background & Motivation
Autonomous AI research agents powered by large language models have rapidly emerged as a promising paradigm to automate the iterative scientific loop of hypothesis generation, algorithmic modification, and empirical experimentation. Existing approaches span an increasingly broad spectrum of search topologies: from single-incumbent greedy hill-climbing (Autoresearch) and parallel linear execution chains (The AI Scientist v1) to best-first tree search (The AI Scientist v2), solution-space search with leaf repair (AIDE), UCT-based Monte Carlo Tree Search (AIRA), and island-model evolutionary optimization (OpenEvolve). Yet despite a steady proliferation of complex heuristics and memory modules, controlled empirical comparisons remain scarce, leaving a fundamental question unanswered: which dimensions of agent strategy actually determine research outcomes?

Investigating this question is severely hindered by two structural obstacles in current evaluations. First, agent strategy is deeply entangled with execution infrastructure. Existing agents typically ship with proprietary code-editing scaffolds (such as Aider or plan_and_code), custom execution environments, and differing validation protocols, making it impossible to determine whether an agent's empirical advantage stems from its search topology or merely from superior compiler retry loops and editing wrappers. Second, existing benchmarks largely report only scalar end-of-run test scores. This scalar compression discards the entire research trajectory, hiding process-level exploration dynamics such as code-space dispersion, early convergence rates, directional concentration, and mechanical failure modes.

To overcome these limitations, the research community needs an evaluation platform that rigorously standardizes execution infrastructure while instrumenting multi-dimensional behavioral diagnostics across the search trajectory. **Core idea: by constructing FML-bench—an 18-task benchmark across 10 fundamental ML domains that decouples search strategies from execution infrastructure and tracks 12 process-level metrics—the paper provides the first systematic search-dynamics analysis revealing how strategy complexity and improvement opportunity density govern agent performance.**

## Method

### Overall Architecture
The FML-bench framework separates the experimental loop into two distinct layers: an agent-governed search strategy layer and a framework-standardized execution infrastructure layer. Each iteration begins with a fixed task specification containing baseline metrics and editable files; the agent's strategy module determines only "what to try next" by emitting a code modification instruction or selecting an existing branch. The framework then executes the modification using a shared lightweight code editor, runs the task's validation suite within an isolated GPU sandbox, formats the resulting scalar metrics, and embeds the code state into a structural data-flow representation via GraphCodeBERT. Throughout the 100-step search budget, the agent only observes validation feedback, with the best-validated codebase evaluated on a strictly held-out test split at the conclusion of the run.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Specification & Baseline Codebase"] --> B["Agent Search Strategy<br/>Generate hypothesis & select next branch"]
    B --> C["Shared Execution Infrastructure<br/>Unified code editor + GPU sandbox execution"]
    C --> D["Process-Level Trajectory Diagnostics<br/>Compute 12 behavioral metrics & opportunity density"]
    D -->|Budget remaining < 100 steps| B
    D -->|Budget exhausted| E["Held-Out Test Evaluation<br/>Evaluate best-validated codebase on unseen test split"]
```

### Key Designs

**1. Strategy and Infrastructure Decoupling: Controlled Evaluation Without Editing Confounds**

Prior agent benchmarks conflate algorithmic search decisions with proprietary editing capabilities and auxiliary subsystems. FML-bench establishes a strict three-layer separation:
- Layer 1 preserves the agent's core search strategy (search topology, node selection heuristics, acceptance rules, and internal prompt/journal representations).
- Layer 2 provides a fully standardized execution infrastructure: a thin, single-LLM-call code editor with identical prompting and safety constraints, a unified step definition where exactly one validation execution counts as one budget step, strict validation/test separation, and a uniform metric formatting display that prevents information leakage.
- Layer 3 uniformly strips away orthogonal auxiliary subsystems—including automated LaTeX paper generation, multi-agent peer review, external literature retrieval APIs, vision-language plot analysis, and multi-seed averaging within a step.

By enforcing identical editing power, runtime environments, and compute budgets across all agents, any observed performance gap is attributable strictly to the agent's search algorithm.

**2. GraphCodeBERT Process-Level Dynamics Suite: Multi-Dimensional Trajectory Metrics**

To diagnose how agents navigate code space, FML-bench defines twelve scalar process metrics across five dimensions. Crucially, the exploration geometry metrics operate on GraphCodeBERT embeddings ($\mathbf{e}_t$) derived from the program's data-flow graph and variable-dependency structure, ensuring that measurements capture algorithmic shifts rather than superficial variable renamings. Let $\bar{\mathbf{e}}$ denote the trajectory centroid, $\mathbf{e}_{\text{base}}$ the baseline embedding, and $\{\lambda_i\}$ the eigenvalues of the centered embedding covariance matrix:
- Exploration Spread ($D_{\text{spread}} = \frac{1}{n} \sum_{t=1}^n \|\mathbf{e}_t - \bar{\mathbf{e}}\|_2$): measures the average within-trajectory dispersion around the centroid.
- Exploration Reach ($D_{\text{reach}} = \max_{t \in \{1,\dots,n\}} \|\mathbf{e}_t - \mathbf{e}_{\text{base}}\|_2$): records the farthest structural distance the trajectory achieves from the starting baseline.
- Exploration Uniqueness ($U = \frac{\#\text{clusters}(\{\mathbf{e}_t\})}{n}$): computes the ratio of distinct solution families via cosine agglomerative clustering.
- Effective Dimension ($D_{\text{eff}} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}$): computes the participation ratio; low values ($\approx 1$) indicate search concentrated along a few principal directions, whereas high values reflect isotropic scattering.

These are paired with efficiency metrics (AUC-over-steps, first-improvement step, late-gain fraction), reliability metrics (valid step ratio), generalization metrics (val-test gap), and cost metrics (token count, wall-clock time).

**3. Opportunity Density and AdaptiveSearch: Online Stagnation Detection and Strategy Switching**

The paper hypothesizes that search strategy efficacy depends fundamentally on the task's improvement opportunity structure. The opportunity density is formulated as the ratio of cumulative metric gains to structural distance traversed:

$$\phi_{\text{opp}} = \frac{\sum_{k \in \mathcal{P}} \mathrm{imp}_k}{\sum_{k \in \mathcal{P}} (d_k / d_{\max})}, \quad \mathcal{P} = \{k: \mathrm{imp}_k > 0\}$$

On opportunity-dense tasks, small modifications frequently produce gains, enabling greedy hill-climbing to exploit local gradients rapidly without spending budget on speculative frontiers. On opportunity-sparse tasks, local edits stall on plateaus, requiring multi-branch tree or evolutionary exploration to break through. Based on this insight, the authors introduce AdaptiveSearch:
- Phase 1 executes greedy hill-climbing as an online probe, maintaining an incumbent and tracking the slope of the best-so-far validation curve over a sliding window $W=50$:

$$\mathrm{slope}_W[k] = \frac{\mathrm{curve}[k-1] - \mathrm{curve}[k-1-W]}{W} \le 0.0005$$

- Irreversible Switching: upon detecting slope stagnation below threshold $\varepsilon = 0.0005$, the agent enters Phase 2, branching into $N \in \{1, 2, 3\}$ independent exploration frontiers seeded from the top-$N$ historical candidates.
- Search Guidance: inside Phase 2, the agent continuously diagnoses branch-local $D_{\text{reach}}$ and $D_{\text{eff}}$ to detect shallow stagnation (demanding deeper algorithmic intervention) or divergent stagnation (demanding consolidation around the most promising direction).

## Key Experimental Results

### Main Results
All evaluations were conducted with GPT-5.4 as the underlying backbone LLM across 18 tasks and 10 ML domains, running 3 independent trials per agent under a strict 100-step budget (324 total runs). The normalized test improvement is defined as $\hat{p} = \max(0, (p_{\text{agent}} - p_{\text{baseline}}) / |p_{\text{best}} - p_{\text{worst}}|)$.

| Agent | Search Topology | Mean Norm. Test Impr. | Pairwise Win-Rate (%) | Dense-Opp Tasks Mean | Sparse-Opp Tasks Mean |
|---|---|---|---|---|---|
| **AdaptiveSearch (Ours)** | Adaptive probe & switch | **0.208** | **58.6%** | 0.345 | **0.071** |
| **TAS v2** | 4-stage BFTS + journal | 0.193 | 56.2% | 0.318 | 0.067 |
| **Autoresearch** | Single-incumbent greedy | 0.192 | 56.2% | **0.349** | 0.035 |
| **AIDE** | Tree search + leaf repair | 0.178 | 49.4% | 0.301 | 0.055 |
| **OpenEvolve** | Island MAP-Elites evolution | 0.151 | 52.8% | 0.240 | 0.062 |
| **TAS v1** | Parallel linear chains | 0.132 | 40.4% | 0.223 | 0.041 |
| **AIRA** | UCT-MCTS tree search | 0.132 | 28.4% | 0.229 | 0.035 |

### Process Metric Correlation Analysis
Pooled Spearman rank correlations ($\rho$) between the 12 process-level metrics and final normalized test improvement across all 324 runs reveal which behavioral factors actually predict success:

| Dimension | Metric | Spearman $\rho$ | $p$-value | Behavioral Insight & Mechanism |
|---|---|---|---|---|
| **Efficiency** | AUC-over-steps | **+0.784** | $< 10^{-15}$ | Strongest single predictor; rapid early gains maintained over time drive top outcomes. |
| **Efficiency** | First-improvement step | **-0.291** | $< 10^{-6}$ | Significant negative correlation; breaking baseline performance early is critical. |
| **Exploration** | Effective dimension ($D_{\text{eff}}$) | **-0.140** | 0.011 | Significant negative correlation; scattered isotropic exploration wastes budget. |
| **Exploration** | Exploration Reach ($D_{\text{reach}}$) | **+0.115** | 0.039 | Significant positive correlation; reaching structurally distant code solutions pays off. |
| **Exploration** | Exploration Uniqueness ($U$) | +0.012 | 0.823 | **No correlation**; producing superficial cluster diversity does not enhance performance. |
| **Cost** | Token cost (total tokens) | -0.005 | 0.935 | **No correlation**; burning higher inference token volume yields no empirical gain. |

### Key Findings
- **Strategy complexity does not determine performance**: The highly sophisticated 4-stage best-first tree search with journal memory (TAS v2, 0.193) virtually ties the simplest greedy hill-climber (Autoresearch, 0.192), while theoretically grounded UCT-MCTS (AIRA) finishes last (0.132), demonstrating that architectural complexity is not a proxy for performance.
- **Extreme polarization of greedy search**: Autoresearch displays the highest cross-task variance (std 0.243), ranking either 1st or 6th on 10 out of 18 tasks. It dominates dense-opportunity tasks (mean 0.349) but collapses on sparse-opportunity tasks (mean 0.035, dropping to 6th place).
- **Effective exploration is far-and-focused, not wide-and-scattered**: TAS v1 achieves high Reach but scatters along many directions (high $D_{\text{eff}}$), resulting in low AUC and poor final gains. OpenEvolve achieves the highest solution uniqueness ($U=0.0796$) but remains trapped near the baseline ($D_{\text{reach}}=42.39$), demonstrating that diversity without reach fails to find breakthroughs.

## Highlights & Insights
- **Standardized Infrastructure Paradigm**: By isolating code editing and execution from search logic, FML-bench eliminates evaluation artifacts where benchmark results merely reflect differences in underlying editing tools.
- **Data-Flow Structural Diagnostics**: Utilizing GraphCodeBERT embeddings transforms black-box agent trajectories into quantifiable geometric properties ($D_{\text{reach}}$, $D_{\text{eff}}$) that diagnose why certain exploration styles fail.
- **Online Adaptive Search Feasibility**: Demonstrates that an agent can monitor its own validation trajectory slope to switch from greedy exploitation to multi-branch exploration without requiring any prior knowledge of task difficulty.

## Limitations & Future Work
- **Omission of Auxiliary Components**: Stripping out literature retrieval, automatic reviewing, and VLM plot analysis guarantees a controlled test of search topology, but may underestimate the end-to-end capabilities of agents natively designed around multi-modal or retrieval feedback.
- **Fixed 100-Step Budget Constraint**: Heavyweight tree-search and evolutionary algorithms that rely on long-horizon posterior updates may suffer relative to fast-starting greedy heuristics under a bounded 100-step horizon.
- **Future Directions**: Developing fine-grained dynamic branching criteria conditioned on real-time $D_{\text{eff}}$ geometry and extending controlled evaluation to multi-agent collaborative workflows.

## Related Work & Insights
- **vs MLE-bench / DSBench**: MLE-bench and DSBench focus on Kaggle competitions and data science pipelines where agents utilize bespoke execution scaffolds; FML-bench addresses fundamental ML research across 10 academic domains under controlled, uniform infrastructure.
- **vs The AI Scientist / AIDE / Autoresearch**: Rather than benchmarking individual agents in isolation, FML-bench places these paradigms on an equal footing, categorizes their behavior across dense and sparse improvement landscapes, and inspires hybrid adaptive search designs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First controlled benchmark decoupling agent search dynamics from execution infrastructure, introducing 12 process-level behavioral metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 agent topologies, 18 tasks, and 324 full-budget runs, validated with a novel adaptive agent.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous mathematical definitions, and detailed empirical breakdowns.
- Value: ⭐⭐⭐⭐⭐ Highly actionable insights for the design of next-generation autonomous AI research agents and automated discovery frameworks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[ICLR 2026\] EXP-Bench: Can AI Conduct AI Research Experiments?](../../ICLR2026/llm_agent/exp-bench_can_ai_conduct_ai_research_experiments.md)
- [\[NeurIPS 2026\] Intern-Atlas: A Methodological Evolution Graph as Research Infrastructure for AI Scientists](intern_atlas_a_methodological_evolution_graph_as_research_infrastructure_for_ai.md)
- [\[NeurIPS 2026\] From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_intent_to_evidence_a_categorical_approach_for_structural_evaluation_of_deep/)
- [\[NeurIPS 2026\] AIRA 2: Overcoming Bottlenecks in AI Research Agents](aira_2_overcoming_bottlenecks_in_ai_research_agents.md)

</div>

<!-- RELATED:END -->
