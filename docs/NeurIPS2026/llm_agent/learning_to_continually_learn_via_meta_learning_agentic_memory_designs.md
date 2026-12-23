---
title: >-
  [Paper Note] Learning to Continually Learn via Meta-Learning Agentic Memory Designs
description: >-
  [NeurIPS 2026][LLM Agent][Continual Learning] ALMA meta-learns domain-specialized agentic memory designs in executable code via open-ended exploration, consistently outperforming human-crafted memory baselines across sequential decision-making domains.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Continual Learning
  - Agentic Memory
  - Meta-Learning
date: 2026-10-30
content_hash: 841f4d412d79b1fe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta_learning_agentic_memory_designs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta_learning_agentic_memory_designs/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Continually Learn via Meta-Learning Agentic Memory Designs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.07755](https://arxiv.org/abs/2602.07755)  
**Code**: [https://github.com/zksha/alma.git](https://github.com/zksha/alma.git)  
**Area**: LLM Agent  
**Keywords**: continual learning, agentic memory, meta-learning, open-ended exploration, sequential decision-making  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta_learning_agentic_memory_designs/](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta_learning_agentic_memory_designs/)  

## TL;DR
ALMA introduces an open-ended meta-learning framework that searches over executable code to automatically evolve domain-specialized agentic memory designs and retrieval-update mechanisms, outperforming state-of-the-art human-crafted memory systems across diverse sequential decision-making benchmarks.

## Background & Motivation
The inherent statelessness of foundation models during inference severely bottlenecks agentic systems' ability to continually learn and adapt over long horizons. When facing complex, continuous sequential interaction tasks, agents without memory must repeatedly solve problems from scratch, failing to accumulate successful strategies or avoid recurring pitfalls. To overcome this limitation, agentic architectures commonly incorporate external memory modules (such as Trajectory Retrieval, ReasoningBank, Dynamic Cheatsheet, and G-Memory) to store, retrieve, and reuse past trajectory experiences at test time.

However, existing agentic memory systems remain almost exclusively handcrafted by human experts. Every architectural facet—ranging from internal storage formats (vector databases, graph topologies, or flat cheatsheets) to information extraction granularity, retrieval heuristics, and dynamic update protocols—is manually engineered. Because distinct real-world domains impose vastly different memory requirements (e.g., household physical interactions require precise spatial layouts and object affordances, whereas strategic reasoning puzzles require abstract state transitions and rule-manipulation strategies), researchers must laboriously tailor customized memory schemas for each domain. This manual design paradigm is not only labor-intensive but also fundamentally constrained by human cognitive intuition, making it hard to find optimal memory topologies and information flows for dynamic, non-stationary environments.

Following the recurring trend in machine learning where handcrafted components are superseded by learned ones (e.g., NAS, Meta-RL, and AutoML), this paper investigates whether agentic systems can "learn to continually learn" by automating memory architecture design. **Core idea: define the memory search space as Turing-complete executable Python code, employ a Meta Agent to conduct open-ended exploration over an evolving memory archive using stratified evaluation logs and success rates, and discover domain-specialized external memory designs through a self-reflective "sample-plan-code-debug-evaluate" loop.**

## Method

### Overall Architecture
The ALMA framework comprises three primary components: a Meta Agent, an evolving Memory Design Archive ($\mathcal{A}_l$), and a decoupled two-phase evaluation protocol. Rather than fine-tuning existing human-designed memory baselines, ALMA discovers memory designs from scratch starting from an empty abstract template.

The overall operational pipeline proceeds through four stages: First, candidate base designs are sampled from the archive via a weighted sampling strategy that balances historical performance against visitation counts. Second, the Meta Agent analyzes the sampled memory source code, stratified execution logs, and performance scores to formulate an architectural improvement plan. Third, the Meta Agent implements the complete executable Python code, refining syntax and runtime errors through an interactive debugging loop (up to 3 retries in a sandbox environment). Finally, the candidate memory design undergoes rigorous evaluation across a memory-free collection phase and a deployment phase, after which its performance metrics and representative interaction logs are added back to the archive to guide subsequent iterations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initialize Memory Archive<br/>Empty template and abstract classes"] --> B["Weighted Archive Sampling<br/>Balancing fitness score and visit penalty"]
    B --> C["Meta Agent Planning and Code Generation<br/>Reflecting on trajectory logs to design new architectures"]
    C --> D["Sandbox Trial Run and Self-Reflection Debugging<br/>Catching runtime errors with up to 3 repair attempts"]
    D --> E["Two-Phase Memory Evaluation<br/>Memory-free collection phase + deployment evaluation"]
    E --> F["Archive Update with Evaluation Logs<br/>Updating visitation counts and expanding candidate pool"]
    F -->|Budget remaining| B
    F -->|Search converged| G["Output Optimal Learned Memory Design"]
```

### Key Designs

**1. Code-based search space and Turing-complete abstraction: eliminating human architectural constraints**
Traditional automated search methods are typically confined to fixed hyperparameter configurations or predefined operation pools. In contrast, ALMA treats executable Python code as the search space, theoretically covering any computable memory structure due to Turing completeness. To avoid unconstrained code generation while preserving expressivity, ALMA introduces a lightweight object-oriented abstraction consisting of `MemoStructure` and `Sub_memo_layer`. Each concrete layer subclasses `Sub_memo_layer`, encapsulating its own database engine (such as Chroma vector stores, NetworkX graphs, or JSON states) and custom `update()` / `retrieve()` methods. The overarching `MemoStructure` exposes two global interfaces: `general_update(recorder)` and `general_retrieve(recorder)`, orchestrating inter-module execution order and data flow. This abstraction empowers the Meta Agent to synthesize sophisticated composite pipelines, including ASCII map parsers, local directional topology analyzers, semantic similarity indices, action oscillation suppressors, and lesson distillers.

**2. Exploration-exploitation balanced archive sampling: preventing premature convergence**
The success of open-ended exploration hinges on preserving intermediate "stepping stones" that may not immediately deliver peak performance. Greedy selection of top-performing candidates leads to rapid loss of diversity and local optima. ALMA maintains an archive $\mathcal{A}_l$ recording each candidate memory design $\mathcal{M}_i$, its historical task performance $f_{\mathcal{M}_i}$, stratified evaluation trajectories $\mathcal{S}_{\mathcal{M}_i}$, and visitation count $t_{\mathcal{M}_i}$. During sampling, ALMA first computes a baseline-subtracted relative gain mapped through a sigmoid function:
$$\hat{f}_{\mathcal{M}_i} = \sigma\left(f_{\mathcal{M}_i} - f_0\right) = \frac{1}{1 + \exp\left(-\lambda (f_{\mathcal{M}_i} - f_0)\right)}$$
A logarithmic visitation penalty is then subtracted to produce a final selection score $J_i = \hat{f}_{\mathcal{M}_i} - \alpha \log(1 + t_{\mathcal{M}_i})$. A temperature-controlled softmax distribution over $J_i$ determines sampling probabilities without replacement:
$$p_i = \frac{\exp\left(\left(J_i - \max_j J_j\right)/T\right)}{\sum_{k=1}^{|\mathcal{A}_l|} \exp\left(\left(J_k - \max_j J_j\right)/T\right)}$$
This mechanism guarantees that moderately performing designs carrying crucial structural primitives (such as spatial coordinate normalizations or property validators) retain non-zero sampling odds, allowing them to serve as foundations for later performance breakthroughs.

**3. "Plan-implement-debug" Meta Agent evolution loop: ensuring syntactic and logical robustness**
Upon sampling a base design $\mathcal{M}_{\text{base}}$, the Meta Agent (powered by GPT-5) executes an iterative refinement workflow. The Planner inspects stratified failure and success trajectories $\mathcal{S}_{\mathcal{M}_{\text{base}}}$ to pinpoint behavioral bottlenecks (e.g., obstacle collisions, misaligned query embeddings, or bloated context prompts) and outlines concrete code modifications. The Implementor then generates complete Python class implementations, leveraging provided lightweight foundation model utilities (such as GPT-4o-mini and text-embedding-3-small). If execution errors occur during an initial 5-task trial run, the Debugger analyzes traceback messages and revises the code across up to 3 self-healing iterations. This closed loop ensures that all candidate memory designs entering the full evaluation phase are syntactically valid and runtime-stable.

**4. Decoupled two-phase evaluation and cross-model transferability: isolating genuine memory benefits**
To evaluate memory designs independently of policy model confounds, ALMA adopts a decoupled evaluation protocol. During the Memory Collection Phase, the base agent executes tasks on a collection set $\mathcal{G}_{\text{collection}}$ without memory access. The resulting interaction logs and ground-truth feedback are fed into the candidate design's `general_update` to construct a static memory database $D_N$. Because these trajectories are identical across all candidate evaluations, memory construction costs and data quality remain completely fair and unbiased. In the Deployment Phase, the agent leverages `general_retrieve` on $D_N$ to solve tasks on $\mathcal{G}_{\text{deployment}}$ in static mode. To test architectural robustness and cross-model generalizability, ALMA evaluates discovered memory modules not only on the training model (GPT-5-nano) but also via zero-shot transfer onto a significantly stronger agent policy (GPT-5-mini).

### A Worked Example
The optimal memory design discovered for the MiniHack dungeon navigation domain illustrates how raw environment observations are parsed, indexed, and retrieved:
1. **Raw observation parsing**: At step 0, the agent receives ASCII grid lines, vital statistics, and language descriptions (e.g., `You are a chaotic female human Monk`, with closed doors and stairs down).
2. **Structural entity extraction**: `TaskSchemaLayer` extracts canonical entities (`['door', 'stairs_down']`), the hero's position `(x=12, y=5)`, and an 8-neighbor adjacency mask (e.g., `N:., E:stone, S:stone, W:.`).
3. **BFS heuristic routing**: An internal breadth-first search module traverses passable corridor tiles within a radius of 5 steps toward target stairs (`>`), producing an immediate movement hint (`suggested_first_moves: ['north']`).
4. **Composite knowledge query construction**: The schema assembles a deterministic task signature `minihack:sha1_hash` alongside a dense contextual query string (incorporating role, inventory, and hazard warnings) to execute a top-12 similarity search in a Chroma vector store.
5. **Actionable lesson distillation**: A lightweight agent summarizes the retrieved past cases, discarding generic stubs to yield two concise, high-priority guidelines (e.g., "Avoid trap tiles `^`; search before turning in dead ends"), injecting a tight summary under 200 characters into the action policy's prompt.

## Key Experimental Results

### Main Results
Evaluated across four distinct sequential decision-making benchmarks, ALMA's discovered memory designs were compared against four competitive human-designed baselines (Trajectory Retrieval, ReasoningBank, Dynamic Cheatsheet, and G-Memory). All results report mean $\pm$ standard error (%) across three independent deployment runs.

| Memory Design | ALFWorld | TextWorld | Baba Is AI | MiniHack | Overall Avg. | Gain vs No Memory |
|---|---|---|---|---|---|---|
| **GPT-5-nano (In-Domain)** | | | | | | |
| No Memory | 2.9 ± 0.8 | 5.4 ± 1.0 | 9.5 ± 2.4 | 6.7 ± 1.7 | 6.1% | +0.0% |
| Trajectory Retrieval | 5.2 ± 1.9 | 2.7 ± 0.9 | 19.0 ± 6.3 | 7.5 ± 1.4 | 8.6% | +2.5% |
| ReasoningBank | 5.2 ± 1.3 | 5.3 ± 0.8 | 9.5 ± 2.4 | 9.8 ± 1.7 | 7.5% | +1.4% |
| Dynamic Cheatsheet | 5.7 ± 0.8 | 4.3 ± 1.0 | 9.5 ± 4.8 | 9.2 ± 0.8 | 7.2% | +1.1% |
| G-Memory | 7.6 ± 0.5 | 2.1 ± 0.8 | 14.3 ± 4.1 | 6.8 ± 2.3 | 7.7% | +1.6% |
| **ALMA (Ours)** | **12.4 ± 0.5** | **6.2 ± 1.7** | **19.0 ± 2.4** | **11.7 ± 2.2** | **12.3%** | **+6.2%** |
| **GPT-5-mini (Transferred)** | | | | | | |
| No Memory | 67.6 ± 1.0 | 60.5 ± 4.4 | 21.4 ± 0.0 | 15.0 ± 1.4 | 41.1% | +0.0% |
| Trajectory Retrieval | 80.0 ± 1.4 | 67.0 ± 1.3 | 30.9 ± 2.4 | 16.7 ± 0.8 | 48.6% | +7.5% |
| ReasoningBank | 67.1 ± 2.9 | 56.1 ± 3.4 | 21.4 ± 4.1 | 15.8 ± 3.0 | 40.1% | -1.0% |
| Dynamic Cheatsheet | 78.6 ± 3.3 | 57.8 ± 7.9 | 38.0 ± 6.3 | 11.7 ± 3.3 | 46.5% | +5.4% |
| G-Memory | 74.8 ± 0.5 | 68.8 ± 4.7 | 26.2 ± 6.3 | 14.2 ± 2.2 | 46.0% | +4.9% |
| **ALMA (Ours)** | **87.1 ± 1.4** | **75.0 ± 2.3** | **33.3 ± 2.4** | **20.0 ± 2.9** | **53.9%** | **+12.8%** |

### Ablation Study
To assess the effectiveness of open-ended exploration against standard greedy optimization (which selects only the highest-performing candidate at each iteration), ALMA was compared on ALFWorld under an identical exploration budget (43 total candidate designs):

| Search Strategy | GPT-5-nano Success Rate (%) | GPT-5-mini Transferred Success Rate (%) | Note |
|---|---|---|---|
| Greedy Search | 11.9 ± 0.5 | 77.1 ± 0.8 | Trapped in local optima; exploits narrow variants of early winners |
| **Open-Ended Exploration (ALMA)** | **12.4 ± 0.5** | **87.1 ± 1.4** | Balances performance and novelty; +10.0% higher transfer gain on stronger LLM |

### Key Findings
- **Open-ended exploration uncovers critical stepping stones**: In complex environments like Baba Is AI, archive lineage trees show that intermediate primitives (such as spatial coordinate canonicalization) did not immediately boost task success rates. Greedy search discarded these variants, whereas ALMA preserved them, eventually synthesizing game-winning strategy-switching mechanisms when combined with later modules.
- **Strong positive cross-model transferability**: Memory architectures meta-learned on the compact GPT-5-nano transferred seamlessly to GPT-5-mini, achieving an average success rate boost of +12.8% (from 41.1% to 53.9%), more than double the improvement observed on the smaller model (+6.2%). More capable foundation models utilize the structured external memories far more effectively.
- **Robust adaptation under task distribution shifts**: When trained on ALFWorld `valid_seen` (70 tasks) and evaluated on `valid_unseen` under dynamic update mode, ALMA achieved an 84.1% success rate, significantly surpassing all manual baselines and proving that its learned update rules adapt effectively to novel environments.
- **Superior cost and token efficiency**: Across all benchmarks, the end-to-end foundation model compute cost required to build and query ALMA's memory was only $0.09, while retrieved context token lengths remained compact, demonstrating that ALMA achieves higher performance without context bloating.

## Highlights & Insights
- **Shifting memory design from manual heuristics to executable code evolution**: Moving beyond rigid graphs and raw trajectory dumps, ALMA enables agents to invent custom database schemas, topological hash signatures, and algorithmic heuristics (such as BFS) directly within Python code.
- **Stepping-stone preservation via visitation-penalized sampling**: Incorporating visitation counts into fitness-proportionate selection resolves the multi-modal search problem in code generation, maintaining search diversity and preventing premature collapse into greedy local optima.
- **Domain-adaptive memory specialization**: ALMA automatically tailored its structures to task demands: fine-grained object and room topology graphs emerged for embodied manipulation (ALFWorld/TextWorld), whereas abstract rule libraries and dead-end avoidance heuristics emerged for strategic puzzles (Baba Is AI/MiniHack).

## Limitations & Future Work
- **Offline search budget overhead**: The exploration phase required 11 meta-learning steps (exploring 43 candidates) with multiple environment rollouts, incurring noticeable API compute costs. Extending ALMA to online, real-time continuous memory self-modification remains an open challenge.
- **Sandbox security and code verification**: Executing agent-generated code dynamically necessitates strict sandbox confinement and human oversight to prevent potential prompt injection or unsafe operations before widespread production deployment.
- **Decoupling from parametric model updates**: ALMA currently optimizes external token-level memory. Co-evolving code-based external memories with parameter-efficient model updates (e.g., continual LoRA adaptation) is a promising avenue toward lifelong learning agents.

## Related Work & Insights
- **vs Trajectory Retrieval / Dynamic Cheatsheet**: Raw trajectory retrieval causes extreme context bloat, while monolithic cheatsheets lose task-specific nuances; ALMA automatically synthesizes modular indexing and selective distillation tailored to each domain.
- **vs ReasoningBank / G-Memory**: While ReasoningBank and G-Memory introduce task-level schemas and 3-tier graphs, their topologies and update rules are human-specified and rigid (causing negative transfer on TextWorld, where G-Memory drops to 2.1%); ALMA dynamically searches for the optimal database schema and retrieval workflow for each domain.
- **vs ADAS / DGM (Automated Agent Design)**: Prior agentic architecture search works optimize single-turn prompting or one-shot problem solving; ALMA is the first framework to direct open-ended code evolution toward test-time memory architectures and lifelong continual learning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering work that formulates agentic memory design as an open-ended meta-learning search over executable code space.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 challenging benchmarks with cross-model zero-shot transfer, distribution shift tests, and ablation against greedy search.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, clear mathematical formulation of archive sampling, and fully transparent open-source implementation.
- Value: ⭐⭐⭐⭐⭐ Provides a viable path toward addressing foundation model statelessness and building self-improving, lifelong continual learning agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning Agentic Policy from Action Guidance](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_agentic_policy_from_action_guidance/)
- [\[NeurIPS 2026\] Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents](auto_dreamer_learning_offline_memory_consolidation_for_language_agents.md)
- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
