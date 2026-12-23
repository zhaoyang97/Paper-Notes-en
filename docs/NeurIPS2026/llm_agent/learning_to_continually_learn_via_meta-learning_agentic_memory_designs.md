---
title: >-
  [Paper Note] Learning to Continually Learn via Meta-learning Agentic Memory Designs
description: >-
  [NeurIPS 2026][LLM Agent][Agentic Memory] ALMA introduces an open-ended meta-learning framework over executable code to automatically evolve domain-specialized agentic memory systems that outperform manual designs across sequential decision benchmarks.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agentic Memory
  - Continual Learning
  - Meta-Learning
date: 2026-11-30
content_hash: 588cbf3b2f5b6cae
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Continually Learn via Meta-learning Agentic Memory Designs

**Conference**: NeurIPS 2026  
**arXiv**: [2602.07755](https://arxiv.org/abs/2602.07755)  
**Code**: [https://github.com/zksha/alma](https://github.com/zksha/alma)  
**Area**: LLM Agent  
**Keywords**: Agentic Memory, Continual Learning, Meta-Learning, Open-ended Exploration, Automated Architecture Design  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_to_continually_learn_via_meta-learning_agentic_memory_designs/)  

## TL;DR
ALMA introduces an open-ended meta-learning framework over an executable Python code search space, allowing a Meta Agent to automatically discover domain-specialized agentic memory architectures that consistently outperform handcrafted baselines on sequential decision-making benchmarks.

## Background & Motivation
Autonomous agentic systems powered by Foundation Models (FMs) have demonstrated impressive decision-making and planning capabilities across interactive domains. However, standard foundation models remain fundamentally stateless during inference. When confronted with long-horizon sequential environments or non-stationary task streams, agents cannot naturally accumulate knowledge or adapt model parameters on the fly, forcing them to solve each episode tabula rasa and preventing true test-time lifelong learning. To alleviate this bottleneck, external memory modules are widely integrated into agent systems to store, organize, and retrieve historical trajectories and insights.

Despite widespread use, existing agent memory architectures remain almost exclusively handcrafted by human researchers. Different operational domains exhibit starkly divergent memory requirements: conversational agents prioritize user profiles and behavioral preferences, embodied manipulation agents must track spatial relations and container affordances, while strategic puzzle and rogue-like navigation agents require abstract rule decoupling, procedural skill banks, and obstacle avoidance heuristics. Manually designing bespoke database schemas, update algorithms, and retrieval pipelines for every target domain is labor-intensive and prone to human cognitive blind spots.

Historically in machine learning, human-engineered heuristics—from handcrafted computer vision features to manual hyperparameter tuning and neural architecture design—are systematically superseded by automated learning algorithms. Following the "learning to learn" paradigm, this work investigates whether agentic systems can learn to continually learn by automating the creation of their memory modules. **Core idea: formulate the memory search space as Turing-complete executable Python code, and leverage a Meta Agent guided by open-ended archive exploration to autonomously discover domain-specialized memory architectures that surpass human-crafted designs.**

## Method

### Overall Architecture
ALMA (Automated meta-Learning of Memory designs for Agentic systems) operates as an iterative evolutionary loop over an expanding Memory Design Archive. In each meta-learning iteration, a Meta Agent samples previously explored memory designs using a non-greedy, score-and-visitation-balanced sampling policy. The Meta Agent analyzes execution logs and failure trajectories from the sampled candidates, formulates structured improvement plans, and implements new candidate memory modules in Python code. Each newly programmed memory design undergoes self-reflective sandbox trial runs for syntax and runtime error debugging before being evaluated on a standardized baseline agent in two distinct operational phases. The resulting performance scores, execution costs, and stratified log samples are archived to guide future evolutionary steps.

The end-to-end framework and data flow are illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Memory Design Archive<br/>historical code + logs + visit counts"] --> B["Archive Sampling Mechanism<br/>balances performance gain & visit penalty"]
    B --> C["Meta Planning & Implementation<br/>Meta Agent reflects & writes Python code"]
    C --> D["Reflective Debugging & Trial Run<br/>sandboxed execution with up to 3 retries"]
    subgraph E["Two-Phase Continual Learning Evaluation"]
        direction TB
        E1["Memory Collection Phase<br/>memory-free rollouts update database via general_update"] --> E2["Deployment Phase<br/>inject retrieved context via general_retrieve & score success"]
    end
    D --> E
    E --> F["Archive Update & Stratified Logging<br/>record scores, cost, & failure trajectories"]
    F --> A
```

### Key Designs

**1. Code-based Memory Abstraction Interface: unconstrained topology and retrieval pipelines**

To escape the rigidity of fixed hyperparameter spaces without descending into unstructured syntax chaos, ALMA formalizes memory systems using two Python abstract classes: `Sub_memo_layer` and `MemoStructure`. Each `Sub_memo_layer` defines its own `update()` and `retrieve()` logic and optionally manages private databases (such as Chroma vector stores or NetworkX topological knowledge graphs). `MemoStructure` orchestrates overall coordination via `general_update()` and `general_retrieve()`. By operating directly over Turing-complete Python code, the Meta Agent can spontaneously synthesize complex multi-tier graph networks, symbolic rule verifiers, oscillation-detection heuristics, and dynamic action-masking pipelines.

**2. Open-ended Archive Sampling: escaping local optima and nurturing stepping stones**

Greedy optimization in complex code spaces rapidly stagnates in local optima. ALMA adopts a principled probabilistic sampling mechanism inspired by quality-diversity and novelty-seeking exploration algorithms. For any candidate design $\mathcal{M}_i$ in archive $\mathcal{A}_l$, its raw performance gain relative to a no-memory baseline $f_0$ is normalized through a logistic function:
$$\hat{f}_{\mathcal{M}_i} = \sigma\big(\lambda (f_{\mathcal{M}_i} - f_0)\big) = \frac{1}{1 + \exp\big(-\lambda(f_{\mathcal{M}_i} - f_0)\big)}$$
A logarithmic penalty is imposed on the cumulative sampling frequency $t_{\mathcal{M}_i}$ to compute the final selection score $J_i$:
$$J_i = \hat{f}_{\mathcal{M}_i} - \alpha \log(1 + t_{\mathcal{M}_i})$$
Sampling probabilities are derived via temperature-controlled Softmax:
$$p_i = \frac{\exp(J_i / T - \max_j J_j / T)}{\sum_{k=1}^{|\mathcal{A}_l|} \exp(J_k / T - \max_j J_j / T)}$$
This formulation prioritizes high-performing yet underexplored candidates while guaranteeing non-zero probability for all designs. Crucially, it preserves "stepping stones"—intermediate components like spatial coordinate normalization or entity validation that may not yield immediate score jumps but are vital prerequisites for subsequent algorithmic breakthroughs.

**3. Reflective Debugging and Sandboxed Trial Runs: ensuring bug-free autonomous code generation**

Complex code generated by foundation models often suffers from runtime exceptions, missing imports, or schema mismatches. ALMA inserts an automated "Plan-Implement-Trial-Debug" safeguard before full-scale evaluation. The Meta Agent first formulates a structured implementation plan based on sampled code and stratified trajectory logs. After generating candidate code, it triggers a lightweight trial run on a tiny 5-task slice (2 collection tasks, 3 deployment tasks). If an exception is detected, a dedicated Debugger agent ingests the complete execution traceback and performs iterative self-reflection and code patches, repeating for up to 3 rounds until the candidate executes cleanly.

**4. Two-Phase Continual Learning Protocol: decoupling memory construction from deployment generalization**

To rigorously quantify memory efficacy without confounding factors, ALMA splits benchmark task suites into equal halves:
- **Memory Collection Phase**: A fixed base agent interacts with environment tasks in $\mathcal{G}_{\text{collection}}$ without memory assistance, generating raw trajectories and ground-truth scalar feedback. These trajectories sequentially feed `general_update` to build the static memory store $D_N$;
- **Deployment Phase**: Across unseen tasks in $\mathcal{G}_{\text{deployment}}$, the agent queries the accumulated memory $D_N$ via `general_retrieve` using the initial goal and state. The retrieved context $e$ is prepended to the system prompt. The evaluation supports both static mode (benchmarking utilization of fixed experience) and dynamic mode (allowing continuous test-time memory updates on out-of-distribution tasks).

### A Worked Example
On the MiniHack procedurally generated dungeon benchmark, ALMA evolved an intricate 5-layer hierarchical memory system:
1. **TaskSchemaLayer**: Extracts structured descriptors from initial text and ASCII maps, canonicalizing player role, alignment, starting inventory, and local 8-neighbor tile representations into a deterministic task hash and embedding query;
2. **SpatialPriorLayer**: Operates an internal NetworkX relational graph that parses failure messages (e.g., "cannot pass through bars") to dynamically update entity-affordance edges (e.g., `wall -> blocks_movement (support=280.5)`, `boulder -> pushable`);
3. **StrategyLibraryLayer**: Vector-indexes transferable heuristics distilled from past trajectories (e.g., "avoid pushing boulders into corners unless goal-aligned");
4. **RiskAndInteractionLayer**: Tracks health volatility and consumable usage rules across combat and trap encounters;
5. **ReflexRulesLayer**: Dynamically generates an immediate directional action mask based on adjacent tiles and spatial priors, flagging blocked directions (e.g., solid stone walls) and providing prioritized first-step navigation advice directly to the agent prompt.

### Loss & Training
ALMA operates as a gradient-free, black-box meta-learning search algorithm. The Meta Agent uses GPT-5 for planning and coding, while the search-time evaluator agent utilizes GPT-5-nano to maintain computational efficiency during exploration. Across 11 meta-learning iterations, ALMA discovered and archived 43 unique executable memory designs. Discovered memory modules were subsequently evaluated in zero-shot transfer settings on a larger foundation model (GPT-5-mini) to confirm cross-model architectural generality.

## Key Experimental Results

### Main Results
Evaluations were conducted across four diverse sequential decision-making benchmarks in the BALROG suite: embodied household tasks (ALFWorld), text-based interactive adventure games (TextWorld), dynamic rule-manipulation puzzles (Baba Is AI), and complex roguelike navigation (MiniHack). Testing includes both the native training model (GPT-5-nano) and zero-shot transfer to a stronger model (GPT-5-mini).

| Benchmark | Base Model | No Memory | Trajectory Retrieval | ReasoningBank | Dynamic Cheatsheet | G-Memory | ALMA (Ours) | Gain vs No Memory |
|---|---|---|---|---|---|---|---|---|
| ALFWorld | GPT-5-nano | 2.9 ± 0.8% | 5.2 ± 1.9% | 5.2 ± 1.3% | 5.7 ± 0.8% | 7.6 ± 0.5% | **12.4 ± 0.5%** | +9.5% |
| TextWorld | GPT-5-nano | 5.4 ± 1.0% | 2.7 ± 0.9% | 5.3 ± 0.8% | 4.3 ± 1.0% | 2.1 ± 0.8% | **6.2 ± 1.7%** | +0.8% |
| Baba Is AI | GPT-5-nano | 9.5 ± 2.4% | 19.0 ± 6.3% | 9.5 ± 2.4% | 9.5 ± 4.8% | 14.3 ± 4.1% | **19.0 ± 2.4%** | +9.5% |
| MiniHack | GPT-5-nano | 6.7 ± 1.7% | 7.5 ± 1.4% | 9.8 ± 1.7% | 9.2 ± 0.8% | 6.8 ± 2.3% | **11.7 ± 2.2%** | +5.0% |
| **Overall Avg.** | **GPT-5-nano** | 6.1% | 8.6% | 7.5% | 7.2% | 7.7% | **12.3%** | **+6.2%** |
| ALFWorld | GPT-5-mini | 67.6 ± 1.0% | 80.0 ± 1.4% | 67.1 ± 2.9% | 78.6 ± 3.3% | 74.8 ± 0.5% | **87.1 ± 1.4%** | +19.5% |
| TextWorld | GPT-5-mini | 60.5 ± 4.4% | 67.0 ± 1.3% | 56.1 ± 3.4% | 57.8 ± 7.9% | 68.8 ± 4.7% | **75.0 ± 2.3%** | +14.5% |
| Baba Is AI | GPT-5-mini | 21.4 ± 0.0% | 30.9 ± 2.4% | 21.4 ± 4.1% | 38.0 ± 6.3% | 26.2 ± 6.3% | **33.3 ± 2.4%** | +11.9% |
| MiniHack | GPT-5-mini | 15.0 ± 1.4% | 16.7 ± 0.8% | 15.8 ± 3.0% | 11.7 ± 3.3% | 14.2 ± 2.2% | **20.0 ± 2.9%** | +5.0% |
| **Overall Avg.** | **GPT-5-mini** | 41.1% | 48.6% | 40.1% | 46.5% | 46.0% | **53.9%** | **+12.8%** |

### Ablation Study
To validate the effectiveness of open-ended exploration against standard greedy optimization, the authors conducted a controlled ablation on ALFWorld matching the total search budget (43 candidate iterations):

| Search Strategy | GPT-5-nano Success Rate | GPT-5-mini Transferred Success Rate | Note |
|---|---|---|---|
| Greedy Search | 11.9 ± 0.5% | 77.1 ± 0.8% | Always samples only the single highest-scoring historical design |
| **ALMA (Open-ended Exploration)** | **12.4 ± 0.5%** | **87.1 ± 1.4%** | Preserves diverse, underexplored stepping stone branches |

### Key Findings
- **Open-ended exploration avoids premature convergence**: Greedy search quickly trapped the evolutionary process in minor parameter tweaks of initial architectures. The archive ancestry tree demonstrates that optimal memory designs frequently originated from ancestor nodes with mediocre initial scores that introduced essential architectural primitives (e.g., spatial object normalization and strategy switching).
- **Stronger models yield amplified gains**: Transferring learned memory systems to GPT-5-mini expanded the performance advantage over the no-memory baseline from +6.2% to +12.8% (a net delta of +6.6%). This surpasses the scaling delta of all human-engineered baselines, demonstrating that more capable models extract greater utility from high-purity, structured memory representations.
- **Superior trajectory scaling and distribution shift adaptation**: On ALFWorld, ALMA achieved higher success rates with fewer collection episodes and scaled more effectively as trajectory volume increased. Furthermore, under significant task distribution shifts (`valid_seen` collection to `valid_unseen` dynamic deployment), ALMA attained 84.1% success, substantially outperforming all human-crafted baselines.
- **Exceptional cost efficiency**: ALMA achieved its leading 53.9% average performance while incurring an end-to-end memory construction cost of only $0.09 across benchmarks, delivering concise, information-dense context injections that avoid prompt bloating.

## Highlights & Insights
- **From manual heuristic tuning to autonomous code evolution**: Replaces arbitrary human schema design with open-ended search over executable code, providing a concrete demonstration of the "Bitter Lesson" applied to agent lifelong learning.
- **Emergence of domain-specialized memory paradigms**: The Meta Agent spontaneously discovered appropriate structural priors tailored to each environment—generating spatial relationship graphs and room topological maps for embodied environments (ALFWorld/TextWorld), while evolving abstract strategy banks, rule verifiers, and action masks for complex symbolic games (Baba Is AI/MiniHack).
- **Robust cross-model transferability**: Memory modules meta-learned on small, efficient models (GPT-5-nano) transferred seamlessly to larger models (GPT-5-mini) with amplified performance benefits, proving that the discovered code structures represent general algorithmic mechanisms rather than prompt-specific overfitting.

## Limitations & Future Work
- **Offline decoupled learning and deployment**: Memory architectures were discovered on pre-collected task sets before deployment. True lifelong learning agents would ideally synthesize and refactor their own memory code dynamically online during real-time environmental interactions.
- **Execution safety and sandbox containment**: Executing dynamically synthesized Python code poses inherent security and prompt injection risks. The current setup strictly relies on isolated Docker sandboxes and manual inspection, necessitating formalized automated safety verification protocols in broader deployments.
- **Unchanged parametric statelessness**: The framework currently targets external token-level memory; the underlying weights of foundation models remain frozen and stateless throughout. Future extensions could combine meta-learned code memory with parametric memory update mechanisms.

## Related Work & Insights
- **vs Handcrafted Agent Memory (ReasoningBank, Dynamic Cheatsheet, G-Memory)**: Prior methods enforce static, human-conceived database structures that struggle to adapt across heterogeneous domains; ALMA treats these mechanisms as points within a broader code search space, outperforming them in task success, token overhead, and transferability.
- **vs Automated Agent System Design (ADAS, AgentSquare, DGM)**: Previous automated design frameworks targeted one-shot execution workflows; ALMA is the first to explicitly optimize memory architectures for test-time continual learning across dual collection and deployment phases.
- **vs Greedy Memory Evolution (MemEvolve)**: While concurrent work relies on seeding from human-engineered designs and greedy local pruning, ALMA evolves memory code from an abstract base class template using open-ended exploration to discover counterintuitive architectural designs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering exploration of open-ended meta-learning in code space for agent continual memory design]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across 4 sequential decision benchmarks, cross-model transfer, distribution shifts, and cost analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formulation of continual learning evaluation, clear narrative structure, and extensive open-sourced code]
- Value: ⭐⭐⭐⭐⭐ [Paves an actionable path toward self-improving, lifelong adaptive artificial general intelligence]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Autonomous Continual Learning for Environment Adaptation of Computer-Use Agents](autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents.md)
- [\[NeurIPS 2026\] AgentOdyssey: Open-Ended Long-Horizon Text Game Generation for Test-Time Continual Learning Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/agentodyssey_open_ended_long_horizon_text_game_generation_for_test_time_continua/)
- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)
- [\[NeurIPS 2026\] Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents](auto_dreamer_learning_offline_memory_consolidation_for_language_agents.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)

</div>

<!-- RELATED:END -->
