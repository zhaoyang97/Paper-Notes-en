---
title: >-
  [Paper Note] EVOCHAMBER: Test-Time Co-evolution of Multi-Agent System at Individual, Team, and Population Scales
description: >-
  [NeurIPS 2026][LLM Agent][Multi-Agent System] Training-free test-time multi-agent co-evolution via three-level state decomposition and CoDream asymmetric knowledge transfer.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Multi-Agent System
  - Test-Time Evolution
  - Collective Intelligence
date: 2026-10-31
content_hash: b8a3e742c19f5d60
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test-time_co-evolution_of_multi-agent_system_at_individual_team_and_p/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test-time_co-evolution_of_multi-agent_system_at_individual_team_and_p/) for clean math rendering, diagrams, and cross-venue search.

# EVOCHAMBER: Test-Time Co-evolution of Multi-Agent System at Individual, Team, and Population Scales

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11136](https://arxiv.org/abs/2605.11136)  
**OpenReview**: [https://openreview.net/forum?id=jNJFL5PPGJ](https://openreview.net/forum?id=jNJFL5PPGJ)  
**Code**: [https://github.com/Mercury7353/EvoChamber](https://github.com/Mercury7353/EvoChamber)  
**Area**: LLM Agent  
**Keywords**: multi-agent system, test-time evolution, collaborative dreaming, asymmetric transfer, emergent specialization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test-time_co-evolution_of_multi-agent_system_at_individual_team_and_p/](https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test-time_co-evolution_of_multi-agent_system_at_individual_team_and_p/)  

## TL;DR
EvoChamber is a training-free test-time multi-agent co-evolution framework that decomposes evolvable state across individual, team, and population levels, leveraging Collaborative Dreaming (CoDream) for asymmetric knowledge transfer to spontaneously induce stable niche specialists across heterogeneous task streams.

## Background & Motivation
Large Language Model (LLM) based Multi-Agent Systems (MAS) have demonstrated remarkable efficacy in complex reasoning, software engineering, and multi-hop question answering by coordinating heterogeneous roles and communication topologies. When deployed across non-stationary, continual task streams, an effective multi-agent system should continually improve with experience: problem-solving breakthroughs on early tasks should inform downstream challenges, and recurring task niches should naturally route to the most competent agent specialists.

However, evolving a multi-agent system at test time is fundamentally distinct from replicating single-agent evolution across $N$ independent instances. Single-agent learners, such as Reflexion or ExpeL, restrict evolution strictly to an isolated individual's context and memory store. In sharp contrast, a multi-agent system maintains a pool of agents with a strictly richer evolvable state space—encompassing team-level dynamics (who collaborates, under which interaction topology) as well as population-level dynamics (how knowledge flows across agents, and how the roster itself adapts over time). Prior paradigms fail to activate this complete state space: individual-memory methods confine experiences within single agents, forfeiting collective transfer when individual success rates are low; symmetric shared memory (e.g., MemCollab) broadcasts shared memory indiscriminately to all agents, homogenizing skill profiles and erasing specialization; while RL fine-tuning and offline architecture search freeze workflows post-training and cannot adapt online without gradient updates.

The core tension lies in enabling continuous, gradient-free multi-agent adaptation while preserving the functional diversity and emergent specialization essential for collaboration. **Core idea: decompose test-time multi-agent evolution across individual competence, niche-conditioned team formation with adaptive topology selection, and population-level Collaborative Dreaming (CoDream) that asymmetrically routes distilled insights from strong to deficit agents on failure, enabling identically initialized agents to spontaneously differentiate into stable niche specialists.**

## Method

### Overall Architecture
EvoChamber models an online task stream $\mathcal{T}=(t_1, \ldots, t_T)$ with per-task niche labels $z_t$ and scalar rewards $r_t \in [0, 1]$, decomposing the system's evolvable state across three coupled tiers:
$$\theta_t^{\text{MAS}} = \underbrace{\{(C_t^i, M_t^i)\}_{i\in\mathcal{P}_t}}_{\text{individual}} \;\oplus\; \underbrace{(T_t, L_t)}_{\text{team (intra-task)}} \;\oplus\; \underbrace{(\Sigma_t, \Omega_t, \mathcal{P}_t)}_{\text{population (inter-task)}}$$
For each incoming task $t$, EvoChamber assembles a three-agent team $T_t$ comprising an anchor, complement, and scout from the candidate pool $\mathcal{P}_t$ conditioned on niche $z_t$. The anchor acts as leader and invokes LeadLearn to dynamically select a collaboration topology $L_t$ (voting, debate, generator-critic, or decompose) conditioned on past leadership reflections. Upon task execution, team reward $r_t$ updates per-agent niche competence $q_i(z_t)$ and pair synergy $\sigma_{ij}(z_t)$. If the team fails ($r_t < \theta$) or exhibits severe disagreement, a five-phase CoDream session extracts crystallized insights and injects them asymmetrically into below-median agents on that niche. Finally, every $\tau$ tasks, lifecycle operators dynamically edit the pool roster.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Task["Task Input t (Niche z_t)"] --> TeamSelection["Niche-Conditioned Team Assembly<br/>Anchor a_t + Complement c_t + Scout s_t"]
    TeamSelection --> StructureSelection["LeadLearn Topology Selection<br/>Query Leadership Bank for L_t"]
    StructureSelection --> Execution["Team Execution<br/>Voting / Debate / Gen-Critic / Decompose"]
    Execution --> OutcomeEval{"Task Outcome Evaluation<br/>Shared Reward r_t"}
    OutcomeEval -->|Update Competence & Synergy| OnlineUpdates["Metric Tracking Updates<br/>q_i(z_t) EWMA & Synergy σ_ij"]
    OutcomeEval -->|Failure r_t < θ or Disagreement| CoDream["Collaborative Dreaming (CoDream)<br/>Reflect→Contrast→Imagine→Debate→Crystallize"]
    CoDream -->|Asymmetric Knowledge Routing| SelectiveInjection["Targeted Injection into Deficit Agents<br/>Experience Archive Augmentation"]
    OnlineUpdates --> LifecycleCheck{"Every τ Tasks"}
    SelectiveInjection --> LifecycleCheck
    LifecycleCheck -->|Lifecycle Management| LifecycleOps["Population Lifecycle Operators<br/>Fork / Merge / Prune / Genesis"]
    LifecycleOps --> PoolState["Evolving Agent Pool P_t"]
    PoolState -.->|Supplies Agents| TeamSelection
```

### Key Designs

**1. Three-Role Niche-Conditioned Team Assembly: Balancing Exploitation, Complementarity, and Exploration**

Greedy selection of the top-three agents according to competence $q_i(z_t)$ inevitably triggers rich-get-richer dynamics: early winners monopolize experience while lagging agents starve, causing the pool to collapse into redundancy. EvoChamber counteracts this by instantiating three functional roles:
- **Anchor ($a_t$)**: The niche's top performer, $a_t = \arg\max_{i\in\mathcal{P}} q_i(z_t)$, who simultaneously serves as the team leader;
- **Complement ($c_t$)**: Selected from $\mathcal{P}\setminus\{a_t\}$ to supply skills the anchor lacks, balancing niche competence, pairwise synergy, and stylistic divergence:
  $$c_t = \arg\max_{i\in\mathcal{P}\setminus\{a_t\}} \Big[\lambda_q q_i(z_t) + \lambda_\sigma \sigma_{i, a_t}(z_t) + \lambda_\omega (1 - \omega_{i, a_t})\Big]$$
  where style overlap $\omega_{ij} = \cos(\vec{q}_i, \vec{q}_j)$ measures cosine similarity between whole-spectrum competence profiles, penalizing redundant skill overlap;
- **Scout ($s_t$)**: Explicitly enforces exploration by favoring under-exposed agents with high distinctness:
  $$s_t = \arg\max_{k\in\mathcal{P}\setminus\{a_t, c_t\}} \Big[\lambda_u u_k(z_t) + \lambda_d (1 - \bar{\omega}_{k, \{a_t, c_t\}})\Big]$$
  where $u_k(z_t) = 1 / (1 + n_k(z_t))$ guarantees that every pool member periodically receives task exposure, preventing premature convergence.

**2. LeadLearn Online Leadership Learning: Adaptive Collaboration Topology Selection**

No single multi-agent interaction topology dominates across all problem domains: majority voting suffers from self-consistency collapse when individual accuracy is below 50%, whereas task decomposition introduces excessive context overhead on tightly coupled reasoning. EvoChamber equips the anchor with LeadLearn to dynamically select $L_t \in \{\text{voting}, \text{debate}, \text{generator-critic}, \text{decompose}\}$. The pool maintains a globally shared leadership experience bank of tuples: `(team_profile, task_profile, structure, outcome, reflection)`. The leader constructs a query $\xi_t$ from the niche tag and team competence vector, retrieves top-$k$ relevant past experiences, conditions the backbone LLM to select $L_t$, and subsequently writes back a natural-language causal reflection upon task completion.

**3. CoDream Asymmetric Distillation: Resolving Specialization vs. Cross-Agent Transfer**

Existing collective memory paradigms broadcast shared trajectories symmetrically to all agents, homogenizing individual prompts and erasing the specialization that justifies multi-agent collaboration. CoDream fires when a team fails (reward $r_t < \theta = 0.6$) or exhibits output disagreement, executing a five-phase reasoning protocol:
1. **Reflect**: Each team member privately diagnoses its trajectory;
2. **Contrast**: Pairs failing and successful attempts to extract the causal performance delta;
3. **Imagine**: Hypothesizes generalized problem-solving strategies tagged with applicable niches;
4. **Debate**: The three members cross-critique candidate strategies to filter out fragile heuristics;
5. **Crystallize**: Formulates verified strategies into structured insights categorized into niche-specific subtask lessons and cross-domain meta-insights.
Crucially, distilled insights are **never routed back to the high-performing producers**; instead, they are selectively injected solely into agents whose competence on that niche falls below the pool median. Strong agents preserve their specialized edge while deficit agents assimilate remediated strategies, elevating the population's performance floor without eroding diversity.

**4. Performance-Driven Population Lifecycle Management: Reshaping the Agent Roster**

Static pool topologies stagnate when exposed to non-stationary task shifts. EvoChamber inspects the pool every $\tau = 10$ tasks, applying four lifecycle operators to edit roster $\mathcal{P}_t$:
- **Fork**: Clones an agent in the top 10% rolling reward bracket and mutates its persona prompt via LLM to specialize further in its dominant niche, inheriting full memory under a distinct ID;
- **Merge**: Fuses agent pairs with profile cosine similarity $> 0.95$ and $\ge 10$ tasks, deduplicating combined memories via LLM to free roster capacity;
- **Prune**: Permanently retires persistent underperformers scoring below $0.8\times$ the pool mean over 10 consecutive tasks;
- **Genesis**: Seeds fresh agents with domain-targeted personas and clean memory stores when the pool shrinks below 15 or when maximum niche affinity on a new task type falls below 0.4;
- **Specialize**: Nudges top performers' persona descriptions toward dominant niches without modifying roster size.

### Loss & Training
EvoChamber operates entirely at inference/test time without gradient updates or fine-tuning loss functions. Adaptation is driven by non-stationary online metric estimation:
1. **Niche Competence Tracking**: Each agent's estimated capability $q_i(z) \in [0, 1]$ on niche $z$ is updated via Exponentially Weighted Moving Average (EWMA) following outcome $r_t \in [0, 1]$:
   $$q_i(z) \leftarrow (1-\alpha) q_i(z) + \alpha r_t$$
   with decay $\alpha = 0.3$ and neutral initialization $q_i(z) = 0.5$;
2. **Pairwise Synergy Tracking**: The co-participation synergy $\sigma_{ij}(z)$ updates analogously via EWMA with coefficient $\beta$, remaining clamped at 0 until the pair completes at least 5 shared tasks to suppress small-sample noise;
3. **Experience Retrieval & Deduplication**: During execution, agents retrieve top-$k$ subtask lessons and cross-domain meta-insights using cosine similarity over task embeddings; CoDream injection applies an embedding similarity threshold of 0.85 to prune redundant entries.

## Key Experimental Results

### Main Results
Experiments evaluate EvoChamber across three heterogeneous task streams: Hard Math Stream (262 MATH Level 4/5 problems + 120 AIME 2022–2025 problems, 382 tasks), Hard Code Stream (257 MBPP+ problems + 165 CodeContests problems, 422 tasks), and AFlow-Stream (600 tasks across GSM8K, HotpotQA, MBPP, MATH, HumanEval, and DROP).

**Table 1: Comprehensive performance across three benchmark streams with Qwen3-8B**

| Task Stream / Benchmark | Metric | Single Agent (SA) | Self-Consistency (SC, k=5) | MemCollab | EvoChamber (Ours) | Relative Gain vs. Best Baseline |
|---|---|---|---|---|---|---|
| **Hard Math Stream** | Accuracy (EM) | 0.298 | 0.390 | 0.484 | **0.639** | **+32.0%** |
| - MATH Level 4/5 | Accuracy (EM) | 0.374 | 0.542 | 0.603 | **0.763** | +26.5% |
| - AIME 2022-2025 | Mean Accuracy | 0.133 | 0.117 | 0.225 | **0.366** | +62.7% |
| **Hard Code Stream** | Pass@1 | 0.667 | 0.708 | 0.682 | **0.757** | **+6.9%** |
| - CodeContests (Hard) | Pass@1 | 0.068 | 0.198 | 0.084 | **0.352** | **+77.8% (5.2× vs. SA)** |
| - MBPP+ | Pass@1 | 0.842 | 0.849 | 0.870 | **0.861** | -1.0% |
| **AFlow-Stream (6 Domains)** | Micro-Avg F1/Acc | 0.819 | 0.656 | 0.832 | **0.871** | **+4.7%** |
| - HotpotQA (Multi-hop) | F1 / Acc | 0.791 | 0.778 | 0.847 | **0.895** | +5.7% |
| - DROP (Discrete Reasoning)| F1 / Acc | 0.800 | 0.690 | 0.840 | **0.860** | +2.4% |

Cross-backbone validation under GPT-4.1-mini confirms strong generalizability: on Hard Math, EvoChamber improves accuracy from 0.675 (SA) and 0.764 (MemCollab) to 0.796.

### Ablation Study
Ablations on the 600-task AFlow-Stream dissect the contribution of each architectural innovation, accompanied by controlled isolation and stream permutation tests on Hard Math.

**Table 2: Methodological ablations on AFlow-Stream and robustness under stream permutation**

| Experiment Category | Configuration | Accuracy | Metric Delta ($\Delta$) | Empirical Analysis |
|---|---|---|---|---|
| **Mechanism Ablation (AFlow)**| **EvoChamber (Full System)** | **0.871** | — | Synergistic integration across all 3 tiers |
| | Random Team (w/o Niche Selection) | 0.847 | -0.024 | Anchor-complement-scout synergy is non-trivial |
| | Fixed Voting (w/o LeadLearn) | 0.841 | -0.030 | Topology selection adapts across heterogeneous tasks |
| | **w/o CoDream Entirely** | **0.763** | **-0.108** | **Asymmetric cross-agent transfer is the primary driver** |
| **Isolation Test (30 Math Tasks)**| SA (No Pool) | 0.633 | — | Baseline capability |
| | EvoChamber w/o CoDream | 0.633 | 0.000 | Pool infrastructure without knowledge transfer collapses to SA |
| | EvoChamber (Full) | 0.700 | +0.067 | Proves CoDream activates collective pool utility |
| **Stream Permutation (Math)** | Default Fixed Stream Order | 0.639 | — | Canonical sequential order |
| | Random Shuffle (Seed 42) | 0.655 | +0.016 | Gains do not depend on curriculum order |
| | Random Shuffle (Seed 123) | 0.662 | +0.023 | Robustness against non-stationary order shifts |

### Key Findings
1. **Circumventing Self-Consistency Collapse on Hard Regimes**: When per-agent accuracy drops below 20% on competition math (AIME), majority voting (SC k=5) suffers mathematical collapse to 0.067 (theoretical majority-correct probability is $\sim 5.8\%$), actively overriding rare correct outputs. EvoChamber avoids this failure by routing problems through specialized anchors utilizing debate and generator-critic topologies, achieving 0.366 on AIME.
2. **CoDream is the Indispensable Engine of Collective Intelligence**: In a controlled 30-task isolation experiment, maintaining 20 agents with individual memory and lifecycle operators but no CoDream achieves exactly 0.633, matching single-agent performance. Enabling CoDream drives accuracy to 0.700 (+10.5% relative). On full AFlow-Stream, removing CoDream drops overall accuracy by 0.108, with steep collapses on multi-agent dependent tasks (HotpotQA drops from 0.895 to 0.572, DROP drops from 0.860 to 0.480).
3. **Seed-Invariant Emergent Specialization**: Starting from 20 identically initialized agents with generic personas, 4–5 stable niche specialists spontaneously emerge within 30 tasks. Across three random seeds, the pool specialization index ($0.123 \pm 0.008$) and unique anchor count ($38 \pm 5$) remain highly consistent, even though the specific agent IDs assuming each niche role vary across seeds.

## Highlights & Insights
- **Three-Level Evolution Formalization**: Systematically formalizes multi-agent test-time adaptation beyond simple context replication into individual experience, team assembly/topology, and population-level flow/roster management.
- **Asymmetric Distillation via CoDream**: Solves the dilemma between cross-agent knowledge transfer and agent specialization by routing failure-crystallized strategies exclusively to deficit agents below the median competence threshold.
- **Cross-Difficulty and Cross-Domain Generalization**: Demonstrates that debugging abstractions distilled from simple MBPP+ coding problems transfer successfully to hard CodeContests problems, driving a 5.2× improvement over single-agent baselines.

## Limitations & Future Work
- **Inference Latency and Token Overhead**: The full pipeline requires multi-agent interaction, structure retrieval, five-phase CoDream reflections, and periodic lifecycle evaluations, consuming approximately $3.6\times$ the compute of a single agent (though cheaper than SC $k=5$).
- **Coarse-Grained Credit Assignment**: Reward feedback is shared uniformly across team members as a scalar; formalizing role-conditioned Shapley attribution or counterfactual credit assignment could sharpen individual competence estimation.
- **Fixed Heuristic Lifecycle Hyperparameters**: Lifecycle intervals ($\tau=10$) and EWMA decay constants ($\alpha=0.3$) are currently hand-tuned fixed constants; meta-learning these parameters online remains an open challenge.

## Related Work & Insights
- **vs. Reflexion / ExpeL**: Reflexion and ExpeL confine experiential reflection to a single agent's memory store. When base accuracy is low, an isolated agent accumulates only negative feedback; EvoChamber pools experiences across diverse agents and routes verified solutions across individuals.
- **vs. MemCollab**: MemCollab broadcasts distilled team trajectories symmetrically to all agents, diluting niche expertise into a homogenized average; EvoChamber enforces asymmetric transfer to preserve emergent specialization.
- **vs. AFlow / GPTSwarm**: These frameworks optimize agent collaboration graphs offline via Monte Carlo Tree Search or gradients, freezing structures at deployment; EvoChamber continually adapts both agent prompts and pool composition online at test time.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-agent test-time co-evolution across three distinct scales and introduces the asymmetric CoDream protocol.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated on 1,400+ tasks across 3 diverse benchmark streams, validated across Qwen3-8B and GPT-4.1-mini with rigorous ablations, seed-invariance analysis, and case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative progression, precise mathematical formulation, and thorough ablation insights.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational, training-free paradigm for test-time continuous multi-agent self-improvement.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EvoChamber: Test-Time Co-Evolution of Multi-Agent System at Individual, Team, and Population Levels](https://en.papernotes.org/NeurIPS2026/llm_agent/evochamber_test_time_co_evolution_of_multi_agent_system_at_individual_team_and_p/)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2026\] MAGE: Multi-Agent Self-Evolution with Co-Evolutionary Knowledge Graphs](https://en.papernotes.org/NeurIPS2026/llm_agent/mage_multi_agent_self_evolution_with_co_evolutionary_knowledge_graphs/)
- [\[NeurIPS 2026\] Test-time Multi-agent Coordination by Decomposed Value Gradient Flow](https://en.papernotes.org/NeurIPS2026/llm_agent/test_time_multi_agent_coordination_by_decomposed_value_gradient_flow/)
- [\[NeurIPS 2026\] GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators](genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula.md)

</div>

<!-- RELATED:END -->
