---
title: >-
  [Paper Note] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents
description: >-
  [NeurIPS 2026][Robotics][Embodied AI] MineEvolve introduces a training-free self-evolution framework for embodied agents that converts execution traces into typed feedback, induces reusable skills and failure remedies, and performs prefix-frozen local plan repair on long-horizon tasks.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Embodied AI"
  - "Minecraft Agent"
  - "Self-Evolution"
  - "Behavioral Knowledge Bank"
  - "Local Plan Repair"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m/) for clean math rendering, diagrams, and cross-venue search.

# MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2603.13131](https://arxiv.org/abs/2603.13131)  
**OpenReview**: [https://openreview.net/forum?id=7Szr25wtMg](https://openreview.net/forum?id=7Szr25wtMg)  
**Code**: [https://github.com/xzw-ustc/MC-MineEvolve](https://github.com/xzw-ustc/MC-MineEvolve)  
**Area**: Robotics  
**Keywords**: Embodied AI, Minecraft Agent, Self-Evolution, Behavioral Knowledge Bank, Local Plan Repair  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m/](https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m/)  

## TL;DR
MineEvolve introduces a training-free self-evolution framework for embodied agents that converts execution traces into typed feedback, induces reusable skills and failure remedies, and performs prefix-frozen local plan repair on long-horizon tasks.

## Background & Motivation
Building embodied agents capable of functioning in open-world 3D environments like Minecraft demands more than decomposing static instructions into subgoals; it requires agents to continually improve through interaction. Solving complex, long-horizon objectives such as crafting redstone mechanisms, smelting iron equipment, or acquiring diamond gear involves intricate prerequisite chains spanning resource harvesting, crafting table preparation, underground mining, furnace operation, and spatial navigation. Yet, contemporary LLM- and VLM-based planning agents frequently fail on long-horizon tasks due to fine-grained execution bottlenecks—such as missing tools, blocked pathways, GUI interface anomalies, or unfulfilled prerequisites.

Current self-improvement paradigms for embodied agents face an inherent tension: one category of methods stores raw trajectory memories or static success cases, which offer no actionable guidance when faced with unseen failures or environmental perturbations; another category relies on free-form textual reflections, which lack grounded execution fields, state-matching triggers, and executable actions, often devolving into vague admonitions like "try again" or "be more careful" that fail to stop cascading errors in downstream subgoals.

Bridging this gap requires transforming raw, noisy execution signals into structured, actionable behavioral knowledge, turning failures into active guidance for future replanning. **Core idea: establish a closed-loop external behavioral knowledge system that compresses subgoal executions into typed state and stagnation feedback via a Monitor, induces dual-track skills and remedies via an Inducer, and enables an Adaptor to selectively repair unfinished plan suffixes while preserving completed prefixes under strict Curator validation.**

## Method

### Overall Architecture
MineEvolve models self-evolution as the continuous accumulation and retrieval of an external behavioral knowledge store without modifying the weights of the planner LLM or the low-level controller. Given a task goal $g$ and the current state $s_t$, the planner $\pi_\theta$ first retrieves relevant knowledge to generate an initial sequence of high-level subgoals $\mathbf{z}_{1:N}$, which are dispatched to the low-level controller.

The architecture comprises four tightly coupled, sequential modules:
1. **Typed Execution Monitor and Stagnation Detection (Monitor)**: Parses execution traces into state diffs, inventory changes, and progress indicators to identify failure modes and stagnant loops;
2. **Dual-Track Behavioral Knowledge Induction (Inducer)**: Extracts reusable procedural "skills" from verified successful segments and failure-correcting "remedies" from failed or stagnant executions;
3. **Strict Validation and Budget-Constrained Retrieval (Curator)**: Filters candidate knowledge entries for schema completeness, state matchability, executability, specificity, and conflicts, retrieving top-relevant entries under a token budget;
4. **Prefix-Preserving Local Plan Repair (Adaptor)**: When repeated failures or stagnation occur, freezes the successfully completed plan prefix and repairs only the unfinished suffix using active remedies and retrieved knowledge.

The overall architecture and execution workflow are illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Goal & Environment State<br/>(Goal g, State s)"] --> B["Curator: Knowledge Retrieval<br/>Skills & Remedies"]
    B --> C["High-Level Planner<br/>Generate Subgoal Plan z_1:N"]
    C --> D["Low-Level Executor (STEVE-1)<br/>Execute Current Subgoal z_i"]
    D --> E["Typed Execution Monitor<br/>Extract Diffs, Progress & Stagnation"]
    E --> F["Dual-Track Knowledge Inducer<br/>Success→Skill / Failure→Remedy"]
    F --> G["Curator Validation & Budget Retrieval<br/>Filter Conflicts & Update Knowledge K"]
    E -->|Repeated Failure or Stagnation| H["Prefix-Preserving Local Plan Repair<br/>Freeze z_1:i & Repair Suffix"]
    H --> D
    G -.->|Inject Active Remedies & Skills| H
```

### Key Designs

**1. Typed Execution Monitor: Deconstructing Execution Traces into Structured Feedback**

Rather than collapsing interaction outcomes into binary success/failure flags or ungrounded textual summaries, the Monitor compresses the execution of the $i$-th subgoal $z_i$ into a structured 7-tuple:
$$e_i = (z_i, y_i, \Delta s_i, \Delta v_i, f_i, p_i, \ell_i)$$
where $y_i \in \{0, 1\}$ indicates subgoal completion, $\Delta s_i$ and $\Delta v_i$ record environmental state and inventory item differentials, and $f_i$ diagnoses the failure category. To detect subtle execution stalls—such as oscillating near an obstacle without gathering items or idle GUI cycling—the Monitor computes a normalized progress metric $p_i$ combining trajectory coordinate variance, inventory norm, and goal-specific milestones:
$$p_i = \lambda_x \frac{\operatorname{Var}(x_{i,1:T})}{\epsilon_x + \operatorname{Var}(x_{i,1:T})} + \lambda_v \frac{\|\Delta v_i\|_1}{\epsilon_v + \|\Delta v_i\|_1} + \lambda_g p_i^{\mathrm{goal}}$$
A stagnation flag $\ell_i$ is activated whenever progress falls below threshold on an uncompleted subgoal:
$$\ell_i = \mathbb{I}[p_i < \epsilon_p \land y_i = 0]$$
This allows the agent to diagnose low-progress deadlocks without waiting for an episode timeout.

**2. Dual-Track Knowledge Induction: Distilling Skills from Success and Remedies from Failure**

The Inducer maps typed feedback into unified knowledge entries $k = (\mathrm{type}, c, u, \phi, \rho, E)$, where $\mathrm{type} \in \{\mathrm{skill}, \mathrm{remedy}\}$, $c$ denotes trigger context, $u$ is the core behavioral content, $\phi$ is an applicability/verification condition, $\rho$ is a confidence score, and $E$ is the set of supporting feedback episodes. For positive skills, the Inducer extracts reusable subgoal sequences and outcome verification rules upon detecting consecutive successful subgoals yielding inventory gains (e.g., "gather logs $\to$ craft planks $\to$ craft sticks"). For negative remedies, the Inducer triggers on a sliding window failure rate or active stagnation:
$$\frac{1}{h}\sum_{j=i-h+1}^{i}\mathbb{I}[y_j=0] \ge \eta_{\mathrm{fail}} \quad \text{or} \quad \ell_i = 1$$
This mechanism ignores isolated random perturbations while capturing recurring systematic flaws (such as attempting 3×3 crafting without a crafting table), encoding them into actionable "trigger-risk-repair" remedy units.

**3. Curator Validation and Budgeted Retrieval: Safeguarding Knowledge Quality and Context Bounds**

Unchecked accumulation of LLM reflections easily pollutes memory with generic platitudes or conflicting assertions. The Curator enforces a formal acceptance rule $\mathrm{Accept}(k, \mathcal{K})$:
$$\mathrm{Accept}(k,\mathcal{K})=\mathbb{I}\left[V_{\mathrm{schema}}(k)\land V_{\mathrm{match}}(k)\land V_{\mathrm{exec}}(k)\land V_{\mathrm{spec}}(k)\land\neg C_{\mathrm{conflict}}(k,\mathcal{K})\right]$$
where $V_{\mathrm{schema}}$ ensures all schema fields are populated, $V_{\mathrm{match}}$ confirms triggers match environment state variables, $V_{\mathrm{exec}}$ verifies actions belong to the low-level controller's action primitives, $V_{\mathrm{spec}}$ rejects trivial text like "try harder", and $C_{\mathrm{conflict}}$ blocks entries contradicting established high-confidence knowledge. During retrieval, the Curator maximizes context relevance under a fixed prompt token budget $B$:
$$\mathcal{K}^R_i = \arg\max_{\mathcal{S}\subseteq\mathcal{K}} \sum_{k\in\mathcal{S}} r(c_i, k), \quad \text{s.t.} \quad \sum_{k\in\mathcal{S}}\mathrm{tokens}(k) \le B$$
This bounded retrieval supplies positive skills $\mathcal{S}^R_i$ and negative remedies $\mathcal{M}^R_i$ to the planner without context bloat or inference latency spikes.

**4. Prefix-Preserving Local Plan Repair: Targeted Replanning Without Discarding Progress**

Conventional replanning regenerates the entire plan from scratch upon failure, discarding hard-won inventory items and positional progress. The Adaptor implements a prefix-preserving policy: when a failure or stagnation is detected at step $i$, it freezes the valid completed prefix $\mathbf{z}_{1:i}$ and forms an active remedy set $\mathcal{A}_i = \mathcal{M}^R_i \cup \{k_{\mathrm{temp}}^{\mathrm{remedy}}\}$. The planner then repairs only the unfinished suffix:
$$\mathbf{z}'_{i+1:N} \leftarrow \pi_\theta(g, s_i, \mathbf{z}_{1:i}, \mathcal{S}^R_i, \mathcal{A}_i)$$
The updated plan concatenates as $\mathbf{z}'_{1:N} = [\mathbf{z}_{1:i}; \mathbf{z}'_{i+1:N}]$. For instance, if crafting fails due to an absent crafting table, the Adaptor preserves earlier mining progress and injects "craft and place crafting table" immediately before retrying the recipe.

### Loss & Training
MineEvolve operates as a training-free, non-parametric framework.
- **Frozen Models**: The high-level language model planners (e.g., Qwen3.5-Plus, GPT-5.5) and the low-level execution policy (STEVE-1) have their parameters strictly frozen throughout all experiments, avoiding catastrophic forgetting and heavy reinforcement learning costs.
- **Hardware Deployment**: Experiments run on a cluster of 8 NVIDIA A40 GPUs, handling parallel Minecraft environment rollouts, visual processing, and STEVE-1 keyboard-and-mouse action inference, with planner interactions mediated via structured JSON prompts.
- **Budget Control**: Evaluated methods operate under strictly aligned evaluation protocols: retrieval prompt budget is capped at $B \approx 1200$ tokens, and evaluation-time LLM calls are constrained to an average of $\sim 8$ calls per episode, ensuring performance gains stem directly from behavioral knowledge mechanics rather than expanded test-time compute.

## Quantitative Experiments

### Main Results
Evaluated on a 70-task tech-tree suite from the Minecraft MCU benchmark, categorized into easy groups (Wooden, Stone, Gold; 28 tasks) and hard groups (Iron, Redstone, Diamond, Armor; 42 tasks). All STEVE-1-based methods share the identical low-level policy, observation interface, and task seeds.

| Planner Backbone | Method | Easy Avg. SR (%) | Hard Avg. SR (%) | Overall SR (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3.5-Plus** | DEPS | 58.65 | 9.66 | 29.25 |
| | JARVIS-1 | 71.04 | 23.62 | 42.59 |
| | Optimus-1 | 73.66 | 29.93 | 47.42 |
| | Optimus-2 (GOAP) | 74.50 | 33.25 | 49.75 |
| | **MineEvolve (Ours)** | **75.61** | **37.13** | **52.52** |
| **GPT-5.5** | DEPS | 61.34 | 11.92 | 31.69 |
| | JARVIS-1 | 72.41 | 25.07 | 44.01 |
| | Optimus-1 | 75.29 | 31.35 | 48.92 |
| | Optimus-2 (GOAP) | 75.60 | 35.70 | 51.66 |
| | **MineEvolve (Ours)** | **76.98** | **40.23** | **54.93** |
| **Gemini-3-Flash** | DEPS | 59.07 | 10.06 | 29.66 |
| | JARVIS-1 | 70.62 | 22.98 | 42.04 |
| | Optimus-1 | 73.26 | 29.04 | 46.73 |
| | Optimus-2 (GOAP) | 74.86 | 34.19 | 50.45 |
| | **MineEvolve (Ours)** | **75.47** | **36.42** | **52.04** |

### Ablation Study
To isolate how feedback granularity influences remedy quality, the authors compared three feedback formats on the four hard task groups using Qwen3.5-Plus under fixed controller and retrieval budgets:

| Source of Remedies | Iron (%) | Redstone (%) | Diamond (%) | Armor (%) | Hard Avg. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Binary Feedback** | 42.36 | 24.72 | 10.28 | 18.36 | 27.06 |
| **Trajectory-level Reflection** | 46.88 | 26.79 | 11.94 | 20.36 | 29.98 |
| **Typed Execution Feedback (MineEvolve)** | **55.83** | **31.24** | **17.06** | **27.63** | **37.13** |

Component ablations show that removing Curator filtering or Adaptor local repair causes substantial performance drops. Moreover, Remedies Only significantly outperforms Skills Only (e.g., on Diamond and Armor), highlighting that failure-recovery knowledge is the primary driver of robustness in deep prerequisite tasks.

### Key Findings
- **Disproportionate Gains on High-Dependency Tasks**: MineEvolve achieves its most substantial margins over Optimus-1 in the Iron (+9.8%), Redstone (+3.0%), Diamond (+5.6%), and Armor (+8.5%) groups, where missing-prerequisite detection and path recovery are critical.
- **Sustained Knowledge Accumulation**: In freeze-checkpoint evaluations across 0 to 400 training episodes, MineEvolve's hard-task success rate climbed monotonically from 25.13% to 35.02%, clearly outpacing static stores (28.22%) and free-form reflection (29.56%).
- **Minimal Runtime Overhead**: After accumulating 143 skills and 191 remedies across 400 episodes, average retrieval latency remained at 0.25 s, and evaluation-time LLM calls remained flat at 8.31 calls per episode.

## Highlights & Insights
- **From Free-Form Reflection to Grounded Actionable Remedies**: Eliminates hallucinated post-hoc summaries by grounding feedback in concrete state diffs, inventory changes, and progress metrics with verifiable execution rules.
- **Prefix-Preserving Local Replanning**: Avoids discarding hard-won inventory items and environmental progress, reducing replanning overhead by surgically mending only the broken plan suffix.
- **Cross-Tier Knowledge Transfer**: Curriculum experiments demonstrate that fundamental skills and remedies accumulated during early wood and stone stages effectively transfer to high-tier diamond workflows.

## Limitations & Future Work
- **Reliance on Structured Environment Signals**: The current Monitor assumes access to structured inventory diffs, GUI status, and coordinate logs; porting to real-world visual robotic manipulation requires visual state-diff estimators.
- **Low-Level Policy Execution Limits**: The framework improves high-level plan recovery but cannot overcome fatal physical failures of the frozen low-level policy (e.g., falling into lava during complex parkour).
- **Future Directions**: Exploring general visual state differential estimators and co-evolving high-level behavioral knowledge with low-level policy fine-tuning (e.g., LoRA/RL).

## Related Work & Comparisons
- **vs Voyager (Wang et al., 2023a)**: Voyager builds an iterative JavaScript skill library but lacks structured failure diagnosis, stagnation monitoring, and dynamic local plan repair.
- **vs Optimus-1 / Optimus-2 (Li et al., 2025a, 2025b)**: Optimus-1 organizes a multimodal memory pool, while Optimus-2 relies on GOAP action policies; MineEvolve uniquely distills typed failure signals into explicit remedies for local replanning.
- **vs Reflexion (Shinn et al., 2023)**: Reflexion relies on unconstrained linguistic self-reflections without schema verification, whereas MineEvolve enforces formal admission filters and prefix-preserving plan surgery.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant formalization of typed feedback into dual-track skills and remedies with prefix-preserving plan repair.
- Empirical Rigor: ⭐⭐⭐⭐⭐ Comprehensive 70-task benchmark, 5 diverse LLM backbones, rigorous ablations, and longitudinal accumulation curves.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation, comprehensive pseudocode, and transparent prompt schemas.
- Significance: ⭐⭐⭐⭐⭐ Sets a strong reference for non-parametric continual learning and error recovery in open-world embodied intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Tasks](https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self_evolution_with_accumulated_knowledge_for_long_horizon_embod/)
- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://en.papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)
- [\[NeurIPS 2026\] ManiTaskGen: A Comprehensive Task Generator for Benchmarking and Improving Vision-Language Agents on Embodied Decision-Making](manitaskgen_a_comprehensive_task_generator_for_benchmarking_and_improving_vision.md)
- [\[NeurIPS 2026\] NoTVLA: Semantics-Preserving Robot Adaptation via Narrative Action Interfaces](notvla_semantics-preserving_robot_adaptation_via_narrative_action_interfaces.md)
- [\[NeurIPS 2026\] Linguistic Trajectory Encoding for Efficient Long-Horizon Spatial Memory in Embodied Agents](https://en.papernotes.org/NeurIPS2026/robotics/linguistic_trajectory_encoding_for_efficient_long-horizon_spatial_memory_in_embo/)

</div>

<!-- RELATED:END -->
