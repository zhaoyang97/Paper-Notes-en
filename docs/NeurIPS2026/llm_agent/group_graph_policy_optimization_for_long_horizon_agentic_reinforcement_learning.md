---
title: >-
  [Paper Note] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning
description: >-
  [NeurIPS 2026][Others][Agentic RL] G2PO transforms linear trajectories into a state group graph, mitigating state-value estimation variance and identifying critical transitions via globally standardized TD errors.
tags:
  - NeurIPS 2026
  - Others
  - Reinforcement Learning
  - LLM Agent
  - Credit Assignment
date: 2026-10-30
content_hash: 62da2fe4f7a05124
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.22995](https://arxiv.org/abs/2606.22995)  
**Code**: [https://github.com/Nala-YN/G2PO](https://github.com/Nala-YN/G2PO)  
**Area**: LLM Agent  
**Keywords**: reinforcement learning, LLM agent, credit assignment, state transition graph, temporal difference error  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/)  

## TL;DR
To tackle severe reward sparsity, high-variance state valuation, and myopic credit assignment in long-horizon agentic RL, G2PO transforms multi-trajectory rollouts into a global state-transition graph, employing group-aggregation state-value estimation and edge-centric advantage estimation to achieve up to 22.2% higher success rates over GRPO on ALFWorld and WebShop with virtually zero computational overhead.

## Background & Motivation
Large language models are rapidly advancing from passive text-generation interfaces to autonomous interactive agents capable of operating across real-world environments such as e-commerce platforms, embodied simulators, and multi-service software ecosystems. In these long-horizon scenarios, an agent often interacts with the environment for dozens of sequential turns before receiving any meaningful outcome feedback. While early trajectory-level agentic RL frameworks concatenated full multi-turn contexts into single training instances—inducing memory blowup and context length exhaustion—recent frameworks have transitioned to step-level optimization. Under group-based paradigms like GRPO, methods such as GiGPO compute relative advantages across steps sharing identical observations, significantly lightening resource requirements.

Despite finer training granularity, existing step-level agentic RL frameworks suffer from fundamentally coarse credit assignment. They universally treat agent exploration as a disconnected collection of isolated, linear trajectories. This modeling perspective disregards the intrinsic topology of interactive environments: distinct trajectories frequently reach the exact same environmental state (e.g., identical product catalog pages or physical room layouts). These recurring observations naturally form transition nodes, while the agent's actions represent directed edges connecting them. Discarding this state graph topology causes two critical bottlenecks. First, state-value estimation exhibits high variance: stochastic exploration means that identical intermediate states lead to disparate terminal outcomes across trajectories, making single-trajectory returns an unreliable and noisy surrogate for a state's intrinsic expected value. Second, existing local group paradigms suffer from myopic credit assignment: evaluating an action purely relative to other candidate actions available at the same local state fails to capture whether that action advanced the global task, improperly assigning equal advantage scores to minor local tweaks in trivial states and breakthrough actions that drove true task completion.

Overcoming these limitations requires synthesizing a global graph-level perspective across all exploratory rollouts. The core insight is that aggregating identical environment observations across independent trajectories cancels future-step stochastic noise, while measuring transition value increments across the full state graph provides a globally calibrated benchmark for step-wise progress. **Core idea: reconstruct sampled interactive trajectories into a global state-transition graph, employ group-aggregation state-value estimation to eliminate single-sample valuation variance, and introduce edge-centric advantage estimation via globally standardized temporal difference errors to reward critical breakthrough actions.**

## Method

### Overall Architecture
G2PO (Group-Graph Policy Optimization) provides fine-grained, step-wise credit assignment for multi-turn agentic RL without maintaining a learned critic network. The overall pipeline proceeds through five sequential stages: multi-trajectory parallel rollout, state group graph construction, group-aggregation state-value estimation, multi-granularity advantage estimation, and clipped policy optimization. For a given task instruction, the current policy collects $N$ independent rollouts. Intermediate environment observations across all trajectories are clustered by equivalence into state nodes, with executed actions mapped as directed transition edges. On this graph, the algorithm averages the empirical returns of constituent steps to produce stable node values, calculates 1-step temporal difference errors for each transition edge, and standardizes them globally across the entire graph to guide step-level policy updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Trajectory Rollouts<br/>Sample N parallel rollouts per task"] --> B["State Group Graph Construction<br/>Group identical observations into nodes & actions into edges"]
    B --> C["Group-Aggregation Value Estimation<br/>Mean-pool discounted returns across node visits"]
    C --> D["Edge-Centric Advantage Estimation<br/>Globally standardize 1-step TD errors across all edges"]
    C --> E["Node-Centric Advantage Estimation<br/>Normalize local next-state values from same source node"]
    D --> F["Multi-Granularity Advantage Fusion<br/>Combine A_EP with step-level advantages for policy update"]
    E --> F
    F --> G["Optimized Agent Policy"]
```

### Key Designs

**1. State Group Graph Construction: Unifying Disjoint Exploration Paths**
Traditional agentic RL approaches isolate each interaction rollout into an independent linear sequence, neglecting the topological overlap inherent in long-horizon state spaces. G2PO explicitly reconstructs this underlying graph structure. Given task $x$, policy $\pi_{\theta_{\text{old}}}$ samples $N$ trajectories $\{\tau_i\}_{i=1}^N$, where each trajectory consists of sequential observations and actions $(o_1^i, a_1^i, \dots, o_T^i, a_T^i)$ with initial observation $o_1^i = x$. The method collects all intermediate observations into set $\mathcal{O}=\{o_j^i\}$ and partitions $\mathcal{O}$ into $G$ disjoint state groups $\{\mathcal{G}_k\}_{k=1}^G$ based on exact textual observation equality (or string similarity under noisy environments). Each group $\mathcal{G}_k = \{o_j^i \in \mathcal{O} \mid o_j^i = \bar{o}_k\}$ serves as a discrete graph node $\mathcal{V}$, while agent actions induce directed edges $\mathcal{E}=\{(\mathcal{G}_s, a, \mathcal{G}_t) \mid \exists i,j \text{ s.t. } o_j^i \in \mathcal{G}_s, a_j^i = a, o_{j+1}^i \in \mathcal{G}_t\}$. This topological mapping converts disparate linear paths into a unified transition web.

**2. Group-Aggregation Value Estimation: Mitigating Sampling Variance via Cross-Trajectory Pooling**
In long-horizon sparse-reward environments with undiscounted returns ($\gamma=1$), intermediate immediate rewards are strictly zero, causing single-trajectory return estimates $v_j^i = \gamma^{T-j+1} R_i$ to collapse entirely onto the final outcome $R_i$. Evaluating an intermediate state's quality based solely on a single trajectory's outcome incurs severe variance $\text{Var}(v_j^i) = \sigma^2$: a promising exploration step may receive zero return due to a blunder ten steps later, while an ineffective action may receive full credit through subsequent lucky recovery. G2PO replaces single-sample estimates with group-aggregated expectation pooling. For each state group $\mathcal{G}_k$, its value is defined as the arithmetic mean of all constituent step returns:
$$
V(\mathcal{G}_k) = \frac{1}{|\mathcal{G}_k|} \sum_{o_j^i \in \mathcal{G}_k} v_j^i
$$
Under the assumption of independent rollout sampling across trajectories, the variance of this aggregated estimate scales strictly as $\text{Var}(V(\mathcal{G}_k)) = \frac{\sigma^2}{|\mathcal{G}_k|}$. When multiple trajectories traverse identical states ($|\mathcal{G}_k| > 1$), future-step exploratory noise averages out, establishing a statistically stable and unbiased value baseline for each state.

**3. Edge-Centric Advantage Estimation: Rewarding Critical Breakthrough Transitions Globally**
Standard step-level methods evaluate an action exclusively through local comparisons against other actions originating from the same observation node. This local normalization produces acute myopic distortions: a minor improvement within a dead-end state can receive an artificially inflated positive advantage, whereas a decisive breakthrough action (such as locating the target product or acquiring the required tool) receives only modest credit if alternative branches from that state also performed well. To measure the absolute progress an action delivers toward the global goal, G2PO treats actions as directed state-transition edges and computes their 1-step temporal difference (TD) error: $\delta_j^i = V(\mathcal{G}_{k'}) - V(\mathcal{G}_k)$, where $o_j^i \in \mathcal{G}_k$ and $o_{j+1}^i \in \mathcal{G}_{k'}$. Rather than normalizing these differences locally, G2PO aggregates all transition errors across all trajectories into a global pool and applies global Z-score standardization:
$$
A^{EC}(a_j^i) = \frac{\delta_j^i - \text{mean}(\{\delta_j^i\}_{i=1,j=1}^{N,T})}{\text{std}(\{\delta_j^i\}_{i=1,j=1}^{N,T})}
$$
This edge-centric advantage explicitly prioritizes high-impact state transitions that produce substantial leaps in expected task completion. Highly effective actions receive strong positive reinforcement even if subsequent exploratory errors cause the specific rollout to fail, while redundant or wandering actions in successful trajectories are naturally penalized.

### Loss & Training
To retain goal-directed alignment while providing granular step feedback, G2PO fuses episode-level, node-centric, and edge-centric advantage signals. Given source state $\mathcal{G}_k$, node-centric advantage normalizes next-state values within the local candidate set $\Delta_k=\{V(\mathcal{G}) \mid o_m^n \in \mathcal{G}_k, o_{m+1}^n \in \mathcal{G}\}$:
$$
A^{NC}(a_j^i) = \frac{V(\mathcal{G}_{k'}) - \text{mean}(\Delta_k)}{\text{std}(\Delta_k)}
$$
Combined with the global trajectory-level advantage $A^{EP}(a_j^i) = \frac{R_i - \text{mean}(\{R_i\})}{\text{std}(\{R_i\})}$, the overall step advantage is parameterized by balance weight $w$:
$$
A_j^i = A^{EP}(a_j^i) + w \cdot \left(A^{NC}(a_j^i) + A^{EC}(a_j^i)\right)
$$
The policy parameters $\theta$ are updated using the clipped PPO/GRPO objective with a KL penalty against reference policy $\pi_{\text{ref}}$:
$$
\mathcal{J}(\theta) = \mathbb{E}_{\substack{x\sim p(X) \\ \{\tau_i\}\sim\pi_{\theta_{\text{old}}}}} \left[ \frac{1}{NT}\sum_{i=1}^N \sum_{j=1}^T \left( \min\left(\rho_j^i A_j^i, \operatorname{clip}(\rho_j^i, 1-\epsilon, 1+\epsilon)A_j^i\right) - \beta D_{\text{KL}}\left(\pi_\theta(\cdot|o_j^i) \parallel \pi_{\text{ref}}(\cdot|o_j^i)\right) \right) \right]
$$
where $\rho_j^i = \frac{\pi_\theta(a_j^i|o_j^i)}{\pi_{\theta_{\text{old}}}(a_j^i|o_j^i)}$. Because graph parsing and advantage standardization operate on raw text observations via pure CPU statistical routines, G2PO avoids training any neural critic network and adds only 1 second of overhead per training step (occupying less than 0.4% of total RL runtime).

## Key Experimental Results

### Main Results
The authors evaluated G2PO across three demanding agentic benchmarks: WebShop (e-commerce web navigation), ALFWorld (embodied household task planning), and AppWorld (multi-app Python API interaction), benchmarking against prompt-based agents, off-the-shelf frontier models, and RL baselines.

| Model Tier | Method | ALFWorld Success (%) | WebShop Score | WebShop Success (%) | AppWorld Success (%) |
|---|---|---|---|---|---|
| **Off-the-Shelf Frontier** | Qwen3.5-397B (Prompting) | 71.9 | 27.6 | 17.2 | - |
| | DeepSeek-V3.2 (Prompting) | 53.1 | 31.6 | 18.0 | - |
| | Gemini-2.5-Pro (Prompting) | 60.3 | 42.5 | 35.9 | - |
| **Qwen2.5-1.5B** | ReAct | 12.8 | 40.1 | 11.3 | - |
| | Reflexion | 21.8 | 55.8 | 21.9 | - |
| | PPO (with Critic) | 54.4 ± 3.1 | 73.8 ± 3.0 | 51.5 ± 2.9 | - |
| | RLOO | 69.7 ± 2.5 | 73.9 ± 5.6 | 52.1 ± 6.7 | - |
| | GRPO | 72.8 ± 3.6 | 75.8 ± 3.5 | 56.8 ± 3.8 | - |
| | GiGPO | 86.7 ± 1.7 | 83.5 ± 1.8 | 67.4 ± 4.5 | - |
| | **G2PO (Ours)** | **95.0 ± 0.8** | **85.1 ± 1.4** | **71.2 ± 2.6** | - |
| | *Δ vs GRPO* | *+22.2* | *+9.3* | *+14.4* | - |
| **Qwen2.5-7B** | PPO (with Critic) | 80.4 ± 2.7 | 81.4 ± 3.1 | 68.7 ± 5.1 | - |
| | RLOO | 75.5 ± 4.6 | 80.3 ± 3.2 | 65.7 ± 4.0 | - |
| | GRPO | 77.6 ± 5.2 | 79.3 ± 2.8 | 66.1 ± 3.7 | - |
| | GiGPO | 90.8 ± 1.3 | 86.2 ± 2.6 | 75.2 ± 3.8 | - |
| | **G2PO (Ours)** | **96.9 ± 1.3** | **89.8 ± 1.7** | **78.3 ± 0.6** | - |
| | *Δ vs GRPO* | *+19.3* | *+10.5* | *+12.2* | - |
| **Qwen2.5-14B** | ReAct | - | - | - | 10.5 |
| | PPO (with Critic) | - | - | - | 19.1 |
| | GRPO | - | - | - | 24.8 |
| | GiGPO | - | - | - | 25.7 |
| | **G2PO (Ours)** | **-** | **-** | **-** | **27.6** |

### Ablation Study
Ablation experiments conducted on Qwen2.5-1.5B systematically isolate the incremental contribution of each component:

| Configuration | Active Advantages | WebShop Success (%) | ALFWorld Success (%) | Note |
|---|---|---|---|---|
| Baseline | $A^{EP}$ (Trajectory-level GRPO) | 56.8 | 72.8 | Relies solely on outcome reward |
| + NC | $A^{EP} + A^{NC}$ (w/o Group Aggregation) | 60.5 | 78.2 | Adds local node comparison with single-sample value |
| + NC + GA | $A^{EP} + A^{NC}$ (with Group Aggregation) | 67.4 | 86.7 | Mitigates state valuation variance via group mean |
| **Full G2PO** | $A^{EP} + A^{NC} + A^{EC}$ (with GA) | **71.2** | **95.0** | Integrates global edge-centric TD error standardization |

### Key Findings
- **Crucial synergy between group aggregation and edge-centric advantages**: Group aggregation boosts ALFWorld success by +8.5% (from 78.2% to 86.7%) by reducing state value variance. Adding edge-centric TD advantages delivers an additional +8.3% gain (reaching 95.0%), demonstrating that local comparisons alone are insufficient without global absolute progress calibration.
- **Strong correlation with ground-truth critical actions**: On ALFWorld, unnormalized edge-centric advantage values for critical actions along the shortest success path averaged +0.7049, compared to +0.2394 for non-critical actions (exceeding non-critical actions in 91.0% of tasks). Edge-centric advantages demonstrated a Pearson correlation of +0.2531 with subsequent task success—5.1× higher than node-centric advantages (+0.0492) and 8.3× higher than episode-level advantages (+0.0304).
- **Superior inference efficiency**: Policies trained via G2PO completed evaluation tasks in significantly fewer interaction turns than GRPO and GiGPO on both WebShop and ALFWorld, confirming that fine-grained graph credit assignment prunes redundant trial-and-error actions.

## Highlights & Insights
- **Topological transformation of linear rollouts**: Reframing disconnected rollout trajectories as an interconnected state-transition graph bridges classical graph-based RL concepts with modern LLM group post-training paradigms.
- **Global standardization of TD errors without learned critics**: By collecting 1-step TD transitions across all trajectories and standardizing them globally, G2PO establishes a principled measure of breakthrough actions while completely avoiding learned value function approximation.
- **CPU-bound, GPU-free advantage computation**: The complete graph aggregation and advantage estimation pipeline runs on CPU with minimal memory footprint, consuming merely ~1 second per training step (0.4% total training time), making it drop-in compatible with standard distributed RL engines.

## Limitations & Future Work
- **Reliance on state observation overlap**: The variance reduction benefits depend on trajectories revisiting shared states ($|\mathcal{G}_k| > 1$). In environments with continuous, high-entropy observations (e.g., dynamic timestamps or raw pixel streams), exact string matching degrades, necessitating robust semantic representations or clustering heuristics.
- **Evaluation framework scope**: Current experiments were conducted primarily within the verl-agent framework under on-policy rollout setups; scaling to asynchronous distributed architectures and tree-search rollout sampling remains open for exploration.

## Related Work & Insights
- **vs GRPO [DeepSeekMath]**: GRPO applies uniform trajectory-level advantage to every interaction step within a rollout, penalizing good exploratory choices in failed paths and crediting wandering steps in lucky completions; G2PO isolates individual transition edges to provide fine-grained, localized yet globally calibrated advantage scores.
- **vs GiGPO**: GiGPO groups identical observations to perform relative comparisons among actions within that local group, but it computes state returns from single-sample trajectories and lacks a global reference frame; G2PO averages returns across the group to cut variance and standardizes TD transitions across the entire graph.
- **vs GEPO**: GEPO relies on global graph centrality and cross-task similarity measures, introducing 15%~35% training overhead; G2PO achieves higher task success (e.g., 95.0% vs 92.9% on ALFWorld with $N=8$ rollouts) while incurring only 0.4% computational overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of multi-turn interaction traces as state transition graphs with global TD standardization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three distinct long-horizon benchmarks, validated across 1.5B/7B/14B model scales with extensive diagnostic proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, clean mathematical formulation, and well-structured empirical ablations.
- Value: ⭐⭐⭐⭐⭐ Offers a high-impact, lightweight, and critic-free RL post-training methodology for long-horizon agent tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2026\] CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use](cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step.md)

</div>

<!-- RELATED:END -->
