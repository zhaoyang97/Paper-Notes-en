---
title: >-
  [Paper Note] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning
description: >-
  [NeurIPS 2026][Others][Tool Planning] Distills verified successful tool-use trajectories into an explicit pheromone transition prior on MCP graphs to guide GRPO exploration and policy optimization.
tags:
  - NeurIPS 2026
  - Others
  - Tool Planning
  - Reinforcement Learning
  - LLM Agent
date: 2026-10-31
content_hash: a1b2c3d4e5f67890
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning/) for clean math rendering, diagrams, and cross-venue search.

# PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.13691](https://arxiv.org/abs/2602.13691)  
**OpenReview**: [https://openreview.net/forum?id=sAUmVeY7RI](https://openreview.net/forum?id=sAUmVeY7RI)  
**Code**: None  
**Area**: Others  
**Keywords**: tool planning, reinforcement learning, ant colony optimization, pheromone prior, LLM agent  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning/](https://en.papernotes.org/NeurIPS2026/llm_agent/phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning/)  

## TL;DR
Inspired by ant colony optimization, PhGPO distills verified successful tool-use trajectories into an explicit pheromone transition prior on an MCP-grounded tool graph, using evaporation, deposition, and task retrieval to guide GRPO sampling and progressive curriculum training for long-horizon tool planning.

## Background & Motivation
Large language model (LLM) agents have demonstrated impressive performance when solving complex real-world tasks through external tool execution, including web search, code interpreters, and file system commands. However, when complex tasks require coordinating dozens to hundreds of candidate tools across long interaction horizons spanning ten to twenty steps—such as in Toolathlon—tool planning suffers from severe combinatorial explosion. In these long-horizon scenarios, early tool selections tightly constrain reachable future states and determine overall trajectory success. A single suboptimal decision can trigger catastrophic cascading failures across downstream steps.

Reinforcement learning (RL) provides a natural framework for optimizing multi-step tool policies through trial-and-error environmental interactions and outcome feedback. Nevertheless, standard RL paradigms absorb interaction experiences implicitly into high-dimensional policy network parameters, leaving no explicit record of historically verified tool transitions. Consequently, even when an agent discovers a correct, high-value tool-use trajectory, it is typically treated merely as a one-off immediate reward for updating current gradients, failing to provide reusable structural guidance for subsequent training. When verified successful trajectories are scarce, policy exploration quickly degenerates back into blind search, leading to poor sample efficiency.

Addressing the core bottleneck where implicit policy updates fail to explicitly preserve and reuse successful transition patterns, this paper proposes distilling historical successes into an explicit transition prior to guide policy optimization. Drawing inspiration from Ant Colony Optimization (ACO), where foraging ants deposit pheromone to mark high-performing paths and steer the colony toward efficient routes, the authors formalize tool transitions as an adaptive pheromone field on an executable tool graph. **Core idea: construct an MCP-grounded tool-transition graph, distill verified successful trajectories into an explicit, task-adaptive pheromone transition prior with deposition and evaporation, and inject it as a log-space prior into group relative policy optimization (GRPO) to steer sampling and curriculum learning for long-horizon tool planning.**

## Method

### Overall Architecture
The core principle of PhGPO is to explicitly convert long-horizon trajectory successes into structural graph priors that continuously assist policy optimization. The framework first builds a dual-layer topology based on the Model Context Protocol (MCP), consisting of base tool nodes and frequent argument-invocation pattern nodes. During training, PhGPO maintains both task-agnostic and task-dependent pheromone priors, updated via deposition from trajectory-level matching scores and continuous exponential evaporation. During policy rollout generation, the agent samples actions from a modulated distribution combining policy network logits with log-space pheromone values, progressing through supervised warm-up, decaying teacher-forcing curriculum, and fully autonomous GRPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Task["Task Description and Current State"] --> Sampling["Pheromone-Guided Sampling and Group Policy Optimization<br/>Top-K Candidate Filtering with Log-Pheromone Prior Reweighting"]
    Sampling --> Traj["Candidate Trajectory Group and Relative Advantage"]
    Traj --> Score["Trajectory Evaluation and Match Ratio Scoring"]
    Score --> DualPhero["MCP Tool-Transition Graph and Dual Pheromone Modeling<br/>Task-Agnostic Evaporation-Deposition + Task-Dependent Memory Retrieval"]
    DualPhero -.->|Update Pheromone Matrix| Sampling
    Traj --> Progressive["Progressive Curriculum Training and Dynamic Evaporation<br/>Supervised Warm-up → Teacher-Forced Curriculum → Full-Pheromone GRPO"]
    Progressive -.->|Update Policy Network Weights| Sampling
    Progressive --> Output["Optimized Long-Horizon Tool-Planning Agent"]
```

### Key Designs

**1. MCP Tool-Transition Graph and Dual Pheromone Modeling: Explicitly storing and adaptively fusing transition memories**
Conventional RL methods absorb interaction traces implicitly into neural weights, which often obscures sparse high-value transitions and prevents their direct reuse during subsequent exploration. To overcome this limitation, PhGPO organizes tools exposed via the Model Context Protocol (MCP) into a base tool vertex set $\mathcal{V}_{\text{Tool}}$ connected by directed transition edges $\mathcal{E}$, while establishing an argument invocation set $\mathcal{V}_{\text{Arg}}$ with associated edges $\mathcal{E}_{\text{arg}}$ to capture common argument patterns. This decouples each step into selecting a tool followed by selecting an executable argument template. To capture both global statistics and task-specific contexts, the system maintains dual pheromones: a task-agnostic pheromone $\tau^{\text{agn}}$ updated via ACO-style deposition and evaporation clipped to bounds:
$$\tau^{\text{agn}} \leftarrow \text{clip}\left((1-\rho)\tau^{\text{agn}} + \alpha\,q_\tau(\xi),\, [\tau_{\min}, \tau_{\max}]\right)$$
and a task-dependent pheromone $\tau^{\text{dep}}$ retrieved from an edge memory bank $\mathcal{M}_{ij}$ by cosine similarity over sentence embeddings $\bm{e}_x = \phi(x)$. These two signals are dynamically fused via a reliability confidence weight $c_{ij}(x)$, preventing premature bias on novel tasks while providing strong trajectory anchors on familiar workflows.

**2. Pheromone-Guided Sampling and Group Policy Optimization: Bypassing blind exploration to supply informative group contrasts**
In expansive action spaces containing hundreds of candidate tools, unguided policy rollouts predominantly generate failed trajectories, starving Group Relative Policy Optimization (GRPO) of contrastive advantage signals and stalling policy updates. To focus sampling on promising trajectory paths, PhGPO introduces a factorized, pheromone-guided sampling rule. Given current state $s_t$, the policy network $\pi_\theta(a_t \mid s_t)$ filters the Top-$K$ tool candidates, which are then reweighted by the fused tool pheromone in log-space:
$$p(a_t \mid s_t, a_{t-1}) \propto \exp\left(\log \pi_\theta(a_t \mid s_t) + \beta \log \tau_{\text{Tool}}(a_{t-1}, a_t \mid x)\right)$$
Following tool selection, an argument template $u_t$ is chosen according to the argument pheromone $\tau_{\text{Arg}}$ without parameterizing a separate neural head. By steering trajectory generation along verified pheromone highways, PhGPO substantially raises the likelihood of rolling out high-potential trajectories, allowing GRPO to calculate meaningful group relative advantages $A_m = (R_m - \bar{R}) / (\sigma_R + \epsilon_{\text{adv}})$ and robustly optimize policy parameters.

**3. Progressive Curriculum Training and Dynamic Evaporation: Smoothly transitioning control while eliminating outdated biases**
When training starts from scratch, the lack of verified trajectories risks reinforcing arbitrary early actions; conversely, unmanaged accumulation later in training can entrench suboptimal habits and stifle policy discovery. PhGPO counters these failure modes with a three-stage progressive training curriculum. Training begins with supervised next-tool pre-training, followed by a horizon-based curriculum that injects ground-truth reference actions with an annealed oracle probability $p_{\text{tf}}$ and optimizes a blended objective:
$$\mathcal{L}^{\text{mixed}} = \lambda \mathcal{L}^{\text{SL}} + (1-\lambda)\mathcal{L}^{\text{PG}} - \gamma \mathcal{H}[\pi_\theta]$$
As the model accumulates policy-driven successes, the supervisory weight $\lambda$ and teacher-forcing rate $p_{\text{tf}}$ are decayed, while pheromone influence $\beta$ and task-dependent weight $w$ are progressively increased. Finally, the training transitions into fully autonomous rollouts under maximum pheromone modulation $\beta_{\max}$, complemented by continuous evaporation $\rho$ to decay outdated paths, ensuring that the explicit prior continuously aligns with the evolving policy.

### Loss & Training
PhGPO is trained in three progressive stages:
1. **Supervised Warm-up**: Pre-train the policy using cross-entropy loss on golden next-tool actions $\mathcal{L}^{\text{SL}} = -\log \pi_\theta(a_t^* \mid s_t)$ to establish initial tool selection proficiency.
2. **Progressive Mixed RL**: Jointly optimize the supervised loss, clipped GRPO surrogate loss $\mathcal{L}^{\text{PG}}$, and policy entropy regularization $\mathcal{H}[\pi_\theta]$, linearly annealing the mixture weight $\lambda$.
3. **Full-Pheromone Policy Optimization**: Generate $M=5$ rollouts per instance under full pheromone guidance. Training employs LoRA fine-tuning (rank $r=64$, $\alpha=128$) on Qwen2.5-7B and Llama3.1-8B backbones, with decoding temperature 0.7, candidate set size $K=20$, maximum pheromone factor $\beta_{\max}=0.7$, and horizon cap of 20 steps.

## Key Experimental Results

### Main Results
Experiments were conducted on three long-horizon benchmarks: Toolathlon (hundreds of MCP tools), TRAJECT-Bench (executable production APIs), and TOUCAN (large-scale synthetic environment). The evaluation assesses sequence-level Match Ratio (Match R., %) and execution-level Task Success Rate (TSR, % judged by GPT-4o) using Qwen2.5-7B and Llama3.1-8B backbones.

| Dataset | Backbone | Metric | Ours (PhGPO) | Prev. SOTA (Best Baseline) | Gain |
|---|---|---|---|---|---|
| Toolathlon | Qwen2.5-7B | Match Ratio (%) | 25.25 | 21.26 (TreeRL) | +3.99 |
| Toolathlon | Qwen2.5-7B | Task Success Rate (%) | 20.34 | 18.91 (TreeRL) | +1.43 |
| Toolathlon | Llama3.1-8B | Match Ratio (%) | 22.83 | 18.78 (TreeRL) | +4.05 |
| Toolathlon | Llama3.1-8B | Task Success Rate (%) | 19.76 | 14.22 (GTool) | +5.54 |
| TRAJECT-Bench | Qwen2.5-7B | Match Ratio (%) | 41.62 | 35.45 (TreeRL) | +6.17 |
| TRAJECT-Bench | Qwen2.5-7B | Task Success Rate (%) | 32.18 | 28.06 (GTool) | +4.12 |
| TRAJECT-Bench | Llama3.1-8B | Match Ratio (%) | 31.84 | 26.84 (ToolReAGt) | +5.00 |
| TRAJECT-Bench | Llama3.1-8B | Task Success Rate (%) | 22.66 | 21.78 (GTool) | +0.88 |
| TOUCAN | Qwen2.5-7B | Match Ratio (%) | 35.17 | 30.65 (TreeRL) | +4.52 |
| TOUCAN | Qwen2.5-7B | Task Success Rate (%) | 26.28 | 20.86 (StepTool) | +5.42 |
| TOUCAN | Llama3.1-8B | Match Ratio (%) | 24.67 | 20.20 (TreeRL) | +4.47 |
| TOUCAN | Llama3.1-8B | Task Success Rate (%) | 19.86 | 18.62 (TreeRL) | +1.24 |

### Ablation Study
Ablation experiments conducted on Toolathlon using Qwen2.5-7B isolate the contribution of each design component:

| Config | Role / Description | Match Ratio (%) | Drop M. | Task Success Rate (%) | Drop TSR | Note |
|---|---|---|---|---|---|---|
| PhGPO (Full) | full model | 25.25 | — | 20.34 | — | Best performance with all components enabled |
| w/o Mixed Curriculum | removes progressive oracle guidance | 19.34 | -5.91 | 14.86 | -5.48 | Suffers largest degradation due to poor early exploration |
| w/o Pheromone ($\beta=0$) | removes explicit transition prior | 21.23 | -4.02 | 16.72 | -3.62 | Reverts to unguided GRPO; exploration efficiency collapses |
| w/o Evaporation ($\rho=0$) | removes decay of stale statistics | 21.72 | -3.53 | 16.28 | -4.06 | Over-accumulates stale transitions and limits policy exploration |
| w/o Task-dependent | uses only task-agnostic pheromones | 22.45 | -2.80 | 17.35 | -2.99 | Loses instance-tailored transition memories |
| Static Prior | freezes pheromone updates | 23.93 | -1.32 | 18.71 | -1.63 | Cannot adapt to policy distribution shifts |

### Key Findings
- **Mixed curriculum is the foundational pillar**: Removing the progressive curriculum causes the sharpest drop (-5.48% TSR, -5.91% Match Ratio), proving that teacher forcing and horizon scaling are vital for bootstrapping reliable initial pheromone distributions in combinatorially vast spaces.
- **Dynamic evaporation prevents stagnation**: Setting $\rho=0$ incurs a 4.06% TSR drop, confirming that historical decay is essential in biological and algorithmic foraging alike—without evaporation, outdated exploratory paths lock in false confidence.
- **Amplified advantages over extended horizons**: Across 10-to-20-step episodes where state-space complexity explodes, PhGPO halves the number of exploration steps required to discover the first successful trajectory, demonstrating the value of explicit graph memory for mitigating compounding errors.

## Highlights & Insights
- **Bio-inspired foraging mapped to agent tool planning**: Translating ant colony path deposition and evaporation onto an MCP graph cleanly solves the experience forgetting issue inherent in standard RL without adding heavy neural memory architectures.
- **Decoupled tool selection and invocation arguments**: Splitting decisions into structural graph transitions and frequent argument templates simplifies the action space while preserving practical execution viability.
- **Log-space prior seamlessly integrated into GRPO**: Incorporating the pheromone as an additive log-prior during decoding enhances rollout diversity and quality without altering the underlying policy gradient loss formulation.

## Limitations & Future Work
- **Admitted Limitations**: Pheromone deposition depends on reference trajectory matching scores $q_\tau(\xi)$, leaving pure outcome-based verification in open-ended or reference-free environments as an area for future work; argument invocations rely on frequent template clusters rather than open-ended parameter generation.
- **Static Graph Assumption**: The approach assumes a relatively stable tool inventory defined by MCP schemas; dynamic runtime tool addition or deletion requires further exploration of online graph evolution and cold-start pheromone propagation.
- **Future Directions**: Enhancing task-dependent memory retrieval using graph neural network representations and exploring step-level verification agents to dynamically score intermediate tool transitions.

## Related Work & Insights
- **vs ReAct / Plan-and-Solve (Prompting-based planners)**: Pure prompting strategies suffer from severe cascading hallucination and sequence drift over 10-20 step trajectories; PhGPO provides structural transition constraints that maintain sequence consistency.
- **vs Gorilla / ToolReAGt (Retrieval-augmented approaches)**: RAG tools select candidates greedily based on isolated per-step relevance; PhGPO enforces multi-step trajectory coherence via graph-level transition priors.
- **vs ToRL / StepTool / TreeRL (RL-based optimization)**: Standard RL implicitly disperses transition patterns across billions of parameters; PhGPO explicitly extracts and decays graph priors, yielding superior sample efficiency and success rates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant transposition of ant colony pheromone mechanisms onto MCP tool graphs and RL sampling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three challenging benchmarks, extensive ablations, and transition matrix visualizations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous mathematical definitions, and smooth logical progression.
- Value: ⭐⭐⭐⭐⭐ Offers a practical and generalizable paradigm for long-horizon agent planning and explicit experience reuse.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] PROBE: Learning to Audit Policy Compliance in Tool-Using LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/probe_learning_to_audit_policy_compliance_in_tool_using_llm_agents/)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)

</div>

<!-- RELATED:END -->
