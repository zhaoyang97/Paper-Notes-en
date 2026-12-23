---
title: >-
  [Paper Note] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems
description: >-
  [NeurIPS 2026][LLM Agent][Multi-Agent Reinforcement Learning] Dr. MAS theoretically analyzes gradient-norm explosion in multi-agent GRPO and proposes agent-wise advantage normalization with a lifecycle-aware shared GPU pool for stable, efficient co-training.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Multi-Agent Reinforcement Learning
  - GRPO
  - Heterogeneous LLMs
date: 2026-11-30
content_hash: 260208847drmasne
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/) for clean math rendering, diagrams, and cross-venue search.

# Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08847](https://arxiv.org/abs/2602.08847)  
**Project Page**: [https://langfengq.github.io/DrMAS](https://langfengq.github.io/DrMAS)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Reinforcement Learning Post-Training, Advantage Baseline Normalization, Gradient Stability, Heterogeneous Model Scheduling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/)  

## TL;DR
To address gradient-norm explosion and training instability in multi-agent LLM systems optimized via global GRPO baselines, Dr. MAS introduces an agent-wise advantage normalization strategy alongside a unified, lifecycle-aware GPU resource framework, yielding substantial gains in math reasoning and multi-turn search.

## Background & Motivation
Large language models have achieved impressive reasoning and problem-solving performance across mathematical deduction and code generation. However, when deployed in complex, long-horizon real-world settings—such as iterative web research, multi-file software engineering, and open-ended system control—a single model frequently struggles to balance planning, exploration, tool usage, verification, and answer synthesis. Organizing specialized LLMs into cooperative Multi-Agent Systems (MAS) has consequently emerged as a primary paradigm. Yet post-training these coordinated systems with Reinforcement Learning (RL) remains hampered by fundamental algorithmic instabilities and infrastructure limitations.

Algorithmically, popular group-based RL algorithms like GRPO eliminate the requirement of a learned critic by normalizing scalar trajectory rewards across a group of rollouts using a global empirical mean and standard deviation. In heterogeneous multi-agent systems, however, different agents are invoked at widely varying frequencies, operate under distinct prompts, and specialize in fundamentally different functional sub-tasks (e.g., high-level reasoning vs. low-level tool invocation). Consequently, individual agents experience conditional reward distributions that diverge markedly from the global group distribution. Forcing a global baseline onto heterogeneous agent steps injects a systematic shift into each agent's effective advantages, which theoretically inflates the second moment of policy gradients and triggers catastrophic gradient-norm spikes or divergence during online training. Concurrently, existing distributed RL frameworks (such as veRL and ROLL) are engineered around single-actor pipelines, lacking native capabilities for multi-agent role orchestration, heterogeneous model co-location, and dynamic GPU memory recycling.

This paper tackles both challenges by rigorously analyzing the variance-amplification dynamics of global baselines and providing a principled agent-wise calibration mechanism accompanied by a multi-agent distributed runtime. **Core idea: normalize advantages using each agent's own active-step empirical reward statistics (Agent-Wise Baseline) to eliminate the dominant gradient-inflation factor, while orchestrating heterogeneous models on a unified GPU pool via lifecycle-aware backend offloading for stable, scalable co-training.**

## Method

### Overall Architecture
Dr. MAS presents an end-to-end framework integrating algorithmic stabilization and distributed multi-agent execution. During data generation, a task query is processed by a pluggable multi-agent orchestrator that manages role execution across sequential, conditional, or hierarchical interaction loops, ultimately yielding complete trajectories and scalar outcome rewards. In the advantage estimation phase, active steps are filtered per agent to compute local empirical means and variances, normalizing each action's advantage against its role's specific empirical distribution. Finally, during policy updates, the global rollout batch is partitioned by physical worker groups, and gradients are computed and applied to their respective backends on a shared GPU pool with lifecycle-aware memory management.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Instruction x"] --> B["Multi-Agent Orchestrator<br/>Sequential/conditional/hierarchical flow"]
    B --> C["Joint Trajectories with Terminal Reward R"]
    C --> D["Agent-Wise Advantage Normalization<br/>Calibrated per-agent active-step mean and variance"]
    D --> E["Logical Agent to Worker Group Mapping<br/>Decouple shared vs. non-shared model parameters"]
    E --> F["Shared GPU Resource Pool<br/>Lifecycle-aware dynamic resume and offload"]
    F --> G["Per-Worker-Group Policy Updates<br/>Scale-calibrated gradient backpropagation"]
```

### Key Designs

**1. Agent-Wise Advantage Normalization: Eliminating Multi-Agent Gradient Spikes**
Standard GRPO estimates a single global mean $\mu$ and standard deviation $\sigma$ across all rollout trajectories for a query. In multi-agent interactions, however, each agent $k$ executes only on an active subset of steps $\mathcal{Y}_k = \{a_t^i \mid k_t^i = k\}$. The authors theoretically prove that under a global baseline, the unclipped policy gradient second moment for agent $k$ decomposes into:
$$\mathbb{E}_{a_t^i \sim \mathcal{Y}_k} \left[ \|\tilde{g}_k^{\text{global}}\|^2 \right] = \mathbb{E}_{a_t^i \sim \mathcal{Y}_k} \left[ \|z_{i,t}^{(k)}\|^2 \right] \frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2} + \Delta_k$$
where $z_{i,t}^{(k)} \triangleq \nabla_{\theta_k} \rho_{\theta_k}(a_t^i)$ is the score function, $\mu_k = \frac{1}{|\mathcal{Y}_k|} \sum_{a_t^i \in \mathcal{Y}_k} R^i$ and $\sigma_k^2 = \frac{1}{|\mathcal{Y}_k|} \sum_{a_t^i \in \mathcal{Y}_k} (R^i - \mu_k)^2$ represent the empirical mean and variance over agent $k$'s active steps, and $\Delta_k$ is a residual covariance term. When an agent's active reward mean deviates from the global mean or its variance differs from the global variance, the multiplicative inflation factor $\frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2}$ grows rapidly, inducing severe gradient spikes. Dr. MAS replaces the global baseline with agent-specific empirical statistics:
$$A^{i,k}_{\text{agent}} = \frac{R^i - \mu_k}{\sigma_k + \varepsilon}$$
This formulation guarantees that the inflation multiplier is strictly constrained to 1, bounding each agent's gradient second moment purely by its own score function variance and removing the primary catalyst of optimization collapse.

**2. Flexible Agent-Model Mapping: Unifying Shared and Heterogeneous Specialization**
To accommodate varied system topologies, Dr. MAS decouples logical agent definitions from physical execution backends (`wg_id`). In homogeneous or resource-constrained settings (LLM Sharing), multiple logical roles (e.g., solver and verifier) map to a single shared worker group, updating identical model weights via role-differentiated system prompts. In specialized settings (LLM Non-Sharing), distinct logical agents map to independent worker groups, enabling different model architectures (e.g., a 7B planner coupled with a 3B tool operator) to co-evolve independently. The dispatch table `agent_to_wg_mapping` routes rollout generation requests and automatically shards the training buffer $\mathcal{B}$ into per-model sub-batches $\mathcal{B}_{\text{wg}}$, ensuring clean, isolated parameter updates across disparate backends.

**3. Shared GPU Resource Pooling and Lifecycle-Aware Scheduling: Scaling Multi-Actor Post-Training**
Naively extending single-actor RL infrastructure to multi-LLM systems demands dedicated GPU allocations for every active agent, resulting in prohibitive hardware barriers and idle memory fragmentation. Dr. MAS pools all worker groups onto a unified GPU cluster scheduled via Ray Placement Groups with SGLang serving backends. Leveraging a lifecycle-aware manager, each backend implements explicit `resume()` and `offload()` primitives: active backends retain their model weights and KV caches in high-speed GPU memory only during their respective execution turns, dynamically offloading memory footprint when inactive. This allows training multiple independent LLM agents concurrently on the exact same physical GPU footprint as a single-model baseline, incurring negligible switching latency while maintaining high training throughput.

### A Worked Example
Consider a hierarchical three-agent multi-turn search system comprised of a Verifier, a Searcher, and an Answerer:
1. **Initial Invocation**: Given a complex multi-hop question, the orchestrator routes the query to the Verifier (Worker Group 1). The Verifier analyzes existing context, determines evidence is insufficient, and issues a structured search request.
2. **Tool Execution**: The orchestrator invokes the Searcher (Worker Group 2) via the dispatch table. The Searcher outputs query terms, executes retrieval against an E5 index, and integrates external passages into the shared context.
3. **Synthesis & Outcome Evaluation**: The Verifier re-evaluates the accumulated findings, confirms information sufficiency, and transfers execution to the Answerer (Worker Group 3), which compiles the final response. The trajectory receives a binary terminal reward $R^i \in \{0, 1\}$.
4. **Agent-Wise Statistics**: Across 5 rollout iterations for the query, the Searcher is called 6 times across 4 trajectories, while the Verifier runs 14 times across all 5 trajectories. Dr. MAS separately calculates $(\mu_{\text{Searcher}}, \sigma_{\text{Searcher}})$ and $(\mu_{\text{Verifier}}, \sigma_{\text{Verifier}})$, normalizing each agent's individual step advantages against its own active-turn distribution.
5. **Decoupled Optimization**: The aggregated rollout buffer is partitioned into sub-batches by `wg_id`. Both Verifier and Searcher backends receive scale-stabilized gradient updates, preventing sparse, volatile tool-calling steps from blowing up gradients.

## Key Experimental Results

### Main Results
Dr. MAS was evaluated on challenging mathematical reasoning (two-agent loop with Qwen3-4B/8B) and multi-turn search QA (three-agent hierarchy with Qwen2.5-3B/7B) under single-agent, shared-LLM, and non-shared multi-agent configurations.

| Task & Architecture | Benchmark | Metric | Single-Agent GRPO | Multi-Agent Shared GRPO | Multi-Agent Shared Dr. MAS | Multi-Agent Non-Shared GRPO | Multi-Agent Non-Shared Dr. MAS |
|---|---|---|---|---|---|---|---|
| **Math** (Qwen3-4B) | AIME'24 | avg@16 / pass@16 | 38.8 / 63.3 | 39.3 / 64.0 | 39.3 / 63.3 | 42.7 / 73.3 | **46.9** (+4.2) / **80.0** (+6.7) |
|  | AIME'25 | avg@16 / pass@16 | 33.1 / 56.7 | 31.4 / 53.3 | 38.1 (+6.7) / 63.3 (+10.0) | 35.6 / 63.3 | **38.1** (+2.5) / **66.7** (+3.4) |
|  | Overall Avg | avg@16 / pass@16 | 55.9 / 70.9 | 56.8 / 70.7 | 59.0 (+2.2) / 73.2 (+2.6) | 57.5 / 74.4 | **61.1** (+3.6) / **77.7** (+3.3) |
| **Math** (Qwen3-8B) | AIME'24 | avg@16 / pass@16 | 36.0 / 67.3 | 42.7 / 66.7 | 54.8 (+12.1) / 80.0 (+13.3) | 42.9 / 70.0 | **44.6** (+1.7) / **73.3** (+3.3) |
|  | AIME'25 | avg@16 / pass@16 | 32.7 / 50.0 | 31.4 / 53.3 | 39.4 (+8.0) / 70.0 (+16.7) | 31.8 / 53.3 | **41.5** (+9.7) / **56.7** (+3.4) |
|  | Overall Avg | avg@16 / pass@16 | 56.6 / 70.2 | 57.8 / 72.1 | **62.3** (+4.5) / **77.6** (+5.5) | 58.1 / 72.2 | 60.7 (+2.6) / 74.2 (+2.0) |
| **Search** (Qwen2.5-3B) | Overall Avg | avg@16 / pass@16 | 32.5 / 42.8 | 34.8 / 52.9 | 36.7 (+1.8) / 53.8 (+0.9) | 34.5 / 46.7 | **36.9** (+2.4) / **53.0** (+6.3) |
| **Search** (Qwen2.5-7B) | NQ | avg@16 / pass@16 | 46.4 / 57.6 | 45.2 / 60.0 | 47.4 (+2.2) / 60.7 (+0.7) | 27.1 / 39.0 | **47.7** (+20.6) / **59.5** (+20.5) |
|  | PopQA | avg@16 / pass@16 | 47.2 / 53.6 | 43.9 / 55.0 | 45.9 (+2.0) / 57.3 (+2.3) | 20.7 / 27.9 | **46.7** (+26.0) / **57.8** (+29.9) |
|  | HotpotQA | avg@16 / pass@16 | 43.0 / 55.1 | 40.3 / 55.0 | 42.5 (+2.2) / 56.0 (+1.0) | 24.4 / 36.2 | **44.0** (+19.6) / **57.5** (+21.3) |
|  | Overall Avg | avg@16 / pass@16 | 42.1 / 55.6 | 41.5 / 57.0 | 42.5 (+1.1) / 57.7 (+0.7) | 28.0 / 40.5 | **43.8** (+15.8) / **58.3** (+17.8) |

### Ablation Study
On the Qwen2.5-7B non-sharing search task across all benchmarks, the impact of per-agent mean $\mu_k$ versus per-agent standard deviation $\sigma_k$ was evaluated:

| Configuration | Baseline Mean | Baseline Std | avg@16 | pass@16 | Insight |
|---|---|---|---|---|---|
| Vanilla GRPO | Global $\mu$ | Global $\sigma$ | 28.0 | 40.5 | Severe gradient spikes trigger policy collapse; agents avoid calling search |
| Per-Agent Mean Only | Per-agent $\mu_k$ | Global $\sigma$ | 39.1 (+11.1) | 53.5 (+13.0) | Corrects systemic shift between agent expectations |
| Per-Agent Std Only | Global $\mu$ | Per-agent $\sigma_k$ | 42.9 (+14.9) | 57.6 (+17.1) | Calibrating advantage spread yields stronger stabilization than mean shift |
| **Dr. MAS (Full)** | Per-agent $\mu_k$ | Per-agent $\sigma_k$ | **43.8** (+15.8) | **58.3** (+17.8) | Full agent-wise calibration provides optimal gradient conditioning and peak score |

### Key Findings
- **Catastrophic Failure in Non-Shared GRPO**: In Qwen2.5-7B non-shared multi-turn search, uncalibrated global baselines produced violent gradient norm spikes in the Searcher agent (surpassing 80 and encountering NaN values). As a result, the verifier collapsed into never calling the search tool, collapsing accuracy to 28.0% avg@16. Dr. MAS smoothed gradient norms across all agents, restoring and surpassing baseline performance to 43.8%.
- **Dispersal Scaling Exceeds Mean Shift**: The ablation study highlights that calibrating the standard deviation per agent ($\mu, \sigma_k$) delivers greater gains (+14.9%) than calibrating the mean ($\mu_k, \sigma$, +11.1%), proving that differences in reward dispersion across sparse agent activations represent the primary driver of gradient explosion.
- **Heterogeneous Model Efficiency**: Coupling a 7B Verifier with 3B Search and Answer agents maintained accuracy comparable to an all-7B homogeneous configuration while cutting trajectory latency by 31.6% and total API cost by 41.8%.

## Highlights & Insights
- Formulates a clean mathematical proof identifying the mismatch between global advantage baselines and role-specific reward distributions as the root cause of multi-agent RL instability.
- Introduces an elegant, zero-overhead agent-wise normalization formula that completely bounds gradient second moments without requiring learned value critics.
- Solves multi-model RL hardware scalability by combining Ray Placement Groups, SGLang backends, and lifecycle-aware dynamic memory offloading, making multi-LLM co-training viable on standard GPU clusters.

## Limitations & Future Work
- Dr. MAS assumes a terminal scalar outcome reward for the entire trajectory; it does not resolve intermediate credit assignment across heterogeneous roles and multi-step turn sequences.
- Evaluated architectures are restricted to two-agent loops and three-agent hierarchies spanning 3B to 8B parameter models; verification on massive scale models (70B+) and decentralized graph topologies remains open.
- Dynamic GPU offloading introduces CPU-GPU parameter exchange overheads that could constrain training throughput in highly rapid, multi-turn tool-calling loops.

## Related Work & Insights
- **vs GRPO (Shao et al., 2024)**: While GRPO excels at single-model group-relative optimization, Dr. MAS proves it breaks down under multi-agent role heterogeneity and introduces agent-wise empirical statistics to restore optimization stability.
- **vs veRL (Sheng et al., 2024) / ROLL (Wang et al., 2025b)**: Prevailing RL frameworks target single-actor workflows; Dr. MAS provides first-class support for multi-agent orchestration, heterogeneous worker groups, and memory-multiplexed GPU pooling.
- **vs Stronger-MAS (Zhao et al., 2025)**: Unlike Stronger-MAS which relies on external tree-search augmentation, Dr. MAS demonstrates superior reasoning gains through pure, well-conditioned RL policy gradient optimization.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints a critical mathematical flaw in multi-agent group RL and provides an elegant, effective closed-form remedy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across math and search benchmarks, homogeneous and heterogeneous backends, detailed ablations, and gradient tracking.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical proofs, explicit systems architecture, and comprehensive empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Essential milestone for stabilizing and scaling reinforcement learning post-training for cooperative multi-agent LLM systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)
- [\[NeurIPS 2026\] Iterative Critique-and-Routing Controller for Multi-Agent Systems with Heterogeneous LLMs](https://en.papernotes.org/NeurIPS2026/llm_agent/iterative_critique_and_routing_controller_for_multi_agent_systems_with_heterogen/)
- [\[NeurIPS 2026\] FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing](flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive_.md)
- [\[ICLR 2026\] Stronger-MAS: Multi-Agent Reinforcement Learning for Collaborative LLMs](https://en.papernotes.org/ICLR2026/llm_agent/stronger-mas_multi-agent_reinforcement_learning_for_collaborative_llms/)
- [\[NeurIPS 2026\] CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use](cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step.md)

</div>

<!-- RELATED:END -->
