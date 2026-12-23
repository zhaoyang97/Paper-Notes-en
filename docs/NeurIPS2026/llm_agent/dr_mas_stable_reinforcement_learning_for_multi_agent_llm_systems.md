---
title: >-
  [Paper Note] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems
description: >-
  [NeurIPS 2026][LLM Agent][multi-agent systems] Dr. MAS identifies gradient-norm explosion in cooperative multi-agent LLM systems under GRPO caused by global baseline mismatch with heterogeneous agent reward distributions, resolving it via per-agent advantage normalization and lifecycle-aware GPU pooling.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "multi-agent systems"
  - "reinforcement learning post-training"
  - "group relative policy optimization"
  - "advantage normalization"
  - "gradient stability"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/) for clean math rendering, diagrams, and cross-venue search.

# Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08847](https://arxiv.org/abs/2602.08847)  
**Code**: [https://langfengq.github.io/DrMAS](https://langfengq.github.io/DrMAS)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, reinforcement learning post-training, group relative policy optimization, advantage normalization, gradient stability  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/)  

## TL;DR
Dr. MAS identifies gradient-norm explosion in cooperative multi-agent LLM systems under GRPO caused by global baseline mismatch with heterogeneous agent reward distributions, resolving it via per-agent advantage normalization and lifecycle-aware GPU pooling.

## Background & Motivation
Multi-agent systems (MAS) driven by large language models (LLMs) have achieved notable breakthroughs in long-horizon mathematical deduction, deep web search, and agentic software development by decomposing complex goals across role-specialized agents. To advance autonomous reasoning and tool use, reinforcement learning from verifiable rewards (RLVR) has emerged as an essential post-training recipe. However, existing LLM RL literature primarily focuses on single-actor pipelines; directly applying critic-free group-based optimization (such as GRPO) to multi-agent architectures frequently encounters extreme gradient-norm spikes and numerical collapse (NaN), destabilizing multi-agent cooperative learning or leading policies to prematurely abandon sub-agent invocations.

This instability stems from the fundamental tension between heterogeneous agent role distributions and global advantage normalization. In a cooperative multi-agent pipeline, distinct agents operate across wildly different invocation frequencies and context spaces (e.g., high-level verification and planning versus low-level retrieval and execution). Consequently, their empirical reward distributions exhibit persistent divergence in both mean and variance. Standard GRPO computes a single global mean and variance across the entire group trajectory, imposing an artificial shift on individual agents that continually operate above or below the global mean. In theoretical terms, this mismatches the per-agent reward statistics, inflating the second moment of each agent's policy gradient proportionally to its normalized mean deviation and variance ratio. Concurrently, existing distributed RL backends (such as veRL and OpenRLHF) assume a single actor architecture, where allocating static, isolated GPU clusters for each distinct agent incurs severe GPU memory fragmentation and idle execution overhead.

This paper tackles the challenge by mathematically analyzing the inflation term in multi-agent policy gradient moments and providing an infrastructure-level dynamic actor scheduler. **Core idea: normalize advantages on a per-agent basis using each agent's empirical active-step reward statistics to eliminate gradient inflation, combined with a unified GPU resource pool and lifecycle-aware offload/resume scheduling for hardware-efficient co-training.**

## Method

### Overall Architecture
Dr. MAS presents an end-to-end multi-agent reinforcement learning pipeline that bridges theoretical stability guarantees with distributed execution efficiency. The overall loop comprises three main stages: distributed rollout collection across pluggable multi-agent orchestrations, agent-wise advantage normalization computed over active-step subsets, and micro-batch partitioning with independent policy updates across physical worker groups.

The system natively supports both parameter-shared and heterogeneous non-shared LLM configurations over a unified GPU pool, using lifecycle-aware backend management to dynamically schedule models on demand.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task instruction input x ~ p(X)"] --> B["Multi-agent orchestration rollout<br/>Sample N trajectories and track active steps"]
    B --> C["Agent-wise advantage normalization<br/>Form active subsets Y_k and compute A_agent with local stats"]
    C --> D["Worker group batch dispatch<br/>Partition aggregated batch B into B_wg by worker group ID"]
    D --> E["Lifecycle-aware backend scheduling<br/>Unified GPU pool dynamic resume and offload"]
    E --> F["Policy optimization & gradient update<br/>Independent clipped updates per model backend"]
```

### Key Designs

**1. Agent-wise advantage normalization: eliminating gradient inflation from heterogeneous role statistics**

Standard GRPO calculates a single trajectory-level advantage baseline using group mean $\mu$ and standard deviation $\sigma$: $A_{\text{global}}^i = (R^i - \mu) / \sigma$. In a multi-agent system, an agent $k$ only executes on a subset of interaction steps (denoted as active-step action set $\mathcal{Y}_k = \{a_t^i \mid k_t^i = k\}$). The authors theoretically prove that under unclipped policy gradients, the second moment of agent $k$'s gradient satisfies:
$$\mathbb{E}_{\bm{a}_t^i \sim \mathcal{Y}_k}\big[\|\tilde{g}_k^{\mathrm{global}}\|^2\big] = \mathbb{E}_{\bm{a}_t^i \sim \mathcal{Y}_k}\big[\|z_{i,t}^{(k)}\|^2\big] \cdot \frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2} + \Delta_k$$
where the scaling factor $\frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2}$ is the primary driver of gradient explosion. When agent $k$'s conditional mean $\mu_k$ deviates from $\mu$, or its conditional variance $\sigma_k^2$ significantly exceeds $\sigma^2$, the second moment grows unboundedly. Dr. MAS replaces global statistics with action-weighted per-agent empirical statistics:
$$A_{\text{agent}}^{i,k} = \frac{R^i - \mu_k}{\sigma_k + \varepsilon}, \quad \mu_k = \frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} R^i, \quad \sigma_k^2 = \frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} (R^i - \mu_k)^2$$
Because $\mathcal{Y}_k$ captures all active tokens produced by agent $k$, this formulation calibrates the scaling multiplier $(\sigma_k^2 + (\mu_k - \mu_k)^2)/\sigma_k^2 = 1$, bounding each agent's gradient second moment strictly to its own policy score variance and suppressing gradient spikes during training.

**2. Flexible logical-to-physical model assignment: decoupling roles from computational backends**

Cooperative multi-agent architectures require versatility in parameter allocation: agents can either share a single foundation LLM differentiated via system prompts, or employ distinct models tailored to specific roles. Dr. MAS constructs explicit bidirectional mapping tables `wg_to_agents_mapping` and `agent_to_wg_mapping`. In shared configurations, multiple logical agents route to a single LLM worker group for unified batch inference and weight reuse; in non-shared configurations, distinct models receive dedicated worker groups with agent-specific hyperparameters (such as learning rate `actor.optim.lr` and clipping thresholds). Collected interaction steps are seamlessly routed to their designated model backends.

**3. Lifecycle-aware unified GPU pooling: efficient co-training of multiple actors**

Allocating dedicated, static GPU resources to every sub-agent creates severe memory fragmentation and GPU underutilization. Dr. MAS co-locates all actor rollout backends on a unified GPU pool scheduled via Ray placement groups and powered by SGLang. Each backend exposes `resume()` and `offload()` interfaces: inactive models release active parameters and KV cache from GPU memory during multi-turn orchestration, while currently executing agents are scheduled on demand. During the optimization phase, worker groups sequentially execute micro-batch gradient updates, enabling multiple medium-to-large LLM agents to be co-trained on constrained cluster hardware.

### A Worked Example
Consider a three-agent hierarchical search QA setup (Verifier, Search, Answer):
1. **Orchestrated interaction**: Given a multi-hop query, the Top-level Verifier checks context completeness and delegates to the Search agent. After 2 retrieval iterations, the Verifier finds the evidence sufficient and hands over to the Answer agent for synthesis. Step logs record the executing agent index $k_t^i \in \{1, 2, 3\}$.
2. **Per-agent statistics calculation**: In a rollout group of 5 trajectories, the Search agent is invoked 6 times across selected trajectories, yielding high variance in terminal rewards. Meanwhile, the Answer agent executes once per trajectory with higher average rewards. Dr. MAS computes separate statistical pairs $(\mu_1, \sigma_1)$, $(\mu_2, \sigma_2)$, and $(\mu_3, \sigma_3)$.
3. **Calibrated updates**: When trajectory 1 succeeds ($R^1 = 1$), the Answer agent receives advantage $(1 - \mu_3)/\sigma_3$, while Search actions in step 1 are normalized by $(1 - \mu_2)/\sigma_2$. The variance discrepancies of the Search agent cannot distort the gradient updates of the Verifier or Answer models, enabling smooth PPO-clip updates across respective worker groups.

### Loss & Training
Each worker group $g$ updates its policy parameters on partitioned batch $\mathcal{B}_g$ with the clipped surrogate objective:
$$\mathcal{J}_k(\theta_k) = \mathbb{E}\left[\frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} \min\left(\rho_{\theta_k}(\bm{a}_t^i) A_{\text{agent}}^{i,k}, \, \text{clip}\big(\rho_{\theta_k}(\bm{a}_t^i), 1 \pm \epsilon\big) A_{\text{agent}}^{i,k}\right)\right]$$
where $\rho_{\theta_k}(\bm{a}_t^i) = \frac{\pi_{\theta_k}(\bm{a}_t^i \mid \bm{s}_t^i)}{\pi_{\theta_k^{\text{old}}}(\bm{a}_t^i \mid \bm{s}_t^i)}$ denotes the importance sampling ratio, with an optional KL divergence penalty. Math reasoning tasks employ a two-agent loop (up to 2 loops, learning rate $1 \times 10^{-6}$, group size 8); multi-turn search tasks employ a three-agent hierarchy (up to 4 turns, group size 5).

## Key Experimental Results

### Main Results
The authors evaluate Dr. MAS on multi-agent mathematical reasoning (Qwen3-4B / 8B) and multi-turn search QA (Qwen2.5-3B / 7B) across shared and non-shared parameter configurations.

In mathematical reasoning across 6 benchmark datasets (AIME'24, AIME'25, AMC'23, MATH500, Minerva, OlympiadBench):

| Model Backbone | Training Setup | Algorithm | avg@16 | pass@16 | Gain (vs. GRPO) |
|---|---|---|---|---|---|
| Qwen3-4B | Single-Agent | GRPO | 55.9 | 70.9 | Single-agent baseline |
| Qwen3-4B | Multi-Agent Shared | GRPO | 56.8 | 70.7 | Shared baseline |
| Qwen3-4B | Multi-Agent Shared | **Dr. MAS** | **59.0** | **73.2** | +2.2 avg@16 / +2.6 pass@16 |
| Qwen3-4B | Multi-Agent Non-Shared | GRPO | 57.5 | 74.4 | Non-shared baseline |
| Qwen3-4B | Multi-Agent Non-Shared | **Dr. MAS** | **61.1** | **77.7** | +3.6 avg@16 / +3.3 pass@16 |
| Qwen3-8B | Multi-Agent Shared | GRPO | 57.8 | 72.1 | Shared baseline |
| Qwen3-8B | Multi-Agent Shared | **Dr. MAS** | **62.3** | **77.6** | +4.5 avg@16 / +5.5 pass@16 |
| Qwen3-8B | Multi-Agent Non-Shared | GRPO | 58.1 | 72.2 | Non-shared baseline |
| Qwen3-8B | Multi-Agent Non-Shared | **Dr. MAS** | **60.7** | **74.2** | +2.6 avg@16 / +2.0 pass@16 |

In multi-turn search tool calling evaluated on Qwen2.5-7B across 7 benchmarks:

| Benchmark | Single-Agent GRPO (avg/pass) | Multi-Agent Non-Shared GRPO (avg/pass) | Multi-Agent Non-Shared **Dr. MAS** (avg/pass) | Gain (Δ avg / Δ pass) |
|---|---|---|---|---|
| NQ | 46.4 / 57.6 | 27.1 / 39.0 | **47.7** / **59.5** | +20.6 / +20.5 |
| TriviaQA | 63.1 / 72.4 | 53.1 / 64.4 | **63.4** / **72.7** | +10.3 / +8.3 |
| PopQA | 47.2 / 53.6 | 20.7 / 27.9 | **46.7** / **57.8** | +26.0 / +29.9 |
| HotpotQA | 43.0 / 55.1 | 24.4 / 36.2 | **44.0** / **57.5** | +19.6 / +21.3 |
| 2Wiki | 40.6 / 61.6 | 30.3 / 51.2 | **45.4** / **68.1** | +15.1 / +16.9 |
| MuSiQue | 17.8 / 34.6 | 8.3 / 18.1 | **19.4** / **34.9** | +11.1 / +16.8 |
| Bamboogle | 36.7 / 54.4 | 31.9 / 46.4 | **39.8** / **57.6** | +7.9 / +11.2 |
| **Search Average** | 42.1 / 55.6 | 28.0 / 40.5 | **43.8** / **58.3** | **+15.8 / +17.8** |

### Ablation Study
On the multi-turn search QA task with non-shared Qwen2.5-7B, the authors ablate mean and variance baselines:

| Normalization Config | Mean Baseline | Std Baseline | avg@16 | pass@16 | Analysis |
|---|---|---|---|---|---|
| Global Baseline $(\mu, \sigma)$ | Global $\mu$ | Global $\sigma$ | 28.0 | 40.5 | Vanilla GRPO: severe gradient spikes cause search agent collapse |
| Agent Mean Only $(\mu_k, \sigma)$ | Agent $\mu_k$ | Global $\sigma$ | 39.1 | 53.5 | Calibrating mean shift recovers stability (+11.1 avg / +13.0 pass) |
| Agent Std Only $(\mu, \sigma_k)$ | Global $\mu$ | Agent $\sigma_k$ | 42.9 | 57.6 | Calibrating variance scale yields larger gain (+14.9 avg / +17.1 pass) |
| **Full Agent-Wise $(\mu_k, \sigma_k)$** | Agent $\mu_k$ | Agent $\sigma_k$ | **43.8** | **58.3** | **Dr. MAS**: removes dominant inflation term, best overall (+15.8 / +17.8) |

### Key Findings
- **Gradient spikes cause behavioral collapse**: When vanilla GRPO trains the non-shared Qwen2.5-7B search system, the search agent's gradient norm exceeds 80 and triggers NaN values. To prevent reward drops, the model learns a degenerate shortcut—completely refusing to call the search agent—collapsing performance to 28.0. Dr. MAS maintains smooth gradient norms and recovers healthy multi-agent coordination.
- **Heterogeneous model assignment cuts inference budget**: In hierarchical search, assigning Qwen2.5-7B to the top-level Verifier while deploying lightweight Llama-3.2-3B-Instruct for Search and Answer achieves accuracy comparable to the all-7B configuration, while reducing latency by 31.6% and API inference cost by 41.8%.
- **Variance mismatch is the primary volatility factor**: In the ablation study, adjusting the agent-wise standard deviation $(\mu, \sigma_k)$ delivers a +14.9% gain versus +11.1% for the mean $(\mu_k, \sigma)$, confirming that disparate reward dispersion across invocation frequencies is the main destabilizer.

## Highlights & Insights
- Theoretical rigor meets practical simplicity: Rather than introducing auxiliary critic networks or ad-hoc value clipping, the paper isolates the exact gradient-moment inflation factor in multi-agent GRPO and provides a clean closed-form remedy using per-agent statistics.
- Shared GPU resource abstraction: Lifecycle-aware offload and resume primitives allow heterogeneous models to execute on a shared hardware pool without permanent GPU memory residency.
- Heterogeneous deployment validation: Demonstrates that reinforcing multi-agent workflows with specialized, smaller sub-agents preserves full system reasoning capacity at substantially reduced operational cost.

## Limitations & Future Work
- Credit assignment across steps: Normalizing rewards within agents stabilizes gradient scales but does not yet tackle step-level or turn-level temporal credit assignment within long trajectories.
- Evaluated topology scale: Empirical studies focus on two-agent loops and three-agent hierarchies; validation on larger, decentralized mesh collaboration networks or 70B+ model configurations remains open for future research.

## Related Work & Insights
- **vs GRPO / Dr. GRPO**: Traditional group-relative algorithms assume single-agent trajectories; Dr. MAS extends group-relative normalization to multi-agent settings by proving and correcting agent-specific gradient inflation.
- **vs veRL / AReaL**: Existing open-source RL systems are optimized for single-LLM actor pipelines; Dr. MAS provides dynamic model pooling, per-agent configurations, and multi-model co-training.
- **vs MARSHAL / SPIRAL**: Self-play RL frameworks are predominantly tailored to dyadic competitive games; Dr. MAS focuses on cooperative, heterogeneous multi-agent workflows with verifiable rewards.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints the mathematical root of gradient explosion in multi-agent GRPO and formulates an elegant, grounded remedy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across math reasoning and multi-turn search with detailed ablations, gradient tracking curves, and cost analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent system architecture descriptions, and clean experimental tables.
- Value: ⭐⭐⭐⭐⭐ Essential theoretical and systems blueprint for extending LLM post-training from isolated models to cooperative multi-agent ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Stronger-MAS: Multi-Agent Reinforcement Learning for Collaborative LLMs](https://en.papernotes.org/ICLR2026/llm_agent/stronger-mas_multi-agent_reinforcement_learning_for_collaborative_llms/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] COOP2: Defining, Observing, and Repairing Cooperation in LLM Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/coop2_defining_observing_and_repairing_cooperation_in_llm_multi_agent_systems/)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)

</div>

<!-- RELATED:END -->
