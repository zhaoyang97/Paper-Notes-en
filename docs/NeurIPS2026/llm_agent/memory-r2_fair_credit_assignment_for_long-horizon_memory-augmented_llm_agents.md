---
title: >-
  [Paper Note] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][Memory-Augmented Agents] Tackles unfair credit assignment in multi-session memory RL via LoGo-GRPO, shared extractor-manager co-learning, and curriculum training.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Memory-Augmented Agents
  - Credit Assignment
  - Reinforcement Learning
date: 2026-12-01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.21768](https://arxiv.org/abs/2605.21768)  
**Code**: [https://github.com/xxx](https://github.com/xxx)  
**Area**: LLM Agent  
**Keywords**: Memory-Augmented Agents, Reinforcement Learning, Credit Assignment, LoGo-GRPO, Curriculum Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/memory-r2_fair_credit_assignment_for_long-horizon_memory-augmented_llm_agents/)  

## TL;DR
Addressing the core challenge that divergent memory states cause unfair credit assignment in trajectory-level RL for long-horizon agents, Memory-R2 introduces LoGo-GRPO to combine global trajectory optimization with local rerollouts from shared intermediate memory states, a shared-parameter extractor–manager co-learning scheme, and progressive curriculum training to achieve superior and data-efficient memory policy learning.

## Background & Motivation
Large language model (LLM) agents are rapidly evolving from static text generators into autonomous systems capable of complex planning, tool invocation, and long-horizon interactive engagement. However, bounded by finite context windows, LLMs inherently struggle to preserve consistent user personas, maintain factual coherence, or fulfill multi-step goals across dozens of sequential sessions. To break this ceiling, augmenting agents with explicit external memory banks (e.g., Mem0, A-MEM, MemoryOS) and optimizing memory actions through reinforcement learning (RL, such as Memory-R1 and Mem-α) have emerged as promising paradigms for autonomous memory management.

Nevertheless, training memory agents in multi-session environments introduces fundamental non-stationarity: memory turns an agent's past actions directly into part of its future environment. The specific write, update, or delete operations executed during earlier sessions construct the concrete memory state that subsequent sessions inherit. This breaks the foundational assumption behind group-relative policy optimization methods like GRPO, which assume all rollouts within a comparison group are sampled from identical or statistically uniform effective environments. Once rollouts establish differing memory states, standard trajectory-level normalization compares rollouts across fundamentally divergent environments, causing severe credit assignment bias. Compounded by delayed downstream QA rewards, the training signal cannot distinguish whether a failure stems from a recent faulty operation, corrupted memories written sessions ago, or later overwrites that deleted critical clues.

To resolve this dilemma, memory RL must move beyond naive trajectory-level global normalization and enforce controlled intermediate state comparisons. **The core idea is to propose LoGo-GRPO, an algorithm that preserves global trajectory-level end-to-end optimization while introducing local rerollouts from identical intermediate anchor memory states to yield fair session-level attribution, paired with a shared-parameter extractor–manager co-learning architecture and a progressive session-horizon curriculum.**

## Method

### Overall Architecture
Memory-R2 focuses on constructing an external memory bank $\mathcal{M}$ over a multi-session dialogue trajectory $\mathcal{D}=\{S_t\}_{t=1}^T$. Rather than treating each session as a monolithic black-box transition, each session $S_t$ is split into $K$ chunks $\{x_{t,k}\}_{k=1}^K$. On each chunk, a fact extractor $\pi_{\text{ext}}$ and a memory manager $\pi_{\text{mgr}}$ alternate: the extractor identifies atomic factual candidates $z_{t,k}$ from conversation text, and the manager conditions on both $z_{t,k}$ and the active memory state $\mathcal{M}_{t,k-1}$ to emit structured operations $a_{t,k} \in \{\text{INSERT}, \text{UPDATE}, \text{DELETE}\}$, updating the memory bank deterministically.

For policy optimization, LoGo-GRPO coordinates a dual-branch regime: a global branch samples full-length rollouts and computes trajectory-level advantages based on final memory QA performance, while a local branch stochastically selects intermediate sessions, locks their shared anchor memory states, and executes local rerollouts to compute unconfounded local advantages. Both signals are integrated into a step-level length-normalized surrogate objective under progressive session curriculum stages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Session Trajectory<br/>Sessions split into K Chunks"] --> B["Shared Extractor-Manager Co-Learning<br/>Extract atomic facts + execute INSERT/UPDATE/DELETE"]
    B --> C["Chunk-Wise Multi-Step Memory Bank State Evolution"]
    C --> D["LoGo-GRPO Dual-Branch Credit Assignment"]
    D -->|Global End-to-End| E["Global Trajectory Branch<br/>Downstream QA on terminal memory"]
    D -->|Local Anchor Sampling| F["Local Rerollout Branch<br/>Multiple rollouts from identical state"]
    E & F --> G["Step-Level Length-Normalized Objective<br/>Eliminate role length bias with dual clipping"]
    G --> H["Progressive Session-Horizon Curriculum<br/>Scale from 8 to 16 to 32 sessions"]
```

### Key Designs

**1. LoGo-GRPO: Fair Credit Assignment via Global-Local Dual Branches**
To eliminate the unfairness caused by trajectory divergence under standard GRPO, LoGo-GRPO decouples long-horizon discovery from local attribution. The global branch samples $n$ full rollouts and attributes the terminal memory $\mathcal{M}_T^{(i)}$ performance on QA subset $\mathcal{Q}_t$ to session $t$: $r_{t,i}^{\text{G}} = R(\mathcal{M}_T^{(i)}, \mathcal{Q}_t, T)$, normalizing across the $n$ trajectories to obtain global advantage $\hat{A}_{t,i}^{\text{G}}$. To strip away historical environmental drift, the local branch performs independent Bernoulli sampling with probability $p_{\text{local}}$ at each session; for any selected session $t$, an anchor trajectory $i_0$ is chosen, its pre-session memory state $\mathcal{M}_{t-1}^{(i_0)}$ is restored, and $m$ local rerollouts of session $t$ are sampled. The local immediate reward is:
$$r_{t,j}^{\text{L}} = R(\mathcal{M}_t^{(i_0,j)}, \mathcal{Q}_t, t), \quad j=1,\dots,m$$
Local advantages $\hat{A}_{t,j}^{\text{L}}$ are computed strictly within the $m$ rerollouts sharing the exact same anchor memory. Because all candidate rollouts in this group start from an identical environment, cumulative past errors are factored out, providing unbiased gradients for memory construction operations.

**2. Shared-Parameter Extractor–Manager Co-Learning & Length-Normalized Step-Level RL**
Prior memory systems often isolate extraction from management or tune only one module. Memory-R2 unifies memory formation (extraction) and memory evolution (management) into a single base model (Qwen2.5-7B-Instruct) steered by role-specific prompts $p_{\text{ext}}$ and $p_{\text{mgr}}$. This parameter-sharing design reduces memory footprint and fosters joint latent representations. However, fact extraction produces descriptive sentences while memory management outputs short JSON action tuples; token-level RL would assign disproportionate loss weights to verbose extraction outputs. Memory-R2 resolves this through length-normalized step-level RL, treating each extraction or management call as a distinct generation step $u$ (over token set $\mathcal{U}_u$) and aggregating step ratios $\rho_u$ and advantages $\bar{A}_u$:
$$\rho_u = \exp\left(\frac{1}{|\mathcal{U}_u|}\sum_{\ell \in \mathcal{U}_u} \log \frac{\pi_\theta(y_\ell \mid h_\ell)}{\pi_{\theta_{\text{old}}}(y_\ell \mid h_\ell)}\right), \qquad \bar{A}_u = \frac{1}{|\mathcal{U}_u|}\sum_{\ell \in \mathcal{U}_u} A_\ell$$
By weighting each generation step equally regardless of length, and optimizing via a dual-clipped surrogate loss (dual-clipping constant $c>1$), the shared policy remains free from verbosity bias.

**3. Progressive Session-Horizon Curriculum Learning**
Training directly on 32-session trajectories before the policy masters basic memory manipulation is intrinsically brittle: early invalid writes or erroneous deletions cascade forward, corrupting dozens of subsequent sessions and inducing policy collapse. Memory-R2 introduces a progressive curriculum expanding from 8 to 16 to 32 sessions across training stages. In Stage 1 (8 sessions), the model learns reliable atomic extraction and non-destructive operations under minimal error propagation; in Stage 2 (16 sessions), deeper temporal dependencies and fact overwriting are introduced; in Stage 3 (32 sessions), the model refines full long-horizon dynamics from a pre-stabilized checkpoint. Best validation checkpoints from each stage initialize the next, safeguarding training stability.

### Loss & Training
The framework adopts a judge-free reward function. For question set $\mathcal{Q}_t$ attributed to session $t$, QA accuracy is measured via token-level $\text{F1}(\hat{a}, a^*)$. A compression penalty $\text{Comp}(\mathcal{M}, t)$ penalizes memory size whenever its token count exceeds an $\alpha$ fraction of cumulative input tokens. The session reward is:
$$R(\mathcal{M}, \mathcal{Q}_t, t) = \text{QA}(\mathcal{M}, \mathcal{Q}_t) - \lambda_{\text{comp}} \text{Comp}(\mathcal{M}, t)$$
with default compression factor $\lambda_{\text{comp}}=0.3$. Policy optimization uses the step-level length-normalized surrogate objective $\mathcal{L}(\theta)$ augmented with token-level entropy and KL divergence penalties ($\beta_{\text{kl}}=10^{-3}, \beta_{\text{ent}}=10^{-3}$).

## Key Experimental Results

### Main Results
Evaluation on the long-term conversational memory benchmark LoCoMo (all base models controlled to Qwen2.5-7B-Instruct, with matching 7B answer agents across baselines):

| Model | Multi-hop F1 | Single Hop F1 | Temporal F1 | Open Domain F1 | Overall F1 | Overall B1 | Overall J (Judge) |
|---|---|---|---|---|---|---|---|
| RAG | 9.57 | 8.67 | 8.35 | 11.84 | 8.97 | 7.27 | 12.17 |
| A-MEM | 18.92 | 30.58 | 23.67 | 14.73 | 26.08 | 21.78 | 40.78 |
| Mem0 | 24.96 | 32.74 | 33.16 | 20.31 | 30.61 | 23.55 | 53.30 |
| MemoryOS | 29.55 | 40.85 | 26.26 | 21.03 | 34.64 | 29.36 | 51.26 |
| MEM1 | 17.15 | 28.05 | 31.77 | 22.67 | 26.55 | 21.38 | 50.78 |
| MemAgent | 35.95 | 50.55 | 23.15 | 29.20 | 40.72 | 33.36 | 71.52 |
| Memory-R1 | 33.64 | 46.86 | 47.75 | 23.55 | 43.14 | 36.44 | 61.51 |
| **Memory-R2 (Ours 7B)** | **38.41** | **54.06** | **59.65** | 20.76 | **50.60** | **44.01** | **80.99** |
| Memory-R2 (GPT-OSS 120B Answerer) | 36.37 | 50.98 | 62.48 | **30.22** | 49.67 | 43.77 | 87.10 |

### Ablation Study
Ablations conducted with Qwen2.5-7B memory modules and fixed GPT-OSS-120B answer agent on LoCoMo. M-Fail measures the percentage of ground-truth evidence turn IDs missing from the memory bank (lower is better):

| Config | F1 (%) | BLEU-1 (%) | Judge (%) | M-Fail (%) ↓ | Note |
|---|---|---|---|---|---|
| **LoGo-GRPO (full model)** | **49.67** | **43.77** | **87.10** | **6.72** | full model |
| Standard GRPO | 46.62 | 40.97 | 82.76 | 10.20 | -3.05 F1 without local anchor rerollouts |
| w/o curriculum (-curriculum) | 24.12 | 20.67 | 45.99 | 46.50 | -25.55 F1; direct 32-session training collapses |
| w/o length norm. (-length norm.) | 43.53 | 38.10 | 77.20 | 8.30 | -6.14 F1 due to token-length verbosity bias |
| Single agent | 39.14 | 33.93 | 72.63 | 18.00 | -10.53 F1 without extractor-manager role split |
| Separate params | 44.31 | 38.59 | 78.89 | 33.00 | M-Fail jumps to 33.00% without parameter sharing |
| Train memory manager only | 45.34 | 39.99 | 81.20 | 16.10 | -4.33 F1 without RL-tuned extraction |
| Train fact extractor only | 28.30 | 24.41 | 52.90 | 56.50 | M-Fail surges to 56.50% without manager training |

### Key Findings
- **Local rerollouts and curriculum prevent training collapse**: Without curriculum learning, training directly on 32 sessions experiences catastrophic failure (validation F1 plummets from 0.47 to 0.27 while M-Fail exceeds 70%), whereas progressive scaling keeps M-Fail under 7%; LoGo-GRPO consistently adds +3.05 F1 over standard GRPO across all curriculum stages.
- **Remarkable sample efficiency and OOD generalization**: Memory-R2 trains its memory policy on just two LoCoMo dialogues (328 QA pairs), yet generalizes strongly to out-of-distribution benchmarks (e.g., LongMemEval-oracle F1 increases from 27.88 to 50.60; strong improvements on MSC-Self-Instruct and MemBench) and scales effectively down to 3B models (Qwen2.5-3B F1 surges from 10.3 to 46.8).
- **Reduced inference latency via concise generation**: RL training discourages redundant long-tail outputs and prompts more concise, information-dense extractions and edits, noticeably reducing per-conversation inference latency on both 3B and 7B backbones.

## Highlights & Insights
- **Diagnosing the non-stationary nature of agent memory**: The paper pinpoints the exact mechanism behind RL instability in memory agents: actions shape future environment states, making standard group-relative advantage normalization inherently unfair.
- **Shared-parameter dual-role prompting with length normalization**: Implementing both fact extractor and memory manager on a shared backbone via prompt conditioning saves substantial GPU memory while avoiding verbosity collapse through step-level length normalization.
- **Extremely high data efficiency**: Transforming long-horizon memory management using only 2 training conversations demonstrates that clean credit signals and proper curriculum matter far more than large-scale dataset volume.

## Limitations & Future Work
- **Text-only conversational scope**: The framework is currently validated on textual dialogues; extending fair credit assignment to multimodal streaming memory (e.g., embodied robotics, continuous video logs) remains open.
- **Local rerollout computational overhead**: Although Bernoulli session sampling curbs cost, rerolling intermediate states still incurs additional forward passes during RL trajectory collection.
- **Privacy and security of persistent state**: Highly persistent and accurate memory poses potential privacy risks regarding sensitive personal data retention, requiring future integration of explicit unlearning and compliance-aware reward mechanisms.

## Related Work & Insights
- **vs Mem0 / MemoryOS**: Prior frameworks rely predominantly on prompt-engineered heuristics or graph schemas; Memory-R2 keeps a clean modular design and optimizes the full memory lifecycle directly via reinforcement learning.
- **vs Memory-R1 / Mem-α**: Existing RL memory works evaluate actions only through delayed end-to-end outcome rewards; LoGo-GRPO explicitly tackles state divergence via local rerollouts from shared intermediate memory anchors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the non-stationary credit assignment challenge in memory RL and solves it elegantly with LoGo-GRPO.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive tests across multiple benchmarks, model scales, answerers, with thorough ablations and M-Fail diagnostic tracking.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical modeling, lucid prose, and well-structured diagrams.
- Value: ⭐⭐⭐⭐⭐ High engineering and research utility for building stable, sample-efficient long-term memory agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi_agent_llm_deci/)
- [\[NeurIPS 2026\] Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents](auto_dreamer_learning_offline_memory_consolidation_for_language_agents.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)

</div>

<!-- RELATED:END -->
