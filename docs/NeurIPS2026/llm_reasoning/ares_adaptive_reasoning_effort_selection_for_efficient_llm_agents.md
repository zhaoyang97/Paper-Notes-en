---
date: 2026-10-29
content_hash: 3f1f8164922bb907
description: '[NeurIPS 2026][Reasoning][LLM agents] Ares introduces a lightweight
  per-step reasoning router that adaptively selects the minimum sufficient reasoning
  effort level for each step in multi-turn agent interactions, cutting reasoning tokens
  by up to 52.7% while preserving task success rates.'
tags:
- NeurIPS 2026
- Reasoning
- LLM agents
- reasoning effort selection
- test-time compute efficiency
- dynamic budget allocation
- reinforcement learning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# Ares: Adaptive Reasoning Effort Selection for Efficient LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2603.07915](https://arxiv.org/abs/2603.07915)  
**OpenReview**: [https://openreview.net/forum?id=VbY7iyZuyN](https://openreview.net/forum?id=VbY7iyZuyN)  
**Paper**: [https://arxiv.org/abs/2603.07915](https://arxiv.org/abs/2603.07915)  
**Area**: Reasoning  
**Keywords**: LLM agents, reasoning effort selection, test-time compute efficiency, dynamic budget allocation, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents/)  

## TL;DR
Ares introduces a lightweight per-step reasoning router that adaptively selects the minimum sufficient reasoning effort level for each step in multi-turn agent interactions, cutting reasoning tokens by up to 52.7% while preserving task success rates.

## Background & Motivation
Recent advancements in reasoning large language models have dramatically empowered autonomous agents across multi-step environments including tool execution, web navigation, and deep-research tasks. By generating extensive chain-of-thought traces before executing actions, these agents can perform rigorous state exploration and plan ahead. However, accumulating thousands of thinking tokens across lengthy trajectories leads to prohibitive computational costs and latency. While modern models (such as GPT-5, Gemini-3, and gpt-oss-20b) now expose configurable reasoning effort levels (e.g., low, medium, and high modes), deployed systems predominantly rely on static, uniform configurations across all decision turns.

Uniform configurations create a severe dilemma between computational efficiency and agent effectiveness. Applying a fixed low-effort mode indiscriminately slashes computational expenses but triggers catastrophic task failure—for instance, dropping success rates by nearly 20% on gpt-oss-20b—due to cascading errors during delicate state transitions. Conversely, locking the agent to a fixed high-effort mode squanders substantial resources on trivial steps, such as opening a landing URL or confirming straightforward tool outputs, while sometimes inducing overthinking and action deviation. Furthermore, cross-model routing approaches suffer from non-monotonic performance-cost curves and forfeit the key system advantage of KV cache reuse across sequential turns.

To resolve these tensions, this paper targets intra-model reasoning effort modulation tailored specifically for multi-turn agent decision processes. **Core idea: decouple long-horizon reasoning effort allocation into step-wise minimum sufficient effort identification, fine-tune a lightweight router to jointly produce state complexity rationales and effort predictions, and refine the policy via sequence-level reinforcement learning (GRPO) to mitigate overthinking and optimize the accuracy-efficiency trade-off.**

## Method

### Overall Architecture
The Ares framework introduces a compact router model $\mathcal{M}_{\text{router}}$ (e.g., Qwen3-1.7B) that operates alongside the primary agent $\mathcal{M}_{\text{agent}}$. At each interaction turn $t$, given the accumulated interaction history $h_t$ and the latest observation $o_t$, the router first synthesizes a concise thinking rationale $r_t$ and predicts the lowest appropriate reasoning effort $e_t \in \{e_{\text{low}}, e_{\text{mid}}, e_{\text{high}}\}$. The base agent then performs reasoning under effort level $e_t$ and outputs action $a_t$, maintaining unbroken KV cache continuity throughout the entire trajectory.

To train the router, Ares establishes an automated pipeline that synthesizes robust step-wise supervision from concise reference rollouts, performs supervised fine-tuning (SFT) with explicit rationale generation, and fine-tunes the router via Group Relative Policy Optimization (GRPO) under a normalized cost penalty:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Interaction History & Current Observation<br/>(h_t, o_t)"] --> B["Stage 1: Reference Trajectory Collection<br/>filter concise successful rollouts & isolate steps"]
    B --> C["Stage 2: Minimum Sufficient Effort Annotation<br/>multi-trial verification & lowest-cost label selection"]
    C --> D["Stage 3: Rationale Generation & Router SFT<br/>3-5 sentence state complexity justification & cold-start"]
    D --> E["Stage 4: GRPO Reinforcement Learning<br/>normalized cost penalty & high-variance prompt filtering"]
    E --> F["Lightweight Router Predicts e_t with Rationale r_t"]
    F --> G["Agent Generates a_t with Reused KV Cache"]
```

### Key Designs

**1. Reference Trajectory Decoupling and Step-wise Effort Verification: breaking combinatorial search into isolated step evaluations**

Searching for optimal token allocation across the entire multi-step search space $|\mathcal{E}|^T$ is computationally intractable and easily corrupted by compounding step errors. Ares bypasses this exponential barrier by anchoring evaluation on high-quality reference trajectories. For each task $x$, the agent is prompted under the maximum reasoning level $e_{\text{high}}$ to generate multiple successful rollouts, from which the most concise trajectory $\tau^*=(o_1, a_1^*, \dots, o_T, a_T^*)$ is selected. Fixing this concise sequence isolates each decision point, converting sequential budget optimization into independent single-turn labeling tasks. For every turn $t$, given the fixed historical prefix $(h_t, o_t)$, candidate levels $e \in \{e_{\text{low}}, e_{\text{mid}}, e_{\text{high}}\}$ are sampled independently $K$ times (with $K=3$). A reasoning level qualifies as sufficient only if it replicates the ground-truth action $a_t^*$ in at least $M$ out of $K$ trials:
$$\mathcal{C}_t = \left\{ e \in \mathcal{E} \;\middle|\; \sum_{k=1}^K \mathcal{V}(\hat{a}_{t,k}^{(e)}, a_t^*) \ge M \right\}$$
where the verification operator $\mathcal{V}$ assesses functional equivalence tailored to domains (exact tool and parameter matching in tool use, element targeting in web navigation, and semantic consistency checking via LLM judges for natural language actions and search queries). The minimal sufficient level in $\mathcal{C}_t$ is selected as the step ground-truth label $y_t$.

**2. State Complexity Rationale Generation and Supervised Fine-Tuning: endowing lightweight routers with explicit reflection**

Directly projecting a dense, heterogeneous context history into a discrete three-way decision label often causes small models to fail to generalize. Ares deploys a powerful teacher LLM (such as GPT-5) to inspect the historical state $(h_t, o_t)$ along with ground-truth label $y_t$, producing a concise rationale $r_t$ restricted to 3–5 sentences. The generated rationale explicitly evaluates observation perceptual difficulty, assesses task milestone progress, and quantifies the cognitive risk of the upcoming sub-goal. The router (Qwen3-1.7B) is fine-tuned on the composite dataset $\mathcal{D}=\{(h_t, o_t, r_t, y_t)\}$ using standard next-token prediction, learning to articulate internal reflections within `<think>` tags before emitting the discrete effort label. This rationale functions as a low-cost cognitive bridge, substantially elevating routing accuracy.

**3. Normalized Cost-Penalized Reinforcement Learning via GRPO: counteracting myopic SFT and curbing overthinking**

While SFT instills greedy step-wise optimality, it fails to account for recovery from upstream sub-optimal choices and lacks sequence-level contrastive signals on cumulative token expenditures. Ares addresses this by advancing the router with Group Relative Policy Optimization (GRPO). The composite trajectory reward incorporates a task outcome reward $R_{\text{out}}$ ($+5.0$ upon success, $0.0$ on failure), a formatting penalty $R_{\text{form}}$ ($-1.0$ if templates are violated), and a trajectory-averaged reasoning cost penalty $R_{\text{cost}}$:
$$R(\tau) = \begin{cases} R_{\text{out}} + \frac{1}{T}\sum_{t=1}^T c(e_t) + R_{\text{form}}, & \text{if task succeeds} \\ R_{\text{out}} + R_{\text{form}}, & \text{otherwise} \end{cases}$$
where the step-wise penalty is defined as $c(e_{\text{low}})=-0.2$, $c(e_{\text{mid}})=-0.5$, and $c(e_{\text{high}})=-1.0$. Restricting the cost penalty strictly to successful rollouts prevents the router from learning trivial policies that deliberately abort difficult queries to save tokens. Furthermore, filtering out zero-success instances and selecting training prompts displaying high reward variance (top 30%) forces the optimization to target scenarios where adaptive calculation allocation directly governs the Pareto efficiency frontier, successfully suppressing counterproductive overthinking in high-effort regimes.

### Loss & Training
During the SFT stage, Qwen3-1.7B is fine-tuned for 3 epochs with a global batch size of 64, learning rate $5 \times 10^{-6}$, warmup ratio 0.1, and weight decay 0.01. During GRPO reinforcement learning, the router generates $G=16$ outputs per prompt over a maximum context of 4,096 tokens, optimized via Adam with a constant learning rate of $1.5 \times 10^{-6}$, a KL divergence penalty of 0.01, and a global batch size of 32 across 5 epochs.

## Key Experimental Results

### Main Results
Evaluated on gpt-oss-20b across tool-use interaction (TAU-Bench Retail and Airline), deep research (BrowseComp-Plus), and web navigation (WebArena). Performance metrics comprise accuracy/success rate (Acc), total reasoning tokens ($T_{\text{total}}$), per-task average tokens ($T_{\text{task}}$), and per-step average tokens ($T_{\text{step}}$).

| Benchmark / Domain | Policy Setting | Success / Acc. (%) | Total Tokens ($T_{\text{total}}$) | Per-task Tokens ($T_{\text{task}}$) | Token Reduction vs. High |
|---|---|---|---|---|---|
| **TAU-Bench (Retail)** | Fixed Low | 35.0 | 25k | 223 | -97.5% (Acc. drops by 19.8%) |
| | Fixed Medium | 47.3 | 137k | 1,198 | -86.4% |
| | Fixed High | 54.8 | 1,007k | 8,756 | Baseline (0.0%) |
| | GPT-5 Router | 40.0 | 132k | 1,148 | Severe proprietary router overhead |
| | **Ares (SFT)** | **54.8** | **652k** | **5,677** | **-35.2% (Matches High Acc.)** |
| | **Ares (RL)** | **58.5** | **476k** | **4,141** | **-52.7% (Outperforms High by +3.7%)** |
| **TAU-Bench (Airline)** | Fixed High | 38.0 | 873k | 17,472 | Overthinking pathology (< Medium) |
| | Fixed Medium | 42.0 | 98k | 1,961 | Domain optimal static |
| | **Ares (RL)** | **42.0** | **133k** | **2,653** | **-84.8% (Matches optimal 42.0%)** |
| **BrowseComp-Plus** | Fixed High | 42.7 | 1,841k | 12,276 | Baseline (0.0%) |
| | Fixed Low | 8.0 | 5k | 332 | Complete task failure |
| | **Ares (SFT)** | **41.3** | **1,071k** | **6,781** | **-41.8% (Minimal degradation)** |
| **WebArena** | Fixed High | 45.0 | 2,763k | 21,424 | Risk of exploratory drift |
| | **Ares (SFT)** | **46.5** | **1,512k** | **11,723** | **-45.3% (Outperforms High by +1.5%)** |

### Ablation Study
Ablation experiments conducted on TAU-Bench investigate the architectural and algorithmic components of Ares:

| Environment | Ablation Setting | Accuracy (%) | Total Tokens ($T_{\text{total}}$) | Key Ablation Findings |
|---|---|---|---|---|
| **TAU-Bench Retail** | Full Ares (SFT) | 54.8 | 652k | Preserves maximum task accuracy while cutting costs |
| | w/o SFT (Off-the-shelf Qwen3-1.7B) | 41.7 (-13.1) | 128k | Lacks calibration and defaults naively to low-effort modes |
| | w/o Rationale (Direct label classification) | 51.3 (-3.5) | 474k | Omitting rationale degrades subtle state-difficulty discrimination |
| **TAU-Bench Airline** | Full Ares (RL with normalized cost) | 42.0 | 133k | Overcomes overthinking trap and selects optimal medium/low mix |
| | w/o Normalization ($R_{\text{cost}}$ unnormalized) | 41.3 (-0.7) | 157k | Unscaled step penalty punishes longer trajectories unevenly |
| **Cross-Scale Transfer** | 120B Backbone + Fixed High | 67.8 | 558k | Performance ceiling on 6x larger model scale |
| (Tested on gpt-oss-120b) | **120B Backbone + Ares Router (Trained on 20B)** | **65.2** | **428k** | **Zero-shot router transfer retains 96.2% accuracy while cutting 23% tokens** |

### Key Findings
- **Mitigating the Overthinking Vulnerability**: In tasks governed by strict operational rules (such as airline ticket exchanges or structured web browsing), unbounded reasoning in high-effort mode breeds spurious exploratory thoughts, triggering action syntax violations or hallucinated preconditions. Ares curtails excessive computation on routine turns, enabling the RL-trained router to surpass static high-effort policies.
- **Dynamic Temporal and Action Allocation**: Analyzing WebArena traces reveals that Ares assigns low-effort modes to over 80% of opening turns (e.g., loading URLs and basic searching). Conversely, high-effort modes surge past 70% during critical recovery steps such as `go_back` (path re-planning) or `branch` (plan divergence), verifying that Ares selectively concentrates cognitive budget on high-stakes error correction.
- **Scale-Invariant Difficulty Heuristics**: The lightweight router trained strictly on 20B model trajectories transfers zero-shot to a 120B agent backbone, retaining 65.2% accuracy against the 67.8% high-effort ceiling while delivering 23% token savings, confirming that state complexity awareness is largely model-scale agnostic.

## Highlights & Insights
- **Native KV Cache Preservation**: Unlike heterogeneous multi-model routing where context switching forces complete re-encoding of lengthy conversation histories, Ares modulates intra-model reasoning modes, preserving 100% of the KV cache across turns.
- **Robust Step-wise Decoupling + Sequence RL Synergy**: Resolving combinatorial trajectory optimization into step-wise multi-trial verification creates a stable cold-start dataset; subsequent trajectory-level GRPO corrects greedy labeling myopias and suppresses overthinking.
- **Compact Rationales as Cognitive Anchors**: Enforcing the 1.7B router to articulate 3-5 sentences of environment complexity reflection before label selection acts as an effective, low-overhead reasoning buffer that substantially reduces classification error.

## Limitations & Future Work
- **Discrete Level Dependency**: Ares assumes underlying thinking models support explicit discrete modes (e.g., low, medium, high). It cannot directly provide continuous, fine-grained token-budget truncation for models lacking native effort controls.
- **Domain Cold-Start Requirements**: The initial SFT stage requires collecting successful reference trajectories, which may prove demanding in entirely novel environments without expert demonstrations. Future directions include exploring test-time autonomous reinforcement learning and extending the framework to multimodal vision-agent interaction.

## Related Work & Insights
- **vs. Inter-Model Routing (e.g., RouteLLM, ToolOrchestra)**: Model routers switch queries across separate models of differing sizes, incurring substantial KV cache re-encoding latency in multi-turn agents and suffering from non-monotonic capability-cost trade-offs. Ares operates strictly intra-model, securing seamless system integration and predictable cost frontiers.
- **vs. Single-Turn Adaptive Reasoning (e.g., DAST, DiffAdapt)**: Prior adaptive reasoning works primarily constrain token length on single-turn math or code generation tasks, remaining incapable of modeling sequential error compounding across interactive agent environments; Ares formulates multi-turn reasoning allocation as a Markovian policy optimization problem.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic framework to formalize per-step dynamic reasoning effort allocation and reinforcement learning for multi-turn LLM agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning tool execution, deep research, and web agents with in-depth ablation, dynamic trajectory profiling, and cross-scale transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous problem formulation, transparent design explanations, and well-structured empirical evaluations.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately applicable, low-overhead solution to one of the most pressing inference-cost bottlenecks facing production LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Reliability-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning](../../ACL2026/llm_reasoning/reliability-aware_adaptive_self-consistency_for_efficient_sampling_in_llm_reason.md)
- [\[ACL 2026\] Stabilizing Efficient Reasoning with Step-Level Advantage Selection](../../ACL2026/llm_reasoning/stabilizing_efficient_reasoning_with_step-level_advantage_selection.md)
- [\[ICLR 2026\] Adaptive Social Learning via Mode Policy Optimization for Language Agents](../../ICLR2026/llm_reasoning/adaptive_social_learning_via_mode_policy_optimization_for_language_agents.md)
- [\[NeurIPS 2026\] MILES: Modular Instruction Memory with Learnable Selection for Self-Improving LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/miles_modular_instruction_memory_with_learnable_selection_for_self_improving_llm/)
- [\[NeurIPS 2026\] ExpLang: Improved Exploration and Exploitation in LLM Reasoning with On-Policy Thinking Language Selection](https://en.papernotes.org/NeurIPS2026/llm_reasoning/explang_improved_exploration_and_exploitation_in_llm_reasoning_with_on_policy_th/)

</div>

<!-- RELATED:END -->
