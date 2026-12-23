---
title: >-
  Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents
description: >-
  Memory-R2 addresses the non-stationary environment and unfair credit assignment in multi-session memory RL by introducing LoGo-GRPO, shared-parameter co-learning, and curriculum training.
tags:
  - "NeurIPS2026"
  - "LLM Agent"
  - "Memory-Augmented Agent"
  - "Reinforcement Learning"
  - "Credit Assignment"
  - "GRPO"
content_hash: a2d5daab20c23e29
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/) for clean math rendering, diagrams, and cross-venue search.

# Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.21768](https://arxiv.org/abs/2605.21768)  
**Code**: [https://github.com/SikuanYan/Memory-R2](https://github.com/SikuanYan/Memory-R2)  
**Area**: LLM Agent  
**Keywords**: Memory-Augmented Agents, Reinforcement Learning, Credit Assignment, GRPO, Multi-Session Interaction  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen/)  

## TL;DR
Addressing the non-stationary environment and unfair trajectory comparisons caused by memory modifications in multi-session agent RL, this paper proposes LoGo-GRPO, a credit-assignment algorithm combining global trajectory optimization with local rerollouts from shared intermediate memory states, alongside shared-backbone extractor-manager co-learning and curriculum training.

## Background & Motivation
Large language model (LLM) agents have steadily advanced from single-turn text generators into autonomous systems capable of complex planning, tool invocation, and long-horizon interactive reasoning. However, constrained by finite context windows and their fundamentally stateless nature, agents struggle to retain user personas, track evolving goals, and maintain consistency across extended interactions spanning dozens of sessions. Augmenting LLM agents with explicit external memory architectures—such as knowledge graphs, structured schemas, or hierarchical memory stores—has thus emerged as a core paradigm to transcend the context horizon. Recent work has increasingly turned toward reinforcement learning (RL) to train policies that autonomously decide what information to extract, how to update memory entries, and how to utilize retrieved context to directly optimize downstream performance.

Nevertheless, training memory-augmented agents with reinforcement learning in multi-session environments poses an intrinsic non-stationarity challenge. External memory enables the agent's past actions to modify its future environment: the write, update, or delete operations executed during earlier sessions directly construct the state space inherited by subsequent sessions. This property directly violates a foundational assumption underpinning group-relative policy optimization methods like GRPO—namely, that sampled rollouts within a comparison group originate from the same stationary environment. Once different rollouts perform diverging memory edits, they no longer share identical intermediate memory states; normalizing their trajectory rewards within a single global group leads to unfair comparisons and severely biased credit assignment. When downstream task failure occurs, trajectory-level signals cannot disentangle whether the error stemmed from the immediate session's edit, corrupted memory inherited from distant past sessions, or subsequent overwrites of critical evidence.

To resolve the credit-assignment distortion caused by diverging intermediate memory states, this paper tackles the problem by decomposing optimization across spatial and temporal granularities. **Core idea: propose the LoGo-GRPO algorithm that couples global end-to-end trajectory optimization with local rerollouts from identical intermediate anchor memory states, integrated with shared-backbone extractor-manager co-learning and progressive horizon curriculum training to achieve fair credit assignment for long-horizon memory operations.**

## Method

### Overall Architecture
Memory-R2 targets long-horizon memory bank construction across multi-session dialogue trajectories. A multi-session conversation is structured into sequential chunks, where two cooperative roles—a Fact Extractor and a Memory Manager, both instantiated from a single shared LLM backbone—alternate to drive the incremental evolution of the external memory bank. During training, LoGo-GRPO deploys a dual-branch optimization mechanism: a global branch computes end-to-end trajectory rewards on the final memory bank with session-wise evidence attribution, while a local branch stochastically samples intermediate sessions to execute local rerollouts from identical shared memory checkpoints, generating clean, unbiased credit-assignment signals free of upstream memory contamination.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Multi-session Dialogue Chunks<br/>S_t = {x_t,k}"] --> B["Chunk-wise Memory Construction<br/>Shared Backbone Co-inference"]
    B --> C["Length-Normalized Step-level RL<br/>Eliminating Output Length Bias"]
    C --> D["LoGo-GRPO Credit Assignment<br/>Global Trajectories & Local Rerollouts"]
    D --> E["Session Horizon Curriculum<br/>Progressive 8 → 16 → 32 Sessions"]
    E --> F["Downstream Question Answering<br/>Optimized Memory Policy"]
```

### Key Designs

**1. Shared-Backbone Chunk-wise Co-learning: Coordinating Memory Formation and Evolution via Parameter Sharing and Role Prompts**

Standard memory mechanisms frequently treat each session as a single monolithic transition or rely on isolated heuristic rules for extraction and editing. Memory-R2 formulates memory construction as an intra-session chunk-wise Markov decision process, dividing each session $S_t$ into $K$ chunks $\{x_{t,k}\}_{k=1}^K$. Rather than maintaining separate models with substantial parameter redundancy, the system shares a single LLM backbone with weights $\theta$, configuring role-specific prompts $p_{\text{ext}}$ and $p_{\text{mgr}}$ to derive the fact extractor $\pi_{\text{ext}}(\cdot) = \pi_\theta(\cdot \mid p_{\text{ext}}, \cdot)$ and the memory manager $\pi_{\text{mgr}}(\cdot) = \pi_\theta(\cdot \mid p_{\text{mgr}}, \cdot)$. For each input chunk $x_{t,k}$, the extractor first identifies salient source-grounded atomic facts $z_{t,k} \sim \pi_{\text{ext}}(z \mid x_{t,k})$. Conditioned on these facts and the prior memory state $\mathcal{M}_{t,k-1}$, the manager selects an action $a_{t,k} \in \{\text{INSERT}, \text{UPDATE}, \text{DELETE}\}$, updating the bank via a deterministic operator $\mathcal{M}_{t,k} = \mathcal{T}(\mathcal{M}_{t,k-1}, z_{t,k}, a_{t,k})$. This parameter-sharing architecture enforces implicit semantic alignment between information distillation and storage decisions, preventing representation drift observed in disjoint setups.

**2. Length-Normalized Step-level Reinforcement Learning: Eliminating Gradient Skew from Heterogeneous Generation Lengths**

When the extractor and manager share the same parameters, their differing generation lengths introduce severe optimization bias. Fact extraction typically outputs longer natural language propositions, whereas the memory manager produces compact structured operational edits. In standard token-level RL formulations, longer generation outputs accumulate proportionally higher total loss, skewing policy gradients toward verbose responses and favoring longer roles. To establish fair weighting across roles within the unified policy space, Memory-R2 implements a length-normalized step-level optimization scheme. For each generation step $u$ containing token index set $\mathcal{U}_u$, the token-level importance ratios and advantages are aggregated via geometric and arithmetic averages:
$$
\rho_u = \exp\left( \frac{1}{|\mathcal{U}_u|} \sum_{\ell \in \mathcal{U}_u} \log \frac{\pi_\theta(y_\ell \mid h_\ell)}{\pi_{\theta_{\text{old}}}(y_\ell \mid h_\ell)} \right), \qquad \bar{A}_u = \frac{1}{|\mathcal{U}_u|} \sum_{\ell \in \mathcal{U}_u} A_\ell
$$
By injecting step ratio $\rho_u$ and step advantage $\bar{A}_u$ into the surrogate objective, each decision step receives equal supervisory weight regardless of its token span, effectively mitigating length-driven policy collapse.

**3. LoGo-GRPO Credit Assignment: Bridging Terminal Trajectory Returns and Local Shared-State Rerollouts**

To resolve the non-stationary environment and unfair normalization resulting from divergent memory states across rollouts, LoGo-GRPO designs a dual global-local optimization objective. In the global branch, $n$ full rollouts evolve to terminal memory states $\mathcal{M}_T^{(i)}$, where rewards combining downstream QA accuracy and budget compression penalties are attributed to evidence sessions: $r_{t,i}^{\text{G}} = \mathrm{QA}(\mathcal{M}_T^{(i)}, \mathcal{Q}_t) - \lambda_{\text{comp}} \mathrm{Comp}(\mathcal{M}_T^{(i)}, T)$. Normalizing across the global rollout group yields global advantages $\hat{A}_{t,i}^{\text{G}}$, preserving end-to-end long-horizon credit signals. Simultaneously, the local branch stochastically samples intermediate sessions with Bernoulli probability $b_t \sim \text{Bernoulli}(p_{\text{local}})$, retrieves a cached anchor memory state $\mathcal{M}_{t-1}^{(i_0)}$ preceding session $t$, and executes $m$ local rerollouts confined strictly to session $t$. Because these rerollouts initiate from the exact identical memory baseline, their group-relative advantage:
$$
\hat{A}_{t,j}^{\text{L}} = \frac{r_{t,j}^{\text{L}} - \mu_t^{\text{L}}}{\sigma_t^{\text{L}} + \varepsilon}
$$
completely isolates the evaluation from upstream memory discrepancies, providing low-variance, unbiased credit assignment for the specific edit actions of session $t$.

**4. Progressive Session Horizon Curriculum: Mitigating Early Cascading Memory Degradation**

Directly training memory policies on long multi-session interactions from scratch leads to optimization instability. In long trajectories, early extraction omissions or erroneous memory deletions propagate across dozens of subsequent sessions, depriving downstream answering of required evidence and causing catastrophic gradient collapse. Memory-R2 institutes a three-stage progressive curriculum over session horizons. Stage 1 constrains training to 8-session trajectories for 10 epochs, allowing the model to master atomic extraction and syntactic edit operations under minimal error propagation; Stage 2 expands the horizon to 16 sessions for 5 epochs to cultivate multi-session updating and deduplication; Stage 3 executes full 32-session optimization for 5 epochs. Initializing each stage from the best validation checkpoint of the preceding phase guarantees a stable policy foundation prior to navigating deeper state spaces.

### Loss & Training
LoGo-GRPO aggregates valid generation steps across global and local branches into $\mathcal{K}_{\text{step}}$, applying step ratio $\rho_u$ and corresponding advantage $\bar{A}_u$ within a Dual-Clipped PPO surrogate loss:
$$
\ell_u = \begin{cases}
\min\left( -c \bar{A}_u, \; \max\left( -\rho_u \bar{A}_u, \; -\text{clip}(\rho_u, 1-\epsilon, 1+\epsilon) \bar{A}_u \right) \right), & \bar{A}_u < 0, \\[4pt]
\max\left( -\rho_u \bar{A}_u, \; -\text{clip}(\rho_u, 1-\epsilon, 1+\epsilon) \bar{A}_u \right), & \bar{A}_u \ge 0.
\end{cases}
$$
Augmented by token entropy regularization $\overline{H}_{\text{token}}$ and KL divergence penalty $\overline{D}_{\text{KL,token}}$, the unified actor objective is defined as:
$$
\mathcal{L}(\theta) = \frac{1}{|\mathcal{K}_{\text{step}}|} \sum_{u \in \mathcal{K}_{\text{step}}} \ell_u - \beta_{\text{ent}} \overline{H}_{\text{token}} + \beta_{\text{kl}} \overline{D}_{\text{KL,token}}.
$$
Key hyperparameters include global rollout count $N_{\text{rollout}} = 16$, local sampling fraction $p_{\text{local}} = 0.5$ with $N_{\text{local}} = 4$ rerollouts per selected session, PPO clipping parameter $\epsilon = 0.2$, dual-clipping constant $c = 3.0$, actor learning rate $2 \times 10^{-6}$, and KL penalty coefficient $\beta_{\text{kl}} = 10^{-3}$. Memory compression penalty $\lambda_{\text{comp}}$ is set to 0.3 with budget threshold $\alpha = 0.15$. The policy is trained on just 2 long conversations from LoCoMo (328 associated QA pairs), exhibiting remarkable sample efficiency.

## Key Experimental Results

### Main Results
Evaluation was conducted on the demanding long-term persona-grounded conversation benchmark LoCoMo across Multi-hop, Open Domain, Single Hop, and Temporal reasoning questions. Comparisons include state-of-the-art training-free retrieval systems and RL-trained memory agent baselines. For rigorous comparability, all models are evaluated under a controlled Qwen2.5-7B-Instruct backbone setup.

| Model | Type | Multi-hop F1 | Single Hop F1 | Temporal F1 | Overall F1 | Overall B1 | Overall Judge (J) |
|---|---|---|---|---|---|---|---|
| RAG | Training-free | 9.57 | 8.67 | 8.35 | 8.97 | 7.27 | 12.17 |
| A-MEM | Training-free | 18.92 | 30.58 | 23.67 | 26.08 | 21.78 | 40.78 |
| Mem0 | Training-free | 24.96 | 32.74 | 33.16 | 30.61 | 23.55 | 53.30 |
| MemoryOS | Training-free | 29.55 | 40.85 | 26.26 | 34.64 | 29.36 | 51.26 |
| MEM1 | RL-trained | 17.15 | 28.05 | 31.77 | 26.55 | 21.38 | 50.78 |
| MemAgent | RL-trained | 35.95 | 50.55 | 23.15 | 40.72 | 33.36 | 71.52 |
| Memory-R1 | RL-trained | 33.64 | 46.86 | 47.75 | 43.14 | 36.44 | 61.51 |
| **Memory-R2 (Ours)** | **RL-trained (All 7B)** | **38.41** | **54.06** | **59.65** | **50.60** | **44.01** | **80.99** |
| Memory-R2 (OSS) | Frozen 120B Answer Agent | 36.37 | 50.98 | **62.48** | 49.67 | 43.77 | **87.10** |

### Ablation Study
To verify the contribution of each algorithmic component, the authors report ablation variants along with the diagnostic metric $\text{M-Fail}$ (the percentage of required evidence location IDs absent from the constructed memory bank, where lower is better).

| Config Variant | F1 ↑ | BLEU-1 ↑ | Judge (J) ↑ | M-Fail (%) ↓ | Key Diagnostic Observation |
|---|---|---|---|---|---|
| **LoGo-GRPO (Full Model)** | **49.67** | **43.77** | **87.10** | **6.72** | Local rerollouts ensure unbiased credit; minimal evidence loss |
| Replace with Standard GRPO | 46.62 (-3.05) | 40.97 (-2.80) | 82.76 (-4.34) | 10.20 (+3.48) | State divergence induces credit bias; degrades all QA types |
| Remove Curriculum (Direct 32-Sess) | 24.12 (-25.55) | 20.67 (-23.10) | 45.99 (-41.11) | 46.50 (+39.78) | Catastrophic collapse; early errors propagate unchecked |
| Remove Length Normalization | 43.53 (-6.14) | 38.10 (-5.67) | 77.20 (-9.90) | 8.30 (+1.58) | Skews towards verbose outputs; impairs semantic precision |
| Single-Agent (No Role Split) | 39.14 (-10.53) | 33.93 (-9.84) | 72.63 (-14.47) | 18.00 (+11.28) | Conflates extraction and editing; coarse memory operations |
| Disjoint Parameters (No Sharing) | 44.31 (-5.36) | 38.59 (-5.18) | 78.89 (-8.21) | 33.00 (+26.28) | Lacks implicit co-evolution; M-Fail surges nearly fourfold |
| Train Memory Manager Only | 45.34 (-4.33) | 39.99 (-3.78) | 81.20 (-5.90) | 16.10 (+9.38) | Upstream extraction noise limits editing efficacy |
| Train Fact Extractor Only | 28.30 (-21.37) | 24.41 (-19.36) | 52.90 (-34.20) | 56.50 (+49.78) | Lacks adaptive update policy; severely corrupts memory store |

### Key Findings
- **Local Rerollouts Eliminate Non-Stationary Credit Bias**: Replacing LoGo-GRPO with standard GRPO drops overall F1 by 3.05 points across all question categories. This validates that normalizing rewards across trajectories with diverged intermediate memory states introduces systematic bias, whereas local rerollouts from shared anchor states provide pure reference baselines.
- **Curriculum Training is Essential Against Error Cascades**: Omitting progressive horizon expansion causes complete training collapse (F1 drops by 25.55 points, M-Fail surges to 46.50%). Training curves show that direct 32-session optimization collapses after brief early gains, whereas curriculum training maintains M-Fail below 7% throughout.
- **Fact Extraction is Highly Brittle**: Disjoint role training shows that training the manager alone preserves 45.34 F1, whereas training the extractor alone plummets performance to 28.30 F1 and increases M-Fail to 56.50%, highlighting that unguided extraction introduces irreversible noise into the memory store.
- **Enhanced Memory Policies Accelerate Inference**: Analysis reveals that Memory-R2 learns concise, structured memory operations. On Qwen2.5-3B, total generated tokens decrease significantly; on Qwen2.5-7B, long-tail verbose generations are suppressed, demonstrating that policy optimization can enhance task accuracy while reducing latency.

## Highlights & Insights
- **Formulating Agent Memory as a Non-Stationary MDP with Local Anchor Comparison**: Unveiling how memory writes turn past agent actions into future environments, this work resolves trajectory-level reward ambiguity using cost-effective stochastic local rerollouts ($p=0.5, m=4$).
- **Parameter-Shared Multi-Role Co-Learning**: Utilizing a single backbone for both extraction and management roles coupled with step-level length normalization prevents token-length gradient imbalance and achieves cross-lifecycle representation alignment.
- **Extreme Data Efficiency and Cross-Benchmark Generalization**: Trained on only two multi-session dialogues (328 QA pairs), Memory-R2 generalizes zero-shot to LongMemEval, MSC-Self-Instruct, and MemBench without overfitting to prompt distributions or model scales.

## Limitations & Future Work
- **Constrained to Text-Only Modalities**: Current evaluation centers on text-based conversational datasets; applying LoGo-GRPO to multimodal contexts such as video episodic memory or embodied navigation remains to be explored.
- **Privacy Retention and Error Persistence Risks**: Persistent memory systems risk storing sensitive personal data across long horizons, and uncorrected factual errors may permanently corrupt future interactions in the absence of robust forgetting or rollback mechanisms.
- **Future Directions**: Future investigations could design adaptive rerollout scheduling, differential privacy mechanisms for memory stores, and verified rollbacks for mission-critical agent workflows.

## Related Work & Insights
- **vs Heuristic Architectures (A-MEM, Mem0, MemoryOS)**: Prior methods design intricate memory topologies (e.g., knowledge graphs, tiered OS architectures) but rely on heuristic rules or static prompts for memory updates. Memory-R2 adopts a clean pipeline and optimizes the decision policy end-to-end via reinforcement learning.
- **vs RL Memory Agents (Memory-R1, Mem-α)**: Existing RL approaches primarily optimize retrieval or single-step updates using outcome-level rewards, leaving multi-session non-stationarity and credit contamination unaddressed. Memory-R2 introduces LoGo-GRPO for fair credit assignment and co-optimizes both memory formation and evolution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the non-stationarity problem in memory RL and introduces local anchor rerollouts and step-level length normalization with compelling theoretical insight.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous comparisons across four question types, comprehensive ablations with the M-Fail diagnostic metric, latency profiling, and multiple OOD benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, well-structured arguments, and consistent narrative flow from problem identification to resolution.
- Value: ⭐⭐⭐⭐⭐ Establishes a principled training paradigm for long-horizon memory agents with remarkable sample efficiency and broad architectural applicability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi_agent_llm_deci/)
- [\[NeurIPS 2026\] Memory Type Varies: Empowering LLM Agents for Long-Term Memory with Diverse Strategies](https://en.papernotes.org/NeurIPS2026/llm_agent/memory_type_varies_empowering_llm_agents_for_long_term_memory_with_diverse/)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
