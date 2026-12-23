---
title: >-
  [Paper Note] ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search
description: >-
  [NeurIPS 2026][Reasoning][reinforced self-training] ReST-RL introduces a unified policy–value reinforced self-training framework that reconnects policy optimization and value-guided search, reshaping trajectory distributions via state-localized restarts in ReST-GRPO and performing test-time tree search using a line-level value model trained on self-collected MCTS targets.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "reinforced self-training"
  - "GRPO"
  - "process value model"
  - "Monte-Carlo tree search"
  - "code reasoning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided/) for clean math rendering, diagrams, and cross-venue search.

# ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search

**Conference**: NeurIPS 2026  
**arXiv**: [2508.19576](https://arxiv.org/abs/2508.19576)  
**Code**: [https://github.com/THUDM/ReST-RL](https://github.com/THUDM/ReST-RL)  
**Area**: LLM Reasoning  
**Keywords**: reinforced self-training, GRPO, process value model, Monte-Carlo tree search, code reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided/)  

## TL;DR
ReST-RL introduces a unified policy–value reinforced self-training framework that reconnects policy optimization and value-guided search, reshaping trajectory distributions via state-localized restarts in ReST-GRPO and performing test-time tree search using a line-level value model trained on self-collected MCTS targets.

## Background & Motivation
Large Language Models have demonstrated remarkable progress across multistep code generation and complex mathematical reasoning benchmarks, yet substantial challenges persist when addressing long-horizon, rigorous reasoning problems. Reinforcement learning, particularly lightweight online policy optimization paradigms like Group Relative Policy Optimization (GRPO) that eliminate the memory and computational burden of an explicit critic network, has gained widespread popularity for reasoning alignment. However, GRPO relies entirely on relative advantage estimates across sampled response groups. In challenging coding or mathematical settings where an entire group of candidate responses fails, group reward variance collapses to zero, depriving policy parameters of informative gradient updates. While dynamic resampling schemes such as DAPO and step-wise reward heuristics alleviate this issue, they predominantly operate at the original prompt level without revisiting promising intermediate states within partially successful trajectories.

Concurrently, inference-time verification and search methodologies—such as Outcome Reward Models (ORMs) and Process Reward Models (PRMs)—have emerged to enhance reasoning accuracy. Although PRMs provide step-level supervision and yield superior performance in Best-of-N reranking and Monte-Carlo Tree Search (MCTS), existing PRMs depend heavily on labor-intensive human step annotations or fragile heuristic answer matching (e.g., Math-Shepherd), limiting their applicability to rich, executable programming domains where intermediate steps cannot be isolated as standalone correct assertions. Furthermore, existing literature typically decouples policy training from reward learning: verifiers are either trained on static distributions from weak policies—incurring severe distribution shift—or frameworks revert to full online actor-critic optimization with immense compute costs and training instability.

To resolve these tensions, this paper proposes an intrinsically connected two-stage framework: the policy must first reshape its own trajectory distribution to expose informative high-reward subspaces, which in turn enables sample-efficient, unsupervised value learning under the static policy for inference-time search. **The core idea is to reconnect reinforced self-training policy optimization (ReST-GRPO) with tree-search-based value-guided decoding (VM-MCTS), using high-reward prefix restarts to supply high-variance policy updates and deploying a self-supervised line-level value model for variance-reduced MCTS search and candidate reranking.**

## Method

### Overall Architecture
ReST-RL consists of two sequentially dependent stages: policy self-training via ReST-GRPO, followed by value-guided search and decoding via VM-MCTS. In the problem formulation, reasoning is formalized as a Markov Decision Process (MDP). To balance semantic granularity and search efficiency, an action $a_i$ is defined as a single newline-delimited line of text. An intermediate state consists of the instruction and previously generated lines $S_i=(q, a_{1,\dots,i})$, while terminal states $S_{end}=(q, a_{1,\dots,k})$ terminate with an EOS token and receive deterministic scalar rewards $R(S_{end})$ from test-case executions.

The end-to-end pipeline operates as follows: during each ReST-GRPO iteration, the current policy samples offline trajectories across the training prompts; low-variance and low-reward prompts are filtered out, and prefixes of the highest-reward solutions are sampled to construct state-localized restart contexts. Online GRPO then samples fresh code suffixes from these prefix states, updating policy parameters under the relative advantage objective. Once the policy training stabilizes, VM-MCTS runs MCTS simulations under the frozen policy to collect state-level Monte-Carlo expected return targets, training a lightweight regression value model $V_\phi$. Finally, during test-time inference, this value model guides single-step tree search expansion and scores terminal candidates for Best-of-N selection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training prompt set Qtrain"] --> B["Stage 1: ReST-GRPO Policy Self-Training<br/>Offline sampling → variance/reward filtering → prefix extraction"]
    B --> C["State-localized online GRPO<br/>Prefix restarts + fresh suffix sampling + group relative advantage"]
    C --> D["Optimized policy πθ"]
    D --> E["Stage 2: VM-MCTS Target Collection<br/>Frozen policy executes MCTS to gather line-level expected rewards"]
    E --> F["Train line-level Value Model Vϕ"]
    F --> G["Inference-time VM-MCTS Decoding<br/>Single-step value-guided expansion + Best-of-N terminal reranking"]
    G --> H["Final high-accuracy reasoning solution"]
```

### Key Designs

**1. State-localized prefix sampling and dynamic context assembly: reviving group-relative policy updates**
Standard online GRPO requires the model to generate complete solutions from the original prompt $q$. For complex reasoning tasks, random exploratory trajectories rarely discover correct terminal states, collapsing group reward variance to zero. ReST-GRPO overcomes this by filtering out prompts whose candidate reward standard deviation falls below $\sigma_0$ and retaining prompts whose peak reward meets threshold $r_0$. Instead of imitating full trajectories via SFT or DPO—which restricts downstream exploratory diversity—the algorithm extracts partial states from the highest-reward trajectory $A^*$ and prepends the question to construct restart contexts $p \oplus \text{prefix}_j \in P_Q^+$. To balance anchor guidance with exploration, prefix lengths are sampled via a discrete finite exponential distribution parameterized by $\alpha < 1.0$:

$$p(a_{1,\dots,j}) = \frac{1-\alpha}{1-\alpha^{|A|}}\alpha^{j-1}, \quad j = 1, 2, \dots, |A|$$

This distribution allocates higher probability mass to earlier, shorter prefixes than uniform sampling, ensuring the policy begins along a verified high-reward trajectory while preserving a broad suffix action space for online RL exploration. Fresh suffixes are sampled online from each prefix context to compute group relative advantages.

**2. Expected terminal reward target for line-level value modeling: unsupervised process supervision**
Conventional process reward models require expensive step-level correctness annotations. In programming tasks, however, whether a solitary code line is "correct" is inherently ambiguous without considering execution paths. VM-MCTS addresses this by targeting the expected terminal reward under the static policy: $V^\pi(S_i) = \mathbb{E}_\pi [R(S_{end}) \mid S_i]$. Under the frozen policy $\pi_\theta$, MCTS conducts multi-round simulations where each node tracks visit counts $N_S$ and cumulative rewards $U_S$, backpropagating smooth value estimates $v_S = U_S / N_S$. A value network $V_\phi$ is subsequently trained via mean squared error regression:

$$\mathcal{L}_\phi = \mathbb{E}_{(S,v) \sim \mathcal{D}_{value}} \left( V_\phi(S) - v \right)^2$$

Because the preceding ReST-GRPO stage significantly elevates the policy's trajectory distribution into high-reward regions, the self-collected MCTS targets exhibit high signal-to-noise ratios, circumventing the noise and distribution collapse of prior process-reward pipelines.

**3. Value-based single-step expansion: variance-reduced MCTS decoding and unified selection**
Standard MCTS decoding performs complete Monte-Carlo rollouts to terminal states from each expanded leaf node, incurring severe latency and high sample variance. VM-MCTS introduces value-based MC rollouts: starting from state $S$, policy $\pi_\theta$ samples a single action step (one text line) to reach child state $S'$, query the value model $V_\phi(S')$, and backpropagates the estimated value directly. The authors mathematically prove that this estimator is strictly unbiased and achieves equal or lower variance than full-trace rollouts:

$$\mathbb{E}[\hat{V}_v(S_i)] = \mathbb{E}[\hat{V}_r(S_i)] = V(S_i), \quad \mathbb{D}[\hat{V}_v(S_i)] \le \mathbb{D}[\hat{V}_r(S_i)]$$

Upon search termination, all generated complete candidate solutions in $D_{sol}$ are scored using the identical value model $r_i = V_\phi(p, A_i)$ for final Best-of-N selection. Tree search allocation and candidate reranking are thus unified under a single value scale.

### Loss & Training
ReST-GRPO optimizes policy parameters using clipped surrogate advantages with a KL-divergence penalty against reference policy $\pi_{ref}$, evaluated over the augmented context set $P_Q^+$:

$$\mathcal{J}(\theta) = \mathbb{E}_{p \sim P_Q^+, \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}} \left[ \frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\left( \frac{\pi_\theta(o_{i,t}|p, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|p, o_{i,<t})} \hat{A}_{i,t}, \, \text{clip}\left(\frac{\pi_\theta}{\pi_{\theta_{old}}}, 1-\epsilon, 1+\epsilon\right) \hat{A}_{i,t} \right) - \beta' \mathbb{D}_{KL}[\pi_\theta \parallel \pi_{ref}] \right]$$

To prevent reward hacking and redundant token generation during code synthesis, the environment reward augments unit-test pass rates $R_{base}$ with essential substring matching and length penalties:
$$R_{\text{GRPO}}(q, A) = R_{\text{base}}(q, A) + \omega_1 \cdot \mathbb{I}(s \subseteq A) - \omega_2 \cdot n_{\text{redundant\_char}}(A)$$
Key hyperparameters include offline sample count $N=30$, variance threshold $\sigma_0=0.05$, reward threshold $r_0=0.9$, exponential factor $\alpha=0.95$, prefix ratio $\beta=0.5$, group size $G=8$, and weights $\omega_1=10^{-3}, \omega_2=10^{-6}$. Value data collection uses search iterations $T=30$, branch factor $n=5$, and exploration constant $c=0.4$; test-time decoding sets $T=20, n=5, c=0.1$.

## Key Experimental Results

### Main Results
Experiments evaluate ReST-RL across Qwen3-8B, Qwen2.5-Coder-7B-Instruct, DeepSeek-Coder-6.7B-Instruct, and OpenCodeInterpreter-DS-6.7B, trained on 6,945 prompts from BigCodeBench, DS-1000, and APPS. Table 1 demonstrates that ReST-GRPO consistently outperforms ReST-DPO, naive GRPO, and DAPO across two iterative self-training rounds, while Table 2 verifies that the complete ReST-RL pipeline achieves global optimality across all model architectures under a 100-sample verification budget.

**Table 1: Iterative policy self-training pass@1 performance across code reasoning benchmarks**

| Model & Method | Iteration | HumanEval | HumanEval+ | MBPP | MBPP+ | APPS-500 | BCB | Average |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B** Base | 0th iter. | 0.829 | 0.780 | 0.717 | 0.622 | 0.118 | 0.418 | 0.503 |
| Qwen3-8B ReST-DPO | 1st iter. | 0.854 | 0.799 | 0.730 | 0.627 | 0.152 | 0.434 | 0.523 |
| Qwen3-8B Naive GRPO | 1st iter. | 0.799 | 0.750 | 0.754 | 0.651 | 0.346 | 0.439 | 0.566 |
| Qwen3-8B DAPO | 1st iter. | 0.805 | 0.768 | 0.770 | 0.667 | 0.351 | 0.425 | 0.570 |
| **Qwen3-8B ReST-GRPO** | 1st iter. | **0.872** | **0.817** | **0.780** | **0.672** | **0.377** | **0.469** | **0.604** |
| Qwen3-8B ReST-DPO | 2nd iter. | 0.841 | 0.811 | 0.741 | 0.653 | 0.153 | 0.429 | 0.526 |
| Qwen3-8B Naive GRPO | 2nd iter. | 0.829 | 0.787 | 0.757 | 0.667 | 0.403 | 0.436 | 0.590 |
| Qwen3-8B DAPO | 2nd iter. | 0.811 | 0.773 | 0.770 | 0.676 | 0.428 | 0.444 | 0.597 |
| **Qwen3-8B ReST-GRPO** | 2nd iter. | **0.860** | **0.805** | **0.802** | **0.690** | **0.565** | **0.476** | **0.655** |
| **Qwen2.5-Coder-7B** Base | 0th iter. | 0.872 | 0.799 | 0.817 | 0.683 | 0.287 | 0.381 | 0.563 |
| Qwen2.5-Coder Naive GRPO | 2nd iter. | 0.872 | 0.799 | 0.815 | 0.685 | 0.356 | 0.403 | 0.586 |
| **Qwen2.5-Coder ReST-GRPO** | 2nd iter. | **0.890** | **0.835** | **0.849** | **0.712** | **0.415** | **0.462** | **0.630** |

**Table 2: Comparison of decoding and verification methods across models (100-candidate budget)**

| Method | Qwen3-8B | Qwen2.5-Coder-7B | DeepSeek-Coder-6.7B | OpenCodeInterpreter-6.7B |
|---|---|---|---|---|
| Base Policy (No verification) | 0.503 | 0.563 | 0.493 | 0.486 |
| ORM (Skywork) + Best-of-100 | 0.531 | 0.592 | 0.542 | 0.537 |
| PRM (Qwen2.5) + Best-of-100 | 0.516 | 0.591 | 0.539 | 0.532 |
| ORM-MCTS | 0.538 | 0.588 | 0.547 | 0.535 |
| VM-MCTS (applied to Base) | 0.615 | 0.652 | 0.576 | 0.569 |
| **ReST-RL (ReST-GRPO + VM-MCTS)** | **0.689** | **0.673** | **0.584** | **0.583** |

### Ablation Study

**Table 3: Controlled component ablations, matched pipeline controls, and latency alignment (Qwen3-8B)**

| Evaluation Category | Variant | APPS-500 | BCB | Core Analysis |
|---|---|---|---|---|
| **(a) Policy Components** (2,000 updates) | Naive GRPO | 0.180 | 0.416 | Baseline without data filtering or state restarts |
| | Filtering-only | 0.193 | 0.429 | Static filtering without partial-state restarts |
| | E2H-C (Easy-to-Hard Curriculum) | 0.189 | 0.418 | Cosine scheduling across original prompts only |
| | Partial-only | 0.190 | 0.425 | Exponential partial-state starts without filtering |
| | Uniform-prefix | 0.187 | 0.418 | Uniform prefix lengths restrict suffix exploration space |
| | **Full ReST-GRPO** | **0.207** | **0.440** | Full integration yields superior accuracy on both sets |
| **(b) Matched Policy–VM Pipelines** | GRPO (Policy only) | 0.403 | 0.436 | Standalone policy performance |
| | GRPO + matched VM-MCTS | 0.538 | 0.449 | VM trained on trajectories generated by GRPO |
| | ReST-GRPO (Policy only) | 0.565 | 0.476 | Reshaped policy trajectory distribution |
| | **ReST-RL (Matched Pipeline)** | **0.642** | **0.506** | Strong policy data enables high-fidelity VM search |
| **(c) Latency-Matched Search** (≈41.5 s) | VM-BoN ($N=260$) | 0.619 | — | ReST-GRPO policy + VM used solely for candidate reranking |
| | **VM-MCTS** ($n=5, T=20$) | **0.642** | — | Tree search guidance outperforms random sampling under matched latency |

**Table 4: Zero-shot cross-domain transfer to out-of-domain math and science tasks (Qwen3-8B)**

| Method Variant | APPS-500 (Code) | BCB (Code) | MATH (Competition) | Omni-MATH (Olympiad) | GPQA-Diamond (Science) |
|---|---|---|---|---|---|
| Base (0th) | 0.118 | 0.418 | 0.780 | 0.234 | 0.449 |
| Base + Code-trained VM | 0.415 | 0.471 | 0.828 | 0.238 | 0.460 |
| ReST-GRPO (2nd) + Initial VM | 0.630 | 0.496 | 0.862 | 0.246 | 0.480 |
| **ReST-RL (2nd matched)** | **0.642** | **0.506** | **0.872** | **0.256** | **0.490** |

### Key Findings
- **Partial-state restarts fundamentally outperform prompt curricula**: Intervening within trajectory intermediates via exponential prefix sampling raises the training reward standard deviation from 0.104 to 0.168, breaking zero-variance optimization bottlenecks where prompt-level scheduling (E2H-C, 0.189) falls short of ReST-GRPO (0.207).
- **Strong policies provide cleaner value targets**: MCTS data collection on ReST-GRPO yields mean trajectory rewards of 0.68 (vs. 0.37 for Base and 0.56 for GRPO). When paired with its matched VM, ReST-RL achieves 0.642 on APPS-500, outperforming the GRPO-matched pipeline (0.538) by 10.4 percentage points.
- **Tree search allocation beats unguided Best-of-N under matched latency**: Under an identical mean wall-clock latency of 41.5 seconds per prompt, VM-MCTS ($n=5, T=20$) achieves 0.642 compared to 0.619 for VM-BoN with $N=260$ candidates, confirming the utility of intermediate value guidance over pure terminal reranking.
- **Cross-domain transfer without domain tuning**: The code-trained policy and value model generalize effectively to competitive mathematics (MATH improves from 0.780 to 0.872) and expert science reasoning (GPQA-Diamond improves from 0.449 to 0.490), highlighting the domain-agnostic nature of expected terminal reward learning.

## Highlights & Insights
- **Turning offline targets into online launchpads**: Instead of training on accepted solutions via SFT or DPO which leads to mode collapse, ReST-GRPO uses high-reward prefixes strictly as online starting contexts, preserving online exploration over freshly generated suffixes.
- **Unsupervised state value estimation**: Formulating the verification signal as the expected terminal reward under the static policy eliminates the need for manual step-level labels and sidesteps brittle heuristic step verifiers.
- **Theoretically grounded variance reduction**: Defining actions at the line level strikes an optimal balance between token-level branching explosions and coarse block-level heuristics, supported by a formal proof showing that single-step value rollouts guarantee variance reduction.

## Limitations & Future Work
- **Inference latency overhead**: VM-MCTS remains 1.8× to 2.6× slower than standard outcome-based Best-of-N decoding (41.5 s vs. 16.0 s per prompt), limiting its applicability in latency-sensitive interactive settings.
- **Rigid line-level action segmentation**: While line breaks naturally segment code logic, fixed newline boundaries may disrupt semantic coherence in symbolic math expressions or prose reasoning; future work should explore entropy-adaptive boundary segmentation.

## Related Work & Insights
- **vs. Naive GRPO & DAPO**: Naive GRPO suffers from gradient vanishing when entire candidate groups fail, and DAPO relies on repeated resampling until non-zero variance occurs; ReST-GRPO proactively reshapes start states, saving over 300 GPU hours while achieving superior accuracy.
- **vs. Math-Shepherd & PRM800K**: Standard PRMs require labor-intensive manual labeling or synthetic answer matching; VM-MCTS relies on self-supervised Monte-Carlo expected return aggregation, seamlessly adapting to automated unit-test environments.
- **vs. PPO-MCTS**: PPO-MCTS couples actor and critic updates during online training, which suffers from notorious training instabilities; ReST-RL sequentially decouples policy optimization and static-policy value learning while preserving distributional alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant combination of prefix-based online GRPO and self-supervised expected-value MCTS search.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations spanning multiple models, coding benchmarks, ablation controls, matched latency, and out-of-domain transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical proofs, detailed pipeline specifications, and transparent compute accounting.
- Value: ⭐⭐⭐⭐⭐ Provides a practical and effective blueprint for scaling inference-time compute and reinforcement learning in reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] RESTRAIN: From Spurious Votes to Signals — Self-Training RL with Self-Penalization](../../ICLR2026/llm_reasoning/restrain_from_spurious_votes_to_signals_self-training_rl_with_self-penalization.md)
- [\[NeurIPS 2026\] Learning Robust Reasoning through Guided Adversarial Self-Play](learning_robust_reasoning_through_guided_adversarial_self_play.md)
- [\[NeurIPS 2026\] Provable Test-Time Scaling for Beam Search in LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/provable_test-time_scaling_for_beam_search_in_llm_reasoning/)
- [\[AAAI 2026\] Jupiter: Enhancing LLM Data Analysis Capabilities via Notebook and Inference-Time Value-Guided Search](../../AAAI2026/llm_reasoning/jupiter_enhancing_llm_data_analysis_capabilities_via_notebook_and_inference-time.md)
- [\[NeurIPS 2026\] Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation](power_distribution_bridges_sampling_self-reward_rl_and_self-distillation.md)

</div>

<!-- RELATED:END -->
