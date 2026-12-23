---
title: >-
  [Paper Note] Heterogeneous Agent Collaborative Reinforcement Learning
description: >-
  [NeurIPS 2026][Reinforcement Learning][RLVR] This paper introduces Heterogeneous Agent Collaborative Reinforcement Learning (HACRL) and the HACPO algorithm, which uses capability-aware baseline scaling, capability discrepancy gradient modulation, exponential importance sampling, and stepwise clipping to enable cross-agent rollout sharing during training while preserving strictly independent inference.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "RLVR"
  - "heterogeneous agent collaboration"
  - "advantage estimation"
  - "sample reuse"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/heterogeneous_agent_collaborative_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/heterogeneous_agent_collaborative_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Heterogeneous Agent Collaborative Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2603.02604](https://arxiv.org/abs/2603.02604)  
**Code**: [https://zzx-peter.github.io/hacrl/](https://zzx-peter.github.io/hacrl/)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, RLVR, heterogeneous agent collaboration, advantage estimation, sample reuse  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/heterogeneous_agent_collaborative_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/heterogeneous_agent_collaborative_reinforcement_learning/)  

## TL;DR
This paper introduces Heterogeneous Agent Collaborative Reinforcement Learning (HACRL) and the HACPO algorithm, which uses capability-aware baseline scaling, capability discrepancy gradient modulation, exponential importance sampling, and stepwise clipping to enable cross-agent rollout sharing during training while preserving strictly independent inference.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as the premier paradigm for training large language models on complex reasoning benchmarks, such as mathematics and code generation. Within RLVR, group-relative policy optimization methods like GRPO, GSPO, and DAPO compute advantages across sampled candidate responses per prompt, successfully replacing critic networks and substantially lowering training memory overhead. Nevertheless, RLVR remains fundamentally bottlenecked by costly on-policy rollout generation and automated verification, where sampling overhead often dominates overall compute budgets and constrains further scaling.

At the same time, practical LLM ecosystems are intrinsically heterogeneous: models differ in optimization checkpoint states, parameter scales, and even foundational architectures or tokenizers. In standard practice, different agents targeting the same domain are trained in strict isolation. For identical tasks, each model repeatedly samples trajectories and queries verifiers, but these expensive intermediate rollouts are consumed solely for self-training. The resulting isolation leads to severe redundant computation and missed opportunities for cross-model knowledge sharing.

Naively pooling rollouts across heterogeneous agents fails catastrophically because inter-model capability gaps and severe policy distribution shifts distort advantage baselines and cause importance sampling weights to explode. Existing multi-agent reinforcement learning (MARL) requires coordinated multi-agent execution during deployment, while on-/off-policy distillation relies on unidirectional teacher-to-student transfer that cannot support mutual bidirectional learning. **The core idea is to formalize Heterogeneous Agent Collaborative Reinforcement Learning (HACRL) for collaborative training with independent inference, and introduce HACPO—a policy optimization algorithm featuring capability-aware advantage baselines, capability ratio gradient modulation, exponential importance sampling, and stepwise clipping to unlock safe, bidirectional cross-agent rollout reuse.**

## Method

### Overall Architecture
HACPO operates over a system of $n$ LLM agents exhibiting state, size, or model heterogeneity (Heterogeneous State, Size, or Model). During training step $t$, given a prompt $x$ drawn from task distribution $\mathcal{D}$, each agent independently samples $G$ candidate responses, which are scored by a shared verifiable reward function $R(\cdot)$ to form joint response set $\mathcal{Y}_t(x)$ and reward set $\mathcal{R}_t(x)$. Each learner agent is then optimized over a combined objective comprising self-generated on-policy rollouts and cross-agent shared rollouts.

To resolve capability discrepancies and inter-policy distribution mismatch, HACPO decomposes policy optimization into a homogeneous component $\mathcal{J}_{\text{homo}}^{(k)}$ and a heterogeneous collaborative component $\mathcal{J}_{\text{hete}}^{(k)}$, governed by four coordinated algorithmic mechanisms:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompts & Heterogeneous Agent Sampling<br/>Each agent samples G rollouts independently"] --> B["Verifiable Environment Rewards<br/>Binary or scalar verification per trajectory"]
    B --> C["Agent-Capability-Aware Advantage Estimation<br/>Batch-level capability ratio & calibrated baseline"]
    C --> D["Model Capabilities Discrepancy Coefficient<br/>Modulate gradients by relative capability ratio"]
    D --> E["Cross-Tokenizer Alignment & Exponential Importance Sampling<br/>Detokenize/retokenize text & exponential discounting"]
    E --> F["Stepwise Clipping<br/>Progressively tighten lower clipping bound over mini-batches"]
    F --> G["Joint Policy Gradient Backpropagation<br/>Independent model deployment at inference"]
```

### Key Designs

**1. Agent-Capability-Aware Advantage Estimation: Eliminating baseline distortion across heterogeneous rollouts**

Standard group-relative advantage estimation centers rewards around the empirical mean of an agent's own outputs. If rewards from heterogeneous models are simply pooled and averaged, stronger models are evaluated against an artificially lowered baseline and weaker models face an unfairly elevated standard, producing miscalibrated learning signals. HACPO constructs a capability-adjusted baseline $\mu_t^{(k)}$ where rewards from agent $j$ are dynamically scaled by empirical performance ratio $\omega_t^{(k, j)}$:

$$\mu_t^{(k)} = \frac{1}{nG} \sum_{j=1}^n \sum_{i=1}^G \omega_t^{(k, j)} R\left(y_{t, i}^{(j)}\right), \quad \text{where } \omega_t^{(k, j)} = \frac{P_t^{(k)}}{P_t^{(j)}}$$

Here $P_t^{(k)}$ denotes agent $k$'s mean reward across the current training batch. Theoretical analysis in the paper proves that under population expectation, the oracle baseline satisfies $\mathbb{E}[\mu_{t,\star}^{(k)}] = p_t^{(k)}$, rendering centered rewards strictly unbiased. Furthermore, finite-sample concentration bounds via Hoeffding's inequality guarantee uniform error control on the empirical ratio.

**2. Model Capabilities Discrepancy Coefficient: Adaptive gradient modulation by relative competence**

Beyond baseline recalibration, the capability ratio $\omega_t^{(k, j)}$ is repurposed to modulate the magnitude of policy gradient updates. When agent $k$ updates its parameters on response $y_{t, i}^{(j)}$ provided by agent $j$, the effective advantage is reweighted:

$$\tilde{A}_{t, i}^{(k)}\left(y_{t, i}^{(j)}\right) = \begin{cases} A_{t, i}^{(k)}\left(y_{t, i}^{(j)}\right), & j = k \\ \omega_t^{(j, k)} \cdot A_{t, i}^{(k)}\left(y_{t, i}^{(j)}\right), & j \neq k \end{cases}$$

Here $\omega_t^{(j, k)} = P_t^{(j)} / P_t^{(k)}$. When the data generator $j$ outperforms learner $k$, $\omega_t^{(j, k)} > 1$, which amplifies the supervisory gradient to accelerate learning from higher-performing peers. Conversely, when learning from a weaker agent, the coefficient falls below 1.0, naturally dampening exploration noise and suboptimal trajectories.

**3. Exponential Importance Sampling: Robust reweighting across architectures and tokenizers**

When heterogeneous agents belong to distinct model families (e.g., Qwen vs. Llama), vocabulary spaces and token boundaries diverge. HACPO detokenizes external responses into text strings, re-tokenizes them using the learner's own tokenizer, and adopts a sequence-level length-normalized importance sampling ratio:

$$s_{t, i}^{(k, j)} = \frac{\pi_\theta^{(k)}\left(y_{t, i}^{(j)}\right)^{\frac{1}{L_k}}}{\pi_{\theta_{\text{old}}}^{(j)}\left(y_{t, i}^{(j)}\right)^{\frac{1}{L_j}}}$$

Because inter-agent distribution shifts are substantially broader than standard single-step policy shifts, raw ratios can cause extreme gradient volatility. HACPO introduces non-gradient exponential discounting: for $k \neq j$ where $s_{t, i}^{(k, j)} < 1.0$, the adjusted ratio is $\tilde{s}_{t, i}^{(k, j)} = s_{t, i}^{(k, j)} \cdot \left(\text{sg}[s_{t, i}^{(k, j)}]\right)^\alpha$, with $\text{sg}[\cdot]$ denoting the stop-gradient operator. The conservative hyperparameter $\alpha \ge 0$ penalizes trajectories that diverge too far from the learner's manifold while preserving valuable out-of-distribution reasoning patterns.

**4. Stepwise Clipping: Preventing late-batch dominance of cross-agent updates**

Within multi-update mini-batch iterations per step, self-generated ratios $s_{t, i}^{(k, k)}$ remain close to 1.0, whereas cross-agent ratios $s_{t, i}^{(k, j)}$ are systematically lower and display irregular variance. Under static clipping bounds, self-generated samples are clipped more heavily as policy divergence grows, causing late mini-batch updates to be overwhelmed by noisy cross-agent responses. HACPO introduces an asymmetric lower bound and a stepwise tightening schedule:

$$\text{clip}\left(s_{t, i}^{(k, j)},\, 1.0 - \delta + m \cdot \delta_{\text{step}},\, 1.0\right)$$

where $m$ is the count of mini-batch parameter updates completed so far, $\delta$ is initialized to 0.2, and $\delta_{\text{step}}$ (e.g., 0.025) progressively narrows the clipping window. This dynamic constriction stabilizes the training trajectory and ensures balanced gradient contributions throughout each batch.

### Loss & Training
For a two-agent collaborative system, agent 1 minimizes the combined homogeneous and heterogeneous objective:

$$\mathcal{J}^{(1)} = \mathcal{J}_{\text{homo}}^{(1)} + \mathcal{J}_{\text{hete}}^{(1)}$$

where the homogeneous loss uses standard narrow-bound sequence clipping:

$$\mathcal{J}_{\text{homo}}^{(1)} = \frac{1}{G} \sum_{i=1}^G \min\left(s_{t, i}^{(1, 1)} A_{t, i}^{(1)}\left(y_{t, i}^{(1)}\right),\, \text{clip}\left(s_{t, i}^{(1, 1)}, 1-\epsilon_l, 1+\epsilon_h\right) A_{t, i}^{(1)}\left(y_{t, i}^{(1)}\right)\right)$$

and the heterogeneous loss integrates stepwise clipping, exponential reweighting, and capability modulation:

$$\mathcal{J}_{\text{hete}}^{(1)} = \frac{1}{G} \sum_{i=1}^G \left[ \text{clip}\left(s_{t, i}^{(1, 2)},\, 1 - \delta + m \cdot \delta_{\text{step}},\, 1.0\right) \cdot \left(\text{sg}[s_{t, i}^{(1, 2)}]\right)^\alpha \cdot \omega_t^{(2, 1)} \cdot A_{t, i}^{(1)}\left(y_{t, i}^{(2)}\right) \right]$$

Implemented within the verl library on 8 GPUs, training runs on 7.5k MATH prompts with batch size 128 (mini-batch 64, $G=8$ rollouts per prompt) and learning rate $1 \times 10^{-6}$.

## Key Experimental Results

### Main Results
The authors evaluate HACPO across three tiers of heterogeneity (State, Size, and Model) against standard single-agent baselines (GRPO, GSPO), a resource-equivalent baseline with doubled rollouts and updates ($\text{GSPO}\times2$), and a naive rollout-sharing baseline without discrepancy mitigation (Naive).

| Heterogeneity Setting & Models | Method | MATH-500 | GSM8K | AIME2025 | AMC23 | Minerva | Olympiad | 7-Task Avg (AVG) | Gain vs GSPO×2 |
|---|---|---|---|---|---|---|---|---|---|
| **Heterogeneous State** | | | | | | | | | |
| Qwen3-4B | Base (zero-shot) | 0.802 | 0.907 | 0.335 | 0.650 | 0.390 | 0.524 | 0.635 | - |
| Qwen3-4B | GSPO | 0.854 | 0.925 | 0.485 | 0.675 | 0.412 | 0.564 | 0.684 | - |
| Qwen3-4B | $\text{GSPO}\times2$ | 0.876 | 0.923 | 0.522 | 0.675 | 0.390 | 0.579 | 0.691 | baseline |
| Qwen3-4B | Naive (unmitigated) | 0.728 | 0.891 | 0.378 | 0.600 | 0.353 | 0.394 | 0.583 | -10.8% |
| Qwen3-4B | **HACPO (Ours)** | **0.910** | **0.933** | **0.622** | **0.850** | **0.423** | **0.643** | **0.755** | **+6.4%** |
| Qwen3-4B-Instruct | Base (zero-shot) | 0.938 | 0.936 | 0.696 | 0.850 | 0.441 | 0.722 | 0.789 | - |
| Qwen3-4B-Instruct | $\text{GSPO}\times2$ | 0.932 | 0.942 | 0.740 | 0.900 | 0.430 | 0.711 | 0.799 | baseline |
| Qwen3-4B-Instruct | **HACPO (Ours)** | **0.948** | **0.946** | **0.757** | **0.950** | **0.452** | **0.732** | **0.818** | **+1.9%** |
| **Heterogeneous Size** | | | | | | | | | |
| Qwen3-1.7B-Base | $\text{GSPO}\times2$ | 0.664 | 0.829 | 0.177 | 0.375 | 0.265 | 0.293 | 0.465 | baseline |
| Qwen3-1.7B-Base | **HACPO (Ours)** | **0.690** | 0.822 | **0.225** | **0.450** | **0.279** | **0.314** | **0.493** | **+2.8%** |
| Qwen3-4B-Base | $\text{GSPO}\times2$ | 0.756 | 0.873 | 0.208 | 0.550 | 0.382 | 0.463 | 0.575 | baseline |
| Qwen3-4B-Base | **HACPO (Ours)** | **0.808** | **0.903** | **0.267** | **0.575** | **0.386** | **0.467** | **0.601** | **+2.6%** |
| **Heterogeneous Model** | | | | | | | | | |
| Qwen3-4B-Base | $\text{GSPO}\times2$ | 0.756 | 0.873 | 0.208 | 0.550 | 0.382 | 0.463 | 0.575 | baseline |
| Qwen3-4B-Base | **HACPO (Ours)** | **0.786** | **0.921** | **0.268** | **0.600** | 0.379 | 0.442 | **0.597** | **+2.2%** |
| Llama3.2-3B-Instruct| $\text{GSPO}\times2$ | 0.488 | 0.829 | 0.000 | 0.175 | 0.188 | 0.159 | 0.334 | baseline |
| Llama3.2-3B-Instruct| **HACPO (Ours)** | **0.566** | 0.826 | **0.054** | **0.350** | 0.176 | **0.208** | **0.390** | **+5.6%** |

### Ablation Study

**1. Component Ablation on Qwen3-1.7B-Base & 4B-Base**

| Configuration | 1.7B MATH-500 | 1.7B AVG | 4B MATH-500 | 4B AVG | Note |
|---|---|---|---|---|---|
| **Full HACPO** | 0.690 | **0.493** | 0.808 | **0.601** | Full four-component framework |
| w/o Advantage Estimator (Adv) | 0.696 | 0.465 | 0.774 | 0.586 | Removing baseline scaling drops average by 2.8% / 1.5% |
| w/o Capability Discrepancy ($\omega$) | 0.666 | 0.462 | 0.803 | 0.600 | Disabling Eq.(7) gradient modulation drops weaker model by 3.1% |

**2. Sensitivity Analysis of Exponential Importance Parameter $\alpha$ on MATH-500**

| Model Combination | Agent | $\alpha=0.0$ | $\alpha=1.0$ | $\alpha=2.0$ | $\alpha=3.0$ |
|---|---|---|---|---|---|
| Qwen3-1.7B / 4B-Base | 1.7B-Base | 0.630 | **0.664** | 0.654 | 0.668 |
| Qwen3-1.7B / 4B-Base | 4B-Base | 0.756 | **0.792** | 0.768 | 0.770 |
| Qwen3-4B / 8B-Base | 4B-Base | 0.772 | 0.776 | 0.770 | **0.776** |
| Qwen3-4B / 8B-Base | 8B-Base | 0.764 | 0.772 | 0.766 | **0.778** |

### Key Findings
- **Bidirectional Mutual Benefit**: Even across disparate capability levels (such as 4B with 4B-Instruct or 1.7B with 4B), learning is not one-way. While the weaker model achieves significant gains (+6.4% on 4B and +2.8% on 1.7B), the stronger model also pushes its performance frontier (+1.9% on 4B-Instruct). The weaker agent serves as an exploratory scout, providing informative negative trajectories and alternative reasoning branches absent from the strong model's own rollout manifold.
- **Catastrophic Failure of Naive Sharing**: Merely sharing rollouts without discrepancy controls causes acute performance degradation (4B drops from 0.691 to 0.583 AVG), empirically demonstrating that heterogeneous baseline bias and unconstrained distribution shifts destabilize policy training unless explicitly controlled.
- **Superior Sample and Rollout Efficiency**: Compared to $\text{GSPO}\times2$, which consumes double the rollout sampling budget and double policy updates, HACPO achieves a +3.6% average accuracy gain while using only half the rollout budget.

## Highlights & Insights
- **Novel Collaborative Training Paradigm with Independent Deployment**: Decouples multi-agent training synergy from deployment constraints, allowing independent single-agent inference without the coordinated communication runtime demanded by MARL.
- **Theoretical Grounding Paired with Practical Scheduling**: Derives a mathematically unbiased advantage estimator for heterogeneous reward pooling, backed by finite-batch concentration guarantees and paired with practical stepwise clipping schedules to prevent optimization collapse.
- **High Transferability Across Tasks**: The combination of sequence-level retokenization, capability ratio modulation, and dynamic clipping offers a general recipe for multi-agent RL across diverse code, mathematics, and agentic tool-use pipelines.

## Limitations & Future Work
- **Evaluation Limited to Two-Agent Configurations**: Due to high GPU memory demands and engineering bottlenecks in existing distributed RL frameworks (verl), empirical validations are restricted to two-agent pairs rather than $n \ge 3$ systems.
- **Domain Restricted to Verifiable Rewards**: Experiments focus on mathematical problem solving where verification signals are binary and deterministic; behavior on subjective or multi-turn conversational tasks remains unexplored.
- **Future Directions**: Developing scalable communication topologies for large agent pools ($n \ge 3$) and expanding collaborative RLVR to multimodal vision-language reasoning.

## Related Work & Insights
- **vs GSPO (Zheng et al., 2025)**: GSPO introduced sequence-level importance sampling to stabilize intra-model routing in MoE architectures. HACPO generalizes sequence-level ratios across heterogeneous models and tokenizers, adding exponential damping and stepwise clipping to navigate cross-model divergence.
- **vs LLM-based MARL (Liao et al., 2025; Park et al., 2025)**: MARL trains coupled multi-agent systems that interact jointly during inference. HACPO maintains completely independent single-model deployment, confining collaboration strictly to rollout sharing during training.
- **vs Knowledge Distillation (Agarwal et al., 2024; Anil et al., 2018)**: Knowledge distillation enforces unidirectional knowledge transfer from a frozen, homogeneous teacher to a student. HACPO enables symmetric, bidirectional mutual learning across heterogeneous peers of arbitrary relative strength.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an impactful new RLVR paradigm combining collaborative training with independent single-agent deployment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation across state, size, and model heterogeneity over 7 rigorous reasoning benchmarks with multi-seed reproducibility.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, natural motivation transitions, and rigorous mathematical proofs.
- Value: ⭐⭐⭐⭐⭐ Provides a principled, compute-saving framework for multi-model joint post-training and rollout sharing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] CME-CAD: Heterogeneous Collaborative Multi-Expert Reinforcement Learning for CAD Code Generation](../../CVPR2026/reinforcement_learning/cme-cad_heterogeneous_collaborative_multi-expert_reinforcement_learning_for_cad_code_gen.md)
- [\[ICLR 2026\] Heterogeneous Agent Q-weighted Policy Optimization](../../ICLR2026/reinforcement_learning/heterogeneous_agent_q-weighted_policy_optimization.md)
- [\[NeurIPS 2026\] DaCe-DT: Data-Centric Offline Multi-Task Reinforcement Learning via Adaptive Prompts and Trajectory Correction for Heterogeneous Tasks](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/dace_dt_data_centric_offline_multi_task_reinforcement_learning_via_adaptive_prom/)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] Focusing Influence Mechanism for Multi-Agent Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/focusing_influence_mechanism_for_multi-agent_reinforcement_learning/)

</div>

<!-- RELATED:END -->
