---
title: >-
  [Paper Note] Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States
description: >-
  [NeurIPS 2026][Reinforcement Learning][Reinforcement Learning / RLVR / Baseline Estimation / Internal State Probing / Policy Optimization] Addressing the dilemma where GRPO relies on group sampling that sacrifices prompt diversity and PPO doubles training overhead via a separate critic, POISE trains a lightweight linear probe on the actor's forward-pass internal hidden states and token entropy to predict baseline values, while eliminating policy gradient bias via an independe…
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "Reinforcement Learning / RLVR / Baseline Estimation / Internal State Probing / Policy Optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/) for clean math rendering, diagrams, and cross-venue search.

# Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07579](https://arxiv.org/abs/2605.07579)  
**Paper**: [https://arxiv.org/abs/2605.07579](https://arxiv.org/abs/2605.07579)  
**Code**: [https://github.com/holi-lab/poise](https://github.com/holi-lab/poise)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning / RLVR / Baseline Estimation / Internal State Probing / Policy Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati/)  

## TL;DR
Addressing the dilemma where GRPO relies on group sampling that sacrifices prompt diversity and PPO doubles training overhead via a separate critic, POISE trains a lightweight linear probe on the actor's forward-pass internal hidden states and token entropy to predict baseline values, while eliminating policy gradient bias via an independent cross-rollout construction, achieving lower gradient variance and superior multi-domain reasoning under a minimal budget of two rollouts per prompt.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has emerged as a cornerstone in unlocking complex reasoning capabilities in large reasoning models (LRMs). Nevertheless, reinforcement learning remains notoriously brittle during multi-task post-training, particularly when training across diverse domains such as mathematics, coding, logic, and scientific reasoning, where heterogeneous tasks induce vastly conflicting gradient scales and trajectories. To stabilize optimization and reduce policy gradient variance, modern RL algorithms rely fundamentally on advantage estimation, which subtracts a baseline value from the observed reward. However, obtaining a precise, low-variance baseline without incurring prohibitive computational cost has persisted as an unresolved bottleneck in scalable RLVR.

Current mainstream approaches navigate an unfavorable structural trade-off in baseline estimation. Critic-free algorithms like GRPO compute an empirical baseline by averaging rewards across a group of $G$ rollouts sampled from the exact same prompt; under a fixed total rollout budget, increasing the group size $G$ to improve baseline estimation accuracy inevitably curtails the number of distinct prompts accommodated in each training batch. Both theoretical covariance decomposition and empirical tracking demonstrate that this diminished prompt diversity substantially amplifies policy-gradient variance, destabilizing multi-domain optimization. Conversely, actor-critic frameworks such as PPO avoid group sampling by learning a separate value model, but dedicating a full policy-scale LLM as a critic effectively doubles GPU memory footprints and optimization overhead. Meanwhile, tabular trackers that rely on revisiting prompt history fail completely on massive corpora where prompts are visited only once.

This challenge leads to the key observation that an LLM's own internal representations already encode profound signals regarding problem difficulty, model competence boundaries, and generation confidence. Because these representations are naturally generated during the actor's standard forward pass, allocating an auxiliary full-scale critic model is conceptually redundant. **Core Idea: Turn the policy model's own internal states into an accurate value estimator via an online lightweight linear probe, coupled with a cross-rollout feature pairing mechanism to preserve conditional independence and gradient unbiasedness, achieving high baseline accuracy, minimal gradient variance, and maximal prompt diversity with only two rollouts per prompt.**

## Method

### Overall Architecture
POISE (Policy Optimization with Internal State Value Estimation) is designed to provide high-fidelity advantage baselines without requiring extra forward passes through a large language model. Its operational pipeline consists of three primary stages: for each prompt in a batch, two independent rollouts are generated; during the policy model's mandatory teacher-forced log-likelihood calculation, residual-stream hidden states and token-level predictive entropies are tapped non-intrusively via forward hooks; an online-updated lightweight ridge regression probe evaluates cross-rollout features to assign baselines to reciprocal rollouts, thereby constructing unbiased advantages to optimize the policy model via a PPO-style clipped objective.

The overall workflow is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    P["Input Prompts x"] --> R["Independent Dual Rollout Sampling<br/>y(1), y(2) ~ π_old"]
    R --> F["Residual Stream Feature Extraction<br/>Prompt/Reasoning Hidden States + Token Entropy"]
    F --> C["Cross-Rollout Baseline & Advantage Estimation<br/>b(1)=gf(ϕ(2)), b(2)=gf(ϕ(1))"]
    C --> U["Policy PPO-Clipped Optimization<br/>Maximize Surrogate Objective L(θ)"]
    C --> B["Online Sliding Buffer Update<br/>Fit Lightweight Probe gf"]
```

### Key Designs

**1. Internal State Feature Extraction and Lightweight Probe: Harvesting Baselines from Forward Residual Streams**

Conventional critic models require dedicated, full-scale Transformer forward evaluations over completed sequences. In contrast, POISE leverages the fact that policy gradient updates already necessitate a teacher-forced forward pass through the actor to evaluate the importance ratio between current and reference policies. By registering forward hooks on an intermediate transformer layer (e.g., layer 19), POISE extracts a compact multi-aspect feature representation $\phi_\theta = [h_{\theta,p}; h_{\theta,r}; u_\theta]$ without any extra forward computation. Here, $h_{\theta,p}$ pools the final prompt tokens' hidden states to capture pre-generation difficulty and competence awareness; $h_{\theta,r}$ pools reasoning tokens' residual representations to reflect trajectory execution quality; and $u_\theta$ records vocabulary predictive entropy averages across the full response, reasoning steps, and final answers to capture decoding uncertainty. These concatenated vectors are fed into a standardized ridge regressor $g_f$ for scalar value prediction, keeping memory overhead and computational latencies negligible.

**2. Cross-Rollout Baseline and Advantage Estimation: Decoupling Dependencies to Ensure Unbiased Gradients**

Estimating the baseline of a trajectory using its own generated hidden states $b(x, y^{(i)})$ introduces conditional dependence between the baseline and the sampled response $y^{(i)}$, thereby violating the standard expectation requirement $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[b(x) \nabla_\theta \log \pi_\theta(y \mid x)] = 0$ and yielding biased policy gradients that risk suboptimal convergence. POISE resolves this with a principled cross-rollout construction: for each prompt $x$, the actor samples two independent rollouts $y^{(1)}$ and $y^{(2)}$, assigning the value predicted from the internal features of $y^{(2)}$ as the baseline for $y^{(1)}$, and vice versa:
$$b^{(1)}(x) = g_f(\phi^{(2)}), \quad b^{(2)}(x) = g_f(\phi^{(1)})$$
The corresponding advantages $A^{(i)}(x) = R(x, y^{(i)}) - b^{(i)}(x)$ mathematically satisfy conditional independence with respect to the updated rollout, simultaneously harvesting the rich predictive accuracy of trajectory representations while maintaining the strict theoretical unbiasedness of REINFORCE-style optimization.

**3. Online Sliding Trajectory Buffer and Domain-Adaptive Routing: Tracking Non-Stationary Policy Drift**

Throughout reinforcement learning, the policy distribution evolves continuously, rendering fixed value estimators inaccurate due to non-stationarity. POISE maintains a sliding FIFO trajectory buffer $\mathcal{B}_V$ of recent rollout representations and paired rewards. At each optimization step, current batch advantages are evaluated using probe $g_f$ prior to buffer ingestion; subsequent cross-supervised pairs $\{(\phi^{(1)}, r^{(2)}), (\phi^{(2)}, r^{(1)})\}$ are appended to $\mathcal{B}_V$, and the probe parameters $f$ are updated via an analytical or fast iterative ridge regression solve. In heterogeneous multi-task environments, POISE establishes domain-specific lightweight estimators (e.g., routing math, code, and mixed reasoning domains to distinct probes) based on task metadata. This domain routing effectively mitigates cross-domain reward scale discrepancies without adding any policy-model forward calls.

### Loss & Training
The policy parameters $\theta$ are optimized using a sequence-normalized PPO clipped surrogate objective:
$$\mathcal{L}(\theta) = \mathbb{E}_{x, y^{(1)}, y^{(2)}} \left[ \frac{1}{2} \sum_{i=1}^2 \frac{1}{|y^{(i)}|} \sum_{t=1}^{|y^{(i)}|} \min \left( r_t^{(i)}(\theta) A^{(i)}(x), \, \text{clip}(r_t^{(i)}(\theta), 1-\epsilon, 1+\epsilon) A^{(i)}(x) \right) \right]$$
where $r_t^{(i)}(\theta) = \frac{\pi_\theta(y_t^{(i)} \mid x, y_{<t}^{(i)})}{\pi_{\theta_{\text{old}}}(y_t^{(i)} \mid x, y_{<t}^{(i)})}$ denotes the per-token importance weight. The probe $g_f$ is updated on the trajectory buffer via mean squared error:
$$\mathcal{L}_{\text{value}}(f) = \sum_{(\phi, \tilde{r}) \in \mathcal{B}_V \cup \mathcal{S}_V} \left( g_f(\phi) - \tilde{r} \right)^2$$
During the initial 16 warmup steps, the framework defaults to paired empirical rollout rewards as baselines (identical to RLOO), filling the trajectory buffer with zero extra rollouts before seamlessly activating the online value estimators.

## Key Experimental Results

### Main Results
Experiments were conducted using the GURU multi-domain verifiable corpus across six reasoning domains (math, code, science, logic, simulation, and tabular reasoning), evaluated across 17 diverse benchmarks. POISE was compared against base models, RLOO ($m=2$), and state-of-the-art DAPO ($m=8$).

| Backbone | Method | Rollouts $m$ | Code Avg | Math Avg | Science Avg | Logic Avg | Simulation Avg | Tabular Avg | Overall Suite Avg |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | Base | – | 63.33 | 50.35 | 39.72 | 7.14 | 61.71 | 53.48 | 50.16 |
| Qwen3-4B | RLOO | 2 | 69.37 | 64.62 | 47.57 | 22.95 | 62.25 | 55.83 | 56.42 |
| Qwen3-4B | DAPO | 8 | 68.49 | 68.85 | 48.98 | 23.64 | 61.46 | 55.50 | 56.75 |
| Qwen3-4B | **POISE (Ours)** | 2 | **71.75** | 67.72 | **50.18** | 22.28 | **64.62** | **57.09** | **58.10** |
| OLMo-3-7B-Instruct-DPO | Base | – | 25.02 | 48.27 | 33.35 | 9.53 | 46.58 | 28.51 | 34.79 |
| OLMo-3-7B-Instruct-DPO | RLOO | 2 | 62.54 | 61.17 | 37.62 | 13.31 | 58.17 | 41.80 | 48.32 |
| OLMo-3-7B-Instruct-DPO | DAPO | 8 | 61.41 | 62.63 | 36.36 | 15.14 | 55.33 | 40.42 | 47.96 |
| OLMo-3-7B-Instruct-DPO | **POISE (Ours)** | 2 | **63.96** | **64.02** | **39.69** | **17.08** | **58.63** | **42.84** | **49.92** |

### Ablation Study
The value estimator was systematically ablated under controlled conditions on Qwen3-4B against an 8-rollout empirical Oracle, followed by downstream end-to-end RL evaluations on seven mathematical benchmarks.

**Input Feature Ablation (Offline Value Prediction on Qwen3-4B)**:

| Feature Configuration | MAE (↓) | Pearson Correlation $r$ (↑) | Note |
|---|---|---|---|
| Prompt hidden states only | 0.234 | 0.569 | Captures static prompt difficulty without rollout dynamics |
| Reasoning hidden states only | 0.132 | 0.821 | Trajectory states supply dominant outcome signals |
| Mean token entropy only | 0.152 | 0.780 | Generative uncertainty serves as a strong surrogate |
| Response length only | 0.251 | 0.494 | Superficial length statistics correlate poorly with truth |
| **Full Estimator (POISE)** | **0.126** | **0.838** | Combining all complementary signals yields peak accuracy |

**End-to-End Architecture Ablation and Critic Comparison (Math Reasoning Avg@32)**:

| Configuration | Rollouts $m$ | Seven-Benchmark Avg@32 | Note |
|---|---|---|---|
| Base Model | – | 25.8 | Un-tuned checkpoint baseline |
| POISE (no trajectory features, prompt-only) | 1 | 47.5 | Maximizes prompt diversity but provides coarser baselines |
| POISE (no cross-rollout, same-rollout self-probe) | 1 | 40.7 | Severe policy degradation due to gradient bias |
| PPO (Full Token-Level Critic) | 1 | 49.3 | Requires full-scale LLM critic, doubling compute/memory |
| **POISE (Ours)** | 2 | **50.1** | Outperforms full critic while maintaining $m=2$ efficiency |

### Key Findings
- **Prompt diversity decisively governs gradient variance**: Theoretical derivations and empirical Adam-state variance proxies demonstrate that allocating rollout budgets to $m=1$ or $m=2$ produces strictly lower gradient variance than group sampling with $m=8$. Under heterogeneous multi-domain training, DAPO's gradient variance exhibits upward drift over optimization steps, whereas POISE sustains low, stable variance.
- **Cross-rollout pairing is essential to prevent catastrophic bias**: Eliminating the cross-rollout mechanism and using same-rollout internal states causes downstream reasoning performance to collapse from 50.1 to 40.7, confirming that violating conditional independence injects severe systemic bias into policy gradients.
- **Lightweight linear probing matches full-scale policy critics**: A simple ridge regression probe with negligible parameter count outperforms an auxiliary policy-scale critic (50.1 vs 49.3 Avg@32) while maintaining high correlation ($r \approx 0.84$) with ground-truth oracle returns across continuous non-stationary policy updates.

## Highlights & Insights
- **From test-time diagnostic probe to online training primitive**: While prior representation engineering utilized hidden states primarily for inference-time error detection or early exit, POISE integrates internal representations directly into the reinforcement learning loop as a core baseline estimator.
- **Zero-overhead extraction pipeline**: By leveraging the actor's mandatory teacher-forced log-probability forward pass, POISE extracts residual activations via forward hooks and solves a lightweight regularized regressor, incurring virtually zero additional GPU memory or forward evaluation latency.
- **Cross-rollout formulation for unbiased baseline estimation**: The cross-rollout pairing strategy ingeniously circumvents the statistical coupling between response-derived features and sample gradients, establishing an elegant mathematical bridge between post-generation features and unbiased policy optimization.

## Limitations & Future Work
- **Sequence-level baseline granularity**: The current probe outputs a scalar value baseline at the sequence level, precluding fine-grained token-level credit assignment, which is known to benefit reasoning trajectories spanning several thousand tokens.
- **Restriction to verifiable reward environments**: The current framework was verified on binary programmatic environments; its resilience when applied to noisy, continuous rubric-based reward signals or generative LLM judges remains to be explored.

## Related Work & Insights
- **vs GRPO / DAPO**: GRPO requires substantial group rollouts ($m=8 \sim 16$) to formulate empirical mean baselines, drastically reducing batch prompt diversity and exacerbating gradient variance in multi-domain setups; POISE achieves accurate baselines with only $m=2$, dramatically enhancing prompt coverage.
- **vs PPO**: Conventional PPO employs an auxiliary LLM-scale critic model for GAE advantage calculation, doubling memory footprints and training overhead; POISE demonstrates that the actor's internal representations render an external critic model redundant.
- **vs Tabular / Historical Value Trackers (e.g., Free-RL, Selective Rollout)**: Historical tracking relies heavily on multi-epoch prompt revisitation to establish empirical averages; POISE functions as a parametric estimator that zero-shot generalizes baseline values to novel prompts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of online internal state probing and cross-rollout pairing for RLVR baseline estimation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive 6-domain 17-benchmark evaluation, theoretical covariance proofs, Adam variance tracking, and comparisons against full-scale critics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally structured, rigorous mathematical derivations, crisp motivation, and focused ablation design]
- Value: ⭐⭐⭐⭐⭐ [Significant practical implications for cost-effective, memory-efficient LLM reinforcement learning and reasoning post-training]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/one_more_time_revisiting_neural_quantum_states_from_a_reinforcement_learning_per/)
- [\[NeurIPS 2026\] Mirror Descent Actor-Critic Methods for Entropy Regularised MDPs in General State and Action Spaces: Stability and Convergence](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/mirror_descent_actor_critic_methods_for_entropy_regularised_mdps_in_general/)
- [\[NeurIPS 2026\] Generative Actor-Critic with Soft Bridge Policies](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/generative_actor_critic_with_soft_bridge_policies/)
- [\[NeurIPS 2026\] Context Value Informed In-Context Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/context_value_informed_in-context_reinforcement_learning/)
- [\[NeurIPS 2026\] Low-Rank Adaptation for Critic Learning in Off-Policy Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/low_rank_adaptation_for_critic_learning_in_off_policy_reinforcement_learnin/)

</div>

<!-- RELATED:END -->
