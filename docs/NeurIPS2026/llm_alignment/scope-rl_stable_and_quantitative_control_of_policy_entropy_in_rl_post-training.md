---
title: >-
  [Paper Note] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training
description: >-
  [NeurIPS 2026][Alignment & RLHF][Policy Entropy] Uncovering a temperature-sign asymmetry where high-temperature positive samples increase entropy while negative samples suppress it, SCOPE-RL introduces a lightweight regularization branch with <2% temperature-adaptive positive samples to stably control policy exploration and overcome entropy collapse in reasoning LLMs.
tags:
  - "NeurIPS 2026"
  - "Alignment & RLHF"
  - "policy entropy collapse"
  - "reinforcement learning"
  - "GRPO"
  - "temperature-adaptive"
  - "reasoning LLMs"
content_hash: ee34591e10542b5d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training/) for clean math rendering, diagrams, and cross-venue search.

# SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training

**Conference**: NeurIPS 2026  
**arXiv**: [2510.08141](https://arxiv.org/abs/2510.08141)  
**Code**: [https://github.com/597358816/SCOPE-RL](https://github.com/597358816/SCOPE-RL)  
**Area**: Alignment & RLHF  
**Keywords**: RL post-training, GRPO, policy entropy collapse, temperature-adaptive regularization, positive sample filtering  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training/](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training/)  

## TL;DR

Addressing policy entropy collapse in reinforcement learning post-training (RLVR/GRPO), this paper reveals a fundamental temperature-sign asymmetry where positive and negative samples have opposite effects under different temperatures, and proposes SCOPE-RL—a lightweight framework that utilizes less than 2% temperature-adaptive positive samples to achieve stable, quantitative entropy control and consistent gains across reasoning benchmarks.

## Background & Motivation

Reinforcement learning (RL) post-training has emerged as a cornerstone paradigm for enhancing the multi-step reasoning capabilities of large language models (LLMs) across complex domains such as mathematical problem solving and code generation. Within RL with verifiable rewards (RLVR), exploration is vital for discovering genuinely diverse and informative reasoning trajectories, and policy entropy serves as the primary statistical proxy for output diversity and policy uncertainty. Group Relative Policy Optimization (GRPO) has become the dominant backbone algorithm owing to its high efficiency and scalability via critic-free, group-normalized advantage estimation. However, GRPO inherently suffers from a pervasive failure mode known as entropy collapse: policy entropy decays monotonically and precipitously throughout training, outputs become increasingly homogeneous, and exploration terminates prematurely. Consequently, RL often merely sharpens behaviors already latent in base models rather than expanding the true frontier of reasoning capacity.

Existing remedies against entropy collapse primarily follow two directions: explicit entropy regularization/bonuses (e.g., Entropy-Reg, Entropy-Adv) and clipping adjustments (e.g., DAPO's asymmetric clip-higher threshold $\epsilon_{\text{high}}$). Nonetheless, both strategies frequently introduce severe training instabilities. Direct entropy bonuses create optimization bias, inducing chaotic oscillations between entropy collapse and explosion, often accompanied by irreversible reward degradation; similarly, heuristic clip-higher strategies struggle to maintain policy entropy within a stable exploration regime beneficial for learning. The research community has lacked a stable control mechanism that prevents oscillation while enabling quantitative analysis of the exploration-exploitation trade-off.

To overcome this limitation, this work revisits entropy dynamics from a sample-level micro-perspective, observing that globally tuning sampling temperature alone fails to prevent entropy collapse, whereas positive and negative samples exert opposite influences across temperature regimes: under high-temperature sampling, positive samples promote entropy growth while preserving rewards, whereas negative samples accelerate collapse; under low temperatures, this trend completely reverses. **Core Idea: exploit the theoretical property that entropy's derivative with respect to temperature is strictly positive during policy-induced entropy reduction, constructing a lightweight auxiliary policy gradient regularizer using less than 2% temperature-adaptive positive samples to stably clamp policy entropy to an optimal exploration target.**

## Method

### Overall Architecture

The SCOPE-RL framework augments standard GRPO with a lightweight auxiliary policy-gradient regularization branch constructed from temperature-adaptive positive samples. For a given batch of training queries, the primary branch performs standard rollout sampling and computes group-normalized relative advantage updates under GRPO. Concurrently, the auxiliary branch monitors the policy entropy $\mathcal{H}(\pi_{\theta_{\text{old}}})$ from the preceding update relative to a user-defined target exploration entropy $\mathcal{H}_0$, dynamically computing an adaptive sampling temperature $T$.

When the policy entropy drops below $\mathcal{H}_0$ (signaling imminent collapse), the auxiliary branch increases its sampling temperature to draw high-temperature positive samples, injecting an entropy-increasing gradient correction to sustain exploration. Conversely, when entropy exceeds $\mathcal{H}_0$, the temperature is lowered to suppress entropy growth and preserve training stability. By strictly filtering for verifiable positive samples and intentionally preserving an uncorrected sampling distribution bias in the likelihood ratio, SCOPE-RL achieves smooth, closed-loop entropy regulation without disrupting primary reward optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query q"] --> B["GRPO Main Branch Rollout<br/>Standard temperature produces G responses"]
    B --> C["GRPO Relative Advantage Update<br/>Group-normalized reward optimization"]
    A --> D["Temperature Adaptation Computation<br/>Deviation between policy entropy and target"]
    D --> E["Auxiliary Branch Rollout<br/>Sampling candidates under adaptive T"]
    E --> F["Positive Sample Filtering<br/>Retain only verified positive samples R=1"]
    F --> G["Intentional Distribution Bias<br/>Uncorrected likelihood ratio policy gradient"]
    C --> H["Joint Policy Parameter Update<br/>Primary gradient + alpha auxiliary gradient"]
    G --> H
    H --> I["Converged Policy Output<br/>Stable exploration without entropy collapse"]
```

### Key Designs

**1. Discovery of Temperature-Sign Asymmetry in Entropy Dynamics: uncovering the micro-mechanism of entropy control**

The authors decouple sampling temperature and sample reward sign through controlled observation experiments. While altering global sampling temperature in vanilla GRPO does not avert entropy collapse, isolating sample signs reveals a striking asymmetry: under high-temperature sampling, positive samples steadily boost policy entropy while maintaining competitive reward, whereas negative samples severely accelerate entropy collapse; under low temperatures, positive samples accelerate collapse while negative samples induce catastrophic reward failure despite raising entropy.

To explain this phenomenon, the authors formulate a contextual bandit framework with tabular softmax policies and orthogonal logit gradients, proving Theorem 1: whenever a policy update step causes a first-order entropy decrease $\Delta\mathcal{H}_{\theta_k}(1) < 0$ (the condition under which entropy collapse emerges), the derivative of the entropy variation with respect to temperature is strictly positive:

$$
\left.\frac{\mathrm{d}\Delta\mathcal{H}_{\theta_k}(T)}{\mathrm{d}T}\right|_{T=1} > 0
$$

This theorem establishes that when a policy suffers from entropy decay, increasing the sampling temperature under positive-sample updates systematically injects a positive correction into entropy dynamics, providing a principled foundation for counteracting entropy collapse.

**2. Temperature-Adaptive Closed-Loop Regulation: clamping entropy stably within the target exploration regime**

Rather than employing a rigid auxiliary sampling temperature, SCOPE-RL dynamically adjusts temperature $T$ based on the deviation between the mean token entropy of the previous step $\mathcal{H}(\pi_{\theta_{\text{old}}})$ and a target exploration threshold $\mathcal{H}_0$:

$$
T = \mathrm{clip}\left(1 + \mathcal{H}_0 - \mathcal{H}(\pi_{\theta_{\text{old}}}), 0.8, 1.2\right)
$$

When $\mathcal{H}(\pi_{\theta_{\text{old}}}) < \mathcal{H}_0$, $T > 1$ triggers high-temperature sampling to generate entropy-compensating gradients. When $\mathcal{H}(\pi_{\theta_{\text{old}}}) > \mathcal{H}_0$, $T < 1$ activates low-temperature sampling to suppress excessive entropy divergence. The temperature is bounded within $[0.8, 1.2]$ to prevent linguistic incoherence from extreme temperatures.

**3. Positive-Sample Filtering: eliminating destabilizing negative trajectories**

Empirical observations demonstrate that auxiliary updates incorporating negative samples fail to arrest entropy collapse and frequently precipitate severe reward collapse under lower temperatures. SCOPE-RL therefore introduces an indicator filter $\mathbf{1}[R(q, o_i) = 1]$, retaining exclusively positive trajectories in the auxiliary branch. Because positive trajectories satisfy verifiable task correctness, adjusting entropy through positive samples delivers high-confidence corrective reasoning gradients, reconciling entropy preservation with monotonic reward progress.

**4. Intentional Sampling Distribution Mismatch: driving entropy evolution via deliberate reweighting bias**

The auxiliary samples are drawn from the temperature-modulated policy $\pi_{\theta_{\text{old}}}^T$, yet the likelihood ratio retains the original reference policy $\pi_{\theta_{\text{old}}}$ in its denominator:

$$
r_{i,t}(\theta) = \frac{\pi_{\theta}(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q, o_{i,<t})}
$$

Ablation studies reveal that this distribution mismatch is an indispensable design choice. When standard importance sampling corrections (such as IST on the likelihood ratio or ISA on the advantage) are introduced to neutralize the temperature bias, entropy control completely breaks down and policies collapse. Temperature fundamentally alters which positive reasoning paths are sampled; this deliberate reweighting bias constitutes the exact physical mechanism driving entropy recovery. SCOPE-RL sets the auxiliary sample weight $\alpha$ to $1/64$ (less than 2% of the rollout budget), ensuring this bias locally governs entropy without distorting global reward optimization.

### Loss & Training

The complete optimization objective of SCOPE-RL combines the standard GRPO objective with the temperature-adaptive positive-sample regularizer:

$$
\mathcal{J}_{\text{SCOPE}}(\theta) = \mathcal{J}_{\text{GRPO}}(\theta) + \alpha\,\mathbb{E}_{q\sim P(Q), \{o_i\}_{i=1}^{G'}\sim\pi_{\theta_{\text{old}}}^T}\left[\frac{1}{G'}\sum_{i=1}^{G'}\mathbf{1}[R(q, o_i)=1]\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(r_{i,t}(\theta), \mathrm{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\Big)\right]
$$

Implementation details:
- Standard rollout batch contains $512$ queries with $8$ responses per query ($512 \times 8 = 4096$ primary rollouts).
- The auxiliary branch retains a target of $G' = 64$ positive responses with nominal coefficient $\alpha = 64 / 4096 = 1/64$.
- The number of auxiliary candidate prompts is dynamically estimated from the previous step's pass rate; if more than 64 positives are collected, 64 are retained; if fewer, all available positives are utilized without additional rollouts.
- Symmetrical clipping bounds $(\epsilon_{\text{low}}, \epsilon_{\text{high}}) = (0.2, 0.2)$ are maintained. Training uses AdamW with learning rate $1\times 10^{-6}$ on 8 A800 GPUs.

## Key Experimental Results

### Main Results

Evaluated across Qwen2.5-Math-7B, Qwen2.5-7B, and Qwen3-4B trained on DAPO-17K, SCOPE-RL is assessed across seven in-domain mathematical reasoning benchmarks (AIME24, AIME25, AMC23, GSM8K, MATH, Minerva, Olympiad) reporting Pass@1 accuracy.

| Model & Method | AIME24 | AIME25 | AMC23 | GSM8K | MATH | Minerva | Olympiad | Average |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-7B (Base)** | 15.5 | 7.81 | 42.1 | 65.4 | 59.4 | 11.0 | 26.7 | 32.56 |
| + GRPO | 32.1 | 11.0 | 72.4 | 88.7 | 80.6 | 34.6 | 41.8 | 51.60 |
| + Entropy-Reg ($\lambda=0.01$) | 34.2 | 10.1 | 73.1 | 88.7 | 79.8 | 35.3 | 40.8 | 51.71 |
| + DAPO ($\epsilon_{\text{high}}=0.3$) | 33.3 | 13.0 | 73.9 | 87.9 | 79.6 | 34.6 | 40.8 | 51.87 |
| + CISPO | 35.0 | 13.8 | 75.1 | 89.7 | 80.2 | 37.1 | 41.6 | 53.21 |
| + KL-cov | 32.1 | 13.5 | 73.9 | 89.9 | 79.8 | 35.6 | 41.7 | 52.36 |
| **+ SCOPE-RL (Ours)** | **36.4** | **18.9** | **75.3** | **89.5** | **82.6** | **38.2** | **43.0** | **54.84 (+3.23)** |
| **Qwen2.5-7B (Base)** | 7.91 | 5.31 | 36.2 | 88.5 | 64.4 | 22.0 | 29.3 | 36.23 |
| + GRPO | 17.1 | 7.60 | 65.8 | 92.3 | 75.6 | 36.8 | 38.8 | 47.71 |
| + DAPO | 17.7 | 9.06 | 68.0 | 92.1 | 76.4 | 37.1 | 40.1 | 48.64 |
| **+ SCOPE-RL (Ours)** | **17.5** | **12.9** | **69.3** | **92.9** | **78.0** | **37.8** | **40.3** | **49.81 (+2.10)** |
| **Qwen3-4B (Base)** | 36.4 | 22.7 | 71.9 | 93.9 | 84.8 | 42.3 | 47.2 | 57.03 |
| + GRPO | 52.9 | 41.5 | 86.1 | 95.2 | 92.0 | 46.7 | 60.0 | 67.77 |
| + DAPO | 53.1 | 41.7 | 87.3 | 94.5 | 92.0 | 47.1 | 61.1 | 68.04 |
| **+ SCOPE-RL (Ours)** | **56.5** | **43.7** | **89.7** | **95.0** | **92.8** | **48.9** | **61.5** | **69.73 (+1.96)** |

### Ablation Study

Component ablations on Qwen2.5-Math-7B isolate the contribution of temperature adaptation and positive-only filtering:

| Configuration / Variant | 7-Benchmark Average | $\Delta$ vs. Full | Entropy Evolution Behavior |
|---|---|---|---|
| **SCOPE-RL (Full, $\mathcal{H}_0=0.50$)** | **54.84** | - | Stably maintained in the 0.40–0.50 range |
| w/o Temperature Adaptation ($T=1.0$) | 51.31 | -3.53 | Entropy drops monotonically from 0.080 to 0.018 (Collapse) |
| Positive + Negative Samples | 51.56 | -3.28 | Entropy drops monotonically from 0.114 to 0.020 (Collapse) |
| Only Negative Samples | 49.71 | -5.12 | Entropy explodes from 0.492 to 7.235 (Severe Instability) |
| Only Auxiliary Regularizer (No GRPO) | - | Failed | Optimization collapses completely (Training failed) |
| Exploration Target $\mathcal{H}_0 = 0.25$ | 53.00 | -1.84 | Sub-optimal exploration (overly conservative) |
| Exploration Target $\mathcal{H}_0 = 0.75$ | 53.45 | -1.39 | Excessive exploration noise |
| Exploration Target $\mathcal{H}_0 = 1.00$ | 53.13 | -1.71 | Over-exploration degrading accuracy |

### Key Findings

- **Non-monotonic inverted U-curve relationship between exploration and performance**: Quantitative experiments varying $\mathcal{H}_0$ (Table 4) reveal that reasoning performance peaks at an intermediate entropy level ($\mathcal{H}_0 = 0.50$, achieving 54.84). Excessively low entropy targets ($\mathcal{H}_0 = 0.25$, 53.00) strangle exploration diversity, whereas excessively high targets ($\mathcal{H}_0 = 0.75$, 53.45; $\mathcal{H}_0 = 1.00$, 53.13) inject distracting token noise, empirically demonstrating an optimal exploration regime in reasoning RL.
- **Pass@k scaling and true reasoning frontier expansion**: Under large-sample evaluation on AIME24 and AIME25 with Qwen2.5-7B, GRPO's Pass@1024 steadily deteriorates during training, dropping below the base model (falling from 80.0 and 73.3 to 73.3 and 63.3). In contrast, SCOPE-RL elevates Pass@1024 to 86.7 and 76.7, confirming that the preserved entropy translates directly into uncovering new correct reasoning trajectories rather than shallow token randomness.
- **Out-of-domain knowledge and cross-family robustness**: Across knowledge-intensive benchmarks (ARC-Challenge, MMLU-Pro, SuperGPQA), SCOPE-RL consistently leads all RL baselines. Furthermore, three-seed matched-budget trials on Llama-3.1-8B-Instruct substantiate that its entropy-control efficacy transfers reliably across distinct architectural families and parameter scales.

## Highlights & Insights

- **Uncovering the temperature-sign dynamical asymmetry**: Discovered that sampling temperature and sample reward sign interact non-trivially to dictate policy entropy evolution, backed by formal mathematical derivation. This reframes temperature from a blunt global heuristic into an active, sign-dependent steering tool.
- **Closed-loop quantitative control at negligible cost**: By allocating less than 2% additional rollout budget to positive trajectories and preserving intentional sampling distribution mismatch, SCOPE-RL establishes a self-regulating control loop that sidesteps the oscillatory collapse of maximum-entropy bonuses without incurring critic overhead.
- **Disentangling useful exploration from generative noise**: Extensive prompt-level dynamics (categorizing prompts into all-correct, mixed, and all-wrong) prove that SCOPE-RL consistently converts initially unsolved problems into solvable ones, demonstrating genuine capability discovery over pure stochasticity.

## Limitations & Future Work

- **Theoretical assumptions under simplified settings**: The mathematical derivation relies on a contextual bandit abstraction, tabular softmax policies, binary rewards, and local first-order approximations at $T=1$, which do not fully capture multi-step autoregressive token dependencies or complex attention mechanics.
- **Dependence on baseline pass rate**: The auxiliary branch requires a viable initial supply of positive reward signals (empirically recommending an initial pass rate $\ge 30\%$). Under extreme cold-start failure modes with zero positive samples, auxiliary regulation may experience temporary latency.
- **Transition from global to state-dependent entropy regulation**: SCOPE-RL currently enforces a uniform scalar entropy target $\mathcal{H}_0$; extending this paradigm toward difficulty-conditioned or reasoning-stage-adaptive entropy control (e.g., higher exploration during initial drafting, tighter focus during final synthesis) represents a compelling future frontier.

## Related Work & Insights

- **vs GRPO [DeepSeekMath / DeepSeek-R1]**: GRPO utilizes group-normalized advantages to bypass value networks efficiently, but inevitably suffers from monotonic entropy collapse. SCOPE-RL retains GRPO's lightweight scalability while adding a $<2\%$ positive-sample regularizer that permanently remedies early exploration exhaustion.
- **vs Entropy-Reg [Hou et al., 2025]**: Traditional entropy regularization injects an explicit token-level entropy bonus into the loss, provoking catastrophic gradient conflict, oscillatory entropy spikes, and reward degradation. SCOPE-RL avoids explicit bonuses altogether, leveraging temperature-adaptive positive gradients for smooth, stable regulation.
- **vs DAPO [Yu et al., 2025] & CISPO [Chen et al., 2025]**: Asymmetric or gradient-preserving clipping heuristics rely on delicate empirical threshold tuning and frequently suffer from instability or divergence across diverse base models. SCOPE-RL operates seamlessly with standard symmetric clipping, delivering robust cross-model generalization.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates a novel theoretical and empirical perspective on temperature-sign asymmetry in RL entropy dynamics, yielding an elegant closed-loop control design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 4 foundation model backbones, 7 math benchmarks, 3 knowledge benchmarks, with extensive ablation, Pass@1024 curves, and multi-seed evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression connecting empirical observations, mathematical justification, algorithm mechanics, and transparent empirical validation.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the central entropy collapse barrier in open-source reasoning model post-training, offering immense practical utility for scaling test-time RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Think-with-Rubrics: From External Evaluator to Internal Reasoning Guidance](https://en.papernotes.org/NeurIPS2026/llm_alignment/think-with-rubrics_from_external_evaluator_to_internal_reasoning_guidance/)
- [\[NeurIPS 2026\] PAIR: Prefix-Aware Internal Reward Model for Multi-turn Agent Optimization](https://en.papernotes.org/NeurIPS2026/llm_alignment/pair_prefix-aware_internal_reward_model_for_multi-turn_agent_optimization/)
- [\[NeurIPS 2026\] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy](when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via.md)
- [\[NeurIPS 2026\] TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback](tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum.md)
- [\[NeurIPS 2026\] Knowledge-Level Consistency Reinforcement Learning: Dual-Fact Alignment for Long-Form Factuality](https://en.papernotes.org/NeurIPS2026/llm_alignment/knowledge-level_consistency_reinforcement_learning_dual-fact_alignment_for_long-/)

</div>

<!-- RELATED:END -->
