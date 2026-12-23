---
title: >-
  [Paper Note] Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation
description: >-
  [NeurIPS 2026][Reasoning][power distribution] Unifying power sampling, self-reward KL-regularized reinforcement learning, and self-distillation through the sequence-level power distribution, this paper proposes power self-distillation to amortize expensive inference-time sampling into offline supervised fine-tuning.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "power distribution"
  - "self-reward RL"
  - "self-distillation"
  - "power sampling"
  - "distribution sharpening"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/power_distribution_bridges_sampling_self-reward_rl_and_self-distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/power_distribution_bridges_sampling_self-reward_rl_and_self-distillation/) for clean math rendering, diagrams, and cross-venue search.

# Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.04542](https://arxiv.org/abs/2605.04542)  
**Paper**: [https://arxiv.org/abs/2605.04542](https://arxiv.org/abs/2605.04542) [https://openreview.net/forum?id=AjW8i6kx9F](https://openreview.net/forum?id=AjW8i6kx9F)  
**Code**: [https://github.com/tom4649/power-self-distillation](https://github.com/tom4649/power-self-distillation)  
**Area**: Model Compression  
**Keywords**: power distribution, self-reward RL, self-distillation, power sampling, distribution sharpening  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/power_distribution_bridges_sampling_self-reward_rl_and_self-distillation/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/power_distribution_bridges_sampling_self-reward_rl_and_self-distillation/)  

## TL;DR
Unifying power sampling, self-reward KL-regularized reinforcement learning, and self-distillation through the sequence-level power distribution, this paper proposes power self-distillation to amortize expensive inference-time sampling into offline supervised fine-tuning.

## Background & Motivation
Reinforcement learning (RL, such as RLHF, RLVR, and GRPO) has driven remarkable empirical gains in large language model reasoning, yet the underlying mechanism responsible for these improvements remains widely debated. Recent empirical analyses across varying sampling budgets reveal that as the number of sampled generations grows, post-RL models often fail to outperform their pre-RL base counterparts under pass@k evaluation. This suggests that RL primarily functions as a "distribution sharpening" mechanism that concentrates probability mass on reasoning paths already supported by the base model, rather than imparting fundamentally new reasoning knowledge. Motivated by this insight, training-free inference-time methods like power sampling have demonstrated reasoning performance competitive with post-RL training, but they incur prohibitive computational overhead from sequence-level MCMC rejection sampling or sequential importance sampling.

The core tension lies in the apparent disconnection among three distinct paradigms: inference-time sampling optimization, self-reward reinforcement learning, and knowledge distillation. Despite sharing similar distribution sharpening effects, they lack a unified theoretical foundation. Furthermore, while inference-time power sampling is computationally expensive, inexpensive local approximations—such as per-token temperature scaling or greedy one-step proposals—fail to reproduce sequence-level power distributions because they lack information about future suffix distributions. Establishing a theoretical link among these paradigms is crucial for understanding whether seemingly disparate gains share a common mathematical origin, and whether expensive inference-time sampling can be systematically amortized into standard offline training.

This paper tackles this challenge by examining the mathematical properties and optimization duality of the power distribution, establishing that the closed-form optimizer of self-reward KL-regularized RL is identical to the power distribution. **Core idea: establish the sequence-level power distribution as the unified foundation connecting power sampling, self-reward RL, and self-distillation, prove the structural impossibility of local per-token approximations, and introduce power self-distillation by converting reverse KL into forward KL to fully amortize expensive inference-time sampling into offline supervised fine-tuning.**

## Method

### Overall Architecture
The core object of study is the sequence-level power distribution $\pi_\alpha(y \mid x) \propto \pi(y \mid x)^\alpha$ induced by a base policy $\pi$ with an exponent $\alpha > 1$. The theoretical and algorithmic pipeline is organized into three foundational layers: first, analyzing the structural information barrier of local approximations from the sampling perspective; second, proving that KL-regularized RL with sequence-level log-likelihood as self-reward has a closed-form analytic optimizer identical to the power distribution; third, transforming the online reverse-KL minimization objective into an offline teacher-student forward-KL objective, resulting in the power self-distillation algorithm with theoretical guarantees on self-reward sharpening, reward covariance gain, and student transfer bounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Base model policy π(y|x)"] --> B["1. Sequence-level power distribution and local barrier<br/>Per-token scaling & one-step proposal lack suffix info"]
    B --> C["2. Closed-form equivalence to self-reward RL<br/>KL-regularized RL optimum strictly matches power distribution"]
    C --> D["3. Power self-distillation formulation<br/>Reverse KL converted to forward KL for offline SFT"]
    D --> E["4. Self-reward sharpening and covariance gain theory<br/>Monotonic self-reward sharpening and true reward transfer bound"]
    E --> F["Deployed student model q_θ<br/>Standard autoregressive decoding with low latency & high accuracy"]
```

### Key Designs

**1. Sequence-level power distribution and structural information barrier of local approximations: proving why cheap inference cannot replace sequence power**

To address whether expensive sequence-level power sampling can be substituted by cheap token-level operations at inference time, this paper proves that local approximations suffer from structural limitations. For per-token temperature scaling $\pi_{\mathrm{temp},\alpha}(y_t=s \mid x, y_{<t}) \propto \pi(y_t=s \mid x, y_{<t})^\alpha$, the odds ratio gap between it and the true sequence-level power marginal $\pi_{\mathrm{pow},\alpha}(y_t=s \mid x, y_{<t})$ is strictly governed by the suffix Rényi entropy of order $\alpha$:

$$\frac{\pi_{\mathrm{pow},\alpha}(y_t=a \mid x, y_{<t})}{\pi_{\mathrm{pow},\alpha}(y_t=b \mid x, y_{<t})} \bigg/ \frac{\pi_{\mathrm{temp},\alpha}(y_t=a \mid x, y_{<t})}{\pi_{\mathrm{temp},\alpha}(y_t=b \mid x, y_{<t})} = \exp\Big((1-\alpha)\big(H_\alpha(q_{t,a}) - H_\alpha(q_{t,b})\big)\Big)$$

where $q_{t,s}$ denotes the conditional continuation distribution of the suffix given prefix and current token $s$. Because $1-\alpha < 0$, sequence-level power sharpening relatively downweights candidate tokens whose downstream continuations have higher Rényi entropy, strongly preferring branches that lead to peaked, unambiguous futures. Furthermore, in sequential importance sampling (SIS), the unique proposal minimizing the one-step variance of incremental importance weights is precisely the sequence-level conditional marginal $\pi_\alpha(y_t \mid x, y_{<t})$. Thus, any proposal modifying only local logits cannot reproduce the power distribution without accessing suffix totals, establishing that inference-time power sampling is fundamentally expensive.

**2. Closed-form equivalence of self-reward KL-regularized RL to the power distribution: unifying sampling and RL**

To bridge the conceptual gap between reinforcement learning and training-free power sampling, consider the standard KL-regularized RL objective $J_\beta(q; \pi, r) = \mathbb{E}_{x \sim \mu}[\mathbb{E}_{y \sim q}[r(x,y)] - \beta D_{\mathrm{KL}}(q(\cdot \mid x) \,\|\, \pi(\cdot \mid x))]$. The analytic maximizer is the reward-tilted distribution $\pi_\beta^\star(y \mid x) \propto \pi(y \mid x) \exp(\beta^{-1} r(x,y))$. When the reward function is specialized to the model's internal self-reward without external labels, $r_{\mathrm{self}}(x, y; \pi) = \log \pi(y \mid x)$, the exponent combines directly with the base log-likelihood:

$$\pi_\beta^\star(y \mid x) \propto \pi(y \mid x) \exp\big(\beta^{-1} \log \pi(y \mid x)\big) = \pi(y \mid x)^{1 + \beta^{-1}}$$

Setting $\alpha = 1 + \beta^{-1} > 1$, the closed-form optimizer of self-reward RL coincides exactly with the sequence-level power distribution $\pi_\alpha$. This identification proves that power sampling is an explicit Monte Carlo implementation of the optimal policy for self-reward KL-regularized RL.

**3. Power self-distillation algorithm: amortizing reverse-KL online search into forward-KL offline supervised fine-tuning**

To resolve the challenges of self-reward RL (which requires unstable online policy optimization) and power sampling (which suffers from high latency), the paper reformulates the objective into offline distillation. Maximizing $J_\beta$ is equivalent to minimizing the reverse KL divergence $D_{\mathrm{KL}}(q(\cdot \mid x) \,\|\, \pi_\alpha(\cdot \mid x))$, which requires sampling from the learner $q$ within the training loop. The paper substitutes this with the forward KL surrogate $D_{\mathrm{KL}}(\pi_\alpha(\cdot \mid x) \,\|\, q(\cdot \mid x))$, which shares the identical population minimizer $\pi_\alpha$ while enabling offline maximum-likelihood estimation over teacher completions:

$$\min_q \mathbb{E}_{x \sim \mu}\big[D_{\mathrm{KL}}(\pi_\alpha(\cdot \mid x) \,\|\, q(\cdot \mid x))\big] \iff \max_{q \in \Pi_\alpha} \sum_{i=1}^n \log q(y_i \mid x_i), \quad y_i \sim \pi_\alpha(\cdot \mid x_i)$$

As described in Algorithm 1, the implementation is completely decoupled: during offline data generation, a Metropolis-Hastings power sampler produces teacher completions to form dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$; during training, standard causal language modeling SFT is performed on $\mathcal{D}$. At deployment, the distilled student generates outputs via standard autoregressive decoding, amortizing the sampling cost entirely into offline training.

**4. Self-reward sharpening and true reward covariance gain transfer: theoretical guarantees of self-improvement**

To address whether improving internal likelihood translates into external task gains (such as mathematical correctness), the paper provides three theoretical guarantees:
- **Self-reward sharpening**: For sufficiently large sample size $n$ and power exponent $\alpha$, the empirical MLE student policy $\widehat{\pi}$ concentrates on the self-reward maximizer set $\bm{y}^\star(x) = \arg\max_y \log \pi(y \mid x)$, achieving formal $(\epsilon, \delta)$-sharpening.
- **Covariance-governed true reward rate**: For any external true reward $r^\star$, the derivative of the expected reward under the power distribution with respect to $\alpha$ is governed exactly by the covariance between true reward and self-reward:

$$\frac{\partial}{\partial \alpha} \mathbb{E}_{y \sim \pi_\alpha}[r^\star(x,y)] = \mathrm{Cov}_{y \sim \pi_\alpha}\big(r^\star(x,y), r_{\mathrm{self}}(x,y)\big)$$

- **Student transfer bound**: By total variation and Pinsker's inequality, the true reward gain of the student policy $q$ over the base model $\pi$ satisfies:

$$\mathcal{R}(q) - \mathcal{R}(\pi) \ge \Gamma_\alpha - \Delta_r \sqrt{\frac{\mathbb{E}_{x \sim \mu} D_{\mathrm{KL}}(\pi_\alpha(\cdot \mid x) \,\|\, q(\cdot \mid x))}{2}}$$

where $\Gamma_\alpha$ is the integrated covariance gain along the power path. When self-reward positively correlates with true reward and student forward-KL distillation error is small, the ideal teacher gain transfers robustly to the distilled model.

### Loss & Training
Power self-distillation relies on offline supervised fine-tuning. On the teacher dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$ generated via MCMC power sampling with $\alpha=4.0$, training minimizes the completion-only negative log-likelihood with prompt tokens masked:

$$\mathcal{L}(\theta) = -\sum_{(x, y) \in \mathcal{D}} \sum_{t=1}^T \log q_\theta(y_t \mid x, y_{<t})$$

The student model is fine-tuned using LoRA adapters optimized with AdamW, freezing base weights while efficiently fitting the power teacher distribution.

## Key Experimental Results

### Main Results
The main experiments evaluate Qwen2.5-Math-7B on the MATH500 benchmark across base models, random-weight controls (RandW), and power-distilled models under various decoding strategies, reporting accuracy (true reward $r^\star$) and completion-average log-likelihood (self-reward $r_{\mathrm{self}}$).

| Model Config | Sampling Strategy | All Completions Mean $r^\star(\uparrow)$ | All Completions Mean $r_{\mathrm{self}}$ | Self-reward Best-of-N $r^\star(\uparrow)$ | Self-reward Best-of-N $r_{\mathrm{self}}$ |
|---|---|---|---|---|---|
| RandW (Control) | Standard | 0.000 ± 0.000 | -13.406 ± 0.008 | 0.000 | -13.309 |
| RandW (Control) | Power ($\alpha=4$) | 0.000 ± 0.000 | -12.370 ± 0.014 | 0.000 | -12.133 |
| Base (Qwen2.5-Math-7B) | Standard | 0.508 ± 0.016 | -0.316 ± 0.043 | 0.680 | -0.097 |
| Base (Qwen2.5-Math-7B) | Temperature ($\tau=0.25$) | 0.683 ± 0.014 | -0.061 ± 0.015 | 0.756 | -0.036 |
| Base (Qwen2.5-Math-7B) | Power ($\alpha=4$) | 0.714 ± 0.006 | -0.077 ± 0.001 | 0.742 | -0.062 |
| Power-distilled (Ours) | Standard | 0.643 ± 0.025 | -0.089 ± 0.005 | 0.764 | -0.042 |
| Power-distilled (Ours) | Temperature ($\tau=0.25$) | **0.722 ± 0.009** | **-0.043 ± 0.001** | **0.768** | **-0.034** |

### Ablation Study & Challenging Competition Math
To evaluate out-of-distribution transfer and generalization on harder mathematics problems, the authors evaluated AMC23 and AIME24:

| Dataset | Model & Config | All Completions $r^\star(\uparrow)$ | All Completions $r_{\mathrm{self}}$ | Best-of-N $r^\star(\uparrow)$ | Best-of-N $r_{\mathrm{self}}$ | Note |
|---|---|---|---|---|---|---|
| AMC23 | Base / Standard | 0.350 | -0.173 | 0.400 | -0.087 | Base baseline |
| AMC23 | Base / Temperature | 0.502 | -0.063 | 0.575 | -0.045 | Local temperature scaling |
| AMC23 | Base / Power ($\alpha=4$) | 0.525 | -0.051 | 0.525 | -0.051 | Heavy inference power sampling |
| AMC23 | Power-distilled / Standard | 0.506 | -0.063 | **0.600** | -0.031 | Distilled + standard autoregression |
| AMC23 | Power-distilled / Temperature | **0.575** | **-0.030** | **0.600** | **-0.018** | Distilled + low temperature (best) |
| AIME24 | Base / Standard | 0.075 | -0.225 | 0.133 | -0.100 | Hard competition baseline |
| AIME24 | Base / Power ($\alpha=4$) | **0.133** | -0.042 | 0.133 | -0.042 | Inference power sampling |
| AIME24 | Power-distilled / Standard | **0.133** | -0.091 | **0.200** | -0.052 | Matches power sampling with 0 search |
| AIME24 | Power-distilled / Temperature | 0.117 | **-0.038** | 0.100 | **-0.026** | Strongest self-reward concentration |

### Key Findings
- **Power self-distillation outperforms expensive sampling with zero inference overhead**: On MATH500, distilling from just 500 teacher completions allows the student with temperature decoding to achieve 72.2% accuracy, outperforming the base model running full MCMC power sampling (71.4%) while running at standard autoregressive decoding speeds.
- **Reward covariance condition empirically confirmed**: On RandW, power sampling mechanically increases self-reward from -13.406 to -12.370, but accuracy remains strictly 0.000 because random weights have zero covariance with correctness. On trained models with positive covariance, raising self-reward systematically boosts accuracy.
- **Self-reward Best-of-N is a potent verifier-free selection strategy**: Reranking sampled solutions purely using the base model's sequence log-likelihood provides massive performance boosts across all setups (e.g., boosting MATH500 standard base accuracy from 50.8% to 68.0%).

## Highlights & Insights
- **Theoretical triangle unification**: Formally closes the conceptual loop among "power sampling target = closed-form self-reward RL optimum = self-distillation teacher," providing a unified probabilistic perspective on post-training and inference-time compute scaling.
- **Pragmatic offline translation via forward KL**: Replaces unstable, sample-hungry online policy RL (reverse KL) with an offline forward-KL surrogate that strictly preserves the population optimum while enabling stable, standard supervised fine-tuning.
- **Autonomous self-improvement without external rewards**: Eliminates dependence on external PRMs, verifiers, or ground-truth labels, establishing a self-contained framework for self-improvement in open-ended reasoning tasks.

## Limitations & Future Work
- **Performance bounded by base model capabilities**: Self-reward sharpening redistributes probability mass within the base model's support; it cannot invent factual knowledge or reasoning patterns completely absent from pretraining.
- **Scale evaluated up to 7B parameters**: Primary empirical studies are conducted on 7B models and smaller (Qwen2.5-Math-7B, Phi-3.5-mini, Tulu-3-8B); validating scaling dynamics on 70B+ frontier models remains for future work.
- **Offline teacher generation bottleneck**: Although inference latency is fully amortized, constructing the offline training set still requires executing multi-step MCMC sampling; faster approximate teacher generation is an open direction.

## Related Work & Insights
- **vs Karan & Du (2026) Power Sampling**: Karan et al. proposed Metropolis-Hastings power sampling for training-free reasoning at inference time; this work identifies the structural barrier of local approximations and translates power sampling into offline fine-tuning via self-distillation, eliminating inference cost.
- **vs Huang et al. (2025) Sharpening Theory**: Huang et al. formalized self-improvement as computational distribution sharpening; this paper proves that exponential self-reward tilting directly yields the power distribution, deriving exact covariance rate formulas and student generalization transfer bounds.
- **vs Best-of-N & Reward Distillation (Gui et al., 2024; Amini et al., 2025)**: Prior distillation approaches rely on external scalar reward models or automated verifiers; this method operates completely without external reward signals by leveraging internal self-rewards.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a foundational bridge between sampling, self-reward RL, and distillation, supported by rigorous information and covariance bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive validation across multiple models and benchmarks (MATH500, AMC23, AIME24, HumanEval, GPQA), though frontier model sizes (>70B) are not tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition, structured narrative flow, and coherent design-to-theory alignment.
- Value: ⭐⭐⭐⭐⭐ Provides critical theoretical clarity for reasoning post-training and an actionable blueprint for amortizing inference-time compute.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information](anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information.md)
- [\[ICML 2026\] The Role of Feedback Alignment in Self-Distillation](../../ICML2026/llm_reasoning/the_role_of_feedback_alignment_in_self-distillation.md)
- [\[ICLR 2026\] SkillFactory: Self-Distillation for Learning Cognitive Behaviors](../../ICLR2026/llm_reasoning/skillfactory_self-distillation_for_learning_cognitive_behaviors.md)
- [\[NeurIPS 2026\] ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search](rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided.md)
- [\[ICLR 2026\] RESTRAIN: From Spurious Votes to Signals — Self-Training RL with Self-Penalization](../../ICLR2026/llm_reasoning/restrain_from_spurious_votes_to_signals_self-training_rl_with_self-penalization.md)

</div>

<!-- RELATED:END -->
