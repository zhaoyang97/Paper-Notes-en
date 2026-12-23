---
title: >-
  [Paper Note] Diffusion Guidance Is a Controllable Policy Improvement Operator
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Guidance] Proves classifier-free diffusion guidance constitutes a controllable policy improvement operator, enabling test-time optimality control without value networks.
tags:
  - NeurIPS 2026
  - Image Generation
  - Diffusion Guidance
  - Policy Improvement
  - Offline RL
date: 2026-10-26
content_hash: 671a8f59d36fd46a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_guidance_is_a_controllable_policy_improvement_operator/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_guidance_is_a_controllable_policy_improvement_operator/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion Guidance Is a Controllable Policy Improvement Operator

**Conference**: NeurIPS 2026  
**arXiv**: [2505.23458](https://arxiv.org/abs/2505.23458)  
**Code**: [https://github.com/kvfrans/cfgrl](https://github.com/kvfrans/cfgrl)  
**Area**: Image Generation  
**Keywords**: Diffusion Guidance, Policy Improvement Operator, Classifier-Free Guidance, Offline Reinforcement Learning, Goal-Conditioned Behavioral Cloning  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_guidance_is_a_controllable_policy_improvement_operator/](https://en.papernotes.org/NeurIPS2026/image_generation/diffusion_guidance_is_a_controllable_policy_improvement_operator/)  

## TL;DR
This paper rigorously proves that classifier-free guidance in diffusion and flow-matching models is mathematically equivalent to a reinforcement learning policy improvement operator, introducing CFGRL to dynamically tune the exploration-optimality tradeoff at test time without retraining, and dramatically enhancing goal-conditioned behavioral cloning without learning any value function.

## Background & Motivation
The primary power of reinforcement learning (RL) lies in its ability to discover behaviors that transcend the suboptimal performance present in offline datasets. However, scaling conventional temporal-difference (TD) and policy iteration methods on broad offline datasets has proven notoriously brittle, frequently suffering from severe value overestimation, out-of-distribution instability, and delicate hyperparameter sensitivity. Conversely, modern generative modeling frameworks such as diffusion and flow-matching boast remarkable training scalability and stability, but existing generative imitation methods (e.g., behavioral cloning) merely mimic historical trajectories, fundamentally bounding policy quality to the suboptimality of the underlying dataset.

This fundamental tension is acute across offline RL and goal-conditioned control. When applying standard advantage-weighted regression (AWR), the exponential advantage weights inevitably produce extreme gradient spikes on a handful of outlier transitions within each batch, starving the remaining transitions of gradient signal. Crucially, the regularization temperature that balances adherence to prior data against reward maximization must be locked in during training, incurring exorbitant sweep costs. Furthermore, in goal-conditioned behavioral cloning (GCBC)—a widely adopted framework prized for its simplicity and absence of value estimators—the policy inherently converges to a suboptimal imitation solution, while standard attempts to bypass this ceiling require reverting to unstable value learning pipelines.

The key insight of this work is remarkably clean: the classifier-free guidance (CFG) mechanism long utilized in generative modeling naturally performs an odds-ratio adjustment between conditional and unconditional distributions, matching the exact mathematical form of policy improvement via product distributions. **Core idea: formalize policies as product distributions of a reference prior and a monotonic advantage-dependent optimality factor, theoretically prove that amplifying the guidance weight corresponds to strict policy improvement, and establish diffusion guidance as a test-time controllable policy improvement operator (CFGRL) that operates even in the complete absence of an explicit value network.**

## Method

### Overall Architecture
The CFGRL pipeline reframes policy improvement as conditional score sampling within a unified generative model. During training, a single flow-matching network is optimized under a standard supervised regression objective, jointly learning the unconditional reference behavior and the optimality-conditioned action field via condition dropout. At test time, an adjustable classifier-free guidance weight $w$ interpolates and extrapolates between the behavioral prior and the high-reward gradient direction, yielding an improved policy with controllable optimality without retraining.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline State-Action Dataset<br/>(s, a) ~ D"] --> B["Optimality Labeling<br/>o = 1(A >= 0) or goal g"]
    B --> C["Joint Flow-Matching Training<br/>Condition dropout o=∅ on velocity field v_θ"]
    C --> D["Test-Time Guided Velocity Sampling<br/>v = (1-w) v_θ(a,t,s,∅) + w v_θ(a,t,s,o)"]
    D --> E["Controllable Policy Output<br/>Dynamic test-time optimality trade-off"]
```

### Key Designs

**1. Product Policy Formulation and Monotonic Improvement via Chebyshev's Inequality: Bridging RL Improvement to Probability Products**

To connect generative diffusion guidance to policy improvement, the policy $\pi(a|s)$ is formulated as the product of a reference policy $\hat{\pi}(a|s)$ and an advantage-dependent optimality function $f(A(s,a))$:
$$
\pi(a|s) \propto \hat{\pi}(a|s) f(A(s,a))
$$
By applying Chebyshev's sum inequality for probability measures, the authors prove that whenever $f: \mathbb{R} \to \mathbb{R}$ is a bounded, non-negative, and monotonically non-decreasing function of the reference advantage $A_{\hat{\pi}}(s,a)$, the expected action-value under the new policy satisfies $\mathbb{E}_{a \sim \pi(\cdot|s)} [Q_{\hat{\pi}}(s,a)] \geq V_{\hat{\pi}}(s)$ for all states, guaranteeing monotonic expected return improvement $J(\pi) \geq J(\hat{\pi})$. Crucially, under exponentiated optimality $f(A(s,a))^w$, raising the exponent from $w_1$ to $w_2 > w_1 \geq 0$ strictly improves performance. Thus, amplifying guidance is proven to be a mathematically guaranteed policy improvement operator rather than an empirical sampling heuristic.

**2. Bayes' Inversion and Classifier-Free Guidance: Bypassing Discriminator Normalization and Adversarial Exploitation**

Directly learning an explicit optimality discriminator $p(o|s,a) = f(A(s,a))/Z(s)$ requires estimating an intractable state-dependent normalization partition $Z(s)$ and risks generating adversarial out-of-distribution action vectors during gradient ascent. CFGRL circumvents this by applying Bayes' rule to invert the condition, expressing the score of the optimality distribution through score differences of an optimality-conditioned policy:
$$
\nabla_a \log p(o|s,a) = \nabla_a \log \hat{\pi}(a|s,o) - \nabla_a \log \hat{\pi}(a|s)
$$
Scaling this difference by guidance weight $w$ yields the guided score function:
$$
\nabla_a \log \pi_w(a|s) = \nabla_a \log \hat{\pi}(a|s) + w (\nabla_a \log \hat{\pi}(a|s,o) - \nabla_a \log \hat{\pi}(a|s))
$$
This design cancels the partition function entirely and unifies both factors into a single conditional diffusion/flow policy network. Unlike advantage-weighted regression (AWR), where the temperature parameter $\beta$ is hardcoded into the training loss, CFGRL decouples the prior and the conditional factors, allowing users to sweep and fine-tune the conservatism-optimality trade-off dynamically during test-time sampling.

**3. Zero-Critic Goal-Conditioned Extrapolation: Breaking GCBC Suboptimality for Free**

CFGRL yields its most striking practical advantage in goal-conditioned reinforcement learning (GCRL), where learning explicit value critics can be bypassed completely. Traditional goal-conditioned behavioral cloning (GCBC) under geometric goal relabeling implicitly optimizes $\pi(a|s,g) \propto \hat{\pi}(a|s) Q_{\hat{\pi}}(s,a,g)$, representing a product policy with fixed weighting $w=1$. Because future goal reachability probability is monotonically non-decreasing with respect to advantage, CFGRL directly treats the target goal $g$ as the optimality condition and applies guidance:
$$
\nabla_a \log \hat{\pi}(a|s) + w (\nabla_a \log \pi(a|s,g) - \nabla_a \log \hat{\pi}(a|s))
$$
Setting $w > 1$ (e.g., $w=3$) drives policy extrapolation toward the goal far beyond the training data distribution, unlocking significant policy improvements at zero additional training cost. This benefit seamlessly transfers to hierarchical architectures (HCFGRL), concurrently boosting the optimality of both high-level subgoal generators and low-level action executors.

### A Worked Example
Consider an agent solving an AntMaze navigation episode using test-time CFGRL:
- **Step 1 (Initialization & Noise Injection)**: The agent observes the current state $s = [x, y, \theta]$ and desired goal $g$. Action noise is drawn from $a_0 \sim \mathcal{N}(0, I)$ across $N=16$ integration steps.
- **Step 2 (Dual Vector Field Evaluation)**: At integration timestep $t_k$, the flow policy computes two velocity vectors: the unconditional velocity $v_\theta(a_t, t, s, \varnothing)$ (capturing undirected behavior data) and the goal-directed velocity $v_\theta(a_t, t, s, g)$.
- **Step 3 (Velocity Extrapolation)**: Setting $w=3.0$, the combined velocity is evaluated as $v = (1-3.0) v_\theta(a, t, s, \varnothing) + 3.0 v_\theta(a, t, s, g)$. Inefficient meandering drift components are suppressed, while goal-seeking velocity components are amplified threefold.
- **Step 4 (Action Execution & Success)**: Over 16 Euler steps, the continuous physical action $a$ is produced. While baseline GCBC ($w=1.0$) frequently gets stuck in dead ends (22% success), CFGRL ($w=3.0$) propels the agent along optimal trajectories, reaching a 50%+ success rate without any value network training.

### Loss & Training
CFGRL employs conditional flow matching for training. Given state-action tuples $(s,a) \sim \mathcal{D}$, initial noise $a_0 \sim \mathcal{N}(0, I)$, and continuous time $t \sim \mathcal{U}(0, 1)$, linear probability path points are formed via $a_t = (1-t)a_0 + t a$. The network predicts constant velocity field $u_t(a|a_0) = a - a_0$ under mean squared error:
$$
\mathcal{L}(\theta) = \mathbb{E}_{(s,a)\sim\mathcal{D}, a_0\sim\mathcal{N}(0,I), t\sim\mathcal{U}(0,1)} \left[ \| v_\theta(a_t, t, s, o) - (a - a_0) \|^2 \right]
$$
Unconditional paths are trained by randomly masking the condition with probability $p=0.1$ ($o = \varnothing$).
- **Offline RL Condition**: With an offline learned value function (e.g., via IQL), the binary optimality label is assigned using $o = \mathbf{1}(A(s,a) \geq 0)$.
- **Goal-Conditioned BC**: Future visited states along trajectories serve directly as goal conditioning $g$, dropping to $g = \varnothing$ for the unconditional policy.
- **Optimization Architecture**: Networks use 3-4 layer MLPs (hidden dimension 512, Mish/GELU activations) trained with Adam at learning rate $3 \times 10^{-4}$ and batch sizes of 256 or 1024.

## Key Experimental Results

### Main Results

On the exploratory ExORL benchmark, CFGRL is evaluated against advantage-weighted regression (AWR) using identical IQL value functions (mean scores $\pm$ std across 4 random seeds):

| Environment Task (ExORL) | AWR Baseline | CFGRL (Ours) | Relative Improvement |
|---|---|---|---|
| walker-stand | $603 \pm 8$ | $\mathbf{782} \pm 8$ | $+29.7\%$ |
| walker-walk | $444 \pm 4$ | $\mathbf{608} \pm 32$ | $+36.9\%$ |
| walker-run | $247 \pm 10$ | $\mathbf{282} \pm 6$ | $+14.2\%$ |
| quadruped-walk | $\mathbf{776} \pm 15$ | $762 \pm 25$ | $-1.8\%$ |
| quadruped-run | $485 \pm 7$ | $\mathbf{571} \pm 25$ | $+17.7\%$ |
| cheetah-run | $168 \pm 7$ | $\mathbf{216} \pm 15$ | $+28.6\%$ |
| cheetah-run-backward | $146 \pm 8$ | $\mathbf{262} \pm 26$ | $+79.5\%$ |
| jaco-reach-top-right | $33 \pm 2$ | $\mathbf{72} \pm 6$ | $+118.2\%$ |
| jaco-reach-top-left | $30 \pm 8$ | $\mathbf{46} \pm 6$ | $+53.3\%$ |

In value-free goal-conditioned imitation on OGBench tasks spanning state-based and vision-based control, CFGRL demonstrates clear performance gains (success rate %, averaged over 8 seeds for state tasks, 4 seeds for pixel tasks):

| Task Suite (OGBench) | BC | GCBC | Flow GCBC | CFGRL (Ours, $w=3$) | Flow HGCBC | HCFGRL (Ours) |
|---|---|---|---|---|---|---|
| pointmaze-medium | $0 \pm 0$ | $9 \pm 5$ | $66 \pm 4$ | $\mathbf{77} \pm 6$ | $57 \pm 7$ | $\mathbf{63} \pm 5$ |
| pointmaze-giant | $0 \pm 0$ | $2 \pm 2$ | $4 \pm 2$ | $\mathbf{30} \pm 10$ | $6 \pm 5$ | $\mathbf{18} \pm 8$ |
| antmaze-medium | $13 \pm 2$ | $25 \pm 8$ | $42 \pm 9$ | $\mathbf{53} \pm 12$ | $67 \pm 8$ | $\mathbf{90} \pm 5$ |
| antmaze-large | $11 \pm 4$ | $20 \pm 4$ | $22 \pm 5$ | $\mathbf{24} \pm 10$ | $61 \pm 5$ | $\mathbf{78} \pm 4$ |
| antmaze-giant | $0 \pm 0$ | $0 \pm 0$ | $0 \pm 0$ | $\mathbf{1} \pm 1$ | $14 \pm 5$ | $\mathbf{38} \pm 7$ |
| antmaze-teleport | $4 \pm 2$ | $19 \pm 5$ | $24 \pm 7$ | $\mathbf{35} \pm 9$ | $38 \pm 5$ | $\mathbf{50} \pm 5$ |
| humanoidmaze-medium | $3 \pm 3$ | $6 \pm 3$ | $8 \pm 3$ | $\mathbf{19} \pm 6$ | $23 \pm 4$ | $\mathbf{64} \pm 10$ |
| humanoidmaze-large | $0 \pm 1$ | $2 \pm 1$ | $1 \pm 2$ | $\mathbf{3} \pm 2$ | $11 \pm 2$ | $\mathbf{38} \pm 4$ |
| cube-single-play | $4 \pm 2$ | $6 \pm 2$ | $8 \pm 2$ | $\mathbf{11} \pm 5$ | $26 \pm 5$ | $\mathbf{46} \pm 6$ |
| visual-cube-single | $1 \pm 1$ | $1 \pm 2$ | $13 \pm 7$ | $\mathbf{37} \pm 9$ | - | - |
| visual-scene-play | $5 \pm 1$ | $5 \pm 2$ | $25 \pm 4$ | $\mathbf{40} \pm 8$ | - | - |

### Ablation Study

Ablation investigations into the guidance weight $w$ and network parameterization demonstrate the controllable extrapolation dynamics:

| Configuration Setup | Benchmark Performance (pointmaze-large / antmaze-teleport) | Empirical Observation & Mechanism |
|---|---|---|
| Guidance Weight $w = 0$ (Unconditional Prior) | $0 \pm 0$ / $3 \pm 2$ | Fails to reach goals; completely loses target guidance and degenerates to unconditional prior |
| Guidance Weight $w = 1.0$ (Standard Flow GCBC) | $74 \pm 7$ / $24 \pm 7$ | Standard imitation ceiling without active policy improvement extrapolation |
| Guidance Weight $w = 2.0$ (Moderate Guidance) | $76 \pm 5$ / $31 \pm 8$ | Monotonic score increase as predicted by Theorem 2 |
| Guidance Weight $w = 3.0$ (Default Optimum) | $\mathbf{77} \pm 5$ / $\mathbf{35} \pm 9$ | Optimal balance between goal-directed drive and trajectory distribution validity |
| Guidance Weight $w = 5.0$ (Excessive Guidance) | $68 \pm 9$ / $21 \pm 11$ | Over-guidance drives generated actions out of distribution (OOD) relative to environment dynamics |
| Separate Networks (Independent Condition Branches) | Consistent $15\% - 25\%$ degradation | Separate weights prevent representation sharing across unconditional and conditional models |
| Shared Embedding Network (Ours) | Superior generalization across all tasks | Shared backbone with learnable condition tokens regularizes feature representations |

### Key Findings
- **Even Gradient Dynamics**: AWR suffers from peaked per-sample gradients dominated by high-advantage outliers, whereas CFGRL maintains evenly distributed gradients across batches, providing stable learning signals.
- **Significant Extrapolation Beyond Datasets**: On challenging long-horizon environments like pointmaze-giant and visual-cube-single, CFGRL beats the strongest baselines by $7.5\times$ and nearly $3\times$ purely through test-time guidance.
- **Hierarchical and Pixel-Level Versatility**: HCFGRL achieves a $64\%$ success rate on humanoidmaze-medium (vs $23\%$ for Flow HGCBC), demonstrating consistent benefits across multi-level and pixel-level control policies.

## Highlights & Insights
- **Theoretical Unification**: Establishes a formal mathematical connection between classifier-free diffusion guidance and RL policy improvement via Chebyshev's sum inequality.
- **Test-Time Controllability**: Transforms the delicate conservatism-optimality trade-off into an interactive test-time parameter $w$, eliminating repetitive offline retraining sweeps.
- **Value-Free Improvement**: Achieves measurable policy improvement in goal-conditioned RL without training a value function, bypassing Bellman errors and critic instability.

## Limitations & Future Work
- **Dependence on Accurate Condition Signals**: In general offline RL settings, CFGRL relies on external value estimates (e.g., from IQL) to label advantage signs, serving as an extraction operator rather than an end-to-end RL solution.
- **Distribution Shift at Extreme Guidance**: Overly aggressive guidance weights ($w > 4$) push actions into out-of-distribution regions, degrading physical execution feasibility.
- **Future Directions**: Extending CFGRL to online RL policy fine-tuning and integrating guided policy operators into reasoning and decoding in large language models.

## Related Work & Insights
- **vs AWR / CRR**: Traditional weighted regression embeds advantage weights directly into training loss, suffering from gradient explosion and requiring retraining per temperature; CFGRL trains evenly and adjusts temperature dynamically at inference.
- **vs IDQL / Flow Q-Learning**: These approaches require costly backpropagation through time or rejection sampling; CFGRL achieves fast, direct sampling via forward classifier-free guidance.
- **vs Standard GCBC**: GCBC is shown to be a special case of CFGRL where $w=1$; setting $w > 1$ unlocks principled policy extrapolation without value networks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical proof uniting diffusion guidance with RL policy improvement.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across offline RL, goal-conditioned control, vision tasks, and hierarchical settings.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, intuitive explanations, and precise empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, drop-in algorithmic tool for generative imitation, robotics, and sequential decision-making.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] StyleStream 2.0: Fast and Controllable Streaming Voice Style Conversion](https://en.papernotes.org/NeurIPS2026/image_generation/stylestream_20_fast_and_controllable_streaming_voice_style_conversion/)
- [\[NeurIPS 2026\] Best-of-$N$ Guidance for Test-time Diffusion Alignment](https://en.papernotes.org/NeurIPS2026/image_generation/best-of-n_guidance_for_test-time_diffusion_alignment/)
- [\[NeurIPS 2026\] D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)
- [\[ECCV 2026\] On-Policy Diffusion Reinforcement Learning Meets Off-Policy Quality Anchoring](https://en.papernotes.org/ECCV2026/image_generation/on-policy_diffusion_reinforcement_learning_meets_off-policy_quality_anchoring/)
- [\[ICLR 2026\] A Noise is Worth Diffusion Guidance](../../ICLR2026/image_generation/a_noise_is_worth_diffusion_guidance.md)

</div>

<!-- RELATED:END -->
