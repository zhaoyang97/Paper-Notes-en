---
title: >-
  [Paper Note] Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards
description: >-
  [NeurIPS 2026][Reinforcement Learning][Parameter-Space Noise] Perturbing Transformer MLP weights with truncated importance sampling and real-time adaptive scheduling expands the high-budget reasoning exploration frontier in RLVR.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Parameter-Space Noise
  - Exploration Boundary
  - Chain-of-Thought Reasoning
date: 2026-10-30
content_hash: 169e3c0b58198918
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards

**Conference**: NeurIPS 2026  
**arXiv**: [2602.02555](https://arxiv.org/abs/2602.02555)  
**Code**: [https://github.com/hkust-nlp/simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, parameter-space noise, verifiable rewards, long-horizon reasoning, exploration boundary  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/)  

## TL;DR
Addressing the exploration ceiling and diversity collapse of Reinforcement Learning with Verifiable Rewards (RLVR) in long-horizon reasoning, this paper introduces parameter-space noise (PSN) injected into Transformer MLP blocks prior to rollout sampling, paired with truncated importance sampling (TIS) and a lightweight real-time adaptive noise scheduler driven by semantic diversity and self-certainty, substantially expanding the high-budget reasoning boundary without disrupting multi-step chain-of-thought coherence.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR) has become the dominant paradigm for enhancing the mathematical and algorithmic reasoning capabilities of Large Language Models (LLMs), delivering substantial gains on tasks with deterministic correctness signals and propelling frontier reasoning systems like DeepSeek-R1. Typically built upon policy-gradient algorithms like Proximal Policy Optimization (PPO) or Group Relative Policy Optimization (GRPO), these pipelines optimize candidate completions directly against automated verifiers such as symbolic engines or test suites. However, emerging theoretical and empirical analyses reveal that standard RLVR pipelines face a fundamental exploration ceiling: performance improvements largely concentrate on sampling efficiency (pass@1), while the capability frontier under large sampling budgets (e.g., pass@256) remains virtually stagnant. In practice, RLVR acts primarily as a distributional reweighting mechanism—it amplifies pre-existing correct paths in the pretraining support but struggles to uncover qualitatively new problem-solving strategies, accompanied by a severe collapse in semantic and operational diversity.

The central tension in breaking through this bottleneck lies in balancing deep exploration against the preservation of temporal consistency across extended Chain-of-Thought (CoT) trajectories. Conventional exploration techniques fall short: action-space perturbations (such as temperature scaling or Top-p sampling) inject stochasticity independently at each decoding step. In multi-step mathematical derivations that span hundreds or thousands of tokens, these uncorrelated token-level perturbations rapidly accumulate into unstructured drift, disrupting global logical coherence and derailing valid reasoning states. Meanwhile, objective-level regularizers (such as entropy bonuses or pass@k optimization) depend on sensitive proxy signals that struggle under sparse rewards, and external data augmentation introduces substantial generation and curation overhead.

Parameter-Space Noise (PSN), which has proven effective in continuous control by perturbing policy weights rather than output actions, induces state-dependent, globally consistent exploration: a perturbed policy executes an entire rollout as a coherent "agent" guided by an internally consistent heuristic. **Core idea: introduce parameter-space noise into verifiable-reward reinforcement learning (PSN-RLVR) by perturbing Transformer MLP weights prior to rollout generation to foster trajectory-level exploration, correct the resulting off-policy discrepancy via truncated importance sampling, and regulate noise scales in real time using a lightweight surrogate combining semantic diversity and predictive self-certainty.**

## Method

### Overall Architecture
The PSN-RLVR pipeline operates in four coordinated phases: first, an adaptive scheduler assesses batch complexity and model confidence to determine the Gaussian noise scale; second, noise is injected into the policy parameters (specifically the feed-forward MLP layers) and held fixed across the rollout generation to produce temporally consistent reasoning paths; third, verified ground-truth rewards are evaluated and standardized within query groups to compute relative advantages; finally, Truncated Importance Sampling (TIS) rectifies off-policy sampling mismatch, allowing exploratory gradients to safely update the clean, unperturbed policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query Batch"] --> B["Real-Time Adaptive Noise Scheduling<br/>semantic diversity + normalized self-certainty"]
    B --> C["MLP Parameter-Space Perturbation<br/>induces trajectory-level consistent policy"]
    C --> D["Sample Reasoning Rollouts<br/>long-horizon Chain-of-Thought paths"]
    D --> E["Truncated Importance Sampling Correction<br/>bounds weight variance and updates clean policy"]
    E --> F["Output Policy with Expanded Exploration Frontier"]
```

### Key Designs

**1. Parameter-Space Noise Injection & Sublayer Targeting: Preserving Long-Horizon Consistency**

Action-space noise (e.g., temperature scaling) injects uncorrelated stochasticity at every decoding step, where accumulated token-level jitter frequently derails long-horizon derivations. To establish temporally consistent exploration throughout multi-step derivations, PSN-RLVR applies additive Gaussian perturbations directly to the current policy parameters before generating each rollout:
$$\tilde{\theta} = \theta + \varepsilon, \quad \varepsilon \sim \mathcal{N}\left(0, \sigma^2 I\right)$$
Crucially, the perturbed weight vector $\tilde{\theta}$ remains frozen across the generation of the entire CoT trajectory. Conditioned on the problem prompt and intermediate generation steps, the model is driven by a unified, internally consistent behavioral bias, preventing unstructured local drift.

Regarding injection location, guided by theoretical evidence that parameter noise is most effective when bounded by normalization layers, the authors empirically evaluate whole-layer perturbation, language modeling head (lm_head) perturbation, and feed-forward sublayer (MLP) perturbation. Results demonstrate that MLP blocks—which are bounded by LayerNorm and residual streams and encode the bulk of factual and operational reasoning associations—induce meaningful operator variations without destroying grammar or degenerating token representations. Consequently, PSN-RLVR perturbs only the MLP sublayer parameters.

**2. Truncated Importance Sampling (TIS): Resolving Sampling–Update Mismatch**

Injecting parameter noise introduces an inherent distribution mismatch: rollouts are generated by the perturbed policy $\pi_{\tilde{\theta}}$, whereas parameter updates must be applied to the clean policy $\pi_\theta$. Directly optimizing standard on-policy GRPO objectives introduces severe off-policy gradient bias. To address this mismatch, PSN-RLVR incorporates an importance weight into the relative policy optimization objective:
$$\mathcal{J}_{\text{PSN}}(\theta) = \mathbb{E}_{q \sim P(Q), o \sim \pi_{\tilde{\theta}}}\left[\frac{1}{|o|} \sum_{t=1}^{|o|} w_t \cdot \ell_t^{\text{clip}}(\theta)\right]$$
where $\ell_t^{\text{clip}}(\theta) = \min\left(r_t(\theta) A_t, \operatorname{clip}(r_t(\theta), 1-\varepsilon_{\text{clip}}, 1+\varepsilon_{\text{clip}}) A_t\right)$.

Because token-level probability ratios across a massive vocabulary can diverge rapidly—especially on out-of-distribution exploratory paths—unbounded importance weights risk catastrophic gradient variance. To stabilize training, PSN-RLVR enforces a hard upper truncation bound:
$$w_t := \min\left(\frac{\pi_\theta(a_t)}{\pi_{\tilde{\theta}}(a_t)}, C\right)$$
where $C$ is a clipping hyperparameter (set to 10 by default). This design ensures numerical stability while enabling the primary policy to learn effectively from high-reward exploratory trajectories discovered by the perturbed sampler.

**3. Real-Time Adaptive Noise Scheduling: Driven by Semantic Diversity and Self-Certainty**

A static noise scale $\sigma$ cannot accommodate variable question difficulty: insufficient noise fails to stimulate exploration on simpler problems, while excessive noise shatters delicate reasoning chains on complex ones. Conventional retrospective KL-divergence adjustment suffers from dual pitfalls: calculating whole-vocabulary KL between policies adds prohibitive rollout overhead (doubling generation time), and cross-batch feedback latency applies noise adjustments to subsequent, unrelated problems.

To achieve low-overhead, synchronized calibration, PSN-RLVR introduces a real-time adaptive scheduler (Variant II). For each query $q$, the clean policy $\pi_\theta$ generates two lightweight probe rollouts $o^{(1)}, o^{(2)}$ to compute two complementary signals:
1. **Semantic Similarity**: A frozen sentence embedding model extracts representations to evaluate pairwise cosine similarity, averaged across the batch as $\overline{d}_{\text{sem}}$. High similarity indicates repetitive reasoning patterns that require stronger perturbation.
2. **Normalized Self-Certainty**: Measures how far the token-level predictive distribution departs from a uniform prior over vocabulary $V$:
$$\text{Self-certainty}(o \mid q) = \frac{1}{|o|} \sum_{i=1}^{|o|} \mathrm{KL}\left(U \,\|\, p_{\pi_\theta}(\cdot \mid q, o_{<i})\right)$$
which is scaled to $[0, 1]$ via running extrema tracking to yield $\overline{\text{SC}}^{\text{norm}}$. Higher certainty denotes concentrated, rigid probability mass.

Combining these into $\text{Ind}_t = \overline{\text{SC}}^{\text{norm}}_t + \overline{d}_{\text{sem}, t}$, the scheduler compares the current batch indicator against running historical mean $\overline{\text{Ind}}$ using scaling factor $\beta = 1.01$:
$$\sigma_k = \begin{cases} \beta \sigma_{k-1}, & \text{if } \overline{\text{Ind}} \le \text{Ind}_t \\ \frac{1}{\beta} \sigma_{k-1}, & \text{otherwise} \end{cases}$$
Because the probe generations run on the clean policy and help absorb batched decoding tail-latency (straggler effects), the end-to-end throughput reduction is merely $\approx 8\%$, eliminating the overhead of full exploratory rollouts while delivering instant adaptation.

## Key Experimental Results

### Main Results
Experiments are conducted on the `SimpleRL-Zoo` framework with `Qwen2.5-Math-7B` trained on NuminaMath and evaluated across AIME 2024, AIME 2025, AMC 2023, OlympiadBench, and Minerva Math. Comparisons include standard GRPO (GRPO-Train), training-time action-space temperature scaling (B.Train), and test-time temperature scaling (B.Eval).

| Dataset | Avg. Len | Method | pass@64 | pass@128 | pass@256 |
|---|---|---|---|---|---|
| AMC 23 | 738 | **PSN-GRPO (Ours)** | **96.9%** | **99.3%** | **100.0%** |
| AMC 23 | 738 | B.Train (Action-space noise) | 95.7% (+1.2%) | 98.5% (+0.8%) | 99.9% (+0.1%) |
| AMC 23 | 738 | B.Eval (Eval-time temperature) | 94.6% (+2.3%) | 97.0% (+2.3%) | 99.6% (+0.4%) |
| OlympiadBench | 923 | **PSN-GRPO (Ours)** | **73.5%** | **77.0%** | **80.1%** |
| OlympiadBench | 923 | B.Train (Action-space noise) | 72.0% (+1.5%) | 75.0% (+2.0%) | 77.9% (+2.2%) |
| OlympiadBench | 923 | B.Eval (Eval-time temperature) | 72.6% (+0.9%) | 75.8% (+1.2%) | 78.7% (+1.3%) |
| AIME 25 | 1030 | **PSN-GRPO (Ours)** | **49.9%** | **56.1%** | **62.2%** |
| AIME 25 | 1030 | B.Train (Action-space noise) | 47.3% (+2.6%) | 54.1% (+2.0%) | 61.6% (+0.6%) |
| AIME 25 | 1030 | B.Eval (Eval-time temperature) | 48.6% (+1.3%) | 53.9% (+2.2%) | 61.3% (+0.9%) |
| AIME 24 | 1978 | **PSN-GRPO (Ours)** | **65.2%** | **73.0%** | **81.6%** |
| AIME 24 | 1978 | B.Train (Action-space noise) | 64.6% (+0.6%) | 69.0% (+4.0%) | 72.7% (+8.9%) |
| AIME 24 | 1978 | B.Eval (Eval-time temperature) | 58.9% (+6.3%) | 64.7% (+8.3%) | 71.7% (+9.9%) |

### Ablation Study
Ablations investigate: (1) the necessity of Truncated Importance Sampling (TIS); (2) noise scheduling variants (real-time Var-II vs. delayed Var-I vs. fixed noise); (3) composability with objective-level exploration (Pass@k training).

| Config | pass@1 | pass@2 / pass@128 | pass@256 | Note |
|---|---|---|---|---|
| PSN-GRPO (w/o TIS) | 36.01% | 71.10% (pass@128) | 74.33% | Suffers from off-policy sampling mismatch and high gradient variance |
| **PSN-GRPO (with TIS)** | **36.15%** | **73.07%** (pass@128) | **76.94%** | TIS controls variance, boosting pass@256 by +2.61% |
| GRPO Train (Baseline) | - | 42.7% (pass@2) | 74.7% | Standard RLVR with limited high-budget exploration boundary |
| PSN Fixed ($\sigma=0.004$) | - | 43.6% (pass@2) | 77.1% | Static noise expands search space but compromises low-budget accuracy |
| PSN Var-I (Retrospective KL) | - | 42.5% (pass@2) | 75.1% | Feedback latency causes noise mismatch across problem difficulties |
| **PSN Var-II (Real-Time Adaptive)** | - | **44.1%** (pass@2) | **79.5%** | Synchronized calibration achieves optimal low- and high-budget gains (+4.8%) |
| GRPO-pass@K (Strong Baseline) | - | 73.48% (pass@128) | 76.37% | Objective-level exploration optimization |
| **PSN-GRPO-pass@K (Composition)** | - | **74.82%** (pass@128) | **79.12%** | Parameter-space noise composes orthogonally with Pass@k (+2.75%) |

### Key Findings
- **Amplified Advantages in Long-Horizon CoT**: On shorter tasks like AMC 23 (average 738 tokens), action-space temperature scaling performs reasonably close to PSN (gap $<1\%$). However, on challenging long-sequence benchmarks like AIME 24 (average 1978 tokens), accumulated token stochasticity causes severe logical drift in temperature baselines (pass@256 plateaus at 72.7%), whereas PSN-GRPO maintains trajectory-level consistency to reach **81.6%** (+8.9% improvement).
- **MLP Layers as Optimal Injection Target**: Injecting noise across whole layers degrades overall representations, and perturbing the language model head degrades token probability distribution. Perturbing LayerNorm-bounded MLP sublayers preserves grammatical and structural coherence while unlocking diverse algorithmic operations.
- **Feedback Latency Degrades Noise Adaptation**: The retrospective KL divergence schedule (Var-I) underperforms static noise due to lag across heterogeneous problems. In contrast, the probe-driven real-time schedule (Var-II) accurately calibrates noise per batch, lifting average pass@2 to 44.1% and pass@256 to 79.5%.
- **Discovery of Qualitatively New Reasoning Modes**: On hard AIME problems where the base model fails across all 300 rollouts, PSN-GRPO discovers verified solutions using algebraic and geometric perspectives absent from the base distribution, proving it expands the capability frontier rather than merely reweighting existing paths.

## Highlights & Insights
- **Trajectory Consistency as a Shield for Reasoning**: Action-space noise rolls a die at every token step, making long derivations prone to drift; parameter-space noise alters the policy's behavioral bias prior to generation, preserving unbroken chain-of-thought logic.
- **Zero-Rollout-Waste Real-Time Scheduling**: By avoiding costly full-rollout KL estimations and instead computing semantic cosine similarity alongside vocabulary probability sharpness (self-certainty) from just two probe outputs, the method achieves responsive noise control with only $\approx 8\%$ wall-clock overhead.
- **Orthogonal Composability**: Operating at the sampling generation stage, PSN is fully orthogonal to objective-level modifications like Pass@k optimization or negative reward penalties, delivering clear compounding gains when combined.

## Limitations & Future Work
- **Diminishing Returns on Short-Horizon Tasks**: For simple pattern recognition or short question answering where local token-level randomness is sufficient, the trajectory consistency provided by PSN offers limited marginal benefit.
- **Bound by Base Model Latent Capabilities**: PSN functions by activating latent reasoning circuits in the base weights; it cannot synthesize domain knowledge or mathematical theorems completely absent from the pretraining corpus.
- **Future Directions**: Exploring structured, low-rank parameter perturbations (e.g., perturbing only LoRA adapters or specialized attention projections) to further reduce memory overhead and enable targeted domain exploration.

## Related Work & Insights
- **vs. Action-Space Decoding Perturbations (Temperature / Top-p Sampling)**: Token-level stochasticity lacks temporal correlation, degrading long-horizon CoT reasoning; PSN fixes weights during rollout generation, maintaining global structural and logical integrity.
- **vs. Objective-Level Regularization (Pass@k Training / Entropy Bonuses)**: Loss-based methods attempt to force diversity through gradient shaping but often overfit surrogate metrics or fail under reward sparsity; PSN diversifies the exploratory rollout distribution directly and composes seamlessly with objective regularizers.
- **vs. Experience / Data Augmentation (QuestA / RL-plus)**: Data augmentation requires generating synthetic question variants or querying external teachers, adding heavy computation and curation costs; PSN explores autonomously within the model's own parameter space without external supervision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering systematic study bringing parameter-space noise into verifiable RL for LLMs, challenging the dominance of action-space decoding heuristics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across five competitive mathematics benchmarks, covering injection locations, noise scaling, TIS ablations, and orthogonal composability.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise mathematical formulations, sharp diagnostic insights, and lucid explanations of the exploration-exploitation dynamics in reasoning models.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, general-purpose blueprint to counter policy collapse and overcome the exploration ceiling in post-training reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)
- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[NeurIPS 2026\] VIGOR: Zero-Shot Visual Generalization via Latent-Space Consistency in Model-Based Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/vigor_zero-shot_visual_generalization_via_latent-space_consistency_in_model-base/)
- [\[NeurIPS 2026\] DUET: Optimize Token-Budget Allocation for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/duet_optimize_token_budget_allocation_for_reinforcement_learning_with_verifiable/)

</div>

<!-- RELATED:END -->
