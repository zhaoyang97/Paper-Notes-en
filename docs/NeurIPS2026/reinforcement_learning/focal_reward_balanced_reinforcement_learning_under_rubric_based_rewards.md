---
title: >-
  [Paper Note] Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards
description: >-
  [NeurIPS 2026][Reinforcement Learning][Rubric-Based Rewards] Addressing reward polarization and imbalanced criterion optimization caused by static scalarization in rubric-based RL, this paper introduces Focal Reward to dynamically estimate criterion saturation via inverse reward projection and reweight optimization toward high-headroom criteria, outperforming static baselines across all 18 model-benchmark settings.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "Rubric-Based Rewards"
  - "Inverse Reward Projection"
  - "RLAIF"
  - "Multi-Objective Alignment"
date: 2026-10-30
content_hash: 0f3171a229064f11
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards/) for clean math rendering, diagrams, and cross-venue search.

# Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26579](https://arxiv.org/abs/2605.26579)  
**Area**: Reinforcement Learning  
**Keywords**: Rubric-Based Rewards, Reinforcement Learning, Inverse Reward Projection, Focal Reweighting, Multi-Objective Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards/)  

## TL;DR
Addressing the reward polarization and criterion-level imbalance caused by static scalarizers in rubric-based reinforcement learning for open-ended generation, this paper proposes Focal Reward, which uses inverse reward projection to dynamically measure frontier criterion saturation and adaptively reweights optimization toward high-headroom criteria, outperforming static aggregation baselines across three model scales and six benchmarks.

## Background & Motivation
Unlike formal domains like mathematics and code where outcomes are verifiable, open-ended text generation in large language models exhibits inherent subjectivity and multi-dimensional quality trade-offs. To provide reliable and interpretable supervision beyond coarse or opaque preference labels, modern alignment paradigms increasingly rely on rubric-based AI judges that evaluate candidate outputs across structured, fine-grained criteria such as fluency, formatting compliance, factual grounding, character role-play, and complex constraint following. In typical rubric-based reinforcement learning pipelines, criterion-level feedback must be aggregated into scalar training rewards before policy updates, where existing approaches predominantly employ static scalarizers with uniform or pre-assigned weights.

However, static scalarization induces severe reward polarization across rubric criteria throughout reinforcement learning training. Because criteria vary widely in difficulty, language models quickly conquer easy surface-level criteria like fluency and basic layout early in training, driving them into early saturation. Conversely, harder criteria—such as subtle prompt constraints, intricate persona tracking, and domain-specific completeness—require deeper exploration and remain under-satisfied. Static scalarizers fail to adapt to these shifting saturation profiles, continuously awarding fixed weight mass to already-saturated dimensions. Consequently, models often produce high-reward yet behaviorally flawed generations: an output can completely miss a decisive user-specified constraint, yet because its surface-level polish and format compliance score high, its aggregated scalar reward remains superior to compliant responses. Reinforcement learning degenerates into gaming easily scored aspects while neglecting decisive user intent.

Existing rule-based workarounds, such as hard vetoes or minimum-score gating, suffer from non-smooth gradient surfaces and extreme sensitivity to occasional judge noise. The angle of attack in this paper is to intervene strictly at the reward-synthesis boundary—leaving the rubric, judge model, and downstream policy optimization algorithm untouched. **Core idea: estimate the dynamic saturation degree of each criterion on the competitive response frontier via Gibbs-weighted inverse reward projection, and adaptively reallocate reward weights away from saturated dimensions toward high-headroom criteria with substantial room for improvement.**

## Method

### Overall Architecture
Under the rubric-based group relative policy optimization framework (e.g., GRPO / GSPO), a policy generates a group of $G$ candidate rollouts $Y = \{y_i\}_{i=1}^G$ for a given prompt $x$. An LLM judge evaluates pairs of rollouts across $K$ rubric criteria $\mathcal{C} = \{c^{(k)}\}_{k=1}^K$, returning criterion-level pairwise score vectors $\bm{s}_{i,j} \in [0, S_{\max}]^K$. Instead of directly summing these scores with fixed static weights $\bm{w}_{\mathrm{base}}$, Focal Reward introduces a lightweight, frontier-aware reweighting pipeline that rebalances credit assignment before converting pairwise margins into discrete rewards and token-level advantages.

The end-to-end pipeline consists of three sequential stages: first, base scalar rewards are computed using initial weights to establish a baseline quality ranking, from which Gibbs probabilities extract the competitive rollout frontier; second, these rollout weights are inversely projected back onto the rubric dimensions to quantify the saturation level of each criterion; third, an adaptive focal reweighting formula modulates criterion weights proportionally to remaining headroom while preserving total weight mass, synthesizing the final balanced scalar rewards for policy optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt & Candidate Sampling<br/>Sample group of G rollouts"] --> B["Rubric-Based Pairwise Scoring<br/>Obtain K-dimensional score tensor"]
    B --> C["Frontier Inverse Reward Projection<br/>Gibbs-weighted estimation of criterion saturation"]
    C --> D["Focal Weight Rebalancing<br/>Amplify under-saturated criteria via remaining headroom"]
    D --> E["Focal Reward Synthesis & Policy Optimization<br/>Resynthesize scalar rewards and update policy via GRPO"]
```

### Key Designs

**1. Base Pairwise Aggregation and Discrete Scoring: Establishing Baseline Frontier Credit**

For an ordered rollout pair $(y_i, y_j)$ on prompt $x$, the judge assigns a score $s_{i,j}^{(k)} \in [0, S_{\max}]$ for criterion $c^{(k)}$. The base scalar score and pairwise margin under base weights $\bm{w}_{\mathrm{base}}$ are given by:
$$S_{i,j}(\bm{w}) = \langle\bm{w}, \bm{s}_{i,j}\rangle = \sum_{k=1}^K w^{(k)} s_{i,j}^{(k)}, \qquad \Delta_{i,j}(\bm{w}) = S_{i,j}(\bm{w}) - S_{j,i}(\bm{w})$$
To prevent small score noise from polluting policy gradients, each pairwise margin is discretized into win/loss points via a scoring function $\Phi_\tau(\Delta)$ equipped with a strong-preference threshold $\tau > 0$, and accumulated across the sampled group to yield the base scalar reward $R_i(\bm{w}_{\mathrm{base}})$:
$$\Phi_\tau(\Delta) = \begin{cases} 2\,\mathrm{sgn}(\Delta), & |\Delta| \ge \tau \\ \mathrm{sgn}(\Delta), & 0 < |\Delta| < \tau \\ 0, & \Delta = 0 \end{cases}, \qquad R_i(\bm{w}) = \sum_{j \ne i} \Phi_\tau(\Delta_{i,j}(\bm{w}))$$
This score reflects the uncalibrated initial ranking of candidate responses and serves as the foundation for identifying competitive solutions.

**2. Frontier Inverse Reward Projection: Estimating Criterion Saturation via Gibbs Weighting**

Taking a naive arithmetic mean of criterion scores across all sampled candidates fails to identify the true learning frontier, because low-quality, degenerate rollouts obscure the actual bottleneck criteria of strong responses. Focal Reward introduces a Gibbs distribution with temperature $T > 0$ over base rollout rewards to define response-level frontier weights $r_i$:
$$r_i = \frac{\exp(R_i(\bm{w}_{\mathrm{base}})/T)}{\sum_{i'=1}^G \exp(R_{i'}(\bm{w}_{\mathrm{base}})/T)}$$
Using this frontier-concentrated distribution $\bm{r} = (r_1, \dots, r_G)$, the average criterion score $\bar{s}_i^{(k)} = \frac{1}{G-1} \sum_{j \ne i} s_{i,j}^{(k)}$ of each rollout is inversely projected to determine the effective saturation degree $P^{(k)} \in [0, 1]$ of criterion $c^{(k)}$:
$$P^{(k)} = \frac{\langle\bm{r}, \bar{\bm{s}}^{(k)}\rangle}{S_{\max}}$$
When top-performing rollouts consistently achieve high scores on criterion $c^{(k)}$, $P^{(k)} \to 1$, indicating that this dimension is already satisfied; conversely, if competitive rollouts still score poorly on a subtle requirement, $1 - P^{(k)}$ remains large, isolating a high-headroom target.

**3. Focal Adaptive Reweighting: Reallocating Emphasis under Preserved Weight Mass**

Given the saturation vector $\bm{P} = (P^{(1)}, \dots, P^{(K)})$, the remaining frontier headroom $\bm{1} - \bm{P}$ modulates the base rubric weights $\bm{w}_{\mathrm{base}}$. To avoid zero weights and control reallocation strength, a smoothing offset $\epsilon > 0$ and curvature hyper-parameter $\gamma > 0$ are incorporated:
$$\tilde{\bm{w}} = (\bm{1} - \bm{P} + \epsilon)^\gamma \odot \bm{w}_{\mathrm{base}}, \qquad \bm{w}_{\mathrm{focal}} = \frac{\langle\bm{w}_{\mathrm{base}}, \bm{1}\rangle}{\langle\tilde{\bm{w}}, \bm{1}\rangle} \tilde{\bm{w}}$$
The normalization factor guarantees that the sum of focal weights equals the sum of base weights ($\langle\bm{w}_{\mathrm{focal}}, \bm{1}\rangle = \langle\bm{w}_{\mathrm{base}}, \bm{1}\rangle$), modifying relative criterion priority without altering the overall reward scale or interfering with policy optimization hyper-parameters. The final focal scalar reward $R_i(\bm{w}_{\mathrm{focal}})$ is resynthesized from the original pairwise score tensor with minimal computational overhead.

### Loss & Training
The adjusted scalar rewards $R_i(\bm{w}_{\mathrm{focal}})$ are converted into group-relative advantages:
$$\hat{A}_i = \frac{R_i(\bm{w}_{\mathrm{focal}}) - \mathrm{mean}(\{R_j\})}{\mathrm{std}(\{R_j\})}$$
The policy parameters $\theta$ are updated using the standard clipped surrogate objective:
$$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \left( \min(r_{i,t}(\theta)\hat{A}_i, \mathrm{clip}(r_{i,t}(\theta), 1-\epsilon_{\mathrm{clip}}, 1+\epsilon_{\mathrm{clip}})\hat{A}_i) - \beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) \right) \right]$$
Theoretically, the authors establish an exponential bound on pairwise credit misallocation: $\Pr(L_t \bm{a}^\top \bm{D}_t \le 0) \le \exp(-\frac{1}{2} \Xi_t(\bm{a}))$, where $\Xi_t(\bm{a})$ represents the local signal-to-noise ratio of scalarizer $\bm{a}$. Under heterogeneous remaining headroom $H_t^{(k)} = 1 - q_t^{(k)}$, the optimal scalarizer direction satisfies $[\bm{a}_t^\star]^{(k)} \propto w_{\mathrm{base}}^{(k)} (H_t^{(k)})^{\gamma_0}$, and the static surrogate gap is rigorously proportional to the base-weighted headroom variance $\mathrm{Var}_\mu(H_t^{\gamma_0})$.

## Key Experimental Results

### Main Results
Experiments were conducted using the verl framework and GSPO algorithm on 32 H800-80GB GPUs. Models evaluated include Qwen2.5-7B-Instruct, Qwen3-8B, and Qwen3-30B-A3B across two 10K OpenRubrics training subsets (general and science domains). Evaluation covers AlpacaEval 2.0 (AE2), Arena-Hard (AH), WritingBench (WB), and EQ-Bench 3 (EQB3) for general domain, and GPQA Diamond (GPQA) and HealthBench (HB) for science domain.

The table below summarizes model performance across benchmarks (%):

| Model & Method | AE2 | AH | WB | EQB3 | GPQA | HB | Avg. |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-7B-Instruct** (Base) | 24.50 | 39.91 | 47.16 | 35.31 | 33.74 | 22.29 | 33.82 |
| + Veto | 35.84 | 40.70 | 50.92 | 40.42 | 34.96 | 38.27 | 40.19 |
| + Min-Score | 40.31 | 37.18 | 50.81 | 39.16 | 35.90 | 40.18 | 40.59 |
| + Static (uniform) | 41.22 | 48.06 | 53.52 | 41.78 | 36.05 | 40.31 | 43.49 |
| + Static (prior) | 40.86 | 47.48 | 52.71 | 41.24 | 36.55 | 40.65 | 43.25 |
| **+ Focal Reward (uniform)** | **44.06** | **51.93** | **54.76** | **43.72** | 37.44 | **42.16** | **45.68** |
| + Focal Reward (prior) | 43.75 | 50.83 | 53.89 | 43.53 | **37.63** | 41.89 | 45.25 |
| **Qwen3-8B** (Base) | 53.86 | 49.90 | 63.51 | 47.70 | 48.33 | 36.57 | 49.98 |
| + Static (prior) | 71.81 | 60.23 | 68.04 | 53.07 | 51.31 | 47.37 | 58.64 |
| **+ Focal Reward (uniform)** | **74.15** | 59.83 | **70.50** | **54.69** | 52.15 | **48.81** | **60.02** |
| + Focal Reward (prior) | 73.96 | **60.47** | 70.24 | 54.38 | **52.21** | 48.50 | 59.96 |
| **Qwen3-30B-A3B** (Base) | 63.36 | 55.26 | 64.76 | 51.80 | 51.10 | 40.26 | 54.42 |
| + Static (prior) | 75.63 | 80.21 | 72.05 | 58.13 | 56.22 | 55.95 | 66.36 |
| + Focal Reward (uniform) | 76.87 | 83.99 | **73.92** | 58.98 | 57.04 | 56.67 | 67.91 |
| **+ Focal Reward (prior)** | **77.59** | **88.69** | 73.38 | **59.03** | **57.07** | **57.39** | **68.86** |

### Ablation Study
Component ablations on Qwen2.5-7B-Instruct demonstrate the indispensability of online tracking and frontier estimation:

| Config | AE2 | AH | WB | EQB3 | Avg. | Note |
|---|---|---|---|---|---|---|
| **Focal Reward (Full)** | **44.06** | **51.93** | **54.76** | **43.72** | **48.62** | Online adaptive reallocation |
| w/o frontier weighting | 41.75 | 48.73 | 53.96 | 42.35 | 46.70 | Global uniform averaging across rollouts (-1.92) |
| w/ frozen scalarizer | 40.97 | 47.67 | 53.63 | 41.89 | 46.04 | Freezes initial focal weights throughout training (-2.58) |
| Static Baseline | 41.22 | 48.06 | 53.52 | 41.78 | 46.15 | Uniform static weights |

Additional empirical findings include:
1. **Difficulty-stratified performance**: On hard criteria (initial score $<5$), pass rates jumped from 39.2% (Static) to 47.4% (Focal), with mean scores rising from 5.24 to 5.71. On easy criteria (initial score $>8.5$), Focal retained a 9.50 mean score and 88.2% pass rate (matching Static's 9.51 and 88.6%), proving that gains on bottlenecks do not compromise mastered capabilities.
2. **Rollout length and training efficiency**: On Qwen2.5-7B, average rollout length decreased from 1351 tokens (Static) to 1083 tokens (Focal). Because the model stops exploiting length verbosity to accumulate score, total training step time dropped from 282.0s to 175.4s (saving 106.6s per step), while reward synthesis itself added only 36ms.

### Key Findings
- **Frontier concentration is essential**: Replacing Gibbs weighting with an unweighted average over all rollouts causes a sharp performance drop to 46.70 points, proving that uncompetitive rollouts distort saturation measurements and blunt targeted updates.
- **Online tracking avoids stale emphasis**: Freezing scalarizer weights at step zero underperforms even the static baseline (46.04 vs. 46.15), confirming that model bottlenecks shift continuously during training and require online tracking.
- **Invariance to base weight priors**: Starting from either uniform or GPT-4o-predicted prior weights, Focal Reward drives criterion weights toward distributions with ~0.90 cosine similarity, demonstrating strong robustness against imperfect priors.

## Highlights & Insights
- **Focal principle translated to multi-rubric scalarization**: Extending the vision Focal Loss philosophy to multi-dimensional RL, the method formulates inverse reward projection to dynamically redirect gradient pressure to under-satisfied criteria without extra judge queries.
- **Mitigating length hacking without explicit length penalties**: By dynamically attenuating rewards for saturated surface-level and formatting criteria, Focal Reward curbs verbosity naturally, cutting rollout length by ~20% while improving true response quality.
- **Zero-friction drop-in integration**: Because the intervention resides purely in the reward synthesis arithmetic, it reuses existing pairwise evaluation tensors without extra inference passes, fitting seamlessly into existing RL pipelines.

## Limitations & Future Work
- **Dependence on judge score calibration**: While policy advantages rely on relative pairwise differences, saturation estimation utilizes absolute judge scores; systematic scoring drift in judge models could bias saturation estimates.
- **Independent criterion weighting**: The current formulation modulates criteria independently and does not model covariance, mutual exclusivity, or synergy among conflicting rubric dimensions.
- **Static hyper-parameter schedules**: Curvature $\gamma$ and temperature $T$ remain constant; exploring entropy-aware or curvature-driven dynamic scheduling could further accelerate optimization.

## Related Work & Insights
- **vs Rubrics as Rewards (Gunjal et al., 2025) / Checklists (Viswanathan et al., 2025)**: Previous work concentrated on rubric generation and structured judging, yet relied on static linear scalarization; this work identifies the resulting optimization imbalance and introduces dynamic synthesis.
- **vs Veto (Huang et al., 2025) / Min-Score (Park et al., 2024a)**: Rule-based hard gating creates non-smooth optimization landscapes vulnerable to evaluator noise; Focal Reward provides continuous, variance-bounded frontier rebalancing.
- **vs Dynamic Multi-Objective Alignment (Rewards-in-Context / APEX)**: Existing dynamic weighting adjusts coarse preferences (e.g., helpfulness vs. safety); Focal Reward operates on fine-grained, criterion-level rubric structures under a unified reward model.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces inverse reward projection for frontier saturation measurement, bridging focal weighting with multi-rubric RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across three models (7B, 8B, 30B-A3B) and six benchmarks with thorough mechanism analysis and efficiency metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical derivations, intuitive problem setup, and transparent empirical presentation.
- Value: ⭐⭐⭐⭐⭐ A practical, computationally negligible reward synthesis operator that directly enhances open-ended RLAIF stability and alignment quality.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR](not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr.md)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)
- [\[NeurIPS 2026\] Multi-Step Likelihood-Ratio Correction for Reinforcement Learning with Verifiable Rewards](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/multi_step_likelihood_ratio_correction_for_reinforcement_learning_with_veri/)
- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[NeurIPS 2026\] Offline Constrained Reinforcement Learning under Partial Data Coverage](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/offline_constrained_reinforcement_learning_under_partial_data_coverage/)

</div>

<!-- RELATED:END -->
