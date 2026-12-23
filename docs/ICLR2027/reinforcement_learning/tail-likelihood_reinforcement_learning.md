---
title: >-
  [Paper Note] Tail-Likelihood Reinforcement Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Tail Likelihood] Maximizes the log-probability of exceeding a uniformly sampled reward threshold, decomposing harmonically into all Best-of-k gradients via a drop-in critic-free advantage estimator.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Tail Likelihood
  - Best-of-k
  - Test-Time Compute
date: 2026-12-19
content_hash: 0ea5cf8f4c659ef1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Tail-Likelihood Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2609.02987](https://arxiv.org/abs/2609.02987)  
**OpenReview**: [https://openreview.net/forum?id=TEw9rDyXY7](https://openreview.net/forum?id=TEw9rDyXY7)  
**Code**: [https://zanette-labs.github.io/TailRL-website/](https://zanette-labs.github.io/TailRL-website/)  
**Area**: Reinforcement Learning  
**Keywords**: tail likelihood, continuous-reward RL, Best-of-k, test-time compute, policy gradient  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/)  

## TL;DR
To counter the loss of upper-tail coverage in expected-reward RL, this paper introduces Tail-Likelihood Reinforcement Learning (TailRL), which maximizes the log-probability of exceeding a uniformly drawn reward threshold, decomposes harmonically over all Best-of-k gradients, and acts as a drop-in advantage replacement that improves test-time scaling and prevents shortcut collapse across localization, maze navigation, GUI grounding, and code optimization.

## Background & Motivation
Post-training of generative policies with critic-free group-based policy gradient methods such as GRPO and RLOO almost universally optimizes expected reward. For generative models, however, the mean reward captures only a single summary statistic and can conceal major differences in the upper tail: two policies with nearly identical mean reward may differ drastically in how often they produce rare, exceptionally high-reward rollouts. Recent empirical studies show that expected-reward optimization steadily shrinks policy entropy and sharpens the distribution around its mean, eroding coverage over high-reward rollouts. Once those rollouts become too unlikely to sample, further training stalls—or collapses onto dependable but suboptimal shortcuts—and drawing extra samples at inference time (Best-of-k or Pass@k) yields diminishing returns.

The core tension lies in extending likelihood-based tail amplification from binary to continuous rewards. For binary rewards, MaxRL addresses coverage loss by maximizing the log-probability of success, yielding a harmonic mixture of Pass@k gradients. Yet forcing a continuous reward into a binary event via a single threshold discards all fine-grained ordering above and below the cut: once a rollout clears the threshold, the objective no longer incentivizes further improvement, and choosing a low threshold severely degrades stricter quality metrics. Conversely, methods such as PKPO directly optimize Best-of-$k_{\mathrm{opt}}$, but they commit to a single inference budget in advance and assign gradient weights that decay as tail probability grows.

This paper views a continuous reward not as a single scalar to average, but as a continuum of binary threshold events—one for every threshold $\tau$ in the reward range—where standard expected reward merely averages tail probabilities arithmetically. **Core idea: apply the log-likelihood principle across every reward threshold by introducing Tail-Likelihood Reinforcement Learning (TailRL), which maximizes the expected log-probability of exceeding a uniformly sampled threshold and admits a closed-form, unbiased finite-rollout advantage estimator compatible with existing critic-free RL pipelines.**

## Method

### Overall Architecture
TailRL operates on continuous scalar rewards $r(x, z) \in [0, 1]$ (and extends without modification to any bounded range $[r_{\min}, r_{\max}]$) using a purely critic-free, KL-free, hyperparameter-free policy-gradient template. For each input $x$, the policy draws $N$ independent rollouts and evaluates their continuous rewards; these rewards induce binary clearance events across all thresholds, from which a closed-form sorting recurrence computes tail-likelihood rollout weights and mean-centered advantages to drive standard score-function updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input x<br/>Sample N independent rollouts"] --> B["Continuous Rewards & Threshold Events<br/>r(x, z) > τ defines tail-probability curve"]
    B --> C["All-Threshold Log-Tail-Likelihood Objective<br/>Harmonic mixture of all Best-of-k objectives"]
    C --> D["Closed-Form Finite-Rollout Advantage<br/>Sort rewards → accumulate 1/(N-i+1) → mean-center"]
    D --> E["Critic-Free Policy Gradient Update<br/>Drop-in replacement for GRPO/RLOO advantage"]
```

### Key Designs

**1. All-Threshold Log-Tail-Likelihood Objective: Geometric aggregation over thresholds with inverse-probability weighting**

By the layer-cake identity, expected reward equals the integral of the tail probability $p_\theta(x, \tau) = \Pr_{z \sim \pi_\theta(\cdot \mid x)}(r(x,z) > \tau)$ over $\tau \in [0, 1]$, treating every threshold equally regardless of how rarely the policy reaches it. TailRL replaces $p_\theta(x, \tau)$ with $\log p_\theta(x, \tau)$, maximizing the average log-probability of clearing a uniformly drawn threshold:

$$J_{\mathrm{TailRL}}(\theta; x) = \int_0^1 \log p_\theta(x, \tau)\,d\tau, \qquad \nabla_\theta J_{\mathrm{TailRL}}(\theta; x) = \int_0^1 \frac{1}{p_\theta(x, \tau)} \nabla_\theta p_\theta(x, \tau)\,d\tau$$

Probabilistically, this is the $L \to \infty$ normalized log-pass-rate of an independent quality audit that assigns an independent rollout to each of $L$ equally spaced thresholds, and it is also identical to minimizing ordinal cross-entropy against the ideal target $r=1$. Because each threshold's gradient is weighted by $1/p_\theta(x, \tau)$, harder reward levels automatically receive higher optimization weight without introducing any threshold or weighting hyperparameter, while recovering MaxRL exactly when rewards are binary. Under the unifying gradient-weight view $J_\phi = \int_0^1 \phi(p_\theta(x, \tau))\,d\tau$, expected-reward RL sets $\phi'(p)=1$, PKPO sets $k_{\mathrm{opt}}(1-p)^{k_{\mathrm{opt}}-1}$ (capped at $k_{\mathrm{opt}}$ and vanishing as $p$ grows), whereas TailRL sets $\phi'(p)=1/p$.

**2. Harmonic Best-of-k Decomposition: Simultaneous alignment with all inference-time budgets**

Objectives that target a single test-time budget $k_{\mathrm{opt}}$ risk over-specializing to that budget at the expense of single-sample or larger-budget performance. Theorem 1 establishes that the population TailRL objective and gradient decompose exactly into a harmonic sum over all Best-of-k objectives:

$$J_{\mathrm{TailRL}}(\theta; x) = \sum_{k=1}^{\infty} \frac{\mathrm{Best\text{-}of\text{-}}k(\theta; x) - 1}{k}, \qquad \nabla_\theta J_{\mathrm{TailRL}}(\theta; x) = \sum_{k=1}^{\infty} \frac{1}{k}\,\nabla_\theta\,\mathrm{Best\text{-}of\text{-}}k(\theta; x)$$

The $1/k$ coefficients emerge naturally from the Maclaurin series of the logarithm, balancing $k=1$ quality with high-$k$ tail coverage without choosing a target budget beforehand. Truncating the series at order $T$ defines a finite-order family $J_{\mathrm{TailRL}}^{(T)}$ whose threshold gradient weight is $\frac{1-(1-p)^T}{p}$: at $T=1$ it recovers the standard expected-reward gradient, and as $T \to \infty$ it monotonically approaches the population tail-likelihood objective.

**3. Closed-Form Finite-Rollout Advantage Estimator: Unbiased order-N estimation as a drop-in RL swap**

Because $p_\theta(x, \tau)$ is unknown in large action spaces, TailRL estimates the truncated gradient from a single group of $N$ independent rollouts. At each threshold $\tau$, one unit of credit is split equally among all sampled rollouts exceeding $\tau$, and each rollout integrates this credit from $0$ to its own reward $r_i$. Sorting the group rewards as $0 = r_{(0)} \le r_{(1)} \le \cdots \le r_{(N)}$ turns the integral into an exact $O(N \log N)$ recurrence:

$$\omega(r_{(i)}) = \omega(r_{(i-1)}) + \frac{r_{(i)} - r_{(i-1)}}{N - i + 1}, \qquad A_i = \omega(r_i) - \bar{\omega}$$

Theorem 2 proves that $\sum_{i=1}^N \omega(r_i) S(x, z_i)$ is an unbiased estimator of $\nabla_\theta J_{\mathrm{TailRL}}^{(N)}$. Unlike REINFORCE, where larger $N$ merely reduces variance around the same expected-reward target, increasing $N$ in TailRL directly shifts the underlying objective toward higher-order Best-of-k terms. Moreover, the weights always telescope to the group maximum $\sum_{i=1}^N \omega(r_i) = r_{(N)}$, so mean-centering within the group yields an unbiased estimator of $\nabla_\theta J_{\mathrm{TailRL}}^{(N-1)}$ while reducing variance. Affine rescaling of bounded rewards $[r_{\min}, r_{\max}]$ scales all weights uniformly without changing the update direction, enabling a drop-in swap of the advantage function in GRPO or RLOO pipelines.

### Loss & Training
All four experimental domains use strictly on-policy policy gradients (one optimizer step per batch, no importance-sampling clipping, no KL penalty, and no learned critic) so that GRPO, RLOO, PKPO, and TailRL differ solely in their advantage computation. Under mean-reduced losses, advantages are multiplied by $N$ to match the sum-reduced gradient scale. Proposition 9 further shows that any non-uniform threshold density $w(\tau)$ is equivalent to applying uniform TailRL after a monotone reward transformation, so all experiments use the hyperparameter-free uniform threshold distribution.

## Key Experimental Results

### Main Results
The paper evaluates TailRL across four complementary regimes: ImageNet object localization (ResNet-50 with four 50-bin categorical heads, enabling exact population optimization and comparison against supervised losses), 17×17 Text-Maze navigation (33M decoder-only Transformer trained from scratch to test low-coverage initializations), GUI grounding (Qwen2.5-VL-3B/7B trained on GTA1 and evaluated zero-shot on ScreenSpot-Pro for test-time scaling), and code runtime optimization (Qwen3-1.7B on PIE C++ programs timed deterministically via gem5 to test resistance to shortcut collapse).

| Task / Benchmark | Model & Setup | Key Metric | TailRL | Baselines (GRPO / RLOO / Others) | Gain / Headline |
|---|---|---|---|---|---|
| ImageNet Localization (Hard band) | ResNet-50, $N=1024$ | Hard-band Mean IoU (area $<0.10$ or $>0.95$) | **0.49** | GRPO & RLOO both ~0.30 | **+0.18 IoU** on hard images (+0.09 easy, +0.16 medium); population TailRL beats L1/GIoU and matches DETR L1+GIoU |
| Text-Maze Navigation (17×17) | 33M Transformer, $N=16$ | Pass@1 from 0.012%–0.024% initial shortest-path rate | **Learns reliably** | GRPO / RLOO stall near floor; PKPO trails TailRL | Learns even from ~0.01% initial success and dominates at larger inference budgets $k$ |
| GUI Grounding (ScreenSpot-Pro) | Qwen2.5-VL-3B (GTA1) | Inference rollouts to match RLOO Pass@1024 | **8 rollouts** | RLOO requires 1024; single TailRL beats GRPO Pass@1024 | **128×** test-time compute reduction; up to **+12.0 pts** over best baseline at Pass@128 (Dev) |
| GUI Grounding (ScreenSpot-Pro) | Qwen2.5-VL-7B (GTA1) | Inference rollouts to match RLOO Pass@1024 | **4 rollouts** | RLOO requires 1024; single TailRL beats GRPO Pass@1024 | **256×** test-time compute reduction; up to **+11.5 pts** over best baseline at Pass@128 (CAD) |
| Code Runtime Optimization (PIE, 878 test) | Qwen3-1.7B, $N=16$, 1 epoch | Train mean reward / Test Best-of-1024 speedup | **2.92** / **7.7×** | GRPO: ~1.0 / **0.98×**; RLOO: ~1.0 / **0.96×** | Avoids input-copying collapse (1.0× spike) and achieves 7.7× test-set Best-of-1024 speedup |

### Ablation Study
The paper ablates reward binarization (continuous TailRL vs. thresholded MaxRL) and training rollout budget $N$ on ImageNet localization, alongside rollout-budget sweeps on Text-Maze:

| Config | Metric | Note |
|---|---|---|
| TailRL (continuous IoU) | CorLoc@0.5 ≈ **0.78** / @0.75 ≈ **0.63** / @0.9 ≈ **0.39** | Strong across all quality thresholds without selecting a cut-off |
| MaxRL (binarized at $\mathrm{IoU}>0.75$) | CorLoc@0.5 ≈ 0.78 / @0.75 ≈ 0.63 / @0.9 ≈ **0.24** | Loses ordering above 0.75, dropping sharply at stricter CorLoc@0.9 |
| MaxRL (binarized at $\mathrm{IoU}>0.50$) | CorLoc@0.5 ≈ 0.78 / @0.75 ≈ **0.30** / @0.9 ≈ **0.02** | Collapses on higher-precision localization; larger $N$ cannot recover lost signal |
| Rollout budget $N$ (ImageNet) | TailRL($N=16$) > GRPO/RLOO($N=1024$) | Beats baselines with $1/64$ the training rollouts; gradient cosine similarity to population TailRL increases monotonically with $N$ |
| Rollout budget $N$ (Text-Maze, 0.024% init) | $N=4$ floor → $N=16$ sharp jump | Needs sufficient $N$ to sample rare high-reward paths; GRPO/RLOO gain little as $N$ grows |

### Key Findings
- **Binarization destroys information that compute cannot recover**: Binarizing continuous IoU for MaxRL specializes the policy to the chosen threshold while severely degrading stricter CorLoc metrics, and increasing $N$ flattens out rather than restoring lost ranking signal.
- **Training rollout budget $N$ selects the objective**: On ImageNet, increasing $N$ steadily raises the cosine similarity between the finite-rollout gradient and the exact population gradient, confirming that $N$ controls truncation order $T$ rather than variance alone.
- **Largest gains occur under rarity and shortcut pressure**: On ImageNet, TailRL's margin over expected-reward baselines widens monotonically with task difficulty (+0.09 easy → +0.16 medium → +0.18 hard). On PIE code optimization—where 23.5% of initial rollouts are correct but not faster (1× spike) and only 2.1% are faster—GRPO and RLOO lose 1–2 orders of magnitude of entropy and collapse to byte-for-byte copying, whereas TailRL preserves entropy and discovers genuine speedups (up to 27.0× on held-out example p02318).
- **Pass@1 hides distribution quality**: On ScreenSpot-Pro and well-initialized Text-Maze checkpoints, single-sample accuracy is similar across methods, yet TailRL separates within the first epoch at larger $k$ and maintains that gap across nearly all ScreenSpot-Pro categories.

## Highlights & Insights
- **Unified threshold-event view of continuous rewards**: Decomposing a continuous reward into all binary threshold events and taking the average log-probability simultaneously generalizes MaxRL, yields a harmonic Best-of-k decomposition, and connects RL directly to ordinal cross-entropy at target $r=1$.
- **Minimal, zero-hyperparameter $O(N\log N)$ drop-in advantage**: Sorting group rewards, accumulating $(r_{(i)}-r_{(i-1)})/(N-i+1)$, and mean-centering requires no critic, no extra network, and no tunable threshold, making it immediately transferable to any group-based continuous-reward RL pipeline (GUI agents, robotics control, visual localization, or performance-oriented code generation).
- **Intrinsic defense against shortcut collapse**: By weighting rare upper-tail improvements inversely by how often the policy reaches them, TailRL sustains exploration entropy endogenously without needing hand-tuned entropy bonuses.

## Limitations & Future Work
- **Reliance on verifiable, hack-resistant continuous rewards**: All four benchmarks use deterministic, verifiable rewards (IoU, maze shortest-path progress, click proximity, gem5 cycles). Under imperfect learned reward models, amplifying rare high-scoring outliers could accelerate reward hacking.
- **Minimum group-size requirement under extreme rarity**: When high-reward rollouts are extremely scarce (e.g., 0.024% initial success on Text-Maze), small groups like $N=4$ rarely contain tail events and stall near the baseline floor until $N$ is large enough (e.g., $N=16$) to surface rare successes.
- **Experimental scope caveats**: PIE code optimization runs for only 1 epoch (300 steps, matched-compute rather than converged); GUI grounding uses a single seed per method; and all experiments use strictly on-policy unclipped updates, leaving interactions with off-policy replay, PPO/GRPO clipping, and asynchronous RL systems to future work.
- **Adaptive reward scaling**: While Proposition 9 shows non-uniform threshold weighting equals monotone reward rescaling, designing principled nonlinear scalings for heavy-tailed unbounded rewards (such as code speedup ratios) remains an open direction.

## Related Work & Insights
- **vs MaxRL (Tajwar et al., 2026)**: MaxRL maximizes $\log q_\theta(x)$ for binary rewards and decomposes into Pass@k gradients; TailRL strictly generalizes it to continuous rewards via all-threshold log-tail-likelihood, recovering MaxRL on binary tasks while avoiding threshold-binarization information loss.
- **vs PKPO (Walder & Karkhanis, 2025)**: PKPO derives unbiased estimators for a single pre-selected Best-of-$k_{\mathrm{opt}}$ objective whose gradient weight caps at $k_{\mathrm{opt}}$ and vanishes at larger $p$; TailRL optimizes all $k$ harmonically without choosing a budget and Pareto-dominates PKPO on ImageNet and Text-Maze.
- **vs GRPO / RLOO (Shao et al., 2024; Ahmadian et al., 2024)**: Both are variance-reduction or scale-normalization estimators for expected reward with flat threshold weight $\phi'(p)=1$; TailRL changes the population objective itself while reusing the exact same critic-free group template.
- **vs Distributional RL & CVaR (Bellemare et al., 2017; Rockafellar & Uryasev, 2000)**: Distributional and risk-sensitive RL typically learn a value-distribution critic or optimize a single fixed risk quantile; TailRL is critic-free, estimates weights directly from each rollout group, and integrates uniformly over all reward thresholds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clean, principled generalization of log-likelihood RL to continuous rewards with an exact harmonic Best-of-k decomposition and closed-form unbiased estimator.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers four diverse domains, exact population convergence, and binarization ablations, with minor gaps in code training horizon, single-seed GUI runs, and off-policy clipped settings.
- Writing Quality: ⭐⭐⭐⭐⭐ Theory, unifying gradient-weight perspective, and empirical questions align tightly, backed by thorough proofs and appendices.
- Value: ⭐⭐⭐⭐⭐ Drop-in few-line advantage replacement with immediate practical impact for continuous-reward post-training and test-time scaling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICLR 2026\] All Roads Lead to Likelihood: The Value of Reinforcement Learning in Fine-Tuning](../../ICLR2026/reinforcement_learning/all_roads_lead_to_likelihood_the_value_of_reinforcement_learning_in_fine-tuning.md)
- [\[ICLR 2026\] Policy Likelihood-based Query Sampling and Critic-Exploited Reset for Efficient Preference-based Reinforcement Learning](../../ICLR2026/reinforcement_learning/policy_likelihood-based_query_sampling_and_critic-exploited_reset_for_efficient_.md)
- [\[ICLR 2027\] Tropical Reinforcement Learning](tropical_reinforcement_learning.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
