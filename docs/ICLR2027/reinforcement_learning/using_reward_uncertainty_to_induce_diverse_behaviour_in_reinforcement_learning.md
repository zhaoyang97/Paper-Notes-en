---
title: >-
  [Paper Note] Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Reward Uncertainty] ROSA reformulates behavioural diversity as a rational response to reward uncertainty via non-linear action-set objectives over reward distributions, yielding controllable stochastic optimal policies without sacrificing expected reward.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Reward Uncertainty
  - Policy Gradient
  - LLM Post-Training
date: 2026-12-19
content_hash: 050e9cbb39a40196
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2606.03962](https://arxiv.org/abs/2606.03962)  
**OpenReview**: [https://openreview.net/forum?id=HxeuXB34hg](https://openreview.net/forum?id=HxeuXB34hg)  
**Area**: Reinforcement Learning  
**Keywords**: reward uncertainty, behavioural diversity, policy gradient, action-set optimization, LLM post-training  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning/)  

## TL;DR
This paper reframes behavioural diversity in reinforcement learning as a rational response to reward uncertainty, proposing the ROSA framework that optimizes non-linear set functions over action multisets under a distribution of reward functions to obtain controllable stochastic optimal policies without sacrificing expected reward.

## Background & Motivation
Classical reinforcement learning (RL) models preferences through the expected sum of a single scalar reward function, which guarantees the existence of an optimal deterministic policy. In open-ended domains such as large language model (LLM) post-training, scientific discovery, and training against imperfect proxy reward models, collapsing onto a single deterministic behaviour causes severe mode collapse, degrades inference-time exploration for creative writing and chain-of-thought reasoning, and accelerates reward over-optimization. Existing remedies largely rely on modifying the scalar reward. Entropy regularization forces non-zero probability mass onto every action—including poor-quality ones—imposing a fragile trade-off between stochasticity and expected return. Diversity bonuses (such as multiplying per-sample or group rewards by pairwise distance or cluster count) depend on heuristic similarity metrics, distort the ranking of sub-optimal policies so that diverse low-reward policies outrank high-reward ones, and suffer from gradient bias or extreme sensitivity to scaling hyperparameters.

Multi-objective reinforcement learning (MORL) explicitly accounts for multiple reward functions, yet its two standard scalarization paradigms remain inadequate here. Expected scalarized return (ESR) still admits a deterministic optimal policy and thus cannot guarantee diversity, while scalarized expected return (SER) applies non-linearities outside expectations, precluding straightforward unbiased sample-based policy gradients and failing to scale to continuous or infinite reward distributions. Similarly, recent action-set policy gradient methods targeting best-of-$n$ or pass@$k$ inference objectives optimize over sets of actions under a single reward function, where a deterministic policy remains globally optimal.

This paper shifts perspective by treating behavioural diversity as the rational response to uncertainty over the reward function itself—whether stemming from ambiguous user preferences, tasks with multiple valid answers, or epistemic uncertainty in an approximate reward model. **Core idea: replace the scalar reward with a probability distribution over reward functions and apply a non-linear aggregation function (such as $\max$ or Softmax) over i.i.d. sampled action multisets—forming the Randomized Objectives, Set Actions (ROSA) objective with an unbiased leave-one-out policy gradient estimator—so that calibrated, controllable diversity emerges naturally at the global optimum.**

## Method

### Overall Architecture
Focusing on the contextual bandit setting (which covers single-turn LLM post-training), ROSA replaces standard scalar policy gradient updates with a four-stage loop of parallel action sampling, reward distribution sampling, non-linear set aggregation, and unbiased variance-reduced gradient updates. For each state (prompt) $X$, the policy $\pi_\theta(\cdot|X)$ draws $n$ i.i.d. candidate actions forming a multiset, while $m$ reward functions are sampled or enumerated from a reward distribution $\rho$. Each reward function evaluates the action multiset via a non-linear set function $f$, and an unbiased leave-one-out control variate computes each action's effective advantage before aggregating across the reward distribution to update $\theta$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input state X & policy π_θ"] --> B["Parallel Action-Set Sampling<br/>Sample n i.i.d. actions Y_1...Y_n"]
    C["Reward Distribution ρ<br/>Sample or enumerate m rewards R_k"] --> D["Non-Linear Set Aggregation & Advantage<br/>Compute f(R_k(Y)) with leave-one-out baseline"]
    B --> D
    D --> E["Cross-Reward Weighted Aggregation<br/>Expectation of advantages over m rewards"]
    E --> F["Unbiased Policy Gradient Update<br/>Update θ with total effective advantage"]
```

### Key Designs

**1. Non-Linear Set Aggregation over Reward Distributions: Making Stochastic Policies Uniquely Optimal**

Introducing a reward function distribution $\rho$ alone is insufficient under vanilla policy gradient: taking a linear average over actions collapses the outer expectation into a single marginalized reward $\bar{R}(X, Y) = \mathbb{E}_{R\sim\rho}[R(X, Y)]$, causing conflicting preferences to cancel out and multiple correct answers to collapse onto a single deterministic mode. Conversely, applying a non-linear $\max$-of-$n$ set function to a single scalar reward still admits a deterministic optimal policy. ROSA resolves both failure modes by applying a permutation-invariant non-linear set function $f$ to the reward multiset $R(X, \mathbf{Y}) = (R(X, Y_i))_{i=1}^n$ inside the expectation over $R \sim \rho$:

$$\mathcal{J}_{\text{ROSA}}(\pi_\theta) = \mathbb{E}_{X\sim\mu,\,\mathbf{Y}\overset{\text{i.i.d.}}{\sim}\pi_\theta(\cdot|X)}\Big[\mathbb{E}_{R\sim\rho}\big[f(R(X,\mathbf{Y}))\big]\Big]$$

With $f = \max$ (ROSA +Max), each sampled reward function only requires at least one action in the multiset to achieve high reward. From a risk-sensitive RL perspective (Lemma C.1), the expected $\max$-of-$n$ evaluates an optimistic distortion risk measure $\int_0^1 F^{-1}(u^{1/n})\,\mathrm{d}u$ over the aleatoric randomness of policy outputs, while the outer expectation integrates over epistemic reward uncertainty. Combining the two forces the optimal policy to spread probability mass across all modes supported by $\rho$ without ever placing mass on actions that are sub-optimal under every reward function. Theorem 4.1 proves that for $m$ uniformly weighted binary one-hot rewards, any set function whose success-count representation $\tilde{f}(\sum_{i=1}^n R(X, Y_i))$ is strictly increasing and strictly concave yields the uniform maximally diverse policy as its unique global optimum. Under non-uniform weights $(\alpha_1, \dots, \alpha_m)$, Proposition 4.2 further derives a closed-form optimal sampling distribution for ROSA +Max, enabling precise diversity control through $\rho$.

**2. Leave-One-Out Unbiased Gradient Estimator & Softmax Smoothing: Unbiased Optimization with Dense Signals**

Unlike SER in MORL—where non-linearities outside expectations prevent unbiased single-sample gradient estimation—ROSA treats the multiset $\mathbf{Y}$ as a joint macro-action. Exploiting action independence $\log \pi_\theta(\mathbf{Y}|X) = \sum_{i=1}^n \log \pi_\theta(Y_i|X)$ and subtracting a leave-one-out control variate $b(R(X, \mathbf{Y}_{-i}))$ yields an unbiased, variance-reduced policy gradient estimator (Proposition A.1). For ROSA +Max, setting $b = \max$ gives the per-action effective advantage under reward $R_k$:

$$A_i^{(k)} = \max_{1\le j\le n} R_k(X, Y_j) - \max_{1\le j\le n,\, j\neq i} R_k(X, Y_j)$$

Only the unique highest-reward action for $R_k$ receives a non-zero advantage (equal to its margin over the runner-up), and whenever two or more optimal actions appear in the batch, all advantages vanish for that reward—naturally slowing updates on already-covered modes. However, curvature analysis (Lemma 3.3 and Appendix B.1) shows that ROSA +Max advantages decay rapidly as policy quality improves and that the Hessian around the optimum flattens when $n \gg 2m$ (suggesting $2 \le n < 2m$ in practice). To provide denser, smoother gradients while retaining the exact same maximally diverse optimum under Theorem 4.1, the authors introduce ROSA +Softmax:

$$f_{\text{Softmax}}\big((R(X, Y_i))_{i=1}^n\big) = \sum_{i=1}^n \frac{\exp(R(X, Y_i))}{\sum_{j=1}^n \exp(R(X, Y_j))} R(X, Y_i)$$

ROSA +Softmax smoothly interpolates between $f_{\max}$ and vanilla PG ($f_{\text{mean}}$), mitigating the sparsity of max-based leave-one-out updates while preserving reward-maximizing policy ordering.

**3. Cross-Reward Weighted Update & Drop-In LLM Post-Training Integration: No Prompt Rewriting or External Diversity Metrics**

In practice (Algorithm 1), evaluating $n$ parallel rollouts against $m$ reward functions produces an $n \times m$ reward matrix, from which all leave-one-out advantages $A_i^{(k)}$ are computed via vectorized matrix operations and aggregated across reward weights $\alpha_k$ (or Monte Carlo average $1/m$) into a single scalar advantage $\sum_{k=1}^m \alpha_k A_i^{(k)}$ multiplying $\nabla_\theta \log \pi_\theta(Y_i|X)$.

This structure drops directly into standard RL post-training pipelines such as REINFORCE or GRPO (with clipped surrogate objectives and KL penalties) by changing only the advantage calculation. Unlike sequential multi-response generation, parallel sampling requires no prompt format modifications or rigid multi-action parsing schemas, and unlike diversity bonuses, it requires no hand-crafted semantic distance metric. Moreover, because the outer expectation is over $R \sim \rho$, unbiased gradient estimates are obtained simply by sampling $m$ reward functions per step, decoupling computation from the total size of potentially infinite reward spaces.

### Loss & Training
Across all experiments, baselines and ROSA variants share identical architectures, rollouts, and optimization pipelines, differing solely in how per-sample advantages are computed:
- **Competing Preferences Small Transformer** (Section 5.1 / Appendix D.2): 3-block causal transformer trained from scratch (embedding dim 64, 1 head, FFN dim 128, vocab size 20, prompt length 3, total length 8) using on-policy REINFORCE with Adam at constant LR $2\times 10^{-4}$, 256 prompts/batch, $n=16$ samples/prompt (temperature 1.0), for 2048 steps.
- **Continuous 1D Uncertain Rewards** (Section 5.3 / Appendix D.4): 2-layer ReLU MLP (64 hidden units/layer) parameterizing a 128-bin categorical policy over $y \in [0, 4]$ given $x \in [0, 10]$, trained against 6 Gaussian reward curves ($\sigma=0.15$) with non-uniform weights $(0.3, 0.2, 0.2, 0.1, 0.1, 0.1)$, Adam LR $3\times 10^{-4}$, batch size 128, group size $n=8$, 100,000 steps; ROSA +Max uses minimal entropy coefficient 0.01 vs. PG with 0.1 (low) and 0.8 (high).
- **LLM Mathematical Reasoning on MATH** (Sections 5.2 & 5.3 / Appendices D.3 & D.5): instruction-tuned Gemma 2 2B fine-tuned on the MATH training split (7,500 problems) using a GRPO-style clipped surrogate pipeline ($\epsilon=0.2$, KL penalty 0.001, no advantage normalization, max absolute advantage 10) for 10,000 steps in bfloat16, max sequence length 2048, Adam ($\beta_1=0.9, \beta_2=0.95$) at constant LR $10^{-7}$, 16 prompts/step, $n=8$ samples/prompt (temperature 1.0), and 4 gradient steps per rollout batch.

## Key Experimental Results

### Main Results
The paper presents its theoretical comparison in Table 1 and reports empirical performance through pass@$k$ curves and 2D policy density plots (Figures 2, 5, 6, 7, and 8; no numerical summary tables are included in the main text). First, Table 1 summarizes the structural desiderata across RL diversity paradigms:

| Method | Preserves Reward-Maximizing Optimum | Ranks Sub-Optimal Policies Correctly | Stochastic Optimal Policy (Diverse) | Unbiased Gradient Estimation | Handles Arbitrary Reward Distributions |
|---|---|---|---|---|---|
| Entropy Regularization | ✗ | ✗ | ✓ | ✓ | N/A |
| Diversity Bonus | ✓ / ✗ | ✗ | ✓ | ✓ | N/A |
| MORL (ESR) | ✗ | ✗ | ✗ | ✓ | ✗ |
| MORL (SER) | ✗ | ✗ | ✓ | ✗ | ✗ |
| **ROSA (Ours)** | **✓** | **✓** | **✓** | **✓** | **✓** |

The table below synthesizes the four empirical benchmark suites reported in Section 5:

| Experiment | Model & Dataset | Reward Distribution Setup | Baseline Behaviour | ROSA (+Max / +Softmax) Result |
|---|---|---|---|---|
| Competing Preferences (Sec. 5.1, Fig. 5) | 3-layer Transformer, 512 train / 512 eval integer prompts | $R_1$ rewards same parity (+1/-1/0), $R_2 = -R_1$ rewards opposite parity | Vanilla PG and PG with multiplicative diversity bonus suffer complete reward cancellation, matching the untrained base model | Starts at $\sim$50% at $k=1$ and cleanly generates both parity types as $k$ increases, balancing strictly opposing preferences |
| Multiple Correct Answers: Length Diversity (Sec. 5.2, Fig. 6) | Gemma 2 2B, MATH train, MATH500 eval | $m=4$ uniform rewards requiring correct `\boxed{}` answer within character ranges $[0,400]$, $[400,1600]$, $[1600,4000]$, $[4000,40000]$ | Vanilla PG collapses primarily into the 400–1.6k character range, neglecting shorter and longer modes | Matches vanilla PG on overall pass@$k$ accuracy while sampling correct responses across all four target length ranges |
| Continuous Uncertain Rewards (Sec. 5.3, Figs. 7 & 18) | 2-layer MLP, 1D continuous state-action (128 bins) | 6 non-uniformly weighted Gaussian rewards with weights $(0.3, 0.2, 0.2, 0.1, 0.1, 0.1)$ | Low-entropy PG (0.1) collapses to the dominant reward mode; high-entropy PG (0.8) broadens coverage but leaks mass onto bad actions | Covers all 6 reward modes proportionally to their weights without allocating probability mass to poor actions |
| Noisy Judge Ensemble & OOD Generalization (Sec. 5.3, Fig. 8) | Gemma 2 2B, MATH train, MATH in-domain & zero-shot AIME 2025 eval | 8 judges per problem with 6, 3, or 1 correct judges (75%, 37.5%, 12.5% accuracy); learner does not know which are correct | Vanilla PG and pessimistic ensemble baselines (Ensemble min, Ensemble mean−stddev) degrade markedly under judge noise | Consistently more robust across all noise levels on MATH and achieves higher zero-shot OOD pass@$k$ on AIME 2025 |

### Ablation Study
The paper analyzes core design choices and hyperparameters via theoretical derivations and controlled simulations (Sections 3.2–4.2, Appendices B.1 & C.3, Figures 2–4, 9–10, 12–16):

| Design / Hyperparameter | Observed Behaviour | Takeaway |
|---|---|---|
| Set function: $f_{\text{mean}}$ vs $f_{\max}$ vs $f_{\text{Softmax}}$ | $f_{\text{mean}}$ collapses to deterministic optima; both $f_{\max}$ and $f_{\text{Softmax}}$ achieve the maximally diverse optimum, but $f_{\max}$ advantages decay quickly to 0 while $f_{\text{Softmax}}$ maintains smoother non-zero advantages controlled by inverse temperature $\sigma$ | Softmax alleviates leave-one-out gradient sparsity without sacrificing optimality guarantees (Fig. 10) |
| Action set size $n$ relative to reward count $m$ | Under uniform binary rewards, any $n \ge 2$ shares the same optimal policy, but the Hessian diagonal at the optimum is $-n(n-1)(1-1/m)^{n-2}$, peaking in magnitude near $n \approx 2m$ and decaying to 0 for $n \gg 2m$ | Excessively large $n$ flattens the landscape prematurely; $2 \le n < 2m$ provides steeper optimization geometry (Lemma 3.3, Fig. 9) |
| Non-uniform reward weights $\alpha_i$ | Under ordered weights $\alpha_1 \ge \dots \ge \alpha_m$, ROSA +Max activates only the top-$k$ modes with closed-form probabilities $p_i^* = 1 - \frac{(k-1)\alpha_i^{-1/(n-1)}}{\sum_{j=1}^k \alpha_j^{-1/(n-1)}}$ | Diversity vs. mode concentration can be smoothly predicted and controlled via $\rho$ and $n$ (Prop. 4.2, Fig. 4) |
| Diversity bonus variants (per-sample mult. / set mult. / additive) | Multiplicative diversity maps to a non-monotone success-count function $\tilde{f}(k)=k(n-k)/(n-1)$ peaking near $k \approx n/2$, ranking a 50-50 good/bad policy above a near-optimal policy; additive bonuses are highly sensitive to $\alpha \in \{0.1, 1, 2\}$ | Explains mathematically why heuristic diversity bonuses distort sub-optimal policy ordering (Appendix C.3, Figs. 12–15) |

### Key Findings
- **Both reward uncertainty and non-linear set aggregation are essential**: a reward distribution with linear averaging (vanilla PG) suffers preference cancellation or mode collapse, whereas a non-linear set max over a single reward (best-of-$n$) still admits deterministic optima; combining both guarantees a stochastic, reward-maximizing optimum.
- **Larger action sets $n$ are not monotonically better for optimization**: while any $n \ge 2$ preserves the uniform optimal policy under uniform rewards, setting $n \gg 2m$ flattens curvature near the optimum and slows learning by driving leave-one-out advantages to zero early.
- **Calibrating to noisy judges improves out-of-distribution reasoning**: even when only 1 or 3 out of 8 judges are correct (12.5% or 37.5% accuracy), ROSA avoids overfitting to wrong consensus rewards or becoming overly conservative, translating into stronger zero-shot pass@$k$ on AIME 2025.

## Highlights & Insights
- **Reframing diversity as rationality under reward uncertainty**: elevating diversity from an ad-hoc regularizer to a Bayes-rational response ensures probability mass stays strictly within the support of actions optimal under at least one plausible reward function, eliminating the bad-action leakage inherent to entropy bonuses.
- **Unified diagnosis of diversity bonuses via success-count functions**: rewriting multiplicative diversity as $\tilde{f}(k) = k(n-k)/(n-1)$ within the ROSA formalism immediately exposes why it violates Theorem 4.1's monotonicity condition and peaks at $k \approx n/2$, explaining its policy-ranking distortion in one line.
- **Minimal-friction transfer to real post-training systems**: because ROSA only modifies per-rollout advantage computation over an $n \times m$ reward matrix, it drops cleanly into existing GRPO or REINFORCE pipelines for multi-solution code generation, molecular discovery, multi-style alignment, and reward-model-ensemble training against over-optimization.

## Limitations & Future Work
- **Requirement for an explicit reward distribution $\rho$**: as the authors note in Section 3.2, unlike entropy regularization, ROSA requires access to a distribution over reward functions (e.g., rule ensembles, style/length constraints, or reward model ensembles); constructing informative reward distributions automatically in open-ended domains remains an open challenge.
- **Scope of theory and empirical evaluation**: closed-form optimality guarantees (Propositions 3.2 & 4.2, Theorem 4.1) are proved for single-state, binary one-hot rewards with disjoint optimal actions; the formulation is restricted to contextual bandits rather than full multi-step MDPs; and large-scale LLM validation is limited to Gemma 2 2B on MATH and AIME 2025 with results plotted as curves rather than tabulated exact scores.
- **Future directions**: extending theoretical optimality analysis to general non-binary rewards and sequential MDPs, exploring richer families of strictly increasing concave set functions (such as temperature-scheduled Softmax), and pairing ROSA with Bayesian reward model ensembles at larger LLM scales.

## Related Work & Insights
- **vs Best-of-$n$ / Pass@$k$ Policy Gradients (Tang et al., 2025; Walder & Karkhanis, 2026)**: Those methods optimize set-level inference objectives under a single scalar reward, so deterministic policies remain globally optimal; ROSA generalizes them to distributions over reward functions (recovering best-of-$n$ when $\rho$ is a point mass) so that stochastic diverse policies become uniquely optimal.
- **vs ReMax (Koyamada et al., 2022; Nishimori et al., 2026)**: ReMax shares the same form as ROSA +Max in bandits, but targets MDP exploration without maintaining an explicit reward distribution (treating non-stationary Q-functions as implicit samples) to ultimately find better deterministic policies; ROSA explicitly models reward uncertainty for generative post-training where the calibrated stochastic policy is the end goal.
- **vs Diversity Bonuses (Li et al., 2025; Hamid et al., 2026; Orney et al., 2026)**: Diversity-bonus methods multiply task rewards by pairwise distance or cluster count, distorting sub-optimal policy rankings and risking gradient bias; ROSA requires no external similarity metric and preserves both unbiased gradients and reward-aligned rankings.
- **vs Vector Policy Optimization (Bahlous-Boldi et al., 2026)**: This concurrent Pareto-optimization method generates multiple actions sequentially within one rollout under Dirichlet-weighted linear scalarizations; the paper shows that its objective is a special case of ROSA +Max with randomized linear scalarizations, whereas ROSA's parallel sampling avoids prompt-schema constraints and supports action-level leave-one-out variance reduction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly reframes behavioural diversity as a rational response to reward uncertainty, unifying vanilla PG, best-of-$n$, and multi-objective scalarization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers theoretical landscapes, competing preferences, length-diverse math reasoning, continuous uncertain rewards, and noisy-judge OOD generalization, though LLM scale stops at 2B and lacks exact numerical tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous yet accessible proofs, illuminating simplex visualizations, and thorough positioning against MORL and diversity bonuses.
- Value: ⭐⭐⭐⭐⭐ Provides a principled, unbiased, and drop-in advantage formulation for mitigating mode collapse and reward over-optimization in LLM RL post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Behaviour Policy Optimization: Provably Lower Variance Return Estimates for Off-Policy Reinforcement Learning](../../AAAI2026/reinforcement_learning/behaviour_policy_optimization_provably_lower_variance_return_estimates_for_off-p.md)
- [\[ICLR 2026\] Learning to Be Uncertainty: Pre-training World Models with Horizon-Calibrated Uncertainty](../../ICLR2026/reinforcement_learning/learning_to_be_uncertain_pre-training_world_models_with_horizon-calibrated_uncer.md)
- [\[ICLR 2027\] Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning](spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning.md)
- [\[NeurIPS 2025\] Robust and Diverse Multi-Agent Learning via Rational Policy Gradient](../../NeurIPS2025/reinforcement_learning/robust_and_diverse_multi-agent_learning_via_rational_policy_gradient.md)
- [\[ICLR 2026\] EUBRL: Epistemic Uncertainty Directed Bayesian Reinforcement Learning](../../ICLR2026/reinforcement_learning/eubrl_epistemic_uncertainty_directed_bayesian_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
