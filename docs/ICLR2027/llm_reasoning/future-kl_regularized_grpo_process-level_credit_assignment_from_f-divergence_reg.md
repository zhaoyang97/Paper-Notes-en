---
title: >-
  [Paper Note] Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization
description: >-
  [ICLR 2027][LLM Reasoning][GRPO] Derives the on-policy gradient of GRPO's non-linear arcsin utility with token-wise $f$-divergence regularization and adds a decoupled future-KL return-to-go after advantage normalization, boosting Qwen3-30B-A3B-Base to 96.07% on MATH500 and 45.23% on AIME25 pass@16.
tags:
  - ICLR 2027
  - LLM Reasoning
  - GRPO
  - KL Regularization
  - Credit Assignment
date: 2026-12-19
content_hash: 13855e6831944d7a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/) for clean math rendering, diagrams, and cross-venue search.

# Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization

**Conference**: ICLR 2027  
**arXiv**: [2601.10201](https://arxiv.org/abs/2601.10201)  
**OpenReview**: [https://openreview.net/forum?id=Q5xY8DQkzw](https://openreview.net/forum?id=Q5xY8DQkzw)  
**Area**: LLM Reasoning  
**Keywords**: GRPO, KL regularization, process-level credit assignment, $f$-divergence, RL reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/](https://en.papernotes.org/ICLR2027/llm_reasoning/future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/)  

## TL;DR
Starting from the on-policy autoregressive trajectory objective, this paper derives the exact policy gradient for GRPO's non-linear group-normalized utility with token-wise $f$-divergence regularization and proposes FRPO—which adds a decoupled future-KL return-to-go after advantage construction—raising Qwen3-30B-A3B-Base pass@16 to 96.07% on MATH500 and 45.23% on AIME25 (up to nearly +18 percentage points over the strongest baseline).

## Background & Motivation
Reinforcement learning (RL) with verifiable outcome rewards has become central to post-training large language models (LLMs) for mathematical reasoning. Group Relative Policy Optimization (GRPO) removes the learned value critic by sampling a group of responses per prompt and normalizing their binary outcome rewards within each group. To prevent excessive drift from the reference policy while optimizing sparse rewards, GRPO pipelines typically add KL regularization—either as a local differentiable loss penalty using the $k_3$ estimator (KL-loss), or by folding KL into rewards before normalization (KL-reward). Recent analyses of KL-regularized policy gradients have focused largely on stale-rollout distribution mismatch and estimator gradient bias, leaving a more fundamental on-policy question unanswered: what token-level credit-assignment signal is induced by regularization itself in an autoregressive trajectory?

The core tension arises from the interaction between autoregressive sequence dependence and the non-linearity of GRPO's group normalization. On the sequence side, even under strictly on-policy sampling, an early token does not merely incur its own local KL cost; it shifts the distribution of all subsequent prefixes and their downstream KL costs. A local loss-side KL term differentiates only the sampled token penalty and therefore misses this future regularization return-to-go. On the objective side, standard MaxEnt RL and PPO/GAE can fold KL directly into an augmented reward because their prompt-level objective is linear in expected reward. In contrast, standardizing binary verifier rewards within a group turns GRPO's implicit prompt-level objective into a non-linear arcsin utility, $\ell(p) = 2\arcsin\sqrt{p}$. Because $\ell$ is non-linear, reward and KL do not commute: inserting KL into the reward before group normalization alters the group mean and standard deviation, distorts the implicit arcsin objective (causing training collapse empirically), and collapses token-level KL information into a single trajectory-wide scalar.

This paper attacks the problem directly by differentiating the general on-policy objective combining a non-linear utility $\ell$ with token-wise $f$-divergence regularization, exposing a structural asymmetry between the reward and regularization terms. **Core idea: preserve GRPO's group-normalized outcome advantage on raw binary verifier rewards for trajectory ranking, and subtract a causal future-KL cumulative sum per token after advantage construction (FRPO), achieving fine-grained process-level credit assignment without a learned critic.**

## Method

### Overall Architecture
FRPO (Future-KL Regularized Policy Optimization) introduces a lightweight yet structurally mandated modification between rollout evaluation and policy updates in standard GRPO. Given a batch of prompts, the old policy samples a group of $G$ responses that are scored by an outcome verifier. Two decoupled branches then compute the group-normalized outcome advantage and the per-token future-KL cumulative sum, respectively; the two signals are combined under a stop-gradient into token-level advantages and fed directly into the standard clipped PPO surrogate objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Batch Rollout<br/>Sample G responses from old policy"] --> B["Non-Linear Utility & Decoupled Advantage<br/>Group-normalize binary verifier rewards"]
    A --> C["Process-Level Future-KL Return-to-Go<br/>Compute token log-ratios & reverse cumsum"]
    B --> D["Decoupled Combination & Clipped Update<br/>Subtract future KL & apply PPO ratio clipping"]
    C --> D
    D --> E["Update current policy parameters"]
```

### Key Designs

**1. Non-Linear Utility & Decoupled Advantage: preserving GRPO's implicit arcsin objective**

To explain and prevent the training collapse observed when placing KL inside the reward before normalization (KL-in-reward), the authors first formalize the population objective of binary-reward GRPO. For binary verifier rewards $r(x,a)\in\{0,1\}$ with pass probability $p_\theta(x)$, replacing empirical group statistics with their population mean and standard deviation yields an expected policy gradient equal to the gradient of $\ell(p_\theta(x)) = 2\arcsin\sqrt{p_\theta(x)}$. As the variance-stabilizing transform for Bernoulli means, this non-linear utility multiplies the reward gradient by a prompt-dependent gain $\ell'(p) = 1/\sqrt{p(1-p)}$.

If KL penalties are subtracted from rewards prior to group normalization, the modified standard deviation absorbs both KL variance and reward-KL covariance. Consequently, the KL gradient is spuriously rescaled by $\ell'(p)$ and the implicit utility loses its variance-stabilizing structure—a discrepancy that vanishes only when $\ell$ is affine. FRPO therefore keeps raw verifier rewards isolated inside group normalization, ensuring that trajectory ranking and the implicit arcsin objective remain intact.

**2. Process-Level Future-KL Return-to-Go: recovering the missing causal trajectory term**

To address the failure of loss-side local KL penalties to credit earlier tokens for downstream divergence, the authors derive the exact on-policy gradient of $Q_f(\theta) = \mathbb{E}_x \ell(\mathbb{E}_{a\sim\pi_\theta} r(x,a)) - \beta \mathbb{E}_x \mathbb{E}_{a\sim\pi_\theta} \sum_{i=1}^T f(u_i)$, where $u_i = \pi_{\rm ref}(a_i\mid s_i)/\pi_\theta(a_i\mid s_i)$. Differentiating this autoregressive expectation yields two components: the direct local derivative $-f'(u_i)u_i$ of the penalty at step $i$, and a score-function sum $\sum_{j=1}^T f(u_j)$ capturing how action $a_i$ alters future prefix distributions. Dropping past terms ($j < i$) via the score-function identity yields the causal regularization weight at token $i$:

$$\mathrm{reg}_i = \sum_{j \ge i} f(u_j) - f'(u_i)u_i = \sum_{j > i} f(u_j) + f(u_i) - f'(u_i)u_i$$

Specializing to reverse KL with $f(u) = -\log u$ (corresponding to the unbiased, signed $k_1$ log-ratio estimator $\delta_{i,j} = \log\frac{\pi_\theta(a_{i,j}\mid s_{i,j})}{\pi_{\rm ref}(a_{i,j}\mid s_{i,j})}$) eliminates the local derivative as an action-independent constant, leaving the reverse cumulative sum $\sum_{j=t}^{T_i} \delta_{i,j}$. The authors reinforce this derivation from an optimality perspective: under entropy-regularized RL, the optimal policy satisfies $r(x,a) - \beta\log\frac{\pi^*(a\mid x)}{\pi_{\rm ref}(a\mid x)} = C(x)$, which decomposes autoregressively so that the optimal process reward after prefix $a^{(t)}$ equals the outcome reward minus the sum of future log-ratios. Unlike the nonnegative $k_3$ estimator—whose cumulative sum acts purely as a one-sided penalty—the signed $k_1$ return-to-go distinguishes helpful from harmful local deviations.

**3. Decoupled Combination & Clipped Update: respecting gradient asymmetry with off-policy correction**

Because the reward term carries the $\ell'(p)$ gain while the regularizer term does not, the only insertion point consistent with the on-policy gradient is directly after group-normalized advantage construction. FRPO constructs the stop-gradient token-level advantage as:

$$\hat{A}_{i,t}^{\rm FRPO} = \operatorname{sg}\!\left(\hat{A}_i^{\rm GRPO} - \beta \sum_{j=t}^{T_i} m_{i,j}\delta_{i,j}\right)$$

where $m_{i,j}$ masks out prompt and padding tokens. Operationally, this requires roughly ten lines of code (a single reverse cumulative sum over already-computed token log-ratios) with zero extra forward passes and no critic network. Folding the future-KL correction into the advantage also delivers a practical off-policy benefit: the entire token weight is multiplied by the PPO importance ratio $\rho_{i,t} = \pi_\theta(a_{i,t}\mid s_{i,t}) / \pi_{\theta_{\rm old}}(a_{i,t}\mid s_{i,t})$ and clipped, giving the regularization signal the same first-order distribution correction as the reward advantage across mini-batch updates.

### Loss & Training
FRPO optimizes the standard clipped PPO surrogate with $\hat{A}_{i,t}^{\rm FRPO}$ and omits any separate additive loss-side KL term:

$$\mathcal{L}_{i,t}^{\rm PPO}(\theta) = \min\!\left(\rho_{i,t}\hat{A}_{i,t}^{\rm FRPO},\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}^{\rm FRPO}\right)$$

All experiments train Qwen3-1.7B-Base, Qwen3-4B-Base, and the MoE model Qwen3-30B-A3B-Base on a filtered ~12,000-problem subset of DAPO-Math-17k. Shared hyperparameters include learning rate `1e-6`, max prompt length `2048`, max response length `8192`, rollout temperature `1.0`, group size $G=5$, train batch size `256`, PPO mini-batch size `64`, and `1` PPO epoch (four sequential mini-batch updates per rollout batch). FRPO uses $\beta = 0.01$ across all model scales.

## Key Experimental Results

### Main Results
Evaluations span six mathematical reasoning benchmarks using 1,000-sample bootstrap pass@16 (%) mean and standard deviation (parentheses). Across all three model scales, `GRPO KL-reward` suffers training collapse:

| Model & Method | MATH500 | AIME24 | AIME25 | AMC23 | OlympiadBench | MinervaMath |
|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base | 69.65 (2.48) | 12.94 (2.87) | 7.15 (2.45) | 52.76 (4.01) | 38.80 (0.75) | 36.02 (1.16) |
| + GRPO (no KL) | 78.62 (2.01) | 25.82 (2.92) | 16.76 (2.72) | 69.73 (2.97) | 57.23 (0.58) | **48.60 (0.83)** |
| + GRPO KL-loss | 77.07 (1.68) | **27.15 (2.65)** | 18.33 (3.26) | **81.56 (3.23)** | 54.90 (0.56) | 46.36 (0.90) |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **85.30 (3.00)** | 27.00 (2.53) | **20.31 (3.73)** | 74.47 (3.00) | **59.13 (0.65)** | 47.15 (1.03) |
| Qwen3-4B-Base | 70.99 (1.08) | 21.08 (2.37) | 22.26 (3.17) | 71.39 (3.27) | 52.27 (0.68) | 46.98 (0.90) |
| + GRPO (no KL) | 86.15 (0.85) | 29.43 (2.87) | 34.16 (2.48) | 85.73 (2.67) | 64.28 (0.51) | 55.07 (0.79) |
| + GRPO KL-loss | 91.11 (1.36) | **46.53 (2.83)** | **50.89 (3.65)** | 90.10 (2.11) | **72.50 (0.48)** | **58.64 (0.87)** |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **92.93 (1.70)** | 41.09 (3.43) | 42.17 (4.03) | **92.41 (2.16)** | 72.23 (0.51) | 58.56 (0.76) |
| Qwen3-30B-A3B-Base | 87.77 (2.08) | 35.31 (3.38) | 21.04 (2.39) | 76.67 (2.44) | 61.36 (0.76) | 51.68 (0.95) |
| + GRPO (no KL) | 91.63 (0.87) | 53.06 (2.99) | 27.45 (2.30) | 91.44 (1.31) | 66.33 (0.49) | 57.46 (0.68) |
| + GRPO KL-loss | 90.23 (1.17) | 51.25 (4.52) | 22.04 (3.05) | 89.06 (2.57) | 62.86 (0.49) | 55.51 (0.70) |
| + GRPO KL-reward | collapse | / | / | / | / | / |
| + **FRPO (Ours)** | **96.07 (1.54)** | **63.88 (3.86)** | **45.23 (3.41)** | **94.25 (1.35)** | **77.71 (0.47)** | **58.65 (0.71)** |

On mean@16 (%) accuracy, FRPO also leads across the board on Qwen3-30B-A3B-Base (MATH500 88.13% vs. 87.10% for no-KL and 84.83% for KL-loss; AIME24 32.08% vs. 24.17%; AIME25 24.17% vs. 17.71%; OlympiadBench 58.32% vs. 51.00%).

### Ablation Study
On Qwen3-1.7B-Base, the authors compare forward vs. reverse KL and test whether subtracting a naive remaining-length baseline $b_i = (T-i)\cdot\overline{\mathbb{D}_{\rm KL}}$ helps the nonnegative $k_3$ estimator (pass@16 %):

| Config | MATH500 | AIME24 | AIME25 | AMC23 | OlympiadBench | MinervaMath |
|---|---|---|---|---|---|---|
| Forward $k_3$ with baseline | 75.21 (2.37) | 20.68 (2.39) | 10.45 (2.52) | 72.66 (2.95) | 52.50 (0.60) | 46.86 (0.90) |
| Forward $k_3$ without baseline | 75.62 (2.55) | 22.32 (3.22) | 18.94 (3.31) | 70.55 (2.84) | 53.05 (0.66) | 46.37 (0.98) |
| Reverse $k_3$ with baseline | 68.27 (0.75) | 20.63 (2.55) | 19.89 (2.89) | 76.36 (3.23) | 54.14 (0.60) | 47.82 (1.01) |
| Reverse $k_3$ without baseline | **84.82 (3.43)** | **32.23 (4.29)** | 11.76 (1.91) | **79.16 (3.83)** | **58.57 (0.62)** | **48.02 (1.02)** |
| FRPO (Reverse $k_1$, default) | **85.30 (3.00)** | 27.00 (2.53) | **20.31 (3.73)** | 74.47 (3.00) | **59.13 (0.65)** | 47.15 (1.03) |

### Key Findings
- **Strongest gains on the large MoE model**: On Qwen3-30B-A3B-Base, FRPO sweeps all six benchmarks, surpassing the best baseline by +10.82% on AIME24, +17.78% on AIME25, and +11.38% on OlympiadBench. Training dynamics show higher final entropy and lower PPO-KL drift, suggesting that FRPO elicits latent long-CoT patterns from capable base models while stabilizing MoE updates.
- **Empirical confirmation of KL-in-reward collapse**: Placing reverse KL into rewards prior to GRPO normalization (`GRPO KL-reward`) collapses across all three model sizes, matching Proposition 3.2. Additional comparisons against KL-in-reward with GAE on Qwen3-30B-A3B-Base further confirm the benefit of keeping GRPO's outcome normalization intact before adding future KL.
- **Reverse KL and signed $k_1$ outperform forward KL and $k_3$**: Forward KL is mode-covering and keeps entropy too high for math reasoning, while nonnegative $k_3$ produces a strictly one-sided cumulative penalty; subtracting a coarse batch-mean length baseline hurts MATH500 and AIME24, favoring signed reverse $k_1$ as the default.
- **Mixed results on smaller dense models**: While FRPO improves MATH500 (+6.68%) and OlympiadBench on Qwen3-1.7B-Base, it trails `GRPO KL-loss` on AIME24 and AIME25 for Qwen3-4B-Base (41.09% vs. 46.53% and 42.17% vs. 50.89%), indicating sensitivity to model capacity or the fixed $\beta=0.01$ setting.

## Highlights & Insights
- **Separating on-policy objective misspecification from off-policy distribution mismatch**: Prior KL analyses largely focused on stale-rollout importance correction or local estimator gradient bias; this paper cleanly shows that even when $\pi_{\theta_{\rm old}} = \pi_\theta$, differentiating a local loss-side KL omits the autoregressive score-function gradient over future tokens.
- **Pinpointing why GRPO breaks standard MaxEnt RL intuitions**: By identifying the implicit $\ell(p) = 2\arcsin\sqrt{p}$ utility induced by binary-reward group normalization, the authors prove why standard KL-in-reward shaping is structurally incompatible with GRPO and establish a general placement rule for any token-level regularizer under non-linear group utilities.
- **Minimal code footprint with dual benefits**: Adding roughly ten lines of code (a reverse cumulative sum folded into the advantage) simultaneously provides critic-free process-level credit assignment and brings the regularization term under PPO's importance-ratio clipping; the same pattern transfers directly to other verifiable RL domains (code, tool use, formal proofs) and alternative $f$-divergences.

## Limitations & Future Work
- **Narrow model family and hyperparameter coverage**: As noted by the authors, compute constraints restricted experiments to three Qwen3 base models and a single math dataset (DAPO-Math-17k) with a single fixed $\beta=0.01$, leaving the AIME regression on Qwen3-4B-Base and broader cross-architecture generalization underexplored.
- **Unaddressed cumulative variance and training-inference mismatch**: Accumulating signed $k_1$ log-ratios over 8K+ token reasoning traces can introduce high variance, yet the naive length-scaled baseline failed to improve performance; more accurate state-dependent baselines and interactions with training-inference numerical mismatch (e.g., FP16/BF16 engine discrepancies) remain open questions.
- **Small group size and single-domain scope**: All runs use a small group size ($G=5$) and a single PPO epoch; evaluating FRPO under larger groups, multi-epoch off-policy updates, and non-math reasoning tasks is left for future work.

## Related Work & Insights
- **vs DeepSeekMath / Classical GRPO (Shao et al., 2024)**: Classical GRPO attaches a local $k_3$ KL penalty to the loss, missing the causal future-KL return-to-go and leaving the penalty outside PPO's importance ratio $\rho_{i,t}$; FRPO moves a reverse-accumulated $k_1$ correction into the advantage to restore token-level credit assignment while remaining critic-free.
- **vs REINFORCE-Ada (Xiong et al., 2025b)**: REINFORCE-Ada similarly notes the implicit $\ell(p)=2\arcsin\sqrt{p}$ objective of standardized binary rewards for adaptive sampling; this work extends that observation to KL regularization, proving reward-KL non-fuseability under non-affine $\ell$.
- **vs KL-Regularized Policy Gradient Analyses (Zhang et al., 2025b) & verl $k_3^+$**: Those works focus on off-policy staleness and reconciling value-unbiased vs. gradient-unbiased local KL estimators; FRPO addresses an orthogonal axis by showing that even an unbiased local gradient misses the future-state score-function terms of the trajectory objective.
- **vs PPO + KL-in-reward + GAE (Ouyang et al., 2022; Sheng et al., 2024)**: Under a linear reward objective with a learned critic, folding KL into token rewards and propagating via GAE captures future KL costs naturally; FRPO achieves process-level KL credit assignment in critic-free GRPO without distorting non-linear group normalization.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies GRPO's non-linear arcsin utility with autoregressive $f$-divergence policy gradients to explain KL-in-reward collapse and derive the missing future-KL term.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers three dense/MoE scales across six math benchmarks with useful ablations, but is limited to Qwen3 with a single $\beta$ and shows an unexplained AIME dip on 4B.
- Writing Quality: ⭐⭐⭐⭐☆ Rigorous derivations and clear alignment between theoretical propositions and empirical failure modes, though several training-curve comparisons lack tabular summaries in the main text.
- Value: ⭐⭐⭐⭐☆ A ~10-line drop-in upgrade for GRPO trainers that delivers substantial stability and pass@k gains on large MoE reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning](../../ICLR2026/llm_reasoning/on_the_design_of_kl-regularized_policy_gradient_algorithms_for_llm_reasoning.md)
- [\[NeurIPS 2026\] Credit Assignment with Resets in Language Model Reasoning](../../NeurIPS2026/llm_reasoning/credit_assignment_with_resets_in_language_model_reasoning.md)
- [\[NeurIPS 2025\] Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models](../../NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_.md)
- [\[NeurIPS 2025\] Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning](../../NeurIPS2025/llm_reasoning/stop_summation_minform_credit_assignment_is_all_process_rewa.md)
- [\[ICLR 2026\] InT: Self-Proposed Interventions Enable Credit Assignment in LLM Reasoning](../../ICLR2026/llm_reasoning/int_self-proposed_interventions_enable_credit_assignment_in_llm_reasoning.md)

</div>

<!-- RELATED:END -->
