---
title: >-
  [Paper Note] D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Efficiency][Speculative Decoding] Derives closed-form dynamic position weights for parallel block speculative drafting from an accepted-length surrogate, improving speedup and emitted length with 2.3% training overhead.
tags:
  - NeurIPS 2026
  - LLM Efficiency
  - Speculative Decoding
  - Parallel Drafting
  - Block Diffusion
date: 2026-10-29
content_hash: 11207a3932349cec
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/) for clean math rendering, diagrams, and cross-venue search.

# D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18810](https://arxiv.org/abs/2605.18810)  
**Code**: [https://github.com/Lucas-TY/D-PACE](https://github.com/Lucas-TY/D-PACE)  
**Area**: LLM Efficiency  
**Keywords**: speculative decoding, parallel drafting, dynamic position-aware cross-entropy, expected accepted length, inference acceleration  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/)  

## TL;DR
Addressing the failure of fixed position-decay schedules in block-diffusion parallel drafters to match dynamic acceptance bottlenecks during training, D-PACE derives closed-form position weights by differentiating a smooth surrogate of expected accepted draft length, boosting wall-clock speedup and emitted length across multiple models with only 2.3% training overhead and zero inference modifications.

## Background & Motivation
Autoregressive decoding is the primary latency bottleneck in large language model (LLM) serving, where memory bandwidth limits and low compute intensity leave modern GPUs severely underutilized, especially when generating long chains of thought. To break this sequential constraint, speculative decoding utilizes a compact draft model to propose multiple candidate tokens that a larger target model verifies in parallel within a single forward pass. However, standard autoregressive drafters with tree decoding (e.g., EAGLE) still rely on step-by-step sequential token generation during drafting, limiting practical draft depth under strict latency budgets. Recent parallel single-sequence drafters inspired by block diffusion (e.g., DFlash) overcome this latency bottleneck by predicting an entire block of $B$ draft tokens in a single forward pass, unlocking deeper and more expressive draft architectures.

Nevertheless, verification of parallel draft blocks remains strictly prefix-dependent: an error at an early position immediately rejects all subsequent draft tokens in the block. Existing parallel drafting objectives rely on static position-dependent weighting heuristics, such as head-dependent loss weights in Medusa or fixed exponential decay schedules across block positions in DFlash. These rigid schedules fundamentally misallocate learning signals: when early positions are already mastered and accurate, downstream positions become the true acceptance bottleneck yet receive diminished gradients under static decay; conversely, when early tokens fail, assigning supervision to subsequent positions cannot yield realized accepted length at inference time.

To resolve this core tension, the training loss must align each position's weight with its marginal contribution to the expected accepted block length. **Core idea: by employing the cumulative prefix product of draft confidences as a smooth differentiable surrogate for expected accepted length, differentiating this proxy yields closed-form dynamic position weights that, combined with asymmetric smoothing, establish the dynamic position-aware cross-entropy loss D-PACE without altering drafter architecture or inference pipelines.**

## Method

### Overall Architecture
Given a context, the DFlash drafter predicts all $B$ positions in one forward pass. During training, the probability of the target-selected token is read from the output distribution at each position. D-PACE derives position weights from an **accepted-length surrogate**, then trains with **dynamically weighted cross-entropy**: one branch smooths the probabilities to compute weights, while the other uses the raw probabilities for cross-entropy. The dashed edges show the derivation, not an extra gradient computation during training. At inference time, DFlash still drafts in parallel and the target model verifies the contiguous prefix; no weights are computed.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context → drafter<br/>One forward pass for the block"] --> B["Read draft confidence at each position<br/>Labels: target-selected tokens"]
    B -.-> C["Accepted-length surrogate<br/>Sum prefix products across lengths"]
    C -.->|Derive weight formula| W["Dynamically weighted cross-entropy<br/>Smooth → prefix products → suffix sums"]
    B --> W
    B --> E["Raw confidence → per-position cross-entropy"]
    W -->|Stop gradients through weights| F["Weighted sum → update drafter"]
    E --> F
```

### Key Designs

**1. Accepted-length surrogate: each prefix that passes verification contributes one more token**

Let $X$ be the number of draft tokens actually accepted in one round. Accepting at least $k$ tokens requires the first $k$ positions to pass. If $a_i$ is the conditional acceptance rate at position $i$ given that the first $i-1$ positions passed, then $\Pr(X\ge k)=\prod_{i=1}^k a_i$. Summing these tail probabilities gives $\mathbb E[X]$, without assuming independent acceptance events.

Training does not verify each block to estimate $a_i$. Instead, the paper uses $q_i=q_\psi(z_i^*\mid\text{prefix})$, the probability the drafter assigns to the target-selected token $z_i^*$, and approximates the expectation with $\tilde S=\sum_{k=1}^B\prod_{i=1}^k q_i$ (§3.1). An individual $q_i$ is not the true acceptance rate; the evidence is a correlation between the block-level surrogate and observed emitted length, not per-position calibration.

**2. Dynamically weighted cross-entropy: smooth prefix contributions while keeping the original token supervision**

The confidence at position $j$ appears only in prefix products of length at least $j$. When differentiating with respect to $\log q_j$, each product containing it contributes unchanged, giving the gradient coefficient $w_j=\sum_{m=j}^B\prod_{i=1}^m q_i=(\prod_{i=1}^j q_i)f_j$ (§3.2). The first factor measures confidence in acceptance through position $j$, inclusive. The continuation value $f_j$ counts one token for position $j$ itself, then adds the surrogate probabilities of accepting consecutive runs starting at $j+1$. As early positions become more reliable, later positions can gain relative weight. Within a block, the weights are still nonincreasing with position; the largest weight does not move to a later slot.

Multiplying low probabilities can leave later positions with very small weights. Algorithm 1 interpolates each probability toward 1 only in the weight branch, $\tilde q_i=(1-\alpha)q_i+\alpha$, then computes prefix products $P_m=\prod_{i=1}^m\tilde q_i$ in a forward scan and suffix sums in reverse. The prefix product is at least $\alpha^m$. This mitigates the effect of multiplying small probabilities, but the bound still decays with position for $\alpha<1$. The cross-entropy branch keeps the raw $q_j$ and treats the weights recomputed at each step as constants:

$$
\mathcal L_{\text{D-PACE}}=\sum_{j=1}^B\operatorname{sg}\left(\sum_{m=j}^B P_m\right)(-\log q_j).
$$

Here $\operatorname{sg}$ denotes stop-gradient. Back-propagation scales the original cross-entropy gradients at each position rather than differentiating through the weights. With smoothing, the update is no longer equivalent to directly optimizing the unsmoothed $-\tilde S$. Once the target-generated training tokens are available, computing the weights takes no extra target-model forward pass.

### Loss & Training
The default smoothing coefficient is $\alpha=0.5$, and the main comparisons use epoch-6 checkpoints. In each paired experiment, only the training objective changes; the drafter, data, and decoding settings for that configuration stay fixed. The DFlash baseline uses fixed within-block exponential decay (§4.1, Appendix C).

## Key Experimental Results

### Main Results
Experiments were conducted using the SpecForge framework on Qwen3-4B (3L and 5L draft layers, block size $B=16$), Qwen3-8B (3L, $B=16$), and Llama-3.1-8B-Instruct (3L, $B=10$). Evaluations span six benchmarks: Math (GSM8K, MATH-500), Code (HumanEval, MBPP), and Chat (MT-Bench, Alpaca). The excerpt from Table 1 covers epoch 6 for Qwen3-4B under greedy decoding ($T=0$) and sampling ($T=1$). SR is wall-clock speedup over autoregressive decoding, and $\tau$ is the average number of tokens emitted per round. The reported emitted length $\tau$ should not be confused with $X$, which counts only accepted draft tokens.

| Depth / Temp | Method | GSM8K (SR / $\tau$) | MATH-500 (SR / $\tau$) | HumanEval (SR / $\tau$) | MBPP (SR / $\tau$) | MT-Bench (SR / $\tau$) | Alpaca (SR / $\tau$) | Avg. (SR / $\tau$) |
|---|---|---|---|---|---|---|---|---|
| **3L / T=0** | DFlash (decayed-CE) | 3.40 / 4.57 | 3.86 / 5.44 | 3.38 / 4.66 | 3.20 / 4.31 | 2.03 / 3.22 | 1.72 / 2.41 | 2.93 / 4.10 |
| | Top-3 prefix mask | 3.29 / 4.44 | 3.67 / 5.19 | 3.22 / 4.43 | 3.06 / 4.13 | 1.95 / 3.11 | 1.62 / 2.29 | 2.80 / 3.93 |
| | Accept-rate (direct opt) | 0.76 / 1.01 | 0.75 / 1.01 | 0.77 / 1.03 | 0.79 / 1.03 | 0.76 / 1.04 | 0.79 / 1.04 | 0.77 / 1.03 |
| | **D-PACE (Ours)** | **3.75 / 5.09** | **4.32 / 6.12** | **3.71 / 5.12** | **3.47 / 4.68** | **2.16 / 3.54** | **1.79 / 2.54** | **3.20 / 4.52** |
| **5L / T=0** | DFlash (decayed-CE) | 3.52 / 4.98 | 3.96 / 5.85 | 3.45 / 4.98 | 3.24 / 4.56 | 2.01 / 3.43 | 1.68 / 2.49 | 2.98 / 4.38 |
| | **D-PACE (Ours)** | **3.91 / 5.54** | **4.47 / 6.61** | **3.81 / 5.54** | **3.53 / 4.99** | **2.18 / 3.79** | **1.73 / 2.61** | **3.27 / 4.85** |
| **3L / T=1** | DFlash (decayed-CE) | 3.23 / 4.37 | 3.41 / 4.91 | 3.16 / 4.37 | 3.04 / 4.11 | 1.93 / 3.05 | 1.67 / 2.32 | 2.74 / 3.86 |
| | **D-PACE (Ours)** | **3.54 / 4.79** | **3.70 / 5.41** | **3.48 / 4.83** | **3.26 / 4.38** | **2.04 / 3.30** | **1.73 / 2.45** | **2.96 / 4.19** |
| **5L / T=1** | DFlash (decayed-CE) | 3.32 / 4.71 | 3.43 / 5.22 | 3.25 / 4.71 | 3.08 / 4.32 | 1.92 / 3.23 | 1.62 / 2.39 | 2.77 / 4.10 |
| | **D-PACE (Ours)** | **3.72 / 5.31** | **3.80 / 5.73** | **3.58 / 5.19** | **3.33 / 4.73** | **2.03 / 3.49** | **1.71 / 2.56** | **3.03 / 4.50** |

Table 2 trains a separate 3-layer drafter on responses generated by each additional target and evaluates only at $T=0$. It does not transfer a single drafter checkpoint between targets. Relative to the corresponding DFlash baselines, for Llama-3.1-8B, average emitted length $\tau$ increases by +12.5% (GSM8K SR improves from 2.21 to 2.52; MATH-500 SR from 2.17 to 2.47); for Qwen3-8B, average $\tau$ rises by +12.8% (GSM8K SR improves from 2.85 to 3.25; MATH-500 SR from 2.64 to 3.04).

### Ablation Study
To isolate the impact of prefix cumulative confidence versus suffix continuation value, the authors evaluated component variants on MATH-500 across training epochs with 3L drafters.

| Ablation Config | Epoch 1 ($\tau$) | Epoch 3 ($\tau$) | Epoch 6 ($\tau$) | Epoch 9 ($\tau$) | Note |
|---|---|---|---|---|---|
| DFlash baseline (decayed-CE) | 4.27 | 5.01 | 5.44 | 5.48 | Static exponential position decay |
| continuation-only ($\bar{w}_j = \tilde{f}_j$) | 4.20 | 5.10 | 5.60 | 5.58 | Considers future value but ignores prefix reachability |
| cumulative-only ($\bar{w}_j = \prod_{i \le j} \tilde{q}_i$) | 4.75 | 5.62 | 6.00 | 6.04 | Models prefix validity; provides dominant dynamic gain |
| **Full D-PACE** | **4.76** | **5.63** | **6.12** | **6.13** | Dynamically couples prefix reachability and continuation value |

In Table 5, the six-benchmark average $\tau$ at epoch 6 for Qwen3-4B (3L, $B=16$) is 1.02, 4.51, 4.52, 4.47, and 4.32 at $\alpha=0,0.3,0.5,0.7,0.9$, respectively, versus 4.10 for DFlash. Without smoothing, the signal is weak. Too much smoothing pushes probabilities toward 1 and makes the weights less example-dependent, not more uniform across positions: at $\alpha=1$, the weight is $B-j+1$. The default of 0.5 is not best in every setting: Table 5 gives slightly higher mean $\tau$ at 0.3 for Qwen3-4B ($B=8$) and Llama-3.1-8B ($B=10$).

### Key Findings
- **Prefix confidence accounts for most of the gain**: On MATH-500 at epoch 6 (Table 3), cumulative-only raises $\tau$ from 5.44 to 6.00, while continuation-only reaches 5.60. Adding continuation value brings the full loss to 6.12. This is the split observed in that configuration.
- **The evidence for the surrogate is block-level, not per-position calibration**: For 3L DFlash on 128 MATH-500 prompts, the Spearman correlation with per-block emitted length is 0.84 for the accepted-length surrogate and 0.79 for the plain sum of position confidences (Figure 1, Appendix A). Keeping weighted cross-entropy but using the target model's probability of the same token to compute weights gives average SR / $\tau$ of 3.01 / 4.25, below the 3.20 / 4.52 obtained with draft probabilities (Table 6).
- **Direct optimization of the unsmoothed surrogate performs poorly**: In the 3L, $T=0$ setting of Table 1, Accept-rate averages $\tau=1.03$ and SR of 0.77, slower than autoregressive decoding without speculation. D-PACE without smoothing but with stop-gradient and cross-entropy also reaches only 1.02 (Table 5), so the failure cannot be attributed to the absence of stop-gradient alone.
- **The block-size trend is specific to the tested settings**: With separate training for each block size, the 3L Qwen3-4B drafter gains +4.2%, +7.1%, and +9.2% in average SR over the matching DFlash baseline at $B=8,12,16$, respectively (Table 4).
- **Training and inference timing are separate measurements**: On one H200, the mean training step for the 3L, $B=16$ configuration rises from 173 ms to 177 ms (+2.3%, Table 7). The inference SR in Table 1 was measured on an L40S.

## Highlights & Insights
- **Parallel prediction does not make position contributions additive**: The drafter can predict all positions at once, but only a contiguous prefix is useful at verification. This helps explain why summing prefix products is more informative than summing individual confidences.
- **The training objective changes; the inference procedure does not**: Paired experiments keep the drafter architecture and verification procedure fixed, so the inference engine does not have to implement dynamic weighting. The measured overhead is incurred during training.

## Limitations & Future Work
- **Evaluation covers lossless, single-trajectory parallel drafting**: The chain rule for actual acceptance events does not require independence. What does not carry over directly is using parallel confidences under a fixed prefix in place of conditional acceptance rates. Autoregressive draft states depend on previously generated tokens, and tree drafters have multiple candidate paths (§7).
- **The proxy is not a calibrated acceptance probability**: Draft confidence in a target token may be less representative of realized acceptance early in training, a gap the paper does not evaluate separately.
- **Soft-label distillation remains untested**: Appendix E derives the KL-distillation variant D-PAKL but does not report experimental results for it.

## Related Work & Insights
- **vs DFlash**: DFlash uses fixed within-block exponential decay $\exp(-(j-1)/\gamma)$; D-PACE recomputes weights from current draft confidences and retains the original architecture and decoding procedure.
- **vs GRIFFIN**: The paper borrows the Top-$K$ prefix mask (with $K=3$) as a baseline, not the full method. If any earlier target token falls outside the drafter's top three, the loss at the current position is zero. D-PACE uses continuous weights without back-propagating through them.
- **vs Accept-rate direct optimization**: The baseline directly maximizes the unsmoothed accepted-length surrogate. D-PACE instead uses smoothed coefficients derived from the surrogate to weight cross-entropy; the surrogate itself is not the training loss.

## Rating
- Novelty: ⭐⭐⭐⭐ [Rigorous mathematical derivation of position weights from an expected accepted length surrogate for parallel speculative drafting]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across two draft depths, two temperatures, three target models, and six benchmarks with deep ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, elegant formulation, and well-structured exposition throughout]
- Value: ⭐⭐⭐⭐⭐ [Provides immediate 8%–12% speedup gains for diffusion-based drafters with negligible 2.3% training overhead and zero inference modifications]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SpecBlock: Block-Iterative Speculative Decoding with Dynamic Tree Drafting](https://en.papernotes.org/NeurIPS2026/llm_efficiency/specblock_block-iterative_speculative_decoding_with_dynamic_tree_drafting/)
- [\[NeurIPS 2026\] RheoSampling: Resolving the One-Hot Dilemma in Stochastic Dynamic-Tree Speculative Decoding](https://en.papernotes.org/NeurIPS2026/llm_efficiency/rheosampling_resolving_the_one-hot_dilemma_in_stochastic_dynamic-tree_speculativ/)
- [\[NeurIPS 2026\] Verification-Aware Training for Speculative Decoding](verification-aware_training_for_speculative_decoding.md)
- [\[ICLR 2026\] SpecBranch: Speculative Decoding via Hybrid Drafting and Rollback-Aware Branch Parallelism](../../ICLR2026/llm_efficiency/specbranch_speculative_decoding_via_hybrid_drafting_and_rollback-aware_branch_pa.md)
- [\[NeurIPS 2026\] TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](talon_confidence-aware_speculative_decoding_with_adaptive_token_trees.md)

</div>

<!-- RELATED:END -->
