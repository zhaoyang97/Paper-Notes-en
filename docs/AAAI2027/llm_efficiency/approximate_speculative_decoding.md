---
title: >-
  [Paper Note] Approximate Speculative Decoding
description: >-
  A budgeted greedy verifier reuses scored draft suffixes and improves fixed-workload throughput by 7.78% on average across seven Qwen3-14B tasks.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Speculative Decoding
  - Greedy Verification
  - Suffix Reuse
content_hash: 4cb0c2ae014c6214
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/approximate_speculative_decoding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/approximate_speculative_decoding/) for clean math rendering, diagrams, and cross-venue search.

# Approximate Speculative Decoding

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2608.03447](https://arxiv.org/abs/2608.03447)  
**Code**: [https://github.com/Kissmetothemoon/ASD](https://github.com/Kissmetothemoon/ASD)  
**Area**: LLM Efficiency  
**Keywords**: speculative decoding, greedy verification, suffix reuse, inference efficiency  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/approximate_speculative_decoding/](https://en.papernotes.org/AAAI2027/llm_efficiency/approximate_speculative_decoding/)  

## TL;DR

Approximate Speculative Decoding (ASD) admits a few low-cost draft mismatches during greedy verification, reuses matching suffix tokens from the same target forward pass, and improves throughput by an average of 7.78% across seven fixed-workload tests on Qwen3-14B.

## Background & Motivation

Speculative decoding uses a draft model to propose a block of tokens and a larger target model to score them in parallel, spreading the cost of a target pass across multiple output tokens. Strict greedy verification switches to the target's preferred token at the first token-ID mismatch and discards the rest of the draft. Even if the draft and target choices are nearly tied, the scores already computed for later positions cannot be reused directly: they are conditioned on a draft token that was never committed.

If the verifier instead makes that nearly tied token part of the actual history, the later scores no longer describe a hypothetical history. That opportunity comes at a cost. Future predictions depend on the new history, so a small local deviation can change the final answer. Resetting the allowance at every draft block would also let deviations accumulate round after round. The question is how to reuse work under explicit constraints and audit task quality separately, not how to pass off a lossy optimization as lossless.

**Core Idea**: Select the longest contiguous prefix subject to a request-level budget, charge only for committed mismatches, and reuse the greedy suffix supported by the realized prefix.

## Method

### Overall Architecture

The inputs are a committed history, a draft block, and the request ledger. A standard target forward pass scores the draft prefixes. The verifier applies local cost screening, budgeted prefix selection, and suffix reuse and commitment to produce the updated history, caches, and ledger for the next round. All stages run at inference time; there is no training stage.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["History and draft block<br/>Request ledger"] --> T["Parallel target scoring"]
    T --> L["Local cost screening"]
    L --> P["Budgeted prefix selection"]
    P --> C["Suffix reuse and commitment"]
    C --> O["Output tokens<br/>Updated caches and ledger"]
```

### Key Designs

**1. Local cost screening: Decide whether a mismatch is worth considering**

The target model is forced to score along the draft history. At position $i$, the target's preferred token $y_i^*$ and the draft token $x_i$ are compared under the same conditioning prefix; a mismatch is defined by token ID. Local regret $r_i=z_i(y_i^*)-z_i(x_i)$ is the logit difference, which also equals the conditional log-probability difference because the normalization term cancels. It measures how much less the target prefers the draft token, not the probability that the draft token is wrong.

Only mismatches are tested against $r_i/q_i\le g$, where $q_i=K-i+1$ counts the positions from the current token through the end of the block of length $K$. With equal regret, an earlier mismatch is more likely to pass because more scores are available for reuse. The remaining length is only a proxy and does not guarantee matches. The opportunity rate in Figure 3 is a separate offline diagnostic: the fraction of all mismatches whose regret is below or equal to a specified threshold and that are immediately followed by a specified number of consecutive greedy draft tokens. It is not the online gate.

**2. Budgeted prefix selection: Constrain local decisions across the request**

Let $d_i$ indicate a mismatch at position $i$. Let $C_t$ and $N_t$ be the sum of mismatch regrets and the mismatch count through position $t$, respectively. The request starts with total budget $B$, has already spent $s$, and allows at most $M$ exceptions per block. The verifier picks the longest prefix satisfying all three constraints:

$$
a=\max\left\{t\in\{0,\ldots,K\}: C_t\le B-s,\ N_t\le M,\ \forall i\le t\ \text{with }d_i=1,\ r_i/q_i\le g\right\}.
$$

The gate filters individually expensive mismatches, the cap controls their concentration within a block, and the ledger accounts for spending across rounds. The verifier cannot skip an infeasible position and pick a later token: the later score is still conditioned on the rejected draft token. The implementation uses prefix sums for the two cumulative quantities, creates a per-position Boolean mask, and uses a cumulative product to invalidate all positions after the first failure. With $B=0$, the verifier explicitly falls back to strict token-ID matching. Checking only summed regret could otherwise let a zero-cost mismatch through when logits tie but token IDs differ.

**3. Suffix reuse and commitment: Keep reused scores aligned with the actual history**

Once a mismatch is accepted, later target scores are conditioned on the actual generation prefix as long as commitment continues along the same contiguous draft. Later matches remain target-greedy on this new trajectory, require no second target forward pass, and add no regret. They are not necessarily greedy on the original strict trajectory. The ledger increases by only the committed prefix's cost $C_a$; uncommitted candidates are not charged.

If the prefix ends before the block does, the verifier commits the prefix and appends the next preferred target token as recovery. If the entire block passes, it appends the bonus token from the final row. Both caches advance only along the emitted sequence, and uncommitted draft state is discarded. The verifier reads the preferred token and two logits per position. Extra computation and temporary storage are $O(K)$, without a new vocabulary-sized matrix. Requests maintain separate ledgers and need no cross-request synchronization for this step.

### A Worked Example

Consider one round with illustrative numbers. A draft of length $K=4$ has a mismatch costing $0.6$ at position 1, matches at positions 2 and 3, and another mismatch costing $0.4$ at position 4. The request has $0.8$ left, with $M=2$ and $g=0.25$. The first mismatch has normalized cost $0.15$ and passes; positions 2 and 3 reuse the scores that have already been computed.

The fourth token fails the local gate and would also bring total spending to $1.0$, so the verifier commits the first three draft tokens and emits the target's preferred token at position 4 as recovery. It charges $0.6$, leaving $0.2$ for the next round. Strict verification would instead recover at position 1 and could not reuse the scores computed under this draft for positions 2 and 3.

## Key Experimental Results

### Main Results

These rows are selected from Table 1 for Qwen3-14B + DSpark-14B on a single NVIDIA L20 with vLLM and frozen $(B,g,M)=(8,0.25,2)$. The fixed-workload protocol equalizes output token counts and compares throughput in tokens/s with the mean of the two neighboring strict runs. The ± values are paired 95% Student-t interval half-widths. Quality is measured separately with natural end-of-sequence (EOS) decoding. Committed length averages the number of committed tokens per decoding round. Output divergence is the fraction of requests with different output hashes.

| Dataset | Throughput gain over strict | Committed length per round: strict → ASD | Natural-EOS accuracy: strict → ASD | Output divergence |
|---|---:|---:|---:|---:|
| GSM8K | +10.08% ± 0.50 | 4.42 → 4.91 | 95.00% → 94.84% | 93.5% |
| MATH-500 | +11.73% ± 0.38 | 5.35 → 6.02 | 82.20% → 80.60% | 99.6% |
| HumanEval | +6.90% ± 0.61 | 3.75 → 4.05 | 80.49% → 79.88% | 19.5% |
| MMLU | +4.41% ± 0.57 | 2.62 → 2.77 | 78.39% → 78.39% | 0.2% |
| Seven-task mean | +7.78% | 3.85 → 4.20 | Not applicable | Not applicable |

Across the seven Qwen3-14B + DSpark-14B tests, fixed-workload throughput rose by 7.78% on average, but this was not token-for-token lossless acceleration. The table shows only selected tasks and does not average accuracy with open-ended preferences. The paired natural-EOS accuracy test found no significant change ($p\ge0.27$), which does not establish equivalence. The paper's description of “two negative rows” also omits the small MBPP decline in Table 1.

### Ablation Study

This ledger ablation is reported in the main text. All three configurations retain the local gate and block cap; throughput is relative to each matched strict run. The ledgered result is the ablation reference, not the main result from Table 1.

| Config | GSM8K fixed-workload throughput gain | MATH-500 fixed-workload throughput gain | Note |
|---|---:|---:|---|
| Persistent request ledger | +6.48% | +10.19% | Accumulates regret across blocks |
| Unlimited request budget | +7.73% | +11.75% | No cap on accumulated request-level cost |
| Budget reset each block | +7.37% | +11.78% | A per-block bound does not constrain the full output |

The main text reports no detectable accuracy differences between these configurations. The budget primarily constrains longer outputs. With $B=8$, it was reached by 93%, 96%, and 97% of the longest third of MATH-500, MT-Bench, and Alpaca outputs, respectively; the shortest third did not approach it.

### Key Findings

- Frozen settings were not robust across model pairs. Llama-3.1-8B + EAGLE3 gained 15.26% throughput on GSM8K but lost 3.34 percentage points in accuracy ($p=0.006$). Per-pair retuning yielded a 5.30% throughput gain and a 1.29-point accuracy drop ($p=0.21$; Table 2).
- In the synchronized profiling in Figure 4, verifier logic added 0.083 and 0.045 ms per output token on Alpaca and GSM8K, respectively, while target verification took 1.479 and 1.509 ms less per output token. The saving comes from amortizing target verification across outputs, not from making individual target passes faster.
- DeepSeek-V4-Flash (284B) + DSpark accepted 10.08%–11.48% more draft tokens per proposal on the independent 1,000-item GSM8K-Confirm split, with an accuracy change of at most 0.30 percentage points. The FP4-to-FP8 compatibility path in Figure 5 adds quantization and dequantization work; this is not an end-to-end throughput measurement.

## Highlights & Insights

- Lossy decisions and cache correctness are separate. A lossy decision occurs when a mismatch passes; cache correctness requires that the scores match the committed history. This lets one exception unlock several matches at no further regret cost.
- Fixed-workload measurement prevents shorter outputs from being mistaken for faster decoding. Natural-EOS accuracy and output divergence answer different questions: how often does the output change, and does the task answer change too?
- A persistent ledger does not have to replace a per-token rule. Existing relaxed verifiers can assess separately how to qualify an exception and how much accumulated deviation to allow.

## Limitations & Future Work

- Summing local regret does not bound sequence distance between strict and approximate trajectories or guarantee preservation of meaning or answers. Workloads that cannot tolerate changed outputs should use the strict zero-budget fallback.
- The fixed budget is spent disproportionately in the first half of longer outputs. The paper discusses length-aware budgets, but allocation by position and task risk, and extensions beyond greedy decoding, remain open.
- This note covers only the cached arXiv v4 main text. The supplementary per-run records, full configurations, and detailed H20/SGLang throughput replication were not in the cache and could not be checked item by item.

## Related Work & Insights

- **vs Strict greedy verification and exact speculative sampling**: The former preserves the target's greedy token sequence, while the latter is designed to preserve the target sampling distribution. Nonzero-budget ASD promises neither; it uses measurable approximation to improve inference efficiency.
- **vs Fuzzy Speculative Decoding and MARS**: FSD gates on a difference between the draft and target distributions, while MARS uses candidate rank and a margin. ASD's request-level ledger can be combined with either local criterion, and the paper compares standalone and combined versions in the same engine.

## Rating

- Novelty: 4/5. Realized-prefix suffix reuse and request-level regret accounting form a clear verification policy.
- Experimental Thoroughness: 4/5. The paper covers multiple drafter families, paired quality audits, and ablations, but comparable throughput is not reported for the largest model.
- Writing Quality: 4/5. The algorithm and cache requirements are easy to reconcile, although some prose summaries are less precise than the tables.
- Value: 4/5. The method is an optional mode for existing greedy verifiers with no training or drafter changes.
