---
title: >-
  [Paper Note] QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction
description: >-
  [AAAI 2027][LLM Efficiency][KV cache] QUILL ranks cached pairs by the reconstructibility of their query-induced readouts and improves mean LongBench scores under a uniform 25% budget.
tags:
  - AAAI 2027
  - LLM Efficiency
  - KV cache
  - cache eviction
  - ridge leverage score
content_hash: 8b5420b57e1cf251
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/quill_query-induced_readout_leverage_for_long-context_cache_eviction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/quill_query-induced_readout_leverage_for_long-context_cache_eviction/) for clean math rendering, diagrams, and cross-venue search.

# QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.08713](https://arxiv.org/abs/2612.08713)  
**Code**: [https://github.com/nguyenngocbaocmt02/QUILL](https://github.com/nguyenngocbaocmt02/QUILL)  
**Area**: LLM Efficiency  
**Keywords**: KV cache, long context, cache eviction, ridge leverage score, random features  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/quill_query-induced_readout_leverage_for_long-context_cache_eviction/](https://en.papernotes.org/AAAI2027/llm_efficiency/quill_query-induced_readout_leverage_for_long-context_cache_eviction/)  

## TL;DR

QUILL measures how hard it is to replace each KV pair's query-induced readout and approximates its ridge leverage with random features, raising the cross-model LongBench mean from the best eviction baseline's 38.74 to 41.18 under a uniform 25% head budget.

## Background & Motivation

Autoregressive decoding uses a KV cache to avoid recomputing prior tokens, but storing and reading that history becomes more expensive as the context grows. Evicting pairs under a budget caps the persistent cache, provided it does not discard evidence needed by later questions. TOVA ranks pairs using recently observed attention. KeyDiff avoids collecting attention matrices and instead retains keys that point away from the centroid. CapKV adjusts scores with query-dependent weights, but the vectors whose reconstructibility it measures are still values.

The informative channel need not be the same across models. The authors build a surrogate label from how summary queries attend back to a source passage, discounting tokens that receive a little attention from nearly every query. They compare single-channel probes using top-25% overlap and Spearman correlation. Results across seven models and five families do not support fixing one channel in advance. This is a diagnostic proxy, not a causal label showing that removing a token necessarily hurts the answer.

**Core Idea: instead of asking how unusual a key or value is on its own, ask whether the rest of the pool can reconstruct the readout that the pair offers to likely queries.**

## Method

### Overall Architecture

QUILL operates at chunk boundaries during both prefill and decoding: within a chunk, attention runs over the persistent cache and the causal prefix of the current chunk; at the boundary, old and new pairs form the candidate pool. Query covariance estimation defines the metric for comparing keys, surrogate readout geometry defines pair similarity, and random-feature leverage scoring selects the pairs retained for the next chunk. The method neither modifies model parameters nor requires materialized attention probabilities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Chunk queries and candidate KV pairs"] --> B["Query covariance estimation"]
    B --> C["Surrogate readout geometry"]
    C --> D["Random-feature<br/>leverage scoring"]
    D --> E["Retained top-B KV pairs"]
```

The middle stages show how query statistics shape the score, not that the implementation explicitly forms the full candidate Gram matrix. A new token can still attend to earlier tokens in its own chunk. With persistent budget $B$ and chunk size $C$, the pool size $N$ can reach $B+C$ before eviction, so $B$ is not a bound on total peak memory.

### Key Designs

**1. Query covariance estimation: compare keys in coordinates aligned to future positions**

At a chunk boundary, the scorer has queries from the current chunk but cannot see the queries the model will actually produce later. Using them directly is not neutral: rotary position embeddings (RoPE) have already rotated each query according to its current position. The estimator undoes that rotation, then applies the average rotation matrix for the next 512 positions to obtain samples oriented toward upcoming positions.

With grouped-query attention, one KV head can serve several query heads. The estimator pools samples from those heads and computes the centered covariance $\Lambda_q$ for that KV head. It does not predict the next query; it determines which directions of key variation distinguish readouts. If the meaning of future queries shifts, correcting for position does not guarantee that the covariance still applies.

**2. Surrogate readout geometry: compare when a pair is read and what it returns**

For pair $i$, let $w_i(q)=\exp(q^\top k_i/\sqrt d)$, where $d$ is the head dimension. Its true contribution is $G_i^Z(q)=w_i(q)v_i/Z(q)$; the normalizer $Z(q)$ depends on which entries are in the cache when the pair is read, which is not yet known at eviction time. Dropping the denominator outright would let the magnitude of the exponential weight dominate similarity. The authors instead use $G_i(q)=w_i(q)v_i/\lVert w_i\rVert_{L^2(P_Q)}$. Its norm equals the value norm and attains an upper bound on the true readout norm, without making the two readouts identical.

Under a Gaussian query model, QUILL writes surrogate readout similarity as a value inner product times a key kernel weighted by query covariance. The normalized weight functions can be compared under the query distribution. Evaluating the Gaussian exponential moments cancels the mean term and yields the Gram matrix in Proposition 5.2:

$$
H_{ij}=(v_i^\top v_j)\exp\!\left(-\frac{(k_i-k_j)^\top\Lambda_q(k_i-k_j)}{2d}\right).
$$

Identical values do not imply redundant functions: if two keys are addressed by different queries, the key kernel can separate their readouts. Conversely, if the keys barely differ along the query directions that matter, the kernel factor approaches one and comparison depends mostly on the values. The multiplication happens in each pairwise comparison; it is not a post hoc sum of separate scalar rankings.

**3. Random-feature leverage scoring: identify hard-to-replace pairs with one small factorization**

The paper defines reconstructibility by leave-one-out ridge regression: fit one readout as a linear combination of the others while penalizing the squared coefficient norm. Lemma 5.3 shows that the optimal objective orders the pairs identically to the exact ridge leverage score $s_i=[H(H+\lambda I_N)^{-1}]_{ii}$. This avoids a separate regression for each pair, but direct factorization of the $N$-dimensional matrix is still cubic.

The exact kernel can be viewed as an inner product of tensor products between value vectors and key features. The implementation multiplies a random Fourier cosine feature of the key by an independent Rademacher projection of the value. Each coordinate uses a random frequency drawn from a zero-mean Gaussian with covariance $\Lambda_q/d$ and an independent uniform phase. The feature inner products recover $H$ in expectation, but the resulting scores need not be unbiased after matrix inversion.

$$
\widehat s_i=\zeta_i^\top(ZZ^\top+\lambda I_D)^{-1}\zeta_i,\qquad Z=[\zeta_1,\ldots,\zeta_N].
$$

The scorer retains the original KV pairs with the top $B$ scores. Here $D$ is the random-feature dimension; the implementation performs a single Cholesky factorization of the $D$-dimensional regularized matrix. The paper counts $O(ND^2+D^3)$ for building that matrix and evaluating the scores, linear in pool size at fixed $D$. Experiments use $D=256$, a ridge equal to $0.05$ times the mean diagonal of the approximate Gram matrix, a fixed random seed, and default chunk size $C=2048$.

### A Worked Example

The simplified setting in Appendix A.9 shows why keeping two copies of a value can be worthwhile. Suppose two pairs have identical values with squared norm $1$, their readouts are orthogonal to the rest of the pool, and the ridge is $\lambda=1$. If they also have identical keys, each exact score is $1/3$. If the key kernel between them tends to zero, each score tends to $1/2$. These numbers instantiate Proposition A.7; they are not measurements.

In the first case, keeping the second pair does not expand the span of retained readouts. In the second, the two pairs return the same value to different queries, a distinction that values alone cannot provide. Whether both survive still depends on the budget threshold and how the rest of the pool scores.

## Key Experimental Results

### Main Results

Selected results from Table 1 and Sections 7.2–7.4. LongBench macro-averages 16 tasks; RULER macro-averages 13 subtasks. Uniform budgets and AdaKV head reallocation are different settings. AIME-25 instead uses an absolute token budget, which should not be equated with the percentages.

| Benchmark and setting | Budget | QUILL | Comparison |
|---|---:|---:|---|
| LongBench, three-model mean, uniform | 25% | 41.18 | Best eviction baseline CapKV 38.74; full cache 44.02 |
| LongBench, three-model mean, uniform | 50% | 43.69 | CapKV 42.59; full cache 44.02 |
| RULER, mean across models and lengths, uniform | 25% | 74.5 | Best eviction baseline 69.5 |
| RULER, mean across models and lengths, uniform | 50% | 83.6 | Best eviction baseline 79.8 |
| RULER, 64K, AdaKV | 50% | 78.4 | Full cache 78.3 |
| AIME-25, Qwen3-4B, Mean@4 | 4096 | 45.0 | Full cache 41.7 |
| AIME-25, Phi-4-mini-reasoning, Mean@4 | 4096 | 25.8 | ManifoldKV 21.7; 0.9 points below full cache |

Under a uniform 25% LongBench budget, QUILL's cross-model mean is 41.18, ahead of the best eviction baseline, CapKV at 38.74. On Llama-3.2-3B alone, QUILL scores 35.52 under the same budget, slightly below KeyDiff at 35.53. Leading on average does not imply leading in every setting. RULER with AdaKV retains 96.4% of mean full-cache accuracy at 25% retention, versus 84.7% under uniform budgets.

### Ablation Study

Selected results from Appendix Tables 5, 6, and 8. The backbone is Qwen3-4B under the paper's 25% ablation setting; LongBench-lite uses eight tasks at 32K and RULER uses 16K. The AIME values come from the covariance ablation, not the absolute-budget comparison above. A dash means the cited tables do not report the corresponding entry.

| Config | LongBench-lite | RULER | AIME-25 Mean@4 |
|---|---:|---:|---:|
| Default: second-moment normalization, $D=256$, full covariance | 48.05 | 75.04 | 45.00 |
| No readout normalization | 41.01 | 46.20 | — |
| Additional unit normalization of value vectors | 39.97 | 68.96 | — |
| $D=16$ | 44.75 | 63.62 | — |
| Exact $H$ | 48.52 | 74.89 | — |
| Identity covariance | 47.62 | 75.06 | 34.16 |
| Isotropic covariance | 47.92 | 75.09 | 40.83 |

### Key Findings

- Normalization does not aim to put every pair on the same scale. Omitting it preserves swings in the magnitude of the exponential weights; additionally unit-normalizing the values removes value magnitude as well. Both changes underperform the default on the reported grid.
- In Table 7, the product kernel beats the stronger single-channel control in all four model–suite combinations, but beats the direct sum in only three. On Llama RULER, the direct sum scores 71.71 and the product scores 69.82. The tabulated values and the difference stated in prose do not exactly agree; the original table entries are retained here. The ablation uses a single random-feature seed.
- Exact set recovery in Theorem 6.3 requires a positive gap between ranks $B$ and $B+1$ and sufficiently large $D$; the sufficient dimension grows with the inverse square of that gap. The paper reports 91–95% overlap with exact sets at deployed $D=256$. This is neither the probability of exact recovery nor a task-accuracy guarantee.
- At 64K with a uniform 25% budget in Table 3, QUILL has 1.91 times the full-cache throughput and reduces peak memory by 52%; the fastest eviction baseline reaches 1.99 times throughput and a 53% reduction. Accuracy and throughput do not form a single ranking.

## Highlights & Insights

- The key choice is what to compare, not a new ranking rule. Ridge leverage already identifies hard-to-reconstruct directions; the product kernel makes it do so for what pairs return to different queries.
- The random features produce a positive semidefinite approximate Gram matrix, so deployed scores are still exact leverage scores of a kernel. This separates what the deployed kernel selects from how closely its selection matches the target kernel.
- For near ties, Appendix A.10 bounds the exact score of the weakest retained pair instead of requiring exact set identity. This is a better diagnostic for the scorer in that regime, but does not replace measurement of the actual attention perturbation or downstream performance.

## Limitations & Future Work

- The true softmax denominator depends on future cache membership. It changes how different queries are weighted in the comparison and cannot be dropped as a constant simply because it is shared across pairs. The proposed kernel describes surrogate readout geometry.
- The Gaussian approximation and chunk-derived covariance can be mismatched at the transition from prefill to decoding. Future work could assess covariance quality separately during decoding and compare the cost of smoothing estimates across chunks with updating the full matrix.
- Deterministic top-$B$ selection is not optimal for total pool reconstruction, and the theory does not guarantee downstream accuracy. System performance also depends on chunk size, the attention implementation, and the transient working set; report the persistent budget, peak memory, and throughput separately.

## Related Work & Insights

- **vs KeyDiff / ManifoldKV**: Both measure how far a key departs from a central direction or point at relatively low cost. QUILL compares readout functions and can distinguish pairs with similar keys but different values.
- **vs CapKV / Expected-Attention**: CapKV scores reconstructibility in weighted value space, while Expected-Attention estimates a key's expected attention from a query distribution. QUILL uses centered covariance to compare key query profiles and incorporates the values in that same geometry.
- **vs AdaKV**: AdaKV decides how many pairs each head can retain; QUILL decides which ones to keep within a head. They complement each other, but results should separate the effects of reallocating the budget from those of changing the score.

## Rating

- Novelty: 4/5. The main contribution is the query-induced joint geometry, not ridge leverage ranking itself.
- Experimental Thoroughness: 4/5. The paper covers prefill, decoding, system metrics, and controlled ablations; some controls have limited seed coverage.
- Writing Quality: 4/5. The paper distinguishes worst-case theory from practical approximation, though readers must keep true and surrogate readouts separate.
- Value: 4/5. The method gives an implementable alternative for retaining original KV pairs under a fixed budget and shows where accuracy comes at a cost.
