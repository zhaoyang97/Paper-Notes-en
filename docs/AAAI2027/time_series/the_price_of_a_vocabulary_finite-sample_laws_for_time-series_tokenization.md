---
title: >-
  [Paper Note] The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization
description: >-
  [AAAI 2027][Time Series][Tokenization] A finite-sample account of input occupancy and output smoothing in probabilistic forecasting, with directional evidence from models trained from scratch.
tags:
  - AAAI 2027
  - Time Series
  - Tokenization
  - Probabilistic Forecasting
  - Wasserstein Distance
date: 2026-12-10
content_hash: 9079417c16d86f56
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization/) for clean math rendering, diagrams, and cross-venue search.

# The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.05476](https://arxiv.org/abs/2612.05476)  
**Code**: [https://github.com/Ringhu/price-of-a-vocabulary](https://github.com/Ringhu/price-of-a-vocabulary)  
**Area**: Time Series  
**Keywords**: probabilistic forecasting, tokenization, context occupancy, Wasserstein distance, finite samples  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization/](https://en.papernotes.org/AAAI2027/time_series/the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization/)  

## TL;DR

The paper prices input and output vocabularies separately in probabilistic time-series forecasting: input resolution is constrained by how training examples are distributed across contexts, whereas the estimation cost of output resolution depends on the smoothing prior, with models trained from scratch offering only qualified directional evidence for these laws.

## Background & Motivation

Probabilistic forecasters such as Chronos bin numerical values, then predict the next-token distribution from historical tokens. A finer input grid can distinguish histories that look similar but imply different futures; a finer output grid can express the same forecast distribution more accurately. Both changes enlarge a vocabulary, but they affect different errors, which are hard to disentangle when the two resolutions are tied.

A larger input vocabulary also carries a less visible cost: it divides observations that previously shared a history bin among distinct discrete contexts. Charging for every representable combination overstates that cost. When adjacent readings are highly correlated, for example, many new combinations are almost never visited. The output side poses a related problem for evaluation: a forecast that lands in an adjacent bin should not incur the same penalty as one that misses by the full forecast range.

**Core Idea: weight conditional estimation errors by the actual occupancy of test contexts, measure forecast error on the real line with the first Wasserstein distance, and price input and output refinement separately.**

## Method

### Overall Architecture

The theory uses the full $k$-lag history and a scalar next-step target, with independent training pairs drawn from the stationary joint law. Given a test history, “Dual-Grid Counting” locates the corresponding conditional-table row and maps its smoothed probabilities back to a discrete distribution on the real line. “Occupancy-Weighted Risk” compares that forecast with the true conditional law given the raw history; “Two-Sided Vocabulary Pricing” uses the comparison to guide grid choices, rather than adding a step at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training histories and targets"] --> B["Dual-Grid Counting"]
    T["Test history"] -->|encode history only| B
    B --> P["One-step forecast distribution"]
    P -.-> C["Occupancy-Weighted Risk"]
    C -.-> D["Two-Sided Vocabulary Pricing"]
```

### Key Designs

**1. Dual-Grid Counting: index histories separately from expressing forecasts**

Each historical coordinate is discretized on an input grid, and the token tuple determines which row to look up. An independent output grid discretizes the target, whose token determines which column in that row is incremented. Each scalar grid has $B$ interior bins and two overflow tokens, for $V=B+2$ tokens in total. The overflow tokens reconstruct to the clipping endpoints. Each output cell receives $1/V_{\mathrm{out}}$ pseudocounts, so each row has a total prior mass of one, not one per cell. An unseen test context receives a uniform distribution over output tokens; the forecast reconstructs the whole row rather than choosing the most likely token.

Even an oracle table row already mixes different raw histories. The paper assumes that the true conditional law given a raw history is coordinatewise Lipschitz in $W_1$. For linear autoregression with additive noise, for example, the lag weights can be the absolute coefficient values. Comparing two histories in the same input cell via their common reconstruction gives an average coarsening cost at most twice the lag-weighted reconstruction error. On the output side, the raw target is coupled with its own reconstruction. Uniform binning incurs at most $R/B$ inside the range, plus the mean overshoot beyond the clipping radius.

**2. Occupancy-Weighted Risk: charge for contexts according to how often they appear at test time**

Let $\pi_z$ be the probability of test context $z$ and $N_z\sim\mathrm{Binomial}(n,\pi_z)$ its training row count. The occupancy functional $\Psi_n(\pi)$ sums each row's $\mathbb E[(N_z+1)^{-1/2}]$ weighted by $\pi_z$. Unseen rows have a count factor of one and cannot be dropped; rare rows may be hard to estimate, but their contribution is limited by their test probability. To compare the smoothed table with the true quantized conditional law, the paper adds the absolute differences between empirical and true cumulative distribution functions along the ordered output axis, weighting each by the gap between adjacent reconstruction points. Those gaps sum to at most $2R_{\mathrm{out}}$, so refining the output grid does not introduce a vocabulary-size multiplier.

$$
\mathcal R_n\le D_{\mathrm{out}}+2\sum_{i=1}^{k}\lambda_i D_{\mathrm{in},i}+4R_{\mathrm{out}}\Psi_n(\pi).
$$

The risk is the expected $W_1$ distance between the forecast and the conditional law given the raw history. The two types of $D$ denote mean absolute reconstruction error for the output and for each input lag. The three terms account for how the target is represented, what history coarsening loses, and how accurately finite samples estimate conditional probabilities. Expected excess continuous ranked probability score (CRPS) integrates the squared difference between the forecast and true cumulative distribution functions; $W_1$ integrates the absolute difference. The former is no larger than the latter, but the two metrics need not rank vocabularies in the same order.

**3. Two-Sided Vocabulary Pricing: distinguish context samples from per-cell pseudocounts**

The input side summarizes occupancy using $K_{1/2}=(\sum_z\sqrt{\pi_z})^2$, the exponential of order-one-half Rényi entropy. It equals $M$ when $M$ contexts are visited uniformly. The occupancy functional is bounded by $\min\{1,\sqrt{K_{1/2}/(n+1)}\}$. If distortion decreases as $B^{-s}$ and $K_{1/2}$ grows as $B^d$, allowing slowly varying factors and subject to regular variation, eventual monotonicity, and the clipping-radius conditions, the balancing resolution is of order $n^{1/(d+2s)}$, with envelope of order $n^{-s/(d+2s)}$. A fixed-range scalar grid takes $s=1$; if the clipping tail term does not vanish with $B$, the scaling is for the resolution-dependent distortion term, not the whole risk. The exponent $d$ describes the growth of occupancy complexity, not the number of lags. Without a credible power envelope, compare the bounds across candidate grids directly. With a constant occupancy envelope, the balancing resolution can attain the optimal rate without being a finite minimizer.

The output-side comparison instead adds fixed mass $\alpha$ per cell. For a context with $m$ labels, the uniform prior has mixture weight $\alpha V/(m+\alpha V)$: refining the grid can spread more total mass into cells unsupported by the data. Theorem 7 bounds the prior cost by $2R$ times this weight; there is a matching-order lower bound when all true labels lie at one endpoint. Balancing the penalty with uniform-grid distortion $R/B$ gives $B^*_{\mathrm{out}}\asymp\sqrt{m/(2\alpha)}$ when $V\asymp B$ and $\alpha B\ll m$. This prices the risk envelope of the specified smoothed estimator. Positive probabilities from a neural softmax do not imply fixed pseudocounts per cell.

### A Worked Example

The AR(1) control in Appendix E uses coefficient $0.98$ and two lags. As the grid is refined, histories tend to occupy pairs of bins with similar values instead of filling the grid uniformly. At 8,000, 32,000, and 128,000 training pairs, the selector charging for nominal $B^2$ contexts chooses 8, 8, and 12 bins; occupancy-based selection chooses 12, 16, and 24, matching the population-risk oracle on the candidate grid. The experiment uses occupancy measured from a large sample to isolate the shape of the envelope; it does not show that each small training set gives equally accurate occupancy estimates. The practical selector cross-fits occupancy on training data and calibrates the cost coefficient on independent synthetic data without using test scores to choose bins.

## Key Experimental Results

### Main Results

Table 1 independently varies the input and output vocabularies over 256, 1024, and 4096, with five seeds per grid cell and two architectures: a Chronos-lineage encoder–decoder and a decoder-only model (3.3–5.3M parameters). CRPS is normalized by each channel's training-split mean absolute deviation, then averaged over seeds within each channel and summarized by the channel median. Channel-cluster bootstrap intervals do not resample seed variation. Below are point estimates from four datasets with $V_{\mathrm{in}}=256$; lower is better.

| Dataset | Encoder–decoder: 256 / 1024 / 4096 | Decoder-only: 256 / 1024 / 4096 |
|---|---|---|
| ETTh2 | 0.471 / 0.492 / 0.532 | 0.180 / 0.175 / 0.182 |
| traffic | 0.787 / 0.804 / 0.900 | 0.254 / 0.247 / 0.292 |
| weather | 0.276 / 0.284 / 0.310 | 0.079 / 0.070 / 0.118 |
| exchange_rate | 0.360 / 0.232 / 0.213 | 0.375 / 0.143 / 0.125 |

With the input vocabulary fixed at 256, exchange_rate is the only one of eight datasets whose lowest CRPS point estimate uses output vocabulary 4096 in both architectures. In fixed contrasts against 4096, a coarser output was significantly better on six and two datasets respectively, or six and one after within-architecture multiple-comparison adjustment. Separately, with output fixed at 1024, refining the input from 256 to 4096 significantly improves both architectures on exchange_rate; on the other datasets, coarser input is never significantly worse.

### Ablation Study

The intervention in Table 2 and Appendix Table 18 fixes the decoder-only architecture and $V_{\mathrm{in}}=256$. Within each output setting, it switches from supervising the final position to supervising every valid position per window (about 127 labels), holding sampled windows, update count, loss normalization, and evaluation fixed. The fine-output penalty is $S=\log\mathrm{CRPS}(4096)-\log\mathrm{CRPS}(256)$. The reported change is the channel-paired median of $S_{\mathrm{dense}}-S_{\mathrm{sparse}}$; negative means the penalty shrinks. Intervals are not adjusted for multiple comparisons.

| Dataset | Penalty change | 95% interval | Best output in intervention: sparse → dense |
|---|---:|---|---|
| traffic | −0.131 | [−0.171, −0.080] | 1024 → 1024 |
| ETTm2 | −0.089 | [−0.175, −0.028] | 1024 → 4096 |
| ETTh2 | −0.042 | [−0.118, +0.012] | 1024 → 4096 |
| exchange_rate | −0.031 | [−0.062, −0.011] | 4096 → 4096 |
| weather | −0.031 | [−0.161, +0.014] | 1024 → 4096 |
| electricity | −0.028 | [−0.044, +0.002] | 4096 → 4096 |
| ETTh1 | +0.005 | [−0.017, +0.027] | 1024 → 1024 |
| ETTm1 | +0.027 | [+0.008, +0.039] | 1024 → 1024 |

### Key Findings

- The occupancy selector matches the candidate-grid oracle in all 30 runs on the concentrated AR(1) process, whereas nominal counting incurs up to 72.3% median relative risk regret. In the weakly dependent AR(2) control, all three selectors agree but still incur regret. Across 107 real series the calibrated rule has about 3.3% median CRPS regret, versus 62.5% using the tied-grid theoretical coefficient directly. The envelope's shape is useful; the coefficient does not transfer directly.
- Dense supervision reduces the penalty point estimate on six of eight datasets, with three intervals excluding zero, but ETTm1 reverses significantly. The best tested size moves up on three datasets and down on none. In the synthetic diagnostic with last-position supervision, the model mass on cells with true probability below $10^{-6}$ has a log–log slope of 0.45 in vocabulary size (seed interval [0.41, 0.49]); by the authors' prespecified rule, this does not identify a fixed per-cell prior.
- In autoregressive evaluation with tied vocabularies, the relative CRPS change for 1024 versus 4096 widens from −20.5% at one step to −28.9% at 336 steps on traffic, and from −5.8% to −26.3% on electricity. Input sensitivity across nine frozen pretrained models generally flattens between 512 and 1024 bins, but weather and exchange_rate do not exhibit a plateau. Changing the vocabulary while retaining a pretrained backbone also yields no aggregate benefit across the 97 GIFT-Eval configurations.

## Highlights & Insights

- The bound retains test weights at the row level, then summarizes complexity with a Rényi effective context count. This explains why the same vocabulary size and history length can split the sample in very different ways.
- The worst-case risk for a uniform discrete table is of order $R\min\{1,\sqrt{M/n}\}$. The continuous Lipschitz lower bound has both a parametric floor and a nonparametric term, with sample exponent $n^{-1/(k+2)}$ when the Lipschitz scale is comparable to $R$. These are lower bounds for distinct model classes, not an additive lower bound.
- A more diagnostic comparison of tokenizers holds one grid fixed while changing the other, instead of comparing two tied vocabularies. Checking whether contexts share observations and whether the output head assigns too much probability far from the target helps separate two sources of error.

## Limitations & Future Work

- The theorem is one-step and assumes a fixed tokenizer, independent pairs, and full relevant history. Appendix A handles $\beta$-mixing trajectories via thinning with a coupling remainder and adds a memory-loss term for short histories. Neither extension makes overlapping windows independent.
- Input-token occurrences and output labels are not effective sample sizes, and shared neural representations have no identified per-context label count. Dense supervision also changes history length, correlation, and gradient paths. A tied-vocabulary control increasing the training pool by a factor of 16 at fixed update count does not significantly support the predicted direction.
- Three resolutions cannot test the square-root exponent, and four encoder–decoder optima are at the 256 boundary. The four ETT datasets come from only two physical sources, and the scratch experiments lack naive and matched continuous-output baselines. Denser grids, parameter-matched heads, and supervision interventions with matched history lengths could help disentangle the mechanisms.

## Related Work & Insights

- **vs Chronos**: Chronos uses scaled uniform grids for probabilistic forecasts. This paper retains a similar token-prediction setup but varies the input and output vocabularies separately to determine which side drives the result.
- **vs SAX and continuous-output forecasting**: SAX uses equiprobable bins to build symbolic sequences, and classical quantization addresses reconstruction distortion. This work also charges for estimation across discrete contexts. Continuous quantile forecasting does not pay for a discrete output vocabulary, making it a useful missing control rather than a baseline already beaten.

## Rating

- Novelty: 4/5. A single bound combines estimation on an ordered output axis with time-series context occupancy, separating the two design variables.
- Experimental Thoroughness: 4/5. Synthetic controls, a dual-grid factorial, and a supervision intervention are present, but output-side neural scale and grid coverage are limited.
- Writing Quality: 4/5. The paper distinguishes estimator-level theorems from neural hypotheses and reports reversals and inconclusive results.
- Value: 4/5. It provides a way to reason about vocabulary choice and explains why theoretical constants and vocabulary surgery do not transfer directly.
