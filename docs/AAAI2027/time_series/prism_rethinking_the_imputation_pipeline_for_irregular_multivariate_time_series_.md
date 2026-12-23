---
title: >-
  [Paper Note] PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting
description: >-
  [AAAI 2027][Time Series][Structured Missingness] PRISM learns observation patterns for training and forwards regular-grid latent states, yielding the lowest forecast MSE among the compared methods on four benchmarks.
tags:
  - AAAI 2027
  - Time Series
  - Structured Missingness
  - Temporal Point Processes
  - Latent States
content_hash: 576592b16fd243c4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_/) for clean math rendering, diagrams, and cross-venue search.

# PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.07577](https://arxiv.org/abs/2612.07577)  
**Area**: Time Series  
**Keywords**: irregular time series, missing-value imputation, temporal point processes, latent states, multivariate forecasting  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_/](https://en.papernotes.org/AAAI2027/time_series/prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_/)  

## TL;DR

PRISM learns observation patterns to construct training views and encodes irregular histories as regular-grid latent states rather than filled-in values, achieving the lowest forecast mean squared error among the compared methods on four benchmarks.

## Background & Motivation

In a multivariate series, timestamps can be unevenly spaced and different variables can be observed at each timestamp. Standard regular-grid forecasters often expect a complete array, so an imputer fills in that array first. Training an imputer by hiding known values provides reconstruction targets, but uniform random masking does not reproduce alternating sensor reports, bursts of measurements, or long gaps. A matched overall missing rate can therefore leave a substantial difference between training and inference histories.

The second problem lies in the handoff. An imputer already derives a representation from event times, masks, and past measurements, but typically compresses it to one number per variable per step before the forecaster encodes it again. Point estimates provide useful supervision, yet a forecaster may benefit from how sparse evidence supports those estimates, not just from the estimates themselves. The authors change both the training views and the interface. **Core idea: train the imputer to build regular-grid latent states from partial evidence under learned observation patterns, then give those states directly to the forecaster.**

## Method

### Overall Architecture

The structured missingness sampler learns when variables are measured from naturally irregular training sequences, then is frozen to generate views for imputer training. Dual-scale evidence extraction retains both event-level detail and binned context; local retrieval and scale fusion update each regular-grid query. Latent-state alignment and forwarding supply the result to the downstream forecaster. At inference, real irregular history goes directly to the imputer without sampling. The auxiliary value decoder provides training supervision and is not on the forwarding path (Figure 2, Eq. 3).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training reference grid"] --> B["Structured missingness<br/>sampler"]
    B -->|training views| C["Dual-scale evidence extraction"]
    I["Observed history"] -->|inference| C
    C --> D["Local retrieval<br/>and scale fusion"]
    D --> E["Latent-state alignment<br/>and forwarding"]
    E --> F["Downstream forecaster"]
    E -.->|training supervision only| G["Auxiliary value decoding<br/>and latent-state constraints"]
```

### Key Designs

**1. Structured missingness sampler: learning when measurements occur, not guessing unobserved values**

An observation event consists of a timestamp, variable values, and an observation mask. The sampler replaces unobserved values with learned placeholders and feeds the gap since the last event, the mask embedding, and an absolute time encoding into a causal Transformer along with the masked values. Variables share the encoded history but have distinct embeddings. A variable's raw intensity sums an exponentially decaying baseline, a neural term that reads the history and elapsed time, and a cross-variable term. The cross-variable weights are nonnegative, but the interaction network can produce positive or negative effects, and a history-dependent gate controls the term's overall contribution. A final Softplus makes the effective intensity positive. One measurement can thus change the sampling probability of another without implying that one causes the other (Eqs. 4–7).

Continuous-time training uses a composite log-likelihood summed over variables. It rewards intensity at actual measurement times and subtracts the integrated intensity over the window, so predicting high intensity everywhere is not rewarded. Simultaneous measurements use the same pre-event history and contribute separate terms; the objective is not a joint likelihood of simultaneous masks. To generate a training view, the sampler scans the reference grid, approximates the intensity as locally constant to estimate the chance of at least one event in the interval, and multiplies that chance by a factor that grows with time since the variable was last retained. This discourages immediate repeats. The gap factor is fitted separately by Bernoulli likelihood on training masks. At each step, only available reference entries can be retained; the history updates only when at least one entry is kept (Supplement §8).

**2. Dual-scale evidence extraction: preserving individual measurements and broader temporal context**

The imputer's event encoder uses the sampler encoder's architecture but has separate weights. Fine-grained memory stores each event's hidden state at its original timestamp, together with a variable-evidence feature projected from its observation mask. This allows two equally recent events to be treated differently if they measure different variables. Coarse-grained memory uses fixed-width bins: for each query, it averages hidden states and variable evidence separately over events in a bin that strictly precede the query, timestamps the result at the latest included event, and masks empty prefixes. This compresses clusters of measurements without averaging in future observations when a bin straddles the query time (Eqs. 8–9).

**3. Local retrieval and scale fusion: letting each query choose how much to use from each scale**

The initial grid query is derived from its timestamp alone. Each decoder block selects the $K$ closest causal candidates separately from each memory. In addition to content similarity, attention scores include a relative-time bias indexed by logarithmic time buckets and a bias derived from variable evidence. Distance decides which candidates qualify, but not necessarily which one receives the most weight. Each query produces two Softmax weights summing to 1, uses them to mix the fine and coarse outputs, and is updated through residual connections and a position-wise feed-forward network. The gate reads the current block's input query rather than a hand-specified missing rate; later blocks can use evidence retrieved by earlier blocks (Eqs. 10–14).

**4. Latent-state alignment and forwarding: avoiding representation reconstruction from filled-in values**

After normalization, the final query goes through a linear projection and a nonlinear residual path. A per-dimension Sigmoid gate determines how much of the residual is added, yielding a latent state $s_t$ for each grid timestamp. PRISM outputs regular-grid latent states as its imputation result; the downstream forecaster uses them to predict future values of the variables. Auxiliary linear heads learn a Gaussian mean and standard deviation from the same state, giving it a reconstruction task without requiring the forecaster to consume the mean (Eq. 15).

On Human Activity, mean decoding compresses 128 dimensions to 12 variables. The linear head cannot be one-to-one on the full 128-dimensional space, but predictive signals may survive on a lower-dimensional data manifold, and the downstream encoder can also use the entire sequence. Supplement §4 reports a mean per-timestep linear centered kernel alignment (CKA) of 0.824 between the two pathways. This shows a representational difference under the tested setup, not how much information was lost or whether task-relevant information was irreversibly lost.

### A Worked Example

Suppose two sensors produce events at times 2, 5, and 7, the query is at grid time 6, and the events at 5 and 7 occupy the same coarse bin. Fine-grained memory can provide only the events at 2 and 5. The coarse bin that spans the query pools only the event at 5. The query can combine this neighbor with older binned context and send its latent state to the forecaster. If a training view hides a known variable at time 5, that value can supervise the decoder; a naturally unmeasured variable has no reconstruction target. This example illustrates the causal prefix and the supervision boundary.

### Loss & Training

The frozen sampler independently draws two views of the same reference grid. With reference availability mask $A$ and sampler keep-mask $S$, the input is $A\odot S$ and the reconstruction target is $A\odot(1-S)$. Gaussian negative log-likelihood (NLL) trains the conditional mean and scale, while mean absolute error (MAE) directly constrains the mean. The first-difference term also requires an available reference value at the preceding grid step, encouraging the model to match changes rather than just individual values (Eq. 16, Supplement §10).

Sliced Wasserstein distance projects both sets of latent states along multiple random directions, sorts the projections for each view, and compares values of equal rank. This brings the distributions closer without forcing states at corresponding times to be equal. An optional regularizer penalizes sharp changes between adjacent latent states. Because this can erase useful changes on coarse grids or in series with genuine jumps, its weight is selected on validation data. In Table S9, both the event hidden states and the forwarded latent states have 128 dimensions, the fine and coarse $K$ values are 32 and 16, and the smoothness weight is 0.0.

## Key Experimental Results

### Main Results

Missingness ranges from 75.0% to 96.72% across four datasets. The data are split before preprocessing and sampler fitting, both of which use training data only. Clinical splits are patient-disjoint, and the forecaster sees only the history window. The table selects MSE from Table 1 and compares PRISM against the non-PRISM method with the lowest mean in each column. Values are mean ± standard deviation; lower is better.

| Dataset | History → Forecast | MSE Scale | PRISM | Strongest Comparator | Relative Reduction |
|---|---|---|---:|---|---:|
| Human Activity | 3000 ms → 1000 ms | $10^{-3}$ | 2.34 ± 0.03 | MM-ISTS: 2.47 ± 0.10 | 5.3% |
| USHCN | 24 months → 1 month | $10^{-1}$ | 4.07 ± 0.05 | VIMTS: 4.86 ± 0.02 | 16.3% |
| PhysioNet’12 | 24 h → 24 h | $10^{-3}$ | 4.61 ± 0.01 | HyperIMTS: 4.65 ± 0.02 | 0.9% |
| MIMIC-III | 24 h → 24 h | $10^{-2}$ | 1.02 ± 0.03 | VIMTS: 1.36 ± 0.13 | 25.0% |

PRISM has the lowest mean MSE in all four Table 1 comparisons, but ties HyperIMTS at 3.57 MAE on PhysioNet’12. Supplement §3 says the four recent baselines do not report MAE or run-level standard deviations, yet Table 1 lists these values. The figures above follow Table 1 and are not independently verified. The paired tests in Table S8 cover only Hi-Patch, T1, and CSDI, not the four recent baselines. With Crossformer fixed, Table 2 shows MSE reductions of 2.9%–12.5% relative to the strongest neural imputation baseline on each dataset. On USHCN, nearest-neighbor and linear imputation still outperform the listed neural imputation baselines.

### Ablation Study

Table 4 uses Human Activity and Crossformer. Lower values are better. The effect of dropping a component here is not a cross-dataset conclusion.

| Config | MSE ($10^{-3}$) | MAE ($10^{-2}$) |
|---|---:|---:|
| Full model | 2.34 ± 0.03 | 3.02 ± 0.02 |
| Without coarse-grained memory | 2.51 ± 0.08 | 3.19 ± 0.07 |
| Without fine-grained memory | 2.93 ± 0.07 | 3.38 ± 0.04 |
| Without scale gate | 2.45 ± 0.02 | 3.11 ± 0.05 |
| Without relative-time bias | 2.49 ± 0.05 | 3.18 ± 0.10 |
| Without variable-evidence bias | 2.40 ± 0.06 | 3.09 ± 0.04 |
| Without Top-K (full attention) | 2.37 ± 0.04 | 3.05 ± 0.03 |
| Without alignment | 2.36 ± 0.05 | 3.05 ± 0.06 |

### Key Findings

- Removing fine-grained memory has the largest effect, increasing MSE by 25.2%; removing coarse-grained memory increases it by 7.3%. Top-K primarily limits the aggregation scope. The reported $O(TK)$ excludes candidate retrieval, memory construction, and event encoding, so it is not an end-to-end complexity figure.
- Table 3 compares decoded means and latent states from the same frozen imputer. Within each iTransformer, SAMformer, and Crossformer comparison, the native embeddings and backbone stay unchanged, with a linear adapter used for dimensional mismatches. The largest reduction is on Human Activity with SAMformer, where MSE drops from 5.17 to 2.38, a reported reduction of 54.0%.
- The matched $2\times2$ comparison in Table S7 shows that TPP masking reduces MSE with either interface, and latent states reduce MSE with either masking scheme. The authors' MCAR control mixes point and block dropout and is not strictly independent entrywise masking. These are point estimates and do not establish a statistically significant interaction.

## Highlights & Insights

- Treat the measurement schedule as part of the data. In Table S5, a classifier that distinguishes real and generated sequences using event gaps and mask features reaches 48.75% accuracy for PRISM and 52.50% for the THP-style sampler, both near 50%. This only shows limited distinguishability with the tested features and classifier.
- Separate value supervision from the downstream interface. For another task using irregular history, auxiliary reconstruction of available values can be retained while matched backbones and training budgets test whether a value grid or latent grid works better.

## Limitations & Future Work

- Very long observation gaps leave both memories short of evidence. A Gaussian scale describes modeled conditional dispersion but does not guarantee calibrated intervals. Empirical coverage could be evaluated by gap length.
- The point process models measurement patterns conditional on observable history; it does not identify dependencies on unobserved values. Generalization to unseen sampling policies needs separate tests; synthetic point and block removal cannot substitute for every real change.
- Latent-state forwarding requires a compatible backbone and may need an adapter. The reported comparisons do not fully separate representation capacity from the effect of projecting to value space.

## Related Work & Insights

- **vs CSDI**: CSDI uses conditional diffusion to generate missing values. PRISM uses an auxiliary Gaussian head for reconstruction supervision but does not generate and pass filled-in values on its default forecast path. Table 2 compares forecast errors, not interval calibration.
- **vs Hi-Patch**: Hi-Patch uses hierarchical graphs to forecast directly from irregular sequences. PRISM first forms a regular-grid representation so it can reuse compatible forecasting backbones. The former needs no bridging interface; the latter makes the interface a variable that can be studied in controlled comparisons.

## Rating

- Novelty: 4/5. Structured training views and latent-state forwarding address distinct problems.
- Experimental Thoroughness: 4/5. The matched masking and interface comparisons are informative, but reporting on recent baseline statistics is inconsistent.
- Writing Quality: 4/5. Method boundaries are clear, but the main text and supplement disagree on baseline reporting.
- Value: 4/5. The method provides a testable interface choice when reusing regular-grid forecasters.
