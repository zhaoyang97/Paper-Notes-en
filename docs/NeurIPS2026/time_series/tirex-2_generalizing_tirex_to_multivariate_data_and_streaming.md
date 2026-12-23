---
title: >-
  [Paper Note] TiRex-2: Generalizing TiRex to Multivariate Data and Streaming
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Time Series][Multivariate Forecasting] Introduces TiRex-2, a recurrent xLSTM-based multivariate time series foundation model that combines bidirectional time mixing with asymmetric grouped-attention variate mixing to use future-known covariates without reading later target tokens. When targets and past covariates arrive as a stream, the state update cost per patch does not grow with the history length.
tags:
  - NeurIPS 2026
  - Time Series
  - Multivariate Forecasting
  - Covariates
  - xLSTM
date: 2026-10-30
content_hash: 7a82b0907e53f548
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/tirex-2_generalizing_tirex_to_multivariate_data_and_streaming/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/tirex-2_generalizing_tirex_to_multivariate_data_and_streaming/) for clean math rendering, diagrams, and cross-venue search.

# TiRex-2: Generalizing TiRex to Multivariate Data and Streaming

**Conference**: NeurIPS 2026  
**arXiv**: [2607.01204](https://arxiv.org/abs/2607.01204)  
**OpenReview**: [https://openreview.net/forum?id=YgN3LimhOJ](https://openreview.net/forum?id=YgN3LimhOJ)  
**Area**: Time Series  
**Keywords**: multivariate time series forecasting, covariate modeling, streaming inference, xLSTM, causality mask  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/tirex-2_generalizing_tirex_to_multivariate_data_and_streaming/](https://en.papernotes.org/NeurIPS2026/time_series/tirex-2_generalizing_tirex_to_multivariate_data_and_streaming/)  

## TL;DR
TiRex-2 extends the recurrent xLSTM-based time series foundation model with bidirectional time mixing and asymmetric grouped-attention variate mixing, so it can use future-known covariates without reading later target tokens; when streaming only targets and past covariates, the cost of updating the recurrent state per patch is independent of the history length.

## Background & Motivation
Time series forecasting is foundational across mission-critical domains including cloud operations, macroeconomic modeling, earth sciences, clinical healthcare, and industrial predictive maintenance. The emergence of time series foundation models (TSFMs) has fundamentally transformed the field, shifting the paradigm from training isolated instance-specific statistical models to large-scale cross-domain zero-shot generalization. However, a stark architectural dilemma persists between univariate scalability and multivariate interaction modeling. On one side, performant univariate foundation models like TiRex, Reverso, and FlowState rely almost universally on a channel-independence assumption when applied to multivariate systems, discarding all cross-variate dependencies. On the other side, prominent multivariate foundation models such as Chronos-2, Moirai, and GTT are overwhelmingly built upon Transformer architectures. While capable of capturing joint correlations, their attention mechanisms scale quadratically with context length and force repeated re-processing of the entire history whenever new observations arrive—a scaling profile fundamentally at odds with real-world streaming forecasting that demands low-latency, incremental updates.

Multivariate forecasting also requires distinguishing what is actually available at prediction time. Target history and past covariates (such as sensor readings) are observed only up to the forecast origin, whereas future-known covariates (such as promotion schedules) can cover the entire forecast window. A target can safely read the schedule; the problem arises if the schedule representation can also read the target, since the next layer’s reverse scan can then carry later target information to an earlier position. Meanwhile, real multivariate corpora are scarce, so adding a variate mixer alone does not ensure the model learns to use different kinds of dependencies.

**Core idea: the time mixer scans only future-known covariates in reverse, and the variate mixer lets targets read covariates but not the reverse, making known future information useful without leaking later target patches into earlier predictions.**

## Method

### Overall Architecture
TiRex-2 uses target history and available covariates to forecast each target’s marginal distribution: targets and past covariates are observed through $T$, while future-known covariates can extend to $T+F$. Binary-aware scaling and patch embedding turn each variate into aligned tokens. Each of the 12 blocks first uses the time mixer to scan along individual variates, then uses the variate mixer to exchange information at the same patch position. From a target token at position $l$, the head forecasts the next patch, returning 99 quantiles per time step in the original units rather than estimating a joint distribution across variates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Targets and past covariates<br/>Future-known covariates"] --> B["Binary-aware scaling<br/>and patch embedding"]
    B --> C["Time mixer<br/>All forward; only future-known covariates in reverse"]
    C --> D["Variate mixer<br/>Same-patch groups; covariate queries cannot read target keys"]
    D -->|Before block 12 is complete| C
    D -->|After block 12| E["Next-patch target quantiles<br/>Inverse scaling to original units"]
```

### Key Designs

**1. Binary-aware scaling and patch embedding: Compress heavy tails without amplifying rare events**

If an alarm flag is almost always 0, ordinary standardization widens the gap between 0 and 1 at a rate of $1/\sqrt{\bar p}$ as the positive fraction $\bar p$ falls. TiRex-2 computes each variate’s mean and standard deviation from non-missing values in the historical context. If all those values lie in $\{0,1\}$, it sets $b=1$ and keeps the original encoding. Otherwise it sets $b=0$, standardizes the values, and uses the inverse hyperbolic sine to compress heavy tails:

$$\tilde{x}_t=(1-b)\operatorname{arcsinh}\!\left(\frac{x_t-\mu}{\sigma}\right)+b x_t.$$

The series is split into non-overlapping patches of 32 steps, with padding for missing values and unobserved future positions. A shared two-layer residual MLP embeds each patch into a token, yielding a $V\times L\times D$ tensor. At the output, a separate two-layer residual MLP projects to next-patch quantiles. Inverse scaling clips the argument to $\sinh$ to prevent overflow and leaves the binary branch unchanged.

**2. Time mixer: Scan only future-known covariates in reverse**

The time mixer runs xLSTM along each variate’s patch sequence. The backbone alternates matrix-memory mLSTM and scalar-memory sLSTM. All variates are scanned from left to right; future-known covariates also get a right-to-left scan with the same weights, followed by a linear projection that fuses the two directions. A promotion token at a given position can thus encode later promotions, while targets and past covariates have no reverse time path of their own.

When streaming targets and past covariates, each incoming patch updates a fixed-size recurrent state without replaying the history. At fixed variate count and model width, the cost per patch does not grow with the amount of history processed, unlike temporal attention that still retrieves history with a KV cache. This bound is for recurrent state updates; it does not include rescaling old data. If the task also uses future-known covariates, their reverse states cannot simply be extended by appending a patch, and schedule changes require recomputing the affected representations. Although the past covariates themselves are scanned only forward, their deeper representations can still receive schedule information through the variate mixer.

**3. Variate mixer: Let targets read covariates, but not the reverse**

The variate mixer uses grouped multi-head self-attention at each patch position, keeping different sequences packed together from interacting. Let $i$ index the query, $j$ the key, $g(\cdot)$ the group, and $\mathrm{cov}$ both covariate types. The additive attention mask is:

$$M_{ij}=\begin{cases}0,&g(i)=g(j)\ \land\ \neg(i\in\mathrm{cov}\land j\in\mathrm{tgt}),\\-\infty,&\text{otherwise}.\end{cases}$$

Without the within-group asymmetry, a future-known covariate could read the target at the same patch position; the next layer’s reverse scan could carry that representation to an earlier patch, where an earlier target could read it. The mask cuts off the first step: covariate queries cannot read target keys, so covariate representations cannot carry target information backward. Purely univariate inputs can bypass the variate mixer.

Proposition 1 (Appendix B.2) concerns dependencies after patch embedding. Starting from covariate inputs that do not contain target tokens, with forward-only target scans and masked attention within the same group and patch, the proof preserves two invariants by induction: covariate representations never read any target token, and a target representation at position $l$ depends only on target input tokens at positions up to $l$. A prediction from $l$ can therefore be supervised on $l+1$ without reading that target patch. The proof does not rule out leakage in the supplied data or in preprocessing before patch embedding. Masking does not make a covariate derived from future targets valid; if backtesting at an earlier origin, the full-context scaling statistics in Appendix C must not use target values that become available only after that origin.

### A Worked Example

Suppose each step is an hour. The model has received 64 hours of sales and foot traffic and has a promotion schedule for the next 32 hours. Sales and foot traffic have two observed patches each; the schedule spans three patches. The reverse scan makes the third patch’s promotions available in the second patch’s schedule representation. The second sales token can read that representation and produce 99 sales quantiles for each hour of the third patch. For a streaming task without the promotion schedule, the state left by the first two patches can process the third patch of actual sales and foot traffic without replaying the previous 64 hours. The schedule example illustrates the use of known future information, not the constant-cost streaming setup in Figure 6.

### Loss & Training

On-the-fly multivariate generation is for training, not inference. The pipeline draws 1–12 series from a univariate pool, perturbs each with amplitude trends, quantile censoring, and spikes, then samples a coupling option uniformly. It can keep the series independent or pass through a single series, use pointwise functions to mimic redundant sensors, mix series linearly with a randomized spectrum to mimic shared factors, combine shared random walks with stationary residuals for cointegration, or create directed dependencies with lagged linear or optionally multiplicatively gated nonlinear structural causal models. Observational perturbations include Brownian-bridge time warping, contiguous missing patches, truncation of future covariates, and value and time discretization. The pool includes Chronos, synthetic Gaussian processes, and the GIFT-Eval pretraining subset; separately mixed-in dysts training trajectories pass through as univariate samples without coupling.

Every available next patch provides supervision, not just the final forecast window. The pinball loss is averaged over 99 equidistant quantiles ($\tau_k=k/100$) and non-missing target positions:

$$\mathcal{L} = \frac{1}{|\mathcal{Q}| |\mathcal{T}_{\text{obs}}|} \sum_{t \in \mathcal{T}_{\text{obs}}} \sum_{q \in \mathcal{Q}} \left[ q (x_t - \hat{x}_t^q)_+ + (1-q) (\hat{x}_t^q - x_t)_+ \right]$$

Training also uses soft sample-impact capping to limit the gradient contribution of exceptionally high-loss samples. Pretraining uses bf16, AdamW, and OneCycle for 700,000 steps, with an effective batch size of 64, a peak learning rate of $1.2\times10^{-3}$, and context/forecast lengths of 2,048/320. Post-training runs for 100,000 steps at 8,192/512 and lowers the peak learning rate to $1.2\times10^{-4}$. Table 3 lists $2\times$ NVIDIA H100; the extracted appendix prose displays “22.”

## Key Experimental Results

### Main Results
The paper filters pretraining data under each benchmark’s overlap rules and trains a separate checkpoint for each (Appendix E). fev-bench probes covariate use; GIFT-Eval probes generalization across domains, frequencies, and horizons. Appendix G defines mean absolute scaled error (MASE) as mean absolute error scaled by historical seasonal-naive error. Scaled quantile loss (SQL) uses the same baseline error to scale quantile loss. GIFT-Eval approximates the continuous ranked probability score (CRPS) using weighted quantile losses normalized by the sum of absolute observations. Evaluation uses 9 quantiles from 0.1 to 0.9, not all 99 used in training. The local text does not retain the bar values from Figure 4, so the table lists only verifiable scores and reported comparisons.

| Zero-shot Benchmark | Metric (Lower Is Better) | TiRex-2 Result | Comparison Setup |
|---|---|---|---|
| fev-bench | MASE, SQL | Reported overall lead (Figure 4); the full-model ablation mean is MASE 1.527 (Table 1) | Includes Chronos-2 with and without cross learning (Figure 4) |
| GIFT-Eval | MASE, CRPS | Reported overall lead | Includes Chronos-2-Synth, TiRex, and TimesFM-2.5 (Figure 4) |

Of the 100 fev-bench tasks, 65 are purely univariate and can skip the variate mixer. Weighted by that task mix, TiRex-2 activates about 53.84M parameters on average, around $1/2.2$ of Chronos-2’s count (Appendix A, Figure 7). This is not the parameter ratio for every multivariate inference call. Figure 4 reports Chronos-2 with cross learning disabled separately because that feature can draw on other series in the evaluation batch and thus depends on batch composition. Figure 5 uses per-task SQL for win rate; its skill score measures error reduction against the seasonal-naive baseline (Appendix G).

### Ablation Study
The fev-bench ablations assess architectural and input choices on all tasks and on the future-known covariate subset, using multiple random seeds.

| Config | All fev-bench MASE / $\Delta$ (↓) | Future-Known Covariate Subset MASE / $\Delta$ (↓) |
|---|---|---|
| **TiRex-2 full model (absolute)** | **1.527 ± 0.006** | **0.990 ± 0.007** |
| No grouped attention | +0.220 ± 0.056 | +0.278 ± 0.048 |
| No binary-aware scaling | +0.014 ± 0.007 | +0.001 ± 0.004 |
| Forward-only time mixing | +0.022 ± 0.006 | +0.077 ± 0.007 |
| sLSTM only | +0.008 ± 0.008 | +0.002 ± 0.004 |
| 8k $\to$ 2k context | +0.002 ± 0.004 | +0.003 ± 0.005 |
| No future-known covariates | +0.033 ± 0.006 | +0.114 ± 0.009 |

As in Table 1, the full-model row reports absolute MASE. Other rows show mean changes from the full model (not percentages), and ± gives the original across-seed standard deviations, not confidence intervals for the changes. Section 4.3 says up to 6 seeds per configuration; Table 1 describes results over 6 seeds. Removing grouped attention is not the same as replacing only the asymmetric mask with a symmetric one, so the ablation does not isolate the mask’s contribution to accuracy.

### Key Findings
- **Variate interaction and reverse scanning serve different roles**: Removing grouped attention causes the largest degradation, increasing MASE by 0.220 overall and 0.278 on the future-known covariate subset. Disabling only the reverse scan increases it by 0.022 and 0.077, respectively. Table 1 measures the contribution to accuracy; the guarantee against target leakage comes from the architectural proof, not this ablation.
- **32M steps is cumulative streamed context, not a single forecast horizon**: Figure 6 uses a first-order autoregressive target and a noisy, lagged past covariate. Patch-by-patch MASE remains stable well beyond the 8,192-step post-training context. Under the experimental definition in §4.2 and Figures 6 and 8, 32M counts observations received cumulatively, not steps predicted at once; Appendix D.1 instead calls it a forecast horizon.
- **The covariate stress tests have distinct scopes**: With synthetic random walks, TiRex-2 benefits from covariates over a wider range of shifts than Chronos-2. The dysts experiment uses the remaining channels as future-known covariates and compares horizons from 32 to 1,056 steps; Figure 6 highlights the lead at short to moderate horizons.

## Highlights & Insights
- **Reconciling bidirectional representation with target causality**: Elegantly solves the dilemma of utilizing bidirectional global context from future covariates while guaranteeing strict temporal causality on target variables, backed by rigorous induction proofs.
- **Revitalizing RNNs for foundation models**: Demonstrates that recurrent architectures (specifically xLSTM) can surpass dense Transformer baselines in zero-shot multivariate forecasting while delivering constant-cost streaming inference.
- **Procedural synthetic coupling paradigm**: The TCM-based synthetic coupling generator provides a generalizable blueprint for pretraining multivariate models using only plentiful univariate datasets.

## Limitations & Future Work
- **Static assumption on future covariates**: While streaming inference is strictly constant-cost for targets and past covariates, dynamically modifying future covariates requires recomputing their bidirectional state representations across the horizon.
- **Patch-level streaming granularity**: Updates operate at patch granularity (32 time steps) rather than single-timestep updates.
- **Static covariate allocation**: Future iterations could incorporate in-context dynamic covariate pruning to eliminate irrelevant variables and further decrease inference FLOPs.

## Related Work & Insights
- **vs Chronos-2**: Both models support the two covariate types, but Table 2 marks Chronos-2 as lacking the paper’s notion of target-token causality. This does not imply that its zero-shot evaluation read future ground truth. The architectural comparison in Table 2 and the task-averaged active parameter comparison on fev-bench in Figure 7 measure different things.
- **vs Moirai / Moirai-MoE**: Moirai flattens all variables into a single sequence, restricting per-variate context and quadratically inflating attention complexity; TiRex-2 decouples time and variate mixing for linear scaling.
- **vs TiRex 1.0**: TiRex was limited to univariate forecasting with channel independence and pure sLSTM; TiRex-2 introduces mLSTM/sLSTM hybrid units, cross-variate interaction, and native past/future covariate support.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant architectural formulation combining asymmetric masking with bidirectional recurrence to achieve target-causal covariate modeling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous leak-free pretraining protocol across two major benchmarks, extensive ablations, and a 32M-step streaming stress test.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical exposition with formal lemmas, intuitive problem formulations, and insightful figures.
- Value: ⭐⭐⭐⭐⭐ Highly practical foundation model for high-throughput streaming and multivariate industrial forecasting deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning](../../NeurIPS2025/time_series/tirex_zero-shot_forecasting_across_long_and_short_horizons_with_enhanced_in-cont.md)
- [\[NeurIPS 2026\] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling.md)
- [\[NeurIPS 2026\] Faithful Embeddings of Irregular and Asynchronous Data for Online Log-NCDEs](https://en.papernotes.org/NeurIPS2026/time_series/faithful_embeddings_of_irregular_and_asynchronous_data_for_online_log_ncdes/)
- [\[NeurIPS 2026\] CVTA: Cross-Variable Temporal Attention for Multivariate Irregular Time Series Prediction](https://en.papernotes.org/NeurIPS2026/time_series/cvta_cross_variable_temporal_attention_for_multivariate_irregular_time_series_pr/)
- [\[NeurIPS 2026\] TENET: Time-point Encoding Network for Multivariate Time Series Anomaly Detection](https://en.papernotes.org/NeurIPS2026/time_series/tenet_time-point_encoding_network_for_multivariate_time_series_anomaly_detection/)

</div>

<!-- RELATED:END -->
