---
title: 'TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series
  Forecasting'
description: TempoPFN introduces a purely synthetically pre-trained linear RNN foundation
  model using GatedDeltaProduct recurrence and state-weaving, achieving fully parallel
  training and constant-time zero-shot quantile forecasting without windowing.
keywords:
- Time Series Forecasting
- Linear RNN
- Synthetic Pre-training
- State-Weaving
- Quantile Forecasting
content_hash: 2b28b41577fd8fe8
tags:
- NeurIPS 2026
- Time Series
- Time Series Forecasting
- Linear RNN
- Synthetic Pre-training
- State-Weaving
- Quantile Forecasting
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/) for clean math rendering, diagrams, and cross-venue search.

# TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting

**Conference**: NeurIPS 2026  
**arXiv**: [2510.25502](https://arxiv.org/abs/2510.25502)  
**Code**: [https://github.com/automl/TempoPFN](https://github.com/automl/TempoPFN)  
**Area**: Time Series  
**Keywords**: Time Series Forecasting, Linear RNN, Synthetic Pre-training, State-Weaving, Quantile Forecasting  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/](https://en.papernotes.org/NeurIPS2026/time_series/tempopfn_synthetic_pre_training_of_linear_rnns_for_zero_shot_time_series_forecas/)  

## TL;DR

TempoPFN presents the first univariate time series foundation model built on linear Recurrent Neural Networks with GatedDeltaProduct recurrence, pre-trained exclusively on an open-source synthetic pipeline spanning regime-switching Ornstein–Uhlenbeck SDEs, causal DAGs, and procedural audio synthesis; armed with an inter-layer state-weaving mechanism, it eliminates windowing heuristics, delivers fully parallelized training alongside constant-time quantile forecasting, and outperforms all synthetic baselines while rivaling top real-data models on Gift-Eval and fev-bench.

## Background & Motivation

Zero-shot time series forecasting aims to deliver out-of-the-box, accurate predictions across unseen temporal domains without task-specific fine-tuning, offering substantial reductions in computational overhead. Dominant foundation models predominantly rely on Transformer architectures (such as Chronos, TimesFM, and MOIRAI); however, self-attention suffers from quadratic complexity over sequence length and memory footprint, while autoregressive decoding accumulates compounding rollout errors across extended prediction horizons. Non-linear recurrent alternatives, exemplified by TiReX (built on sLSTM), maintain temporal hidden states but remain fundamentally constrained by sequential recurrence. Consequently, they resort to aggressive windowing heuristics (pre-summarizing sequences into chunks of size 32), which degrade fine-grained local resolutions and constrain parallel computational scalability.

Concurrently, pre-training foundation models on real-world time series corpora introduces severe risks of downstream benchmark data contamination, licensing hurdles, and privacy vulnerabilities. While Prior-Data Fitted Networks (PFNs)—such as ForecastPFN, CauKer, Mamba4Cast, and TabPFN-TS—demonstrate the feasibility of purely synthetic pre-training to eliminate leakage, their zero-shot performance on comprehensive real-world benchmarks like Gift-Eval has consistently lagged behind real-data baselines. Alternatively, models like TabPFN-TS recast time series as tabular regression but keep their synthetic generation pipeline closed-source, severely impeding reproducibility. The core tension stems from two deficiencies: existing synthetic generators over-index on smooth stationary trends and fail to simulate heteroscedastic volatility, regime switches, or asymmetric dynamics; furthermore, diagonal State Space Models (SSMs) lack coordinate-mixing capacity, causing hidden states to decay exponentially toward zero over long contexts.

To resolve the trade-off between recurrent sequential bottlenecks and synthetic generalization deficits, this paper unites the Bayesian in-context approximation framework of PFNs with non-diagonal linear recurrence. **Core idea: build a fully parallelized, non-windowed sequence backbone using GatedDeltaProduct linear recurrence, introduce inter-layer state-weaving to facilitate bidirectional information flow across horizons with zero overhead, and pre-train exclusively on a diverse synthetic prior combining regime-switching OU stochastic differential equations (SDEs), causal graphs, procedural audio synthesis, and a cascade of augmentations to achieve state-of-the-art zero-shot forecasting.**

## Method

### Overall Architecture

TempoPFN frames zero-shot forecasting as Bayesian posterior predictive distribution approximation over a synthetic prior dynamics distribution. The pipeline operates end-to-end across four components: unified token representation, a GatedDeltaProduct encoder backbone, non-causal state-weaving, and multi-quantile projection heads.

The model accepts raw time steps directly without windowing or patch compression. Historical steps (combining linearly projected observed values and time-feature embeddings) and future query steps (projected time-feature embeddings only) are concatenated into a single input sequence of length $T+H$, enabling future time steps to communicate directly. The backbone stacks 10 encoder layers based on the GatedDeltaProduct block, integrating short one-dimensional convolutions (kernel size 16–32), non-diagonal Householder linear recurrence, pre-normalization, and gated MLPs. Crucially, the final temporal hidden state of each layer is woven into the learnable initial state of the subsequent layer, establishing bidirectional inter-layer context. The terminal embeddings corresponding to the forecast horizon are then mapped in a single forward pass through a linear head to output 9 predictive quantiles (0.1 to 0.9).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Univariate Time Series & Forecast Horizon<br/>History (y, t) and Future Timestamps t"] --> B["Unified Input Representation<br/>Full resolution preserved + learnable NaN embedding"]
    B --> C["GatedDeltaProduct Backbone<br/>Short 1D conv + Householder orthogonal state tracking"]
    C --> D["State-Weaving Mechanism<br/>Layer terminal hidden state passed to next layer initial state"]
    D --> E["Multi-Quantile Prediction Head<br/>Single forward pass yields coherent quantiles [0.1, ..., 0.9]"]
```

### Key Designs

**1. GatedDeltaProduct linear state-tracking recurrence: overcoming diagonal decay via parallel Householder transitions**

Diagonal linear RNNs and SSMs (such as Mamba, GLA, and mLSTM) achieve linear computational complexity by restricting state-transition matrices to diagonal form. However, because each hidden dimension evolves independently without cross-coordinate interaction, their states inevitably decay exponentially toward zero, rendering them incapable of maintaining baseline levels or tracking trends over extended sequences. TempoPFN adopts the GatedDeltaProduct operator, which parameterizes the dense transition matrix $\boldsymbol{A}_i$ as a product of $n_h$ generalized Householder reflection matrices:

$$\boldsymbol{H}_i = \boldsymbol{A}(\boldsymbol{x}_i)\boldsymbol{H}_{i-1} + \boldsymbol{B}(\boldsymbol{x}_i), \quad \boldsymbol{A}(\boldsymbol{x}_i) = g_i \prod_{j=1}^{n_h} \left( \boldsymbol{I} - \beta_{i,j}\boldsymbol{k}_{i,j}\boldsymbol{k}_{i,j}^\top \right)$$

where $g_i \in [0, 1]$ represents a scalar forget gate, $\boldsymbol{k}_{i,j}$ are normalized key vectors, and $\beta_{i,j}$ denotes adaptive step sizes. Because each Householder transformation preserves geometry through orthogonal reflections and negative eigenvalues, the hidden state retains its norm over extended horizons without collapsing, enabling stable tracking of cyclical patterns and trends. Since each step decomposes into $n_h$ rank-1 updates, matrix-vector evaluation scales strictly at $\mathcal{O}(d n_h)$ and is fully parallelizable across sequence lengths via associative prefix scans. After recurrence, the stream is gated via element-wise multiplication with a SiLU activation branch, marrying linear throughput with non-linear selectivity.

**2. Inter-layer state-weaving: zero-cost bidirectional context propagation across prediction horizons**

In causal recurrent architectures, processing extended sequences induces a strict unidirectional constraint: future query tokens can only access prior tokens, creating an information bottleneck during the prediction phase. While bidirectional recurrent passes or global self-attention resolve this, they double computational costs and expand memory footprints. TempoPFN exploits the realization that zero-shot forecasting does not require causal masking across the query horizon.

The state-weaving mechanism connects consecutive layers along the depth dimension. Specifically, the final hidden state $\boldsymbol{H}_T^i$ generated by layer $i$ at the end of the full sequence (which aggregates compressed temporal context from both historical context and future timestamps) is directly added to the learnable initial state $\boldsymbol{H}_0^{i+1}$ of layer $i+1$:

$$\boldsymbol{H}_0^{i+1} \leftarrow \boldsymbol{H}_0^{i+1} + \boldsymbol{H}_T^i$$

Consequently, deeper layers initiate their recurrent pass with global awareness of the entire temporal trajectory. Information circulates seamlessly across both time and layer depth without additional parameters or latency overhead, allowing future tokens to attend effectively to the global horizon and eliminating boundary oscillations.

**3. Multi-dynamical synthetic prior portfolio: spanning real-world dynamics with regime-switching SDEs and audio synthesis**

To empower PFN in-context learning to generalize across heterogeneous real-world manifolds, the authors construct a synthetic prior generator suite structured across four dynamic axes: smoothness, stochastic volatility (roughness), temporal asymmetry, and discontinuities. In addition to adapted generators including CauKer (21-channel causal DAGs with non-linear activations), composite-kernel Gaussian processes (KernelSynth and multi-kernel GP), and ForecastPFN (multiplicative trends and Weibull noise), novel generators address distinct real-world phenomena:
- **Regime-Switching Ornstein–Uhlenbeck SDE Generator**: Governed by the continuous-time SDE $d y_t = \theta(t, r_t)(\mu(t, r_t) - y_t)dt + \sigma(t, r_t) dW_t$, this generator models mean reversion and heteroscedastic volatility clustering. The parameters shift abruptly across discrete states driven by a latent Markov chain $r_t \in \{0, 1\}$ while drifting smoothly over time; fractional Brownian motion with Hurst exponent $H \in [0.3, 0.8]$ is optionally introduced to simulate long-memory persistence;
- **Audio-Inspired Generators**: Leveraging digital signal processing routines via Pyo, the pipeline models stochastic rhythmic event bursts, financial market shocks via Brownian volatility clustering, network packet congestion with DDoS-like spikes, and multi-scale fractal series constructed via logarithmically spaced band-pass filter banks;
- **Sawtooth and Step Generators**: Sawtooth waveforms model irreversible physical processes characterized by gradual depletion and sharp resets; Step and Spike generators introduce non-differentiable structural breaks and transient shocks.

**4. Cascaded augmentation pipeline: multi-stage TS-Mixup and stochastic convolutions**

Raw synthetic series pass through an offline augmentation cascade designed to enforce invariance and expand support. Time series undergo random scaling (80% probability) and early-stage TS-Mixup (50% probability) using Dirichlet weights. A core stage sequentially samples 2–5 transformation categories with weighted probabilities, including invariance (temporal reversal, sign inversion), structural shifts (piecewise affine transforms, exponential decay shocks $I(t) = A e^{-(t-t_0)/\tau}$), calendar effects (weekend dips, month-end spikes), signal operators (Gaussian smoothing, finite-difference operators up to 4th order, random 1D convolutions), and measurement artifacts (censoring at random quantiles, non-uniform Sobol quantization). Dynamic context shortening and random NaN mask injections during training further reinforce robustness against real-world imperfections.

### Loss & Training

TempoPFN is trained by directly minimizing the pinball loss across multiple quantile levels. For each predicted step $t \in \{1, \dots, h\}$ across the forecast horizon, the model outputs quantile predictions $\hat{y}_t^{(q)}$ for $\mathcal{Q} = \{0.1, 0.2, \dots, 0.9\}$. The training loss averages pinball penalties over all horizons and quantiles:

$$\mathcal{L} = \frac{1}{|\mathcal{Q}| h} \sum_{t=1}^{h} \sum_{q \in \mathcal{Q}} \max\left( q (y_t - \hat{y}_t^{(q)}), (1 - q)(\hat{y}_t^{(q)} - y_t) \right)$$

Pre-training utilizes 10 million synthetic time series with a maximum length of 2048. Optimization is performed using AdamW ($\beta_1=0.9, \beta_2=0.98$, weight decay 0.01, gradient clipping 100.0) with a per-GPU batch size of 40 and 5 gradient accumulation steps (effective batch size 200). Learning rates follow a cosine annealing schedule peaking at $7.5 \times 10^{-3}$ with a 0.3% warmup ratio and minimum learning rate ratio of 0.01, trained for 3 million iterations. Context lengths are sampled dynamically (favoring lengths of 1536 and 2048), paired with 50% scaler augmentation and Gift-Eval-matched NaN mask injection. Training runs across 8–16 NVIDIA A100/H100 GPUs using bfloat16 mixed precision.

## Key Experimental Results

### Main Results

Evaluations were conducted across the Gift-Eval benchmark (23 diverse real-world datasets) and fev-bench (100 standardized forecasting tasks with rigorous contamination tracking). Table 1 compares probabilistic CRPS and point MASE on Gift-Eval, while Table 2 outlines competitive standings on the fev-bench leaderboard.

**Table 1: Zero-shot forecasting performance on Gift-Eval (lower CRPS and MASE indicate superior performance)**

| Model | Pre-training Data | Architecture Class | Gift-Eval CRPS | Gift-Eval MASE | Zero-shot Verification |
|---|---|---|---|---|---|
| **TempoPFN (3M)** | **Pure Synthetic** | **Linear RNN (40M)** | **0.533** | **0.788** | **✓ (Zero Leakage)** |
| TabPFN-TS | Pure Synthetic (Closed) | Transformer (11M) | 0.544 | 0.771 | ✓ (Zero Leakage) |
| TiReX | Real + Synthetic | xLSTM (35M) | 0.530 | 0.760 | ✓ (Selected Subsets) |
| TimesFM 2.0 | Real Data (Google) | Transformer (500M) | 0.550 | 0.758 | ✓ |
| Chronos Bolt Base | Real Data (AWS) | Transformer (205M) | 0.574 | 0.808 | ✓ |
| YingLong 50m | Real Data | Transformer (50M) | 0.567 | 0.822 | ✓ |
| Mamba4Cast | Pure Synthetic | SSM (Mamba) | 0.710 | 1.050 | ✓ |
| Seasonal Naive | No Training | Statistical Baseline | 1.000 | 1.000 | ✗ |

**Table 2: fev-bench benchmark leaderboard evaluation (ranked by average Win Rate and relative Skill Score)**

| Rank | Model | Avg. Win Rate (%) | Skill Score (%) | Median Runtime (s) | Leakage (%) | Failed Tasks (%) |
|---|---|---|---|---|---|---|
| 1 | Chronos-2 | 88.0 | 35.5 | 3.57 | 0 | 0 |
| 2 | TiReX | 76.7 | 30.0 | 1.40 | 1 | 0 |
| 3 | TimesFM 2.5 | 74.9 | 30.2 | 10.89 | 10 | 0 |
| 4 | Toto 1.0 | 66.5 | 28.2 | 77.51 | 8 | 0 |
| 5 | Moirai 2.0 | 60.5 | 27.3 | 1.90 | 28 | 0 |
| **6** | **TempoPFN (Ours)** | **60.5** | **25.1** | **8.57** | **0** | **0** |
| 7 | Chronos-Bolt | 60.1 | 26.5 | 1.00 | 0 | 0 |
| 8 | TabPFN-TS | 58.2 | 27.6 | 300.57 | 0 | 2 |
| 9 | Sundial-Base | 52.4 | 24.7 | 33.99 | 1 | 0 |
| 11 | AutoARIMA | 35.6 | 11.2 | 120.16 | 0 | 10 |

### Ablation Study

Leave-one-out prior ablations and architectural variations highlight the specific impact of synthetic components and model mechanics.

**Table 3: Leave-one-out synthetic prior ablation on Gift-Eval (500k iterations, lower is better)**

| Configuration / Excluded Prior | Prior Source | Overall CRPS | Overall MASE | Short CRPS | Medium CRPS | Long CRPS | Impact Description |
|---|---|---|---|---|---|---|---|
| **Base Model (All Priors)** | — | **0.577** | **0.842** | **0.563** | **0.566** | **0.631** | Full portfolio with 10 generators |
| - GP (Gaussian Process) | Adapted | 0.591 | 0.830 | 0.576 | 0.605 | 0.618 | Moderate loss of continuous trends |
| - KernelSynth | Adapted | 0.611 | 0.885 | 0.589 | 0.637 | 0.648 | Loss of composite kernel variety |
| - ForecastPFN | Adapted | 0.617 | 0.885 | 0.588 | 0.643 | 0.674 | Loss of multiplicative harmonics |
| - Sawtooth Wave | Novel | 0.628 | 0.900 | 0.597 | 0.661 | 0.684 | Loss of asymmetric rise/drop dynamics |
| - Step Function | Novel | 0.640 | 0.927 | 0.605 | 0.686 | 0.689 | Severely damages changepoint modeling |
| - CauKer (Causal DAG) | Adapted | 0.656 | 0.928 | 0.605 | 0.728 | 0.729 | Loss of non-Gaussian causal couplings |
| **- SDE (OU Process)** | **Novel** | **0.729** | **1.031** | **0.684** | **0.799** | **0.789** | **Severe degradation: CRPS surges 26.3%** |
| w/o Augmentation Pipeline | — | 0.610 | 0.875 | 0.582 | 0.617 | 0.643 | CRPS drops 5.4%, MASE drops 3.8% |
| w/o State-Weaving (3M) | — | 0.537 | 0.790 | 0.532 | 0.533 | 0.553 | Noticeable drop vs full model (0.533/0.788) |

### Key Findings

- **SDE dynamics provide the critical backbone of synthetic time series**: Removing the regime-switching Ornstein–Uhlenbeck SDE generator causes the most catastrophic performance collapse in the ablation study, driving overall CRPS up by 26.3% (0.578 to 0.729). Continuous-time stochastic volatility and mean-reverting drift terms are essential for zero-shot generalization to real-world physical and economic series.
- **State-weaving eliminates causal information bottlenecks**: Disabling state-weaving in the full 3M-iteration model increases overall CRPS from 0.533 to 0.537, proving that feeding terminal sequence states into subsequent layer initial states effectively injects bidirectional context. Furthermore, scaling Householder matrices to $H=4$ or $H=6$ markedly outperforms $H=1$ (DeltaNet baseline at 0.573), confirming the benefit of high-rank orthogonal state updates.
- **Superior resilience under missing data (NaN)**: Under extreme missing-data stress testing with up to 90% missing values, TiReX's median CRPS error deteriorates by over 11% due to distortions in its 32-step windowing heuristic. In contrast, TempoPFN's uncompressed resolution and learnable NaN embeddings limit median error degradation to only ~4%, establishing exceptional robustness in noisy environments.

## Highlights & Insights

- **Linear recurrence matches non-linear state tracking without sequential bottlenecks**: Challenging the prevailing assumption (promoted by xLSTM/TiReX) that non-linear recurrence is indispensable for temporal state-tracking, TempoPFN proves that linear recurrence with near-orthogonal Householder transformations tracks long-term levels and trends while enabling parallel prefix-scan training.
- **A fully reproducible, open-source synthetic pre-training standard**: TempoPFN breaks the dependency on proprietary or closed-source corpora, releasing its complete data generator suite and pre-training pipeline while outperforming all existing synthetic baselines and rivaling major models trained on real datasets.
- **State-weaving as a general recurrent design principle**: Injecting the terminal hidden state of one layer into the initial state of the next offers an elegant, zero-overhead mechanism to achieve global bidirectional context within unidirectional recurrent stacks, representing a versatile technique applicable to other sequence architectures.

## Limitations & Future Work

- **Univariate scope**: The current architecture and synthetic generator framework are confined to univariate series, lacking explicit cross-channel attention or covariance modeling for high-dimensional multivariate dependencies.
- **Absence of real-world data annealing**: While synthetic pre-training ensures zero data contamination, synthetic distributions may not cover extreme real-world long-tail anomalies. Exploring two-stage training (synthetic pre-training followed by real-data fine-tuning or annealing) remains an open opportunity.
- **Lack of iterative multi-step reflection across ultra-long horizons**: Projecting future time steps simultaneously through concatenated tokens provides implicit communication, but incorporating explicit test-time refinement or iterative correction could further sharpen uncertainty bounds over multi-thousand-step horizons.

## Related Work & Insights

- **vs TiReX (xLSTM)**: TiReX relies on non-linear sLSTM/mLSTM layers requiring chunk-wise windowing (size 32) and sequential unrolling, which induces high-frequency quantile artifacts on extended horizons; TempoPFN operates on raw time steps with linear parallel scans, delivering smoother uncertainty bounds and 3x greater resilience to missing values.
- **vs TabPFN-TS**: TabPFN-TS casts time series into tabular problems, evaluating future time steps in isolation with prohibitively slow inference (median runtime of 300.57s on fev-bench); TempoPFN unifies history and future tokens in an end-to-end recurrent pass, running ~35x faster (8.57s) with a fully open-source pipeline.
- **vs Chronos / TimesFM / MOIRAI**: Transformer foundation models incur quadratic attention complexity $\mathcal{O}(T^2 d)$ and sequential rollout latency $\mathcal{O}(H)$; TempoPFN scales linearly in total training work $\mathcal{O}(T L d^2)$ with logarithmic parallel depth $\mathcal{O}(L \log T)$ and achieves constant-time $\mathcal{O}(1)$ horizon latency.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneers linear RNN foundation modeling for time series via GatedDeltaProduct, state-weaving, and a regime-switching SDE synthetic pipeline]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across Gift-Eval, fev-bench, and Chronos-ZS, supported by rigorous leave-one-out prior ablations and NaN stress tests]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clearly structured narrative, comprehensive mathematical grounding, and complete open-source transparency]
- Value: ⭐⭐⭐⭐⭐ [Establishes a scalable, reproducible, and contamination-free foundation model paradigm for zero-shot time series forecasting]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Zero-shot Forecasting by Simulation Alone](../../ICLR2026/time_series/zero-shot_forecasting_by_simulation_alone.md)
- [\[ICLR 2026\] Relational Transformer: Toward Zero-Shot Foundation Models for Relational Data](../../ICLR2026/time_series/relational_transformer_toward_zero-shot_foundation_models_for_relational_data.md)
- [\[NeurIPS 2026\] OliO: ODE-based Linear Transition Operator for Self-Supervised Time Series Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/olio_ode_based_linear_transition_operator_for_self_supervised_time_series/)
- [\[NeurIPS 2026\] Discretizing Continuous Time Series for Imputation with Masked Diffusion Training](https://en.papernotes.org/NeurIPS2026/time_series/discretizing_continuous_time_series_for_imputation_with_masked_diffusion_trainin/)
- [\[ICML 2025\] VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters](../../ICML2025/time_series/visionts_visual_masked_autoencoders_are_free-lunch_zero-shot_time_series_forecas.md)

</div>

<!-- RELATED:END -->
