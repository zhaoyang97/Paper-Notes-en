---
title: >-
  [Paper Note] CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting
description: >-
  [ICLR 2027][Time Series][Continuous-Time Attention] Embeds asymmetric Continuous-Time Inter-Variable Attention inside an RK4 Neural ODE solver with Linear Residual Augmentation and Outlier-Robust Hybrid Loss for alignment-free, memory-efficient long-horizon forecasting.
tags:
  - ICLR 2027
  - Time Series
  - Continuous-Time Attention
  - Neural ODE
  - Exogenous Variables
date: 2026-12-19
content_hash: 8ce6f4e9d1ff7a80
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/) for clean math rendering, diagrams, and cross-venue search.

# CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2610.19831](https://arxiv.org/abs/2610.19831)  
**OpenReview**: [https://openreview.net/forum?id=qhxK4rCa5z](https://openreview.net/forum?id=qhxK4rCa5z)  
**Code**: [https://anonymous.4open.science/r/CTIA-ODE-15A6/](https://anonymous.4open.science/r/CTIA-ODE-15A6/)  
**Area**: Time Series  
**Keywords**: Long-Term Time Series Forecasting, Continuous-Time Attention, Neural ODE, Exogenous Variables, Outlier-Robust Loss  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/](https://en.papernotes.org/ICLR2027/time_series/ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/)  

## TL;DR
To eliminate rigid step-by-step temporal alignment and long-horizon error accumulation when incorporating heterogeneous exogenous variables, this paper proposes CTIA-ODE, which embeds asymmetric Continuous-Time Inter-Variable Attention inside an RK4 ODE solver alongside Linear Residual Augmentation and an Outlier-Robust Hybrid Loss, ranking first on 44 of 80 benchmark metrics while running within 4GB VRAM at 6.8 ms per sample.

## Background & Motivation
In complex real-world systems such as power grids, meteorology, and financial markets, major shifts in target endogenous series are heavily driven by external factors, so ignoring exogenous variables directly caps forecasting accuracy. Mainstream deep learning forecasters built on RNNs and Transformers (e.g., Autoformer, PatchTST, iTransformer, Crossformer) often suffer from over-parameterization when modeling cross-variable dependencies on noisy, finite datasets, leading to overfitting and over-smoothing of high-frequency dynamics. Moreover, endogenous and exogenous variables carry distinct physical roles; treating them symmetrically causes computational redundancy and negative transfer through reverse causal interference. Although recent asymmetric methods such as TimeXer and CrossLinear mitigate symmetric cross-talk, they remain confined to discrete-time architectures.

The underlying tension is that real-world exogenous sensors frequently suffer from missing observations, phase latency, and frequency mismatch, whereas discrete-time models force strict step-by-step or patch-level alignment across heterogeneous series—causing learned correlation matrices to break down under even minor shifts. On the other hand, directly applying standard Neural ODEs to multivariate long-horizon forecasting burdens a single continuous solver with both macroscopic trend drift and fine-grained spatial dynamics, making the learned vector field prone to oscillation and representation collapse under heavy-tailed MSE gradient spikes.

This paper addresses both issues by projecting exogenous variables into a time-invariant static context field that the continuously evolving endogenous trajectory queries on demand during ODE integration, while decoupling macroscopic trend anchoring and outlier-gradient bounding from the continuous backbone. **Core idea: embed an asymmetric Continuous-Time Inter-Variable Attention (CTIA) mechanism inside an RK4 ODE solver so evolving endogenous latent states dynamically query a precomputed static exogenous field without explicit temporal alignment, stabilized by Linear Residual Augmentation (LRA) and an Outlier-Robust Hybrid Loss (ORHL).**

## Method

### Overall Architecture
Given a historical multivariate window of length $L$ with $M$ variables and known future time features, CTIA-ODE predicts all $M$ variables over horizon $T$. The architecture combines a continuous nonlinear primary branch with a linear residual augmentation branch: raw inputs are first normalized via RevIN and routed in parallel through the continuous path (variable encoding, initial asymmetric fusion, CTIA-driven RK4 integration, dual-loop stable refinement, and an MLP forecast head) and the LRA path (trend-seasonal linear fluctuation projection plus future temporal prior injection). Outputs from all pathways are aggregated with learnable scalar weights and denormalized via RevIN, trained end-to-end under ORHL.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Historical Series + Future Time Features<br/>Normalized via RevIN"] --> ENC["Variable Encoder & Primary/Aux Split<br/>Endogenous States + Static Exogenous Context"]
    IN --> LRA1["Linear Residual Augmentation<br/>Trend-Seasonal Decomp & Linear Projection"]
    ENC --> CTIA["Continuous-Time Inter-Variable Attention & RK4<br/>Endogenous Trajectory Queries Static Exogenous Field"]
    CTIA --> SR["Dual-Loop Stable Refinement<br/>Weight-Shared 2-Step Variate Self-Attention"]
    SR --> HEAD["Nonlinear MLP Forecast Head"]
    SR --> LRA2["Temporal Prior Injection<br/>Bilinear Fusion of Refined States & Future Time"]
    HEAD --> OUT["Weighted Sum + RevIN Denormalization<br/>Optimized End-to-End with ORHL"]
    LRA1 --> OUT
    LRA2 --> OUT
```

### Key Designs

**1. Continuous-Time Inter-Variable Attention & RK4 Integration: Alignment-Free Dynamic Exogenous Forcing**

Discrete attention requires strict temporal correspondence across variables, so missing frames or phase delays in exogenous streams directly corrupt cross-variable attention weights. CTIA-ODE first encodes normalized series into a compact latent space ($D=128$), designates a primary reference channel, and aggregates the remaining $M-1$ channels into a shared exogenous context. Before ODE integration begins, the exogenous representations are projected once into time-invariant static keys $K_{exo}$ and values $V_{exo}$ ($O(1)$ precomputation across integration steps), followed by an initial asymmetric fusion to form $H(0)$.

Over the integration interval $t \in [0, 1]$, all $M$ variable trajectories evolve as moving latent states $H(t)$ that generate dynamic queries $Q(t) = H(t)W_Q$ at any instant $t$ and attend to the static exogenous field, yielding an instantaneous forcing term $\mathcal{C}(t)$ added to the base vector field $f_\phi(H(t))$:

$$\frac{dH(t)}{dt} = f_\phi(H(t)) + \alpha \cdot \text{Softmax}\left(\frac{Q(t)K_{exo}^\top}{\sqrt{d_k}}\right)V_{exo}$$

Here $f_\phi$ is an MLP and $\alpha$ is a learnable scaling factor (initialized to $0.1$). Because the continuous trajectory queries a global static context rather than aligned timestamps, irregular or shifted exogenous observations act as mild vector-field perturbations rather than hard alignment failures. Furthermore, zero-initializing the final projection of $f_\phi$ provides a soft start so early dynamics are guided by the controlled cross-variable forcing rather than chaotic random flows. Integration uses a fixed 5-step 4th-order Runge-Kutta (RK4) solver.

**2. Dual-Loop Stable Refinement: Filtering Numerical Noise Without Over-Smoothing**

The terminal latent state $H(1)$ returned by RK4 inevitably accumulates numerical integration noise, yet stacking deep variate-wise Transformer layers would inflate memory usage and over-smooth distinct channel representations. To resolve this, the authors introduce a weight-sharing Dual-Loop Stable Refinement module (Looped Stable Block) that starts from $H(1)$ and iteratively applies multi-head self-attention along the variate dimension with residual LayerNorm and a GELU feed-forward network for exactly $K=2$ unrolling steps.

Reusing a single set of weights across two iterations acts as a lightweight latent double-check while keeping parameter count minimal. Empirical sensitivity analysis shows a U-shaped error curve: $K=1$ under-fuses multivariate interactions, whereas $K \ge 3$ progressively degrades accuracy due to over-smoothing. Fixing $K=2$ hits the accuracy optimum while bounding spatial refinement complexity at $O(2M^2 D)$, preventing out-of-memory errors on high-dimensional datasets like Traffic ($M=862$).

**3. Linear Residual Augmentation & Temporal Prior Injection: Anchoring Macroscopic Trends**

A standalone Neural ODE tasked with long-horizon forecasting ($T=720$) struggles to simultaneously track slow global trend drift and high-frequency local dynamics, frequently suffering from representation collapse. Linear Residual Augmentation (LRA) offloads macroscopic structure through two parallel mechanisms: Fluctuation Projection decomposes normalized historical inputs into trend and seasonal components via moving average and maps each linearly from $L$ to $T$; Temporal Prior Injection encodes known future time features and fuses them with the refined terminal state via bilinear interaction to capture explicit calendar and periodic effects.

Both auxiliary outputs are combined with the primary nonlinear MLP forecast via learnable scalar weights ($\beta_n, \beta_t, \beta_l$). This decoupling frees the continuous ODE branch from memorizing linear trends, allowing it to focus on residual nonlinear dynamics and exogenous shocks while keeping the vector field smooth.

**4. Outlier-Robust Hybrid Loss (ORHL): Bounding Adjoint Gradients Against Heavy-Tailed Anomalies**

Physical sensor and financial series frequently contain heavy-tailed outliers. Under standard MSE, unbounded linear gradients inject massive initial adjoint states into the backward ODE integration, destabilizing the learned vector field; conversely, pure MAE slows convergence near local optima due to the lack of smooth quadratic curvature. ORHL applies an element-wise piecewise penalty to each residual $e_i = \hat{y}_i - y_i$:

$$\mathcal{L}_{\text{ORHL}}(e) = \frac{1}{N}\sum_{i=1}^{N} \begin{cases} \frac{1}{2}e_i^2 + \lambda |e_i|, & \text{if } |e_i| \le \delta \\ (\delta + \lambda)|e_i| - \frac{1}{2}\delta^2, & \text{otherwise} \end{cases}$$

Inside the local region ($|e_i| \le \delta$), ORHL behaves like an Elastic-Net composite combining smooth quadratic convergence with $\ell_1$ residual sparsity. Beyond threshold $\delta$, the loss transitions to a linear slope whose gradient magnitude is strictly clamped at $\delta + \lambda$ (default $\delta=1.0, \lambda=5.0$, capping gradient norm at $6.0$), preventing extreme anomalies from destabilizing adjoint backpropagation.

### Loss & Training
The full model is trained end-to-end solely with ORHL ($\delta=1.0, \lambda=5.0$), a compact hidden dimension $D=128$, and dropout $0.05$. Optimization uses AdamW (weight decay $10^{-4}$; initial learning rate $5\times 10^{-4}$ by default, $10^{-4}$ on Traffic, $10^{-3}$ on Exchange) with ReduceLROnPlateau (decay $0.5$, patience 3) and early stopping (patience 12). Continuous integration uses 5-step RK4 in `torchdiffeq`, and all experiments run on a single 4GB VRAM GPU.

## Key Experimental Results

### Main Results
Evaluated across 8 real-world multivariate benchmarks ($L=96$, $T \in \{96, 192, 336, 720\}$, 80 total metric entries) against 9 baselines spanning Transformers, SSMs, Linear, and CNN/frequency architectures, CTIA-ODE ranks first on 44/80 metrics (and 11 average metrics), outperforming TimeXer (15/80) and PatchTST (12/80). The table below summarizes average MSE / MAE across all four horizons:

| Dataset | Metric | Ours (CTIA-ODE) | TimeXer | iTransformer | PatchTST | WaveTS-B | S-Mamba |
|---------|--------|-----------------|---------|--------------|----------|----------|---------|
| Electricity | MSE / MAE | **0.172 / 0.264** | 0.178 / 0.278 | 0.178 / 0.270 | 0.216 / 0.304 | 0.176 / 0.268 | 0.183 / 0.284 |
| Exchange | MSE / MAE | **0.348 / 0.402** | 0.359 / 0.411 | 0.459 / 0.463 | 0.367 / 0.404 | 0.415 / 0.431 | 0.372 / 0.413 |
| Traffic | MSE / MAE | 0.441 / **0.268** | 0.474 / 0.293 | **0.428** / 0.282 | 0.481 / 0.304 | 0.448 / 0.283 | 0.459 / 0.288 |
| Weather | MSE / MAE | **0.245 / 0.267** | 0.249 / 0.280 | 0.258 / 0.279 | 0.259 / 0.281 | 0.254 / 0.284 | 0.253 / 0.277 |
| ETTh1 | MSE / MAE | 0.469 / 0.450 | **0.445 / 0.444** | 0.454 / 0.447 | 0.469 / 0.454 | 0.476 / 0.458 | 0.455 / 0.450 |
| ETTh2 | MSE / MAE | 0.383 / **0.402** | **0.375** / 0.404 | 0.383 / 0.407 | 0.387 / 0.407 | 0.390 / 0.410 | 0.381 / 0.405 |
| ETTm1 | MSE / MAE | 0.396 / **0.390** | 0.390 / 0.405 | 0.407 / 0.410 | **0.387** / 0.400 | 0.403 / 0.397 | 0.398 / 0.405 |
| ETTm2 | MSE / MAE | **0.279 / 0.319** | 0.282 / 0.331 | 0.288 / 0.332 | 0.281 / 0.326 | 0.287 / 0.327 | 0.288 / 0.332 |

### Ablation Study
Ablating the linear residual path, continuous ODE path, CTIA cross-variable attention, and ORHL across four datasets confirms every component's role (long-horizon $T=720$ MSE / MAE shown below):

| Config | Electricity ($T=720$) | ETTm1 ($T=720$) | Traffic ($T=720$) | Weather ($T=720$) | Note |
|--------|------------------------|-----------------|-------------------|-------------------|------|
| CTIA-ODE (Full) | **0.205 / 0.296** | **0.472 / 0.434** | **0.474 / 0.285** | **0.351 / 0.342** | full model |
| w/o Linear (Pure ODE) | 0.238 / 0.318 | 0.548 / 0.485 | 0.535 / 0.315 | 0.395 / 0.380 | severe long-horizon collapse (~16% MSE jump on ETTm1) |
| w/o ODE (Pure Linear) | 0.215 / 0.302 | 0.488 / 0.448 | 0.492 / 0.300 | 0.368 / 0.355 | fails to capture high-frequency nonlinear dynamics |
| w/o CTIA (Pure CI) | 0.212 / 0.301 | 0.486 / 0.445 | 0.505 / 0.304 | 0.370 / 0.362 | noticeable drops on heterogeneous datasets (Traffic/Weather) |
| w/o ORHL (Pure MSE) | 0.211 / 0.308 | 0.491 / 0.456 | 0.488 / 0.296 | 0.364 / 0.358 | heavy-tailed anomalies distort vector field, hurting MAE |
| w/o ORHL (Pure MAE) | 0.215 / 0.299 | 0.495 / 0.440 | 0.491 / 0.288 | 0.369 / 0.350 | slower local convergence, higher MSE than full model |

Under exogenous perturbation tests on ETTm2 ($T=96$), randomly masking 30% of exogenous values (Mask-30%) or shifting them by 2 steps (Shift+2) degrades iTransformer MSE by +15.1% and +23.0% and TimeXer by +11.0% and +15.1%, whereas CTIA-ODE degrades by only +3.0% and +4.2%.

### Key Findings
- **LRA is the primary safeguard against long-horizon collapse**: Removing LRA has a modest effect at $T=96$ (ETTm1 MSE 0.326 to 0.332) but causes a +16.1% MSE surge at $T=720$ (0.472 to 0.548), proving that continuous ODE dynamics require a macroscopic linear anchor over extended horizons.
- **Strong resilience to misaligned and missing exogenous sensors**: Encoding exogenous inputs into a static field decouples cross-variable fusion from step-by-step alignment, cutting Shift+2 degradation to less than one-third of TimeXer's and one-fifth of iTransformer's.
- **Hyperparameter, solver, and look-back scaling behavior**: Refinement depth $K$ exhibits a U-shaped curve on Weather ($K=2$ optimal; $K=5$ worsens MSE from 0.154 to 0.161 due to over-smoothing). RK4 consistently outperforms Midpoint and Euler (Weather $T=720$ MSE: 0.351 vs 0.358 vs 0.366). Extending the look-back window $L$ from 96 to 720 yields strictly monotonic error reductions for CTIA-ODE on Weather and ETTh1, whereas Autoformer hits OOM and DLinear saturates.
- **Favorable Pareto efficiency**: With $D=128$ and linear temporal complexity $O(MLD)$, CTIA-ODE achieves 6.8 ms/sample inference latency on Electricity ($T=720$) within 4GB VRAM.

## Highlights & Insights
- **Asymmetric "static exogenous field + continuous dynamic query" decoupling**: Precomputing $K_{exo}, V_{exo}$ once before integration reduces exogenous projection overhead inside the ODE loop to $O(1)$ while naturally sidestepping asynchronous or missing-frame alignment failures.
- **Dual stabilization tailored to continuous dynamical models**: Pairing architectural trend offloading (LRA + zero-initialized soft start) with optimization-side adjoint gradient clamping (ORHL) addresses both representation collapse and numerical stiffness in Neural ODE forecasting.
- **Transferable blueprint**: The combination of a static external context field and zero-initialized vector-field soft start can be transferred to multimodal sensor fusion, state-space models, and physics-informed sequence modeling when integrating asynchronous external controls under tight memory budgets.

## Limitations & Future Work
- **Regularly sampled input assumption (author-acknowledged)**: Although latent evolution is continuous, the front-end encoder still assumes fixed-interval historical windows and cannot directly ingest natively irregular series (e.g., medical EHRs) without an ODE-RNN or Neural CDE encoder.
- **Per-dataset training and fixed-step RK4 (author-acknowledged)**: The model is trained from scratch per dataset without zero-shot transferability like Chronos or MOIRAI, and fixed 5-step RK4 may under-resolve highly chaotic systems (e.g., high-frequency financial ticks) that benefit from adaptive solvers such as `dopri5`.
- **Heuristic primary-channel split and $O(M^2)$ refinement scaling**: Designating a single primary reference channel (defaulting to the last channel) is somewhat heuristic on symmetric multivariate benchmarks like Traffic ($M=862$), and the $O(KM^2 D)$ variate self-attention in the refinement block could still bottleneck scalability at thousands of channels. On low-dimensional hourly ETTh1, CTIA-ODE also trails TimeXer, suggesting its largest advantage lies in high-dimensional or heterogeneous settings.

## Related Work & Insights
- **vs TimeXer (NeurIPS 2024)**: Both adopt asymmetric endogenous-exogenous fusion, but TimeXer relies on discrete patch-level Transformer interaction ($D=512$), whereas CTIA-ODE embeds continuous-time cross-attention inside an RK4 solver ($D=128$), yielding much stronger robustness to missing or shifted exogenous signals, though TimeXer remains slightly stronger on low-dimensional ETTh1.
- **vs iTransformer (ICLR 2024)**: iTransformer applies symmetric variate-wise self-attention and still leads on Traffic MSE, but symmetric alignment suffers severe negative transfer and a +23.0% MSE drop under 2-step exogenous shifts, compared to +4.2% for CTIA-ODE.
- **vs Neural ODE / Augmented Neural ODE**: Classical Neural ODEs struggle with long-horizon multivariate forecasting due to vector-field stiffness and collapse; CTIA-ODE resolves these practical barriers through LRA trend anchoring, zero-initialized base dynamics, and ORHL bounded adjoint gradients.

## Rating
- Novelty: ⭐⭐⭐⭐ Clean and cohesive integration of asymmetric exogenous attention inside an ODE solver with LRA+ORHL dual stabilization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 8 benchmarks, 9 diverse baselines, exogenous missing/shift perturbations, solver/window ablations, and gradient-boundedness proofs; minor scale discrepancy in Appendix Table 7 vs. main results (⚠️ refer to the original paper).
- Writing Quality: ⭐⭐⭐⭐ Clear structure, well-motivated design, and transparent complexity analysis with PyTorch-style pseudocode.
- Value: ⭐⭐⭐⭐ Strong practical appeal for memory-constrained (4GB VRAM) and asynchronous sensor forecasting deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] TimePro: Efficient Multivariate Long-term Time Series Forecasting with Variable- and Time-Aware Hyper-state](../../ICML2025/time_series/timepro_efficient_multivariate_long-term_time_series_forecasting_with_variable-_.md)
- [\[ICLR 2027\] Learning Continuous Patient Trajectories from Electronic Health Records](learning_continuous_patient_trajectories_from_electronic_health_records.md)
- [\[ICLR 2027\] Deep Time-series Forecasting Needs Kernelized Moment Balancing](deep_time-series_forecasting_needs_kernelized_moment_balancing.md)
- [\[ICLR 2027\] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)
- [\[AAAI 2026\] CometNet: Contextual Motif-guided Long-term Time Series Forecasting](../../AAAI2026/time_series/cometnet_contextual_motif-guided_long-term_time_series_forecasting.md)

</div>

<!-- RELATED:END -->
