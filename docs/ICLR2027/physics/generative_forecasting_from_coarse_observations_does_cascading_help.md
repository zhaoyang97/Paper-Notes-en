---
title: >-
  [Paper Note] Generative Forecasting from Coarse Observations: Does Cascading Help?
description: >-
  [ICLR 2027][Physics & Scientific Computing][Generative Forecasting] Shows with hierarchical conditional ensembles and an analytic rotation-OU model when cascading short stochastic interpolant forecasts fixes distributional errors and when non-Markovian memory loss makes it hurt.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Generative Forecasting
  - Coarse Observations
  - Stochastic Interpolants
  - PDE Dynamics
date: 2026-12-19
content_hash: 909f2d9a4d29d6d4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/generative_forecasting_from_coarse_observations_does_cascading_help/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/generative_forecasting_from_coarse_observations_does_cascading_help/) for clean math rendering, diagrams, and cross-venue search.

# Generative Forecasting from Coarse Observations: Does Cascading Help?

**Conference**: ICLR 2027  
**arXiv**: [2611.00686](https://arxiv.org/abs/2611.00686)  
**OpenReview**: [https://openreview.net/forum?id=wqlsVnnqok](https://openreview.net/forum?id=wqlsVnnqok)  
**Area**: Physics & Scientific Computing  
**Keywords**: Generative Forecasting, Coarse Observations, Cascaded Stochastic Interpolants, PDE Dynamics, Conditional Distribution Evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/physics/generative_forecasting_from_coarse_observations_does_cascading_help/](https://en.papernotes.org/ICLR2027/physics/generative_forecasting_from_coarse_observations_does_cascading_help/)  

## TL;DR
By building a five-PDE benchmark with ground-truth conditional ensembles alongside a solvable analytic model, this paper shows that direct generative forecasters trained over long horizons can severely mislearn conditional distributions under coarse observations, and characterizes exactly when cascading shorter transitions helps versus when non-Markovian memory loss makes it detrimental.

## Background & Motivation
In turbulent fluids, atmospheric weather, and wave propagation, measurements typically resolve only coarse large-scale modes while unresolved fine (subgrid) scales continuously feed back into the dynamics. Consequently, a single coarse initial observation $X_0$ is consistent with an entire conditional distribution of future states $P(X_T \mid X_0)$. Conditional generative models such as elucidated diffusion models (EDM) and stochastic interpolants (SI) have recently become standard tools for probabilistic weather and fluid forecasting, generating individual trajectories with realistic local textures. Yet conventional trajectory datasets contain only one realized future per initial state, so standard evaluations rely on marginal statistics (such as averaged energy spectra) or proper scoring rules that cannot verify whether a model actually samples from the right conditional distribution for a given observation.

This evaluation gap hides a fundamental modeling tension. In the idealized limit of infinite data and model capacity, a direct forecaster trained on endpoint pairs $(X_0, X_T)$ recovers $P(X_T \mid X_0)$ exactly, even under partial observation. With finite data and a finite-capacity network, however, learning a complex nonlinear or oscillatory long-horizon map in a single shot is difficult. Practical forecasters therefore roll out shorter transitions sequentially, but coarse-graining breaks the Markov property: unresolved fine scales carry memory across intervals, so composing even exact single-step conditional transitions discards history and distorts the target distribution.

Whether direct forecasting or cascading is preferable, and what physical properties govern the optimal cascade depth, has remained largely unexplored. This paper tackles both questions by designing an evaluation protocol with ground-truth conditional ensembles and pairing it with a tractable analytical model. **Core idea: evaluate generative forecasters directly against hierarchically simulated conditional ensembles, and explain optimal cascade depth as a trade-off between easier short-horizon approximation and non-Markovian memory loss across coarse transitions.**

## Method

### Overall Architecture
The paper combines an empirical evaluation framework with a theoretical trade-off analysis. First, for physical systems observed only through a coarse-graining operator $X_t = \mathcal{H}(Y_t)$, it generates reference conditional ensembles by pairing each coarse initial state with thousands of fine-scale completions evolved by a numerical solver, and measures error with a spatially sensitive conditional Fréchet distance. Next, under a strictly matched budget of supervised transition pairs, it compares direct endpoint forecasting against a weight-shared $S$-step Cascaded SI. To explain the resulting U-shaped depth curves, it constructs a solvable rotating system driven by a hidden Ornstein–Uhlenbeck (OU) process, and validates its predictions across five diverse 2D PDE benchmarks spanning nonlinear flows, linear and nonlinear waves, and passive transport.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Coarse Initial Observation X₀"] --> B["Hierarchical Reference Ensembles & Spatial Metric<br/>Pair one X₀ with many fine scales Z₀"]
    B --> C["Cascaded Stochastic Interpolant<br/>Shared U-Net composes S short transitions"]
    C --> D["Rotation-OU Analytic Model<br/>Characterize approximation vs memory loss"]
    C -->|Tested across 5 PDEs| E["Five-System Benchmark & State Design<br/>Flows, waves, and passive scalar csFID-10k"]
```

### Key Designs

**1. Hierarchical Reference Ensembles & Spatial Metric: measuring conditional distributions directly**

Single-trajectory datasets cannot tell whether a generative model produces plausible local patterns at the wrong spatial locations or collapses the conditional variance around a specific initial state. The authors resolve this with hierarchical data generation: for each conditioning ensemble $e$, they first draw a coarse initial state $x_0^{(e)} \sim P(X_0)$ retaining only Fourier modes with $0 < |k| \le 8$ on a 2D periodic domain (196 real coordinates per field), and then sample $n$ independent fine-scale completions $z_0^{(e,i)} \sim P(Z_0 \mid X_0 = x_0^{(e)})$. A high-resolution numerical solver ($128^2$ to $1024^2$ grids) evolves each full state to time $T$ and projects the endpoint back to the coarse modes. Splits are partitioned by whole conditioning ensembles (80 train, 10 validation, 10 test), with 10,000 reference futures per test condition so every test observation is unseen and statistically well resolved.

Because standard pooled FID is insensitive to spatial misalignment, a model that places realistic vortices in the wrong location can still score well. The benchmark therefore adopts Spatial FID, which keeps intermediate spatial Inception features, and computes the conditional Fréchet distance on 10,000 reference versus 10,000 generated samples for each test condition $e$ before averaging over the 10 test conditions (`csFID-10k`):

$$d_e = \|m_e - \widehat{m}_e\|^2 + \operatorname{tr}\!\Bigl[C_e + \widehat{C}_e - 2\bigl(C_e^{1/2}\widehat{C}_e C_e^{1/2}\bigr)^{1/2}\Bigr]$$

Perturbation checks on Euler fields confirm that `csFID-10k` penalizes spatial flips much more strongly than pooled FID and aligns closely with Fourier-space sliced Wasserstein-2 distance and conditional-mean error.

**2. Cascaded Stochastic Interpolant: composing short transitions under a fixed supervision budget**

Direct forecasters (Direct SI and EDM) train exclusively on endpoint pairs $(X_0, X_T)$, forcing the generative drift in auxiliary diffusion time $\tau \in [0, 1]$ to absorb the entire physical evolution from $0$ to $T$ at once. Cascaded SI partitions $[0, T]$ into $S$ equal segments with grid points $t_i = iT/S$, learns each single-segment transition $K_i(x, \cdot) = P(X_{t_{i+1}} \in \cdot \mid X_{t_i} = x)$, and generates forecasts sequentially via $\widehat{X}_{t_{i+1}} \sim \widehat{K}_i(\widehat{X}_{t_i}, \cdot)$ starting from $\widehat{X}_0 = x_0$. All transitions share a single circular-convolution U-Net (channel widths 64, 128, 256; ~1.52M parameters on Euler) operating on $32 \times 32$ reconstructions and conditioned on segment start and end times $(t_i, t_{i+1})$, so cascading gains expressivity through function composition rather than extra parameters.

To prevent cascading from winning merely by seeing more training pairs, the protocol enforces a harsh equal-budget constraint: every model receives exactly $B = 16{,}000$ supervised pairs and $30{,}000$ optimizer updates. Direct SI and EDM use one endpoint pair from all 200 trajectories per training ensemble, whereas depth-$S$ Cascaded SI uses all $S$ transitions from only $200/S$ trajectories per ensemble. Deeper cascades thus observe fewer distinct trajectories and incur $S$ sequential SDE integrations with compounding error.

**3. Rotation-OU Analytic Model: deriving the approximation-versus-memory trade-off**

To explain why an intermediate depth is often optimal while cascading can fail outright on simple systems, the paper first establishes two general mechanisms for smooth dynamics. On the approximation side, repeated nonlinear interactions push the conditional mean outside any fixed function class (such as quadratic polynomials) at rate $t^n/n!$, whereas composing short maps from the same class can recover the long-horizon map. On the memory side, coarse-graining destroys Markovianity: resampling compatible fine scales at every cascade step averages out persistent subgrid forcing, so an infinitely fine cascade of exact transitions collapses toward a deterministic mean-velocity flow whose error is bounded below by the true conditional standard deviation.

The authors then introduce an exactly solvable 2D rotating system where an observed state $Y_t \in \mathbb{R}^2$ rotates at angular velocity $\omega c$ (with observed $c \sim \operatorname{Unif}[-1,1]$) while driven by an unobserved stationary OU process $H_t$ (forgetting rate $\kappa$) and independent white noise:

$$\mathrm{d}H_t = -\kappa H_t\,\mathrm{d}t + \sqrt{2\kappa}\,\mathrm{d}B_t, \qquad \mathrm{d}Y_t = \bigl(\omega c J Y_t + \beta_\rho R(\omega c t) H_t\bigr)\,\mathrm{d}t + \sigma_\rho\,\mathrm{d}W_t$$

By calibrating $\beta_\rho$ and $\sigma_\rho$, the endpoint conditional distribution $Y_T \mid (Y_0=y, c) \sim \mathcal{N}(R(\omega c T)y, qI_2)$ remains identical for all $\rho \in [0, 1)$, while $\rho$ isolates the fraction of endpoint variance carried by the persistent hidden process. For an SI approximating each segment's rotation mean by a quadratic polynomial, Theorem 3.1 proves that when $\rho = 0$ the squared Wasserstein-2 error vanishes as $O(S^{-2})$; for $0 < \rho < \rho_*$, a finite global optimum $S^\star \ge 2$ strictly beats both Direct SI and infinite depth, scaling as $\rho^2 S^\star(\rho) \propto \omega^4$ as $\rho \downarrow 0$. Stronger hidden coupling ($\rho$) therefore favors shallower cascades, more oscillatory observation dependence ($\omega$) favors deeper ones, and when $\omega = 0$ (an easy direct map) any cascade hurts whenever $\rho > 0$.

**4. Five-System Benchmark & State Design: decoupling nonlinearity, chaos, and intermediate state completeness**

The five 2D periodic PDE systems span distinct dynamical regimes: **Euler** vorticity flow (nonlinear self-advection coupling fine and coarse scales), **SQG** surface buoyancy flow (same transport structure as Euler, but with velocity much more sensitive to fine scales), **heterogeneous damped waves** (linear and nonchaotic, with shape-dependent hidden fine displacement and random initial velocity kicks), **nonlinear Klein–Gordon** (dispersive waves with a local cubic restoring force), and a **passive scalar** advected and diffused by a steady cellular flow (linear evolution with independent Gaussian fine scales, yielding a Gaussian conditional with affine mean and observation-independent covariance).

This suite deliberately separates nonlinearity and chaos from the difficulty of learning the conditional map. Moreover, for second-order wave dynamics, conditioning only on coarse displacement discards directional velocity memory across cascade steps: composing deterministic displacement-only regressors causes correlation with the true conditional mean to drop from 0.73 after one step to 0.11 after five, whereas adding a two-frame velocity proxy (initialized to zero at $t=0$ and rolled forward from generated states) raises it from 0.65 to 0.87.

### Loss & Training
For each normalized pair $(a, b)$, the stochastic interpolant draws $\tau \sim \operatorname{Unif}[0, 1]$ and $z \sim \mathcal{N}(0, I)$ to form $I_\tau = (1-\tau)a + \tau b + \sigma(1-\tau)\sqrt{\tau}\,z$ and target $R_\tau = b - a - \sigma\sqrt{\tau}\,z$, minimizing the drift objective $\frac{1}{2}\|b_\theta\|^2 - b_\theta \cdot R_\tau$ with antithetic draws $(z, -z)$ and gradient clipping at norm 1; sampling integrates the SDE via Euler–Maruyama. EDM uses Karras et al.'s conditional denoising preconditioning with a deterministic Heun sampler. All models train in float32 for $30{,}000$ Adam steps (batch size 256) with EMA weights. Hyperparameters, checkpoints, and $S^\star \in \{1, 2, 5, 10, 20, 40\}$ are selected on the 10 validation ensembles (100 samples per condition) by the unbiased energy distance $\widehat{\mathrm{ED}}_U$, while sampler step counts are calibrated separately on a step ladder using the V-statistic $\widehat{\mathrm{ED}}_V$.

## Key Experimental Results

### Main Results
Test `csFID-10k` (lower is better; mean ± SEM over 10 unseen test conditions with 10,000 reference samples each) comparing Direct SI, EDM, and validation-selected Cascaded SI across all five physical systems:

| System | Dynamics | Direct SI | EDM | Cascaded SI | Selected $S^\star$ | Gain vs. Best Direct |
| --- | --- | --- | --- | --- | --- | --- |
| Euler | Nonlinear vorticity transport | $57.26 \pm 3.35$ | $56.32 \pm 3.74$ | **$16.32 \pm 1.14$** | 10 | ~3.5x lower |
| SQG | Stronger fine-scale nonlinear transport | $138.48 \pm 23.09$ | $118.62 \pm 21.67$ | **$51.24 \pm 8.32$** | 10 | ~2.3x lower |
| Heterogeneous waves | Linear nonchaotic scattering waves | $115.86 \pm 6.76$ | $123.04 \pm 7.07$ | **$36.66 \pm 1.78$** | 5 | ~3.2x lower |
| Nonlinear Klein–Gordon | Nonlinear dispersive waves | $98.48 \pm 6.18$ | $92.37 \pm 5.43^\dagger$ | **$16.24 \pm 1.55$** | 20 | ~5.7x lower |
| Passive scalar | Linear Gaussian advection-diffusion | $8.67 \pm 0.28$ | **$7.88 \pm 0.31$** | $8.67 \pm 0.28$ | 1 | None (cascading hurts) |

Note: $^\dagger$ marks an EDM hyperparameter at the edge of its search grid on Nonlinear Klein–Gordon; on Passive scalar, validation selects $S^\star = 1$, so Cascaded SI coincides with Direct SI.

### Ablation Study
Full test `csFID-10k` sweep across cascade depths $S \in \{1, 2, 5, 10, 20, 40\}$ for all five systems (best SI depth per system in bold):

| Cascade Depth $S$ | Euler | SQG | Heterogeneous waves | Nonlinear Klein–Gordon | Passive scalar |
| --- | --- | --- | --- | --- | --- |
| 1 (Direct SI) | $57.26 \pm 3.35$ | $138.48 \pm 23.09$ | $115.86 \pm 6.76$ | $98.48 \pm 6.18$ | **$8.67 \pm 0.28$** |
| 2 | $53.60 \pm 3.28$ | $83.25 \pm 16.31$ | $71.23 \pm 3.91$ | $99.75 \pm 5.89$ | $18.75 \pm 1.17$ |
| 5 | $22.94 \pm 2.55$ | **$43.57 \pm 8.79$** | **$36.66 \pm 1.78$** | $53.10 \pm 7.30$ | $32.97 \pm 1.61$ |
| 10 | **$16.32 \pm 1.14$** | $51.24 \pm 8.32$ | $44.51 \pm 2.34$ | $22.50 \pm 5.40$ | $41.14 \pm 2.36$ |
| 20 | $17.86 \pm 0.87$ | $89.08 \pm 7.56$ | $58.28 \pm 2.58$ | **$16.24 \pm 1.55$** | $56.95 \pm 2.79$ |
| 40 | $23.29 \pm 1.50$ | $86.98 \pm 12.00$ | $62.81 \pm 3.25$ | $18.23 \pm 2.05$ | $75.21 \pm 4.74$ |

Controlled appendix ablations rule out key confounders. Matching the inference network function evaluations (NFE) of Direct SI and EDM to Cascaded SI (up to 800 NFE on Euler and 6,400 NFE on NLKG) changes direct scores by at most 1–2%. Increasing Euler training-condition diversity 10x ($800 \times 20$) improves Direct SI from $59.88$ to $49.11$, still roughly 3x worse than Cascaded SI ($16.63$) trained on 80 ensembles. Training on a realistic single-trajectory-per-initial-condition dataset (16,000 distinct initial states) yields $14.70 \pm 0.48$ for Cascaded SI ($S=10$) versus $44.20 \pm 3.29$ for Direct SI. Anchoring every cascade segment on $X_0$ consistently improves Passive scalar across all $S \ge 2$ (e.g., $75.21 \to 50.15$ at $S=40$, though error still rises with depth), but brings no gain on Euler at any tested depth.

### Key Findings
- **Direct forecasters produce plausible samples from the wrong conditional**: On Euler and heterogeneous waves, Direct SI and EDM generate locally realistic fields, yet their 10,000-sample conditional means are washed out and their pointwise standard deviations are nearly uniform; longer training overfits training conditions while degrading test performance.
- **Neither nonlinearity nor chaos is necessary for cascading to help**: Heterogeneous waves are linear and nonchaotic with an affine conditional mean, yet cascading cuts `csFID-10k` by more than 3x because the conditional covariance depends on the observation; conversely, on the linear passive scalar with constant covariance, every added cascade stage worsens error monotonically ($8.67 \to 75.21$).
- **Optimal cascade depths are finite and follow theoretical trends**: All four benefiting systems achieve their lowest test error at an intermediate depth ($S=5$ for SQG and waves, $S=10$ for Euler, $S=20$ for Klein–Gordon). Because fine scales couple more strongly to velocity in SQG than in Euler, SQG prefers a shallower cascade (5 vs. 10) and yields a smaller gain (2.3x vs. 3.5x), matching the rotation-OU prediction for larger $\rho$.
- **Large-depth degradation combines memory loss with finite-budget compounding**: Under fixed 16,000 supervised pairs, deeper cascades see fewer trajectories and stack more sampler integrations, so even anchoring on $X_0$ cannot prevent error from rising at large $S$.

## Highlights & Insights
- **Breaking the evaluation bottleneck with hierarchical conditional ensembles**: Pairing each coarse initial state with 10,000 fine-scale simulations and scoring with `csFID-10k` exposes a subtle failure mode—visually convincing samples with collapsed conditional geometry—that marginal metrics and single-trajectory scores miss.
- **An unusually clean solvable model of a practical engineering trade-off**: By calibrating $\beta_\rho$ and $\sigma_\rho$ so the target endpoint distribution is invariant to $\rho$, the rotation-OU model isolates hidden-state memory from direct-map difficulty and yields the sharp scaling law $\rho^2 S^\star(\rho) \propto \omega^4$.
- **Rigorously controlled comparisons transferable to broader scientific forecasting**: Holding supervised transition count and update budget fixed—and confirming 3x gains under matched NFE and one-trajectory-per-condition training—provides a blueprint directly applicable to ensemble weather prediction, subgrid parameterization, and multiscale inverse problems.

## Limitations & Future Work
- **Qualitative rather than quantitative depth prediction for PDEs**: The authors note that the rotation-OU theory does not yet predict the exact optimal $S^\star$ of a given PDE a priori; practical diagnostics for measuring subgrid coupling strength and persistence time remain open.
- **Linear inference overhead and fixed network scale**: Cascading multiplies inference cost by $S$ (reaching 6,400 NFE for Klein–Gordon at $S=20$), and all experiments use a compact ~1.5M-parameter U-Net; scaling model capacity or dataset size by orders of magnitude could shift the crossover point between direct and cascaded forecasting.
- **Limited test-condition count and 2D periodic scope**: Each benchmark has 10 test conditioning ensembles on $32 \times 32$ periodic coarse grids; combining non-Markovian conditioning (such as short history windows or latent filtering) with fast distilled samplers is a promising direction to cut NFE while curbing deep-cascade memory loss.

## Related Work & Insights
- **vs GenCast (Price et al., 2025) & Autoregressive Fluid Diffusion (Kohl et al., 2026)**: Prior systems cascade fixed dataset time steps mainly out of operational convenience without measuring conditional-distribution fidelity; this paper supplies ground-truth conditional ensembles and theory showing that finer steps are not always better and can actively harm easy forecasts.
- **vs Probabilistic Forecasting with Stochastic Interpolants (Chen et al., 2024; Albergo et al., 2025)**: While adopting the same conditional SI formulation, this work reveals that direct long-horizon SIs can severely mislearn conditional means and spreads under finite capacity, and demonstrates that cascading them restores conditional accuracy.
- **vs Mori–Zwanzig Reduced Dynamics & Optimal Prediction (Chorin et al., 2000; 2002)**: Classical coarse-graining theory establishes that eliminating fine scales introduces non-Markovian memory terms; this paper connects that memory loss directly to function-approximation error in modern generative models to explain finite optimal cascade depths.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First large-scale conditional-ensemble benchmark revealing distributional failures of direct generative PDE forecasters, paired with an exact theoretical trade-off for cascading.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong five-system PDE suite with 10,000-sample test ensembles plus matched-NFE, single-trajectory, diversity, and anchoring ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp framing, seamless alignment between the solvable model and PDE findings, and disciplined, well-scoped claims.
- Value: ⭐⭐⭐⭐⭐ High methodological and benchmark value for ensemble weather forecasting, turbulent flow emulation, and multiscale scientific machine learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction](test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction.md)
- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)
- [\[ICLR 2026\] ARROW: An Adaptive Rollout and Routing Method for Global Weather Forecasting](../../ICLR2026/physics/arrow_an_adaptive_rollout_and_routing_method_for_global_weather_forecasting.md)
- [\[NeurIPS 2025\] From Simulations to Surveys: Domain Adaptation for Galaxy Observations](../../NeurIPS2025/physics/from_simulations_to_surveys_domain_adaptation_for_galaxy_observations.md)

</div>

<!-- RELATED:END -->
