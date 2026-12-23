---
title: >-
  [Paper Note] Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting
description: >-
  [NeurIPS 2026][Time Series][Probabilistic Weather Forecasting] Addressing the multiplicative inference bottleneck of multi-step diffusion models scaling with horizon and ensemble size, Tyche introduces a destination-aware average-velocity flow framework with JVP-regularized rectification and curriculum CRPS calibration, delivering calibrated 1-NFE ensemble forecasts with 12x-45x speedup.
tags:
  - NeurIPS 2026
  - Time Series
  - Probabilistic Weather Forecasting
  - One-Step Flow Matching
  - Ensemble Forecasting
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06916](https://arxiv.org/abs/2605.06916)  
**OpenReview**: [https://openreview.net/forum?id=JTuJz4sg7i](https://openreview.net/forum?id=JTuJz4sg7i)  
**Code**: [https://github.com/Sunxkissed/Tyche](https://github.com/Sunxkissed/Tyche)  
**Area**: Time Series  
**Keywords**: Probabilistic Weather Forecasting, One-Step Flow Matching, Average-Velocity Field, Jacobian-Vector Product, Curriculum CRPS Calibration  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/](https://en.papernotes.org/NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting/)  

## TL;DR
To tackle the severe inference bottleneck of multi-step generative weather forecasters, Tyche models the conditional predictive distribution via a destination-aware average-velocity flow with Jacobian-vector product (JVP) rectification for distillation-free 1-NFE sampling, combined with curriculum CRPS rollouts to mitigate autoregressive error accumulation, matching multi-step diffusion quality while running 12x–45x faster.

## Background & Motivation
Medium-range global weather forecasting plays a pivotal role in flight routing, renewable energy management, agricultural resilience, and disaster mitigation. Because atmospheric dynamics are inherently chaotic, infinitesimal initial perturbations amplify exponentially over time, requiring operational forecasters to produce calibrated probability distributions over plausible futures rather than a single deterministic projection. Although modern deterministic machine-learning systems like Pangu-Weather, GraphCast, and NeuralGCM achieve competitive root mean squared errors against operational numerical weather prediction (NWP), their mean-squared-error objectives inevitably succumb to severe over-smoothing at longer horizons, failing to capture high-impact extreme events. Recently, diffusion-based systems like GenCast, ARCI, and ERDM have restored sharp spectra and physically coherent uncertainty, yet their practical deployment is hindered by staggering computational overheads.

The core tension in data-driven probabilistic forecasting stems from a compound inference scaling bottleneck: the total number of neural function evaluations (NFEs) scales multiplicatively as $\mathcal{O}(L \times K \times N_{\text{NFE}} \times M)$ across rollout horizon $L$, ensemble size $K$, denoising steps per transition $N_{\text{NFE}}$, and per-step cost $M$. Operational meteorology typically demands 20 to 50 ensemble members rolled out over 10 to 15 days, meaning that iterative multi-step diffusion or standard flow matching models ($N_{\text{NFE}} \ge 20$) require tens of minutes to hours of GPU computation. Existing single-step attempts, such as consistency distillation (Swift), are structurally constrained to teacher-distillation paradigms and frequently experience acute distributional drift and error explosion during recursive autoregressive rollouts.

This paper tackles the challenge by reconsidering the transport formulation for geophysical fields: standard continuous-time flow matching parameterizes an instantaneous velocity field that necessitates numerical ODE integration at test time; conversely, interval-averaged velocity transport can mathematically make one-step generation intrinsic rather than distilled. **Core idea: formulate conditional one-step transport via a destination-aware average-velocity flow supervised by an efficient forward-mode Jacobian-vector product (JVP) rectification objective without explicit Jacobians, combined with short-horizon curriculum CRPS rollout finetuning to anchor on-policy temporal consistency and prevent autoregressive error accumulation.**

## Method

### Overall Architecture
Given the observed atmospheric condition $c = x^\tau \in \mathbb{R}^{C \times H \times W}$, Tyche models the conditional distribution of the future state $x = x^{\tau+1}$ in a single forward pass. The overall architecture consists of three integrated components: first, a destination-aware average-velocity flow formulation that directly predicts the finite-interval transport vector from Gaussian noise to the target state, supervised via forward-mode automatic differentiation (JVP) to bypass numerical ODE integration; second, an isotropic Swin-style Transformer (IsoSwin) backbone operating at native spatial resolution, leveraging local window attention, cyclic shifts, and 2D axial rotary position embeddings (RoPE) to model atmospheric advection and vortex dynamics; and third, a two-stage training scheme that decouples one-step transport pretraining from curriculum autoregressive CRPS finetuning for reliable ensemble calibration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Weather condition $x^\\tau$ and Gaussian noise $\\epsilon$"] --> B["Destination-Aware Average-Velocity Flow<br/>JVP-regularized rectification objective"]
    B --> C["Isotropic Swin Transformer Backbone<br/>Local window attention and 2D axial RoPE"]
    C --> D["Single-Step Endpoint Transport<br/>$\\hat{x}^{\\tau+1} = \\epsilon - u_\\theta(\\epsilon, 0, 1, x^\\tau)$"]
    D --> E["Curriculum CRPS Calibration Finetuning<br/>Short-horizon rollout mitigating drift"]
    E --> F["Output: 1-NFE parallel calibrated ensemble forecast"]
```

### Key Designs

**1. Destination-Aware Average-Velocity Flow with JVP Rectification: Bypassing Numerical Integration for 1-NFE Sampling**  
To eliminate the iterative ODE integration required by standard continuous-time flow matching, Tyche learns the destination-conditioned average velocity required to transport the noisy state from flow time $t$ to destination time $r$ ($0 \le r < t \le 1$): $u^\star(z_t, r, t, x^\tau) \triangleq \frac{1}{t-r}\int_r^t v(z_s, s, x^\tau)\,\mathrm{d}s = \frac{z_t - z_r}{t-r}$. Because direct integration is intractable during training, the authors exploit the total derivative identity $u^\star = v_t - (t-r)\frac{\mathrm{d}}{\mathrm{d}t}u^\star$, where $\frac{\mathrm{d}}{\mathrm{d}t}u^\star \triangleq v_t \partial_z u^\star + \partial_t u^\star$. Crucially, this total derivative is equivalent to a Jacobian-vector product (JVP) between the velocity Jacobian and the tangent vector $[v_t, 0, 1]$, computed efficiently using forward-mode automatic differentiation without explicitly instantiating high-dimensional Jacobians. The resulting rectified target is:
$$u_{\mathrm{tgt}}(z_t, r, t, x^\tau) = v_t - (t-r)\left(v_t \partial_z u_\theta^\star + \partial_t u_\theta^\star\right)$$
Optimized with mean-squared error $\mathcal{L}_{\text{ave}}(\theta) = \mathbb{E}\left[ \| u_\theta(z_t, r, t, x^\tau) - \operatorname{sg}(u_{\text{tgt}}) \|_F^2 \right]$, the model achieves single-step generation at test time by evaluating the field at the pure noise endpoint ($t=1, r=0$): $\hat{x}^{\tau+1} = \epsilon - u_\theta(\epsilon, 0, 1, x^\tau)$ in exactly 1-NFE.

**2. Isotropic Swin Backbone with 2D Axial RoPE: Preserving Fine-Scale Meteorological Coherence**  
Standard hierarchical vision transformers discard sub-grid meteorological structures and sharp atmospheric fronts through downsampling and pooling. To retain fine-grained spatial fidelity across surface and upper-air pressure levels, Tyche implements an isotropic Swin Transformer (IsoSwin) featuring 12 blocks with a hidden dimension of 1024 (totaling approximately 910M parameters). Atmospheric conditions $x^\tau$ and noisy latents $z_t$ are concatenated channel-wise, patchified, and injected with learned absolute geographical embeddings $P_{\text{abs}}$. Source time $t$ and destination time $r$ are encoded via independent sinusoidal embeddings and MLPs, modulating each block through Adaptive RMSNorm (scale, shift, and zero-initialized residual gates). Attention is computed within local $10 \times 10$ windows, alternating with $5 \times 5$ cyclic shifts across successive layers for teleconnection modeling. Furthermore, 2D Axial Rotary Position Embeddings (RoPE) are applied to queries and keys along both spatial axes, imbuing self-attention with relative translational and rotational awareness tailored to planetary advection, Rossby waves, and cyclonic vortices.

**3. Short-Horizon Curriculum CRPS Calibration: Mitigating Autoregressive Drift and Ensemble Collapse**  
Although Stage I accurately learns the conditional transport, recursive weather forecasting compounds single-step discretization truncation errors. Theorem 1 formalizes this by bounding the $H$-step rollout error under the latitude-weighted Wasserstein-1 metric as $W_{1,w}(\mu_H^\theta, \mu_H^\star) \le \sum_{j=0}^{H-1} \Lambda^{H-1-j}\mathbb{E}_{c \sim \mu_j^\theta}[\delta_\theta(c)]$, where $\Lambda > 1$ represents atmospheric chaos. This underscores that the local defect must be minimized on the model's own drifted trajectory distribution $\mu_j^\theta$ (on-policy). In Stage II, Tyche rolls out small ensembles ($K=2$) autoregressively and optimizes the empirical Continuous Ranked Probability Score (CRPS) at the rollout terminal state:
$$\mathcal{L}_{\mathrm{CRPS}}(l) = \frac{1}{K}\sum_{k=1}^K \|\hat{x}_k^{\tau+l} - x^{\tau+l}\|_1 - \frac{1}{2K^2}\sum_{k=1}^K \sum_{k'=1}^K \|\hat{x}_k^{\tau+l} - \hat{x}_{k'}^{\tau+l}\|_1$$
Because the mathematical expectation of the 1D CRPS is equivalent to the Wasserstein-1 distance with $L_1$ cost ($\mathbb{E}[\mathcal{L}_{\text{CRPS}}] \equiv W_{1,w}(\hat{P}, P^\star)$), this loss acts as an exact, differentiable proxy to minimize the theoretical bound. The first term enforces accuracy while the second term rewards ensemble spread, preventing collapse. Crucially, the curriculum horizon is restricted to short rollouts ($R_m = 1 \to 2$ steps), correcting error accumulation at its root while avoiding chaotic gradient explosions and over-smoothing associated with long backpropagation trajectories.

### Loss & Training
The training pipeline consists of two distinct stages:
1. **Stage I (One-Step Flow Pretraining)**: Trained from scratch on 69 atmospheric and surface variables for 300 epochs using the JVP-rectified MSE objective $\mathcal{L}_{\text{ave}}$. Optimized using AdamW with weight decay $10^{-4}$, initial learning rate $10^{-4}$ decayed to $10^{-6}$ via cosine annealing.
2. **Stage II (Curriculum Probabilistic Calibration)**: Finetuned on autoregressive rollouts using empirical CRPS with ensemble size $K=2$ and learning rate fixed at $10^{-5}$. The curriculum advances from $R_1=1$ step (15 epochs) to $R_2=2$ steps (15 epochs), supervising only the terminal forecast state.

## Key Experimental Results

### Main Results
Evaluated on the ERA5 reanalysis dataset at 1.5° resolution ($120 \times 240$ grid, 6-hour interval, 69 total channels) using training data from 1979–2017, validation from 2018–2019, and testing on 2020.

The table below presents latitude-weighted RMSE comparisons for single-member deterministic evaluation across 10-meter u-wind (u10), 2-meter temperature (t2m), and mean sea level pressure (mslp):

| Model | NFE | 6-Hour (u10/t2m/mslp) | 1-Day (u10/t2m/mslp) | 3-Day (u10/t2m/mslp) | 7-Day (u10/t2m/mslp) | 10-Day (u10/t2m/mslp) |
|---|---|---|---|---|---|---|
| Pangu | 1 | 0.58 / 0.92 / 0.64 | 1.14 / 1.50 / 1.47 | 2.53 / 1.90 / 3.62 | 4.05 / 3.23 / 7.02 | 4.85 / 4.05 / 10.29 |
| GraphCast | 1 | **0.48** / **0.75** / 0.53 | **0.96** / 1.24 / 1.09 | 2.21 / 2.28 / 2.86 | 3.97 / 3.62 / 6.64 | 4.94 / 4.50 / 10.28 |
| ARCI | 10 | 0.89 / 1.41 / 0.95 | 1.45 / 2.40 / 1.63 | 2.75 / 3.55 / 3.50 | 5.32 / 5.23 / 8.47 | 5.92 / 6.37 / 11.26 |
| Swift | 1 | 0.85 / 1.32 / 0.88 | 1.46 / 2.32 / 1.56 | 2.81 / 3.32 / 3.26 | 5.14 / 5.11 / 7.54 | 5.24 / 5.58 / 10.49 |
| ArchesWeatherGen | 10 | 0.62 / 0.82 / 0.57 | 1.11 / 1.25 / 1.27 | 2.15 / 1.88 / 2.71 | 4.25 / 3.35 / 6.84 | 4.88 / 4.17 / 9.91 |
| **Tyche (Ours)** | **1** | 0.51 / 0.76 / **0.49** | 1.09 / **1.19** / **0.93** | **2.13** / **1.68** / **2.49** | **3.89** / **2.77** / **6.03** | **4.71** / **3.74** / **8.58** |

In operational ensemble inference on a single NVIDIA 80GB H100 GPU (20 members, 15-day rollout, 60 autoregressive transitions):

| Model | Methodology | NFE / Step | 20-member × 15-day Latency | Speedup |
|---|---|---|---|---|
| IFS-ENS (Operational NWP) | Numerical Dynamics | N/A | Hours (cluster) | - |
| GenCast | Diffusion (EDM) | 20 | ~45 mins | Baseline (1.0x) |
| ARCI | Continuous Diffusion | 20 | ~12 mins | ~3.8x |
| ArchesWeatherGen | Flow Matching Residual | 25 | ~37 mins | ~1.2x |
| **Tyche (Ours)** | **Average Flow (1-NFE)** | **1** | **~62 secs** | **12x – 45x** |

### Ablation Study
To isolate the effectiveness of the generative transport mechanism, the authors compared alternative generative strategies under identical IsoSwin architectures across 1-step and 10-step autoregressive rollouts:

| Transport Strategy | 1-NFE (Step-1 / Step-10) | 3-NFE (Step-1 / Step-10) | 10-NFE (Step-1 / Step-10) |
|---|---|---|---|
| Unified Diffusion (EDM) | – / – | 0.145 / 0.428 | 0.108 / 0.245 |
| Flow Matching (TrigFlow) | – / – | 0.134 / 0.390 | 0.101 / 0.250 |
| Consistency Model (sCM) | 0.154 / 0.462 | 0.151 / 0.454 | – / – |
| **Tyche (Average Flow)** | **0.103** / **0.242** | **0.099** / **0.237** | – / – |

### Key Findings
- **1-NFE Matches or Exceeds 10-NFE Baselines**: At 1-NFE, Tyche achieves 0.103 RMSE at Step-1 and 0.242 at Step-10, outperforming 10-NFE EDM (0.108 / 0.245) while slashing the sampling budget tenfold, and vastly surpassing 1-NFE sCM (0.462 at Step-10).
- **Outperforming Deterministic Baselines at Medium-Range**: While GraphCast retains a slight edge on 1-day wind fields, Tyche achieves lower RMSE on all variables from 3 to 10 days (e.g., 7-day t2m reduced from 3.62 to 2.77, mslp from 6.64 to 6.03), avoiding conditional-mean blurring.
- **Calibrated Uncertainty and Real-World Tropical Cyclone Tracking**: Tyche's Spread-to-Skill Ratio (SSR) converges smoothly toward 1.0. In ensemble track forecasting for Typhoon Ma-on (2022) and Ernesto (2024), Tyche captures landfall and recurvature dynamics faithfully, avoiding the cross-track errors observed in operational IFS-HRES.

## Highlights & Insights
- **Internalizing Path Integrals into Destination-Aware Average Velocity**: By training the network to predict the interval-averaged velocity via forward-mode JVP without explicitly instantiating Jacobian matrices, Tyche elegantly bypasses numerical ODE solvers while preserving mathematical rigor.
- **Theoretically Founded Short-Horizon CRPS Finetuning**: Rather than unrolling computationally prohibitive long-horizon trajectories that trigger gradient instability, the authors demonstrate that 1-to-2-step rollouts effectively eliminate truncation error at its root under an exact Wasserstein proxy.
- **Millisecond-Scale Batched Ensemble Generation**: Achieving 1-NFE per transition enables all 20 ensemble members to be generated in parallel on a single modern GPU, condensing 15-day ensemble generation from 45 minutes down to 62 seconds.

## Limitations & Future Work
- **GPU Memory Footprint During Parallel Sampling**: Processing 20 full global weather fields concurrently in a single GPU memory batch requires substantial VRAM (e.g., 80GB H100), constraining edge or lower-end deployment.
- **Grid Resolution Constraints**: Experiments were conducted on 1.5° ERA5 grids ($120 \times 240$); scaling the forward JVP calculation and IsoSwin backbone to operational 0.25° resolutions ($721 \times 1440$) remains an open scaling challenge.
- **Future Directions**: Exploring memory-efficient sequence parallelism across multi-GPU setups to support 0.25° operational benchmarks, and extending average-velocity flows to intermittent, non-Gaussian variables like precipitation.

## Related Work & Insights
- **vs GenCast / ARCI**: Both represent leading diffusion architectures requiring 20+ denoising evaluations per forecast transition; Tyche matches their physical sharpness and calibration while running 12x–45x faster via intrinsic 1-NFE transport.
- **vs Swift**: Swift achieves 1-NFE forecasting through continuous-time consistency distillation from a teacher diffusion model, which suffers from compounding rollout drift; Tyche is a distillation-free average-velocity flow stabilized by curriculum CRPS.
- **vs GraphCast / Pangu-Weather**: While deterministic models offer single-forward-pass speed, they suffer from spectral decay and conditional-mean blurring beyond day 3; Tyche matches deterministic latency while delivering calibrated ensembles and realistic extremes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering destination-aware average-velocity flow with JVP rectification for global geophysical forecasting without teacher distillation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive comparisons across deterministic, generative, and NWP baselines, complemented by efficiency, ablation, and extreme typhoon track evaluations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous theoretical proofs establishing Wasserstein rollout bounds and their direct correspondence to the CRPS training objective]
- Value: ⭐⭐⭐⭐⭐ [Breaks the critical inference throughput bottleneck of generative weather prediction, advancing AI forecasting toward real-time operational readiness]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Otter Weather: Skillful and Computationally Efficient Medium-Range Weather Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/otter_weather_skillful_and_computationally_efficient_medium_range_weather_foreca/)
- [\[ICML 2026\] U-Cast: A Surprisingly Simple and Efficient Frontier Probabilistic AI Weather Forecasting](../../ICML2026/time_series/u-cast_a_surprisingly_simple_and_efficient_frontier_probabilistic_ai_weather_for.md)
- [\[NeurIPS 2026\] Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting](njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting.md)
- [\[NeurIPS 2026\] STEP: Learning STructured Embeddings for Progressive Time Series](https://en.papernotes.org/NeurIPS2026/time_series/step_learning_structured_embeddings_for_progressive_time_series/)
- [\[NeurIPS 2026\] FLAME: Flow Enhanced Legendre Memory Models for General Time Series Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/flame_flow_enhanced_legendre_memory_models_for_general_time_series_forecasting/)

</div>

<!-- RELATED:END -->
