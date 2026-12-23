---
title: >-
  [Paper Note] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting
description: >-
  [ICLR 2027][Physics & Scientific Computing][Anisotropic Operators] Proposes AnisoCast, an attention-free architecture combining latitudinal ring embedding with Strang-splitting-inspired weight-shared symmetric zonal-meridional operator composition for global S2S climate forecasting.
tags:
  - ICLR 2027
  - "Physics & Scientific Computing"
  - S2S Forecasting
  - Anisotropic Operators
  - Operator Splitting
date: 2026-12-19
content_hash: f73e91835d70591e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/) for clean math rendering, diagrams, and cross-venue search.

# Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting

**Conference**: ICLR 2027  
**arXiv**: [2602.15040](https://arxiv.org/abs/2602.15040)  
**OpenReview**: [https://openreview.net/forum?id=tU0NdZmxRD](https://openreview.net/forum?id=tU0NdZmxRD)  
**Code**: [https://github.com/zhouziyu02/AnisoCast](https://github.com/zhouziyu02/AnisoCast)  
**Area**: Physics & Scientific Computing  
**Keywords**: Subseasonal-to-Seasonal Forecasting, Anisotropic Dynamics, Operator Splitting, Spectral Mixing, Climate Forecasting  
**Web**: [https://en.papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/](https://en.papernotes.org/ICLR2027/physics/symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona/)  

## TL;DR
To address the lack of explicit coordination between zonal and meridional dynamics in existing subseasonal-to-seasonal (S2S) climate models, this paper proposes AnisoCast, an attention-free architecture pairing latitudinal ring embedding with a Strang-splitting-inspired weight-shared symmetric composition ($\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$), setting a new state of the art on ERA5 S2S benchmarks with over 2x--5x faster inference.

## Background & Motivation
Global subseasonal-to-seasonal (S2S) climate forecasting aims to predict atmospheric states two to six weeks ahead, supporting energy scheduling, agriculture, and disaster preparedness. While data-driven models such as PanguWeather, GraphCast, and GenCast now rival or surpass operational Numerical Weather Prediction (NWP) systems in medium-range weather forecasting up to two weeks, their skill degrades rapidly at subseasonal lead times where initial atmospheric memory fades while slower Earth-system forcings (such as ocean variability) have not yet fully taken over. To bridge this gap, recent S2S models inject spherical geometric inductive biases, including circular patching in CirT, rotation-equivariant spherical mesh message passing in EIMP, spherical harmonic teleconnection modeling in TelePiT, and Fourier embeddings in TianQuan-S2S.

However, geometry-aware representations alone do not specify how zonal and meridional interactions should be separately processed and composed. Real global atmospheric dynamics are inherently anisotropic in both physics and geometry: zonal (east--west) motion is dominated by planetary-scale wave propagation (such as Rossby waves) over a periodic longitudinal domain, whereas meridional (north--south) motion is governed by local transport of heat and momentum over a finite, bounded latitudinal domain. Existing approaches using 2D patching, equivariant message passing, or spherical harmonic aggregation still treat spatial interactions isotropically or mix directions implicitly, leaving open how to compose non-commutative directional processes ($\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$) without accumulating ordering bias over long S2S horizons.

This paper approaches the problem by translating symmetric operator splitting from numerical integration into a latent-space architectural bias that unifies full-ring context with direction-specific symmetric updates. **Core idea: compress each full latitudinal ring into a single token via Anisotropic Embedding, then stack Strang-splitting-inspired Aniso Blocks using a weight-shared palindromic composition $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$—pairing spectral zonal mixing with gated convolutional meridional transport and RMSNorm to preserve zero-frequency background information—achieving state-of-the-art direct S2S forecasting at linear complexity in latitude.**

## Method

### Overall Architecture
AnisoCast targets direct global bi-weekly S2S forecasting: given an initial atmospheric state tensor $\bm{X}_{t_0} \in \mathbb{R}^{K \times H \times W}$ covering $K$ meteorological variables across $H$ latitude bands and $W$ longitude points, the model predicts the 14-day mean fields for weeks 3--4 ($\hat{\bm{Y}}_{15:28}$) and weeks 5--6 ($\hat{\bm{Y}}_{29:42}$) in a single forward pass. The pipeline consists of three stages: **Anisotropic Embedding** compresses each complete latitudinal ring into one ring token to form a length-$H$ sequence; $L$ stacked **Aniso Blocks** evolve these latent tokens through dedicated **Zonal and Meridional Operators** arranged in a **Weight-Shared Symmetric Composition** with **RMSNorm** throughout; and a lightweight linear decoder projects the evolved channel representations back to the longitude-resolved physical grid.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Initial Global State<br/>K × H × W"] --> AE["Anisotropic Embedding<br/>Conv(1×W) per latitudinal ring → H × C"]
    subgraph AB["L Stacked Aniso Blocks (Weight-Shared Symmetric Composition)"]
        direction TB
        Z1["Zonal Operator Z<br/>Channel-wise FFT complex mixing"] --> M1["Meridional Operator M<br/>Gated 1D conv along latitude"]
        M1 --> Z2["Zonal Operator Z (shared weights)<br/>RMSNorm + LayerScale residual"]
        Z2 --> FFN["RMSNorm + FFN residual update"]
    end
    AE --> AB
    AB --> DEC["Linear Decoder<br/>C → 2 × K × W and Reshape"]
    DEC --> OUT["Bi-Weekly Mean Forecasts<br/>Weeks 3–4 & Weeks 5–6"]
```

### Key Designs

**1. Anisotropic Embedding: preserving full longitudinal periodicity while separating spatial axes**

Standard vision-style climate models (such as ClimaX and FourCastNet) slice the globe into local 2D patches, fragmenting east--west planetary waves across the periodic longitude boundary ($-180^\circ$ and $180^\circ$ denote the same meridian) and producing $\mathcal{O}(HW)$ tokens that incur heavy attention costs. Inspired by circular patching in CirT, AnisoCast applies a 2D convolution $\mathrm{Conv}_{1 \times W}$ with kernel size $(1, W)$ across each full latitude band, compressing all $W$ longitude points and $K$ input variables into $C$ latent channels, followed by flattening and RMSNorm:

$$\bm{E}^{(0)} = \mathrm{RMSN}\left(\mathrm{Flat}\left(\mathrm{Conv}_{1 \times W}(\bm{X}_{t_0})\right)\right) \in \mathbb{R}^{H \times C}$$

This projection internalizes the entire periodic longitudinal context into each ring token's feature channels while reserving the sequence axis exclusively for the bounded meridional dimension. Every token immediately accesses full-ring east--west context across the date line, and the backbone sequence length shrinks from a 2D grid to just $H$ latitude rings.

**2. Zonal and Meridional Operators: direction-specific mixing tailored to atmospheric physics**

Once longitude and latitude are decoupled across the channel and sequence axes, AnisoCast replaces generic 2D mixing or self-attention with two complementary operators. For zonal dynamics encoded inside each token's $C$ channels, the **Zonal Operator** $\mathcal{Z}$ applies a 1D Fast Fourier Transform along the channel dimension, modulates both amplitude and phase with a learnable complex weight $\bm{W}_{\mathcal{Z}} \in \mathbb{C}^C$ initialized near identity, and transforms back via inverse FFT:

$$\mathcal{Z}(\bm{E}^{(l-1)}) = \mathrm{iFFT}\left(\bm{W}_{\mathcal{Z}} \odot \mathrm{FFT}(\bm{E}^{(l-1)})\right)$$

This global spectral mixing captures long-range longitudinal dependencies in $\mathcal{O}(C \log C)$ time per ring. In the orthogonal direction, the **Meridional Operator** $\mathcal{M}$ operates along the latitude sequence $H$ via two 1D convolutions of kernel size $k$ (default $k=7$) arranged in a gated architecture followed by a linear projection $\bm{W}_{\mathrm{proj}}$:

$$\mathcal{M}(\bm{E}^{(l-1)}) = \left(\mathrm{Conv}(\bm{E}^{(l-1)}) \odot \sigma(\mathrm{Conv}_{\mathrm{gate}}(\bm{E}^{(l-1)}))\right)\bm{W}_{\mathrm{proj}}$$

The sigmoid gate adaptively regulates local north--south information exchange across neighboring latitude bands. Eliminating pairwise attention across rings yields a backbone complexity of $\mathcal{O}(H(C^2 + C\log C + Ck))$ per block, scaling linearly with $H$ and independently of $W$.

**3. Weight-Shared Symmetric Composition: curbing non-commutative error accumulation via Strang splitting**

Atmospheric evolution can be abstracted as a coupled flow $\partial \mathbf{u}/\partial t = (\mathcal{A} + \mathcal{B})\mathbf{u}$ combining zonal wave dynamics $\mathcal{A}$ and meridional transport $\mathcal{B}$. In discretized linear form, these operators generally do not commute ($\mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A} \neq \mathbf{0}$). Sequential first-order Lie--Trotter splitting incurs $\mathcal{O}(\tau^2)$ local error and introduces systematic ordering bias when composed repeatedly over long horizons, whereas symmetric second-order Strang splitting $\exp(\frac{\tau}{2}\mathbf{A})\exp(\tau\mathbf{B})\exp(\frac{\tau}{2}\mathbf{A})$ enforces time-reversal symmetry and reduces local error to $\mathcal{O}(\tau^3)$. Translating this principle into latent space, each Aniso Block applies a palindromic $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$ update in which the two outer Zonal Operators **share weights**, followed by a LayerScale-modulated FFN residual branch:

$$\bm{E}' = \bm{E}^{(l-1)} + \bm{\gamma}_1 \odot \left(\mathcal{Z} \circ \mathrm{RMSN} \circ \mathcal{M} \circ \mathrm{RMSN} \circ \mathcal{Z}\right)\left(\mathrm{RMSN}(\bm{E}^{(l-1)})\right)$$

$$\bm{E}^{(l)} = \bm{E}' + \bm{\gamma}_2 \odot \mathrm{FFN}\left(\mathrm{RMSN}(\bm{E}')\right)$$

Weight sharing mirrors applying the same half-step generator on both sides of the meridional update, mitigating ordering bias while saving parameters. Ablations confirm that weight-shared $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$ outperforms both unshared $\mathcal{Z}_1 \circ \mathcal{M} \circ \mathcal{Z}_2$ and the reversed symmetric variant $\mathcal{M} \circ \mathcal{Z} \circ \mathcal{M}$.

**4. RMSNorm Over LayerNorm: preserving zero-frequency background state**

Although LayerNorm is standard in S2S Transformers, the authors show in Appendix C that mean-centering inside the LayerNorm core zeroes out the DC (zero-frequency) component of each ring token's channel-wise DFT ($\mathcal{F}(\mathrm{LN}_0(\bm{z}))_0 = 0$). In S2S forecasting, this channel mean can carry slow-varying background-state information critical for long-horizon skill. RMSNorm rescales features by their root mean square without recentering, preserving all spectral coefficients—including the zero-frequency component—up to a single positive scaling factor. Replacing LayerNorm with RMSNorm throughout the embedding and Aniso Blocks yields a substantial accuracy gain.

### Loss & Training
AnisoCast is trained end to end under a direct forecasting paradigm. A single linear decoder projects $\bm{E}^{(L)} \in \mathbb{R}^{H \times C}$ to $2 \times K \times W$ and reshapes the output into both bi-weekly forecast tensors, minimizing the sum of latitude-weighted Mean Squared Errors over weeks 3--4 and weeks 5--6:

$$\mathcal{L} = \frac{1}{2KHW}\left(\left\|\hat{\bm{Y}}_{15:28} - \bm{Y}_{15:28}\right\|_{\mathcal{L}_2}^2 + \left\|\hat{\bm{Y}}_{29:42} - \bm{Y}_{29:42}\right\|_{\mathcal{L}_2}^2\right)$$

where latitude weighting $w_h = \cos(\varphi_h)$ accounts for spherical grid convergence toward the poles. The final model uses $L=7$ blocks, hidden dimension $C=256$, meridional kernel size $k=7$, decoder depth 1, MLP ratio 4.0, and dropout 0.1 (~16.58M parameters). Training runs for 20 epochs on 8 NVIDIA H20 80G GPUs with global batch size 256, AdamW (weight decay $10^{-5}$, gradient clipping 1.0), and cosine annealing from $10^{-3}$ to $10^{-4}$ under FP16 mixed precision, with FFT operations inside the Zonal Operator forced to FP32 for numerical stability.

## Key Experimental Results

### Main Results
Evaluations follow standard ERA5 S2S benchmarks at $1.5^\circ$ resolution ($121 \times 240$ grid) across $K=63$ variables (six variables at 10 pressure levels plus three surface variables), split chronologically into 1979--2016 (train), 2017 (val), and 2018 (test), with an extended 2018--2019 test reported in Appendix F.2. Below is the latitude-weighted RMSE ($\downarrow$) comparison on seven core variables from Table 1:

| Model | Lead Time | z500 (gpm) | z850 (gpm) | t500 (K) | t850 (K) | t2m (K) | u10 (m/s) | v10 (m/s) |
|-------|-----------|-----------|-----------|----------|----------|---------|-----------|-----------|
| ECMWF (NWP) | Weeks 3–4 | 63.674 | 42.349 | 2.067 | 2.391 | **3.232** | N/A | N/A |
| PanguWeather | Weeks 3–4 | 66.224 | 37.959 | 2.271 | 2.569 | N/A | 2.431 | 1.984 |
| CirT | Weeks 3–4 | 55.505 | 34.345 | 1.931 | 2.265 | 5.478 | 2.253 | 1.873 |
| TelePiT | Weeks 3–4 | 59.772 | 35.199 | 2.035 | 2.448 | 4.002 | 2.122 | 1.746 |
| TianQuan-S2S | Weeks 3–4 | 53.212 | 34.662 | 1.898 | 2.232 | 3.286 | 2.022 | 1.885 |
| OmniCast | Weeks 3–4 | 54.423 | 35.561 | 1.992 | 2.341 | 3.366 | 2.213 | 1.903 |
| **AnisoCast (Ours)** | **Weeks 3–4** | **51.956** | **33.453** | **1.824** | **2.145** | 3.255 | **1.994** | **1.621** |
| ECMWF (NWP) | Weeks 5–6 | 68.116 | 45.330 | 2.177 | 2.511 | 4.080 | N/A | N/A |
| CirT | Weeks 5–6 | 55.214 | 33.940 | 1.920 | 2.265 | 5.652 | 2.251 | 1.826 |
| TelePiT | Weeks 5–6 | 58.770 | 35.164 | 1.953 | 2.451 | 4.056 | 2.120 | 1.750 |
| TianQuan-S2S | Weeks 5–6 | 54.623 | 35.551 | 1.991 | 2.368 | 3.446 | 2.121 | 1.908 |
| OmniCast | Weeks 5–6 | 55.522 | 36.015 | 1.991 | 2.340 | 3.347 | 2.326 | 1.912 |
| **AnisoCast (Ours)** | **Weeks 5–6** | **52.268** | **33.437** | **1.830** | **2.156** | **3.231** | **1.993** | **1.606** |

On Anomaly Correlation Coefficient (ACC), AnisoCast ranks first across all seven variables in both forecast windows (e.g., Weeks 3--4: 0.982 on z500, 0.982 on t2m, 0.872 on u10, 0.783 on v10; Weeks 5--6: 0.982 on z500, 0.873 on u10, 0.786 on v10). Measured under batch size 1 and hidden dimension 256, AnisoCast achieves the lowest FLOPs among compared models and delivers over $2\times$ and $5\times$ inference speedups over CirT and ClimaX, respectively.

### Ablation Study
Compiled from Appendix Table 7 (latitude-weighted RMSE $\downarrow$ across weeks 3--4 and weeks 5--6), isolating each architectural decision:

| Config | W3–4 z500 | W3–4 t2m | W3–4 v10 | W5–6 z500 | W5–6 t2m | Note |
|--------|-----------|----------|----------|-----------|----------|------|
| **Full AnisoCast ($\mathcal{Z}\circ\mathcal{M}\circ\mathcal{Z}$)** | **51.956** | **3.255** | **1.621** | **52.268** | **3.231** | full model |
| w/o AE (longitude mean pooling) | 57.088 | 6.801 | 2.531 | 56.368 | 5.033 | loses longitude structure; t2m RMSE more than doubles |
| w/o ZO ($\mathcal{M}\circ\mathcal{M}$) | 61.207 | 4.061 | 3.441 | 61.543 | 3.889 | removes zonal spectral mixing; severe wind degradation |
| w/o MO ($\mathcal{Z}\circ\mathcal{Z}$) | 64.218 | 4.119 | 3.121 | 62.872 | 3.771 | removes meridional exchange; largest z500 drop |
| w/ unshared ZO ($\mathcal{Z}_1\circ\mathcal{M}\circ\mathcal{Z}_2$) | 54.124 | 3.421 | 1.822 | 55.213 | 3.501 | breaks symmetric weight sharing; degrades all metrics |
| w/o RN, w/ LN (LayerNorm) | 62.948 | 4.047 | 3.302 | 63.318 | 4.107 | removes DC component; drop rivals removing an operator |
| $\mathcal{M}\circ\mathcal{Z}\circ\mathcal{M}$ (reversed symmetric) | 52.366 | 3.292 | 1.790 | 54.447 | 3.341 | symmetric but consistently behind $\mathcal{Z}\circ\mathcal{M}\circ\mathcal{Z}$ |

### Key Findings
- **Directional complementarity and RMSNorm drive the largest gains**: Removing the Meridional Operator pushes Weeks 3--4 z500 RMSE from 51.956 to 64.218, while removing the Zonal Operator more than doubles v10 RMSE to 3.441. Strikingly, simply swapping RMSNorm for standard LayerNorm worsens z500 RMSE to 62.948, empirically confirming the importance of retaining zero-frequency channel-mean information in S2S forecasting.
- **Symmetric weight sharing and direct prediction both matter**: Untying the two outer Zonal Operators consistently hurts accuracy across all variables, and direct bi-weekly prediction substantially outperforms autoregressive rollout (Appendix Table 8, where AR degrades Weeks 3--4 z500/t2m RMSE to 56.122/5.881).
- **Robustness across resolutions, years, and non-polar regions**: AnisoCast ranks first across all three evaluated resolutions ($5.625^\circ$, $1.5^\circ$, and $0.25^\circ$, Appendix Table 6), retains the lowest RMSE on z500, z850, u10, and v10 even after excluding high latitudes $|\phi| > 60^\circ$ (Appendix F.6), and leads on the extended 2018--2019 test set, total precipitation TCC, and extreme-event metrics (CSI and SEDI).

## Highlights & Insights
- **Operator splitting as a neural block blueprint**: Translating Strang splitting into a weight-shared palindromic $\mathcal{Z} \circ \mathcal{M} \circ \mathcal{Z}$ block aligns neural architecture with non-commutative zonal--meridional coupling while avoiding quadratic self-attention.
- **Spectral explanation for RMSNorm in climate modeling**: Showing that LayerNorm annihilates the zero-frequency DFT coefficient of each latent ring token clarifies why mean-preserving normalization is critical for slow-varying climate states—an insight transferable to other physical forecasting models where absolute background fields matter.
- **Transferable anisotropic axis decoupling**: Encoding a periodic axis into channels for FFT mixing while applying local gated convolutions along a bounded orthogonal axis transfers naturally to ocean circulation forecasting, cylindrical/toroidal fluid or plasma simulations, and other spatiotemporal fields with mixed periodic and bounded coordinates.

## Limitations & Future Work
- **Deterministic objective without uncertainty quantification**: As noted in Appendix I, AnisoCast optimizes a deterministic MSE loss and does not produce ensemble spread or probabilistic skill scores, which are essential for chaotic S2S horizons; extending it with generative or ensemble frameworks remains future work.
- **Limited process-oriented S2S diagnostics**: Evaluation centers on grid-level RMSE, ACC, TCC, spectral residuals, and extreme-event indices, without yet testing canonical S2S dynamical processes such as Madden--Julian Oscillation (MJO) propagation or specific teleconnection pathways.
- **Atmosphere-only inputs and fixed bi-weekly targets**: The current model takes only 63 atmospheric variables without explicit ocean (e.g., SST), land-surface, or sea-ice boundary forcings that provide key predictability on seasonal timescales, and direct bi-weekly prediction requires training a separate model when daily trajectories are needed.

## Related Work & Insights
- **vs CirT**: Both compress full latitude rings into ring tokens to respect longitudinal periodicity, but CirT relies on $\mathcal{O}(H^2 C)$ global attention across rings without directional operator separation; AnisoCast replaces attention with spectral zonal and gated meridional operators, delivering higher accuracy and over $2\times$ faster inference.
- **vs TelePiT & EIMP**: TelePiT pairs spherical harmonics with neural ODEs for teleconnections and EIMP enforces rotational symmetries via spherical mesh message passing, yet neither explicitly composes zonal and meridional transformations symmetrically; AnisoCast achieves lower errors with a simpler, directionally decoupled backbone.
- **vs TianQuan-S2S & OmniCast**: TianQuan-S2S injects climatology priors and noise while OmniCast uses masked latent diffusion across timescales; AnisoCast surpasses both on bi-weekly S2S metrics purely through its anisotropic architectural inductive bias without external climatology inputs or iterative diffusion sampling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly translates non-commutative Strang operator splitting into a lightweight weight-shared neural block and backs RMSNorm with a crisp channel-spectral rationale.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Unified benchmarking against operational NWP and 9 data-driven baselines, backed by multi-seed, interannual, seasonal, multi-resolution, non-polar, spectral, extreme-event, and full ablation analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight alignment between physical motivation and architecture, with disciplined claims that clearly distinguish latent-space analogies from physical time integration and transparently document baseline reproduction differences.
- Value: ⭐⭐⭐⭐⭐ Sets a strong 16.58M-parameter, linear-complexity benchmark for global S2S climate forecasting with broadly transferable ideas for scientific machine learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] TianQuan-S2S: Constructing Subseasonal-to-Seasonal Global Weather Forecasting Models by Incorporating Climatology](../../ICLR2026/physics/tianquan-s2s_a_subseasonal-to-seasonal_global_weather_model_via_incorporate_clim.md)
- [\[ICLR 2027\] RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](rainatlas_a_multi-continental_dataset_for_precipitation_downscaling.md)
- [\[CVPR 2026\] PhyOceanCast: Global Ocean Forecasting with Physics-Informed Diffusion](../../CVPR2026/physics/phyoceancast_global_ocean_forecasting_with_physics-informed_diffusion.md)
- [\[ICLR 2027\] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)
- [\[NeurIPS 2025\] A Probabilistic U-Net Approach to Downscaling Climate Simulations](../../NeurIPS2025/physics/a_probabilistic_unet_approach_to_downscaling_climate_simulat.md)

</div>

<!-- RELATED:END -->
