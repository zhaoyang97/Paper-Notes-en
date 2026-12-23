---
title: >-
  [Paper Note] Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting
description: >-
  [NeurIPS 2026][Time Series][probabilistic ocean forecasting] Njord introduces a deep latent variable hierarchical GNN with spherical K-means adaptive clustering meshes and sea ice physical constraints, generating calibrated global and regional ensemble ocean forecasts in a single forward pass.
tags:
  - NeurIPS 2026
  - Time Series
  - probabilistic forecasting
  - graph neural network
  - ensemble forecasting
  - ocean dynamics
  - physical constraints
content_hash: a032dab0b9d2f013
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting/) for clean math rendering, diagrams, and cross-venue search.

# Njord: A Probabilistic Graph Neural Network for Ensemble Ocean Forecasting

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15470](https://arxiv.org/abs/2605.15470)  
**OpenReview**: [https://openreview.net/forum?id=YgZlTScsDW](https://openreview.net/forum?id=YgZlTScsDW)  
**Code**: [https://github.com/deinal/njord](https://github.com/deinal/njord)  
**Area**: Time Series  
**Keywords**: ocean dynamics forecasting, probabilistic graph neural network, ensemble forecasting, geometry-adaptive mesh, sea ice physical constraints  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting/](https://en.papernotes.org/NeurIPS2026/time_series/njord_a_probabilistic_graph_neural_network_for_ensemble_ocean_forecasting/)  

## TL;DR

Njord introduces the first conditional deep latent variable hierarchical graph neural network for high-resolution global and regional ocean forecasting, combining spherical K-means geometry-adaptive meshes with sea ice physical constraints to efficiently sample calibrated ocean ensemble forecasts in a single forward pass.

## Background & Motivation

Accurate ocean forecasting is essential for maritime navigation safety, fisheries management, coastal hazard mitigation, and global climate monitoring. For decades, numerical physical systems based on fluid dynamic partial differential equations (such as NEMO and operational GLO12 analysis and forecasting systems) have formed the backbone of operational forecasting. However, running these numerical simulators at operational global (0.25°/0.083°) and regional (kilometer-scale) resolutions incurs tremendous computational costs, typically requiring hours on large CPU supercomputing clusters. Recently developed data-driven machine learning ocean emulators (such as GLONET, WenHai, and XiHe) have shown that neural networks can match or exceed numerical physics-based systems in short-range forecasting accuracy at a fraction of the computational cost.

Nevertheless, existing machine learning ocean models are predominantly deterministic. Trained with mean squared error (MSE) objectives, they tend to predict the conditional mean of the future ocean state, thereby severely smoothing over fine-scale dynamic variance such as mesoscale eddies and ocean fronts, while failing to quantify the dynamic uncertainty stemming from chaotic ocean dynamics. In operational decision-making, where risk mitigation relies on confidence intervals and the full spectrum of extreme scenarios (e.g., storm surges, marginal ice zone shifts, or abrupt current deflections), a single deterministic trajectory is fundamentally insufficient. While diffusion models (e.g., GenCast) and CRPS-based generative models have emerged in weather forecasting, no comparable high-resolution probabilistic generative model has been developed for depth-resolved ocean physics across global and regional domains.

The ocean domain presents distinct structural challenges compared to the atmosphere, including irregular land coastlines, narrow straits and bays, vertical bathymetric stratifications, and strict physical boundary conditions for sea ice concentration and thickness. Standard icosahedral or regular latitude-longitude meshes frequently sever marine hydrodynamic connectivity when masking out land, and unconstrained autoregressive rollouts suffer from runaway unphysical ice accumulation in ice-free basins. **Core Idea: construct a generative ocean forecasting system using hierarchical graph neural networks and deep latent variables, introducing spherical K-means clustering meshes that conform to complex ocean geometry alongside soft-clamping and density channel physical constraints, trained via ELBO and afCRPS to produce physically consistent high-resolution ensemble ocean forecasts in a single forward pass.**

## Method

### Overall Architecture

Njord formulates ocean forecasting as conditional spatio-temporal sequence modeling: given past ocean states over $p=2$ steps $X_{t-2:t-1}$ and multi-source forcing fields $F^{t-2:t}$ covering past and future windows (including static features like bathymetric depth and distance to coast, dynamic temporal cycles, and atmospheric forcing from numerical weather predictions such as wind, surface temperature, and solar radiation), the generative network injects a latent variable $Z_t \sim \mathcal{N}(\mu_t, I)$ to auto-regressively sample single-step residual updates:

$$\hat{X}_t = f_\theta(X_{t-2:t-1}, F^{t-2:t}, Z_t) = X_{t-1} + \hat{r}_t$$

The overall pipeline executes via grid embedding $\to$ hierarchical mesh message passing with top-level latent variable injection $\to$ decoding back to the ocean grid $\to$ physically constrained residual state updating. For regional modeling (Njord-Baltic), the architecture incorporates lateral boundary forcing $B^{t-2:t}$ from global ocean models via a dedicated boundary encoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Ocean States and Atmospheric Forcing<br/>X(t-2:t-1) and F(t-2:t)"] --> B["Adaptive Mesh Encoding<br/>Spherical K-means Ocean Cluster Nodes"]
    B --> C["Heterogeneous Dimension Message Passing<br/>Flexible Interaction / Propagation"]
    C --> D["Top-Level Latent Variable Injection<br/>Z(t) ~ N(μ(t), I) Injected at Coarsest Mesh"]
    D --> E["Cross-Level Multiscale Decoding<br/>Top-Down Aggregation Decoded to Grid"]
    E --> F["Physically Constrained Residual Update<br/>Density Channel Gating and Ice Clamping"]
    F --> G["Sampled Ocean Ensemble Forecast Member<br/>X_hat(t) Autoregressive Rollout Loop"]
```

### Key Designs

**1. Geometry-Adaptive Cluster Mesh Construction: Preserving Marine Connectivity Across Complex Coastlines**

Standard global graph-based weather models (such as GraphCast and Graph-EFM) employ regular icosahedral meshes. Successive icosahedral subdivision quadruples the number of nodes at each level, and nodes are distributed uniformly over the Earth sphere. When applied to ocean surfaces and masking out land, this rigid geometric structure results in severe node sparsity or complete disconnects across narrow straits and inland seas (e.g., the Red Sea, Suez Canal, and Gulf of California). Njord replaces uniform subdivisions with a spatial clustering approach based on actual ocean point distributions:

Using 3D Cartesian coordinates of ocean grid points, spherical K-means clustering is applied with latitude area weighting to construct hierarchical meshes from the bottom up. For the global model, the first level uses a refinement factor $r_0=20$ (yielding 33,777 ocean mesh nodes, flexibly avoiding the discrete jump between 28,753 nodes at 6 splits and 115,016 nodes at 7 splits in icosahedral meshes that exceed memory limits); subsequent hierarchy levels cluster previous nodes by a factor of $r=4$. Same-level edges are constructed via spherical Delaunay triangulation with land-crossing edges filtered out. Grid-to-mesh and mesh-to-grid edges are connected within distance thresholds (approximately 5.7° great-circle arc globally, 20 km regionally) with midpoint land-intersection checks. This ensures dense, uniform node coverage that precisely hugs irregular coastlines, archipelagos, and narrow straits.

**2. Flexible Heterogeneous-Dimension GNN Operators: Overcoming Memory Bottlenecks on High-Resolution Ocean Grids**

Extending GNNs to a global 0.25° grid (spanning 676,736 valid ocean grid cells) creates grid-to-mesh and mesh-to-grid bipartite graphs with millions of directed edges, making traditional Interaction Networks with uniform tensor dimensionalities across nodes and edges computationally intractable.

Njord introduces Flexible Interaction Networks and Flexible Propagation Networks, decoupling the dimensionalities of sender nodes $d_s$, receiver nodes $d_r$, and edge representations $d_e$. Specifically, the hidden and output dimension of encoding/decoding edge MLPs is compressed from 256 to $d_e = 32$, surface ocean grid node features are set to $d_g = 128$, while full expressive capacity is preserved within the deep GNN processor at $d_z = 256$. Furthermore, the grid-to-mesh encoder employs mean aggregation rather than sum aggregation, eliminating the need to manually rescale message weights when transferring from 1° pretraining to 0.25° fine-tuning. Combined with gradient checkpointing across autoregressive rollout steps, the 22M parameter architecture trains smoothly on high-resolution ocean grids.

**3. Physical Constraints with Sea Ice Density Channel: Eliminating Spurious Ice Drift Across Autoregressive Rollouts**

Unlike prior high-resolution ocean emulators that omit sea ice dynamics, Njord jointly forecasts sea ice concentration (SIC) and sea ice thickness (SIT). Sea ice variables are governed by strict physical boundaries: $\text{SIC} \in [0, 1]$ and $\text{SIT} \ge 0$. Standard unconstrained autoregressive rollouts rapidly produce unphysical negative thickness or concentrations exceeding 1. Simple latent space soft clamping (rescaled Sigmoid and shifted Softplus) leaves small non-zero residual increments that accumulate over multi-step rollouts, creating artificial sea ice spread in tropical equatorial waters.

Njord pairs latent space smooth invertible clamping with a discrete density channel mechanism: a binary density channel $d = \mathbb{I}[\text{SIC} > 0]$ is appended to the model state and predicted jointly as unnormalized logit $\hat{d}_{\text{raw}}$. During autoregressive rollout, the predicted logit is passed through a Sigmoid and thresholded at 0.5: if predicted ice-free ($\sigma(\hat{d}_{\text{raw}}) \le 0.5$), the density channel, SIC, and SIT are strictly clamped to zero in the state fed to the next timestep; otherwise, the soft-clamped values are retained. The raw unthresholded predictions are preserved during loss computation, maintaining smooth gradient backpropagation while physically preventing spurious ice accumulation in ice-free oceans.

### Loss & Training

Njord is trained by jointly optimizing the Evidence Lower Bound (ELBO) and the almost-fair Continuous Ranked Probability Score (afCRPS):

$$\mathcal{L} = -\mathbb{E}_{q_\phi}\left[\log p_\theta(X_t | X_{t-2:t-1}, F^{t-2:t}, Z_t)\right] + \lambda_{\text{KL}} \mathcal{D}_{\text{KL}}\left(q_\phi(Z_t | X_{t-2:t}, F^{t-2:t}) \parallel p_\theta(Z_t | X_{t-2:t-1}, F^{t-2:t})\right) + \lambda_{\text{CRPS}} \mathcal{L}_{\text{CRPS}}$$

The base reconstruction loss incorporates vertical depth-level weights $w_l$, grid cell area weights $a_v$, and the inverse variance of daily time differences $\lambda_i$ for each physical variable.

The CRPS term uses the afCRPS estimator with interpolation parameter $\alpha = 0.95$ and ensemble size $M=2$:

$$\mathcal{L}_{\text{CRPS}} = \frac{1}{M}\sum_{m=1}^{M}|\hat{x}_m - x| - \frac{1 - \varepsilon}{2M(M-1)}\sum_{m=1}^{M}\sum_{m'=1}^{M}|\hat{x}_m - \hat{x}_{m'}|, \quad \varepsilon = 1 - \frac{\alpha}{M}$$

Training follows a staged curriculum:
1. **Single-Step Autoencoder Pretraining** (100 epochs): $\lambda_{\text{KL}}=0, \lambda_{\text{CRPS}}=0, T=1$, establishing foundational latent representations;
2. **Prior Alignment** (200 epochs): $\lambda_{\text{KL}}=0.1$, training the prior network $p_\theta(Z_t)$ to match the variational posterior $q_\phi(Z_t)$;
3. **Multi-Step Rollout & Spread Optimization**: unrolling to $T=2$ autoregressive steps, activating afCRPS loss ($\lambda_{\text{CRPS}}=10^6$) for 5 epochs to tune ensemble spread;
4. **Two-Stage Resolution & Operational Analysis Fine-Tuning**: pretraining on 1° GLORYS12 reanalysis, fine-tuning on 0.25° reanalysis for 165 epochs, and finally fine-tuning on 1 year of operational GLO12 analysis for 200 epochs to eliminate bathymetric mismatch and calibrate the ensemble.

## Key Experimental Results

### Main Results: OceanBench Direct Observation Track (IV-TT CLASS-4)

Following the standardized OceanBench protocol, Njord is evaluated against independent in-situ observations across 2024 from Argo autonomous profiling floats, surface drifting buoys, and along-track satellite altimetry (SLA), benchmarked against the operational physics-based GLO12 system and leading deep learning emulators (GLONET, WenHai, XiHe):

| Variable & Depth | Model | Lead 1d | Lead 3d | Lead 5d | Lead 7d | Lead 10d | Evaluation Summary |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Upper Temperature [0-5m]** (°C) | GLO12 (Physics Operational) | 0.491 | 0.570 | 0.865 | 0.881 | 0.961 | Numerical baseline |
| | GLONET | 0.592 | 0.665 | 0.971 | 1.028 | 1.154 | Reanalysis ML baseline |
| | WenHai | 0.526 | 0.738 | 1.104 | 1.260 | 1.564 | High-resolution ML |
| | XiHe | 0.548 | 0.605 | 0.921 | 0.894 | 1.016 | Eddy-resolving ML |
| | **Njord (Ours)** | **0.470** | **0.519** | **0.844** | **0.836** | **0.912** | **Lowest RMSE across all lead times** |
| **Sea Surface Temperature SST** (°C) | GLO12 (Physics Operational) | 0.949 | 0.845 | 0.888 | 0.907 | 0.931 | Drifting buoy in-situ |
| | GLONET | 0.868 | 0.839 | 0.928 | 0.981 | 1.024 | Fast error growth |
| | WenHai | 1.009 | 0.961 | 1.123 | 1.262 | 1.453 | Significant long-term drift |
| | XiHe | 0.912 | 0.834 | 0.925 | 0.933 | 0.968 | Competitive second-best |
| | **Njord (Ours)** | **0.887** | **0.758** | **0.846** | **0.855** | **0.869** | **Consistently lowest error from Day 3 to 10** |
| **15m Zonal Current** (m/s) | GLO12 (Physics Operational) | 0.206 | 0.219 | 0.221 | 0.229 | 0.236 | Upper ocean circulation |
| | GLONET | 0.194 | 0.208 | 0.210 | 0.216 | 0.219 | Strong reanalysis skill |
| | WenHai | 0.215 | 0.228 | 0.224 | 0.231 | 0.234 | Higher error levels |
| | XiHe | 0.210 | 0.220 | 0.218 | 0.220 | 0.221 | Robust performance |
| | **Njord (Ours)** | 0.202 | 0.211 | 0.211 | 0.216 | 0.220 | **Outperforms GLO12, on par with best ML** |

### Ablation Study: Sea Ice Constraints and Graph Topologies

Ablation experiments at global 1° resolution evaluate sea ice boundary enforcement strategies at 30-day forecast horizons, reporting Pearson correlation $r$, spurious equatorial ice formation, and graph mesh performance:

| Module / Configuration | SIC Correlation $r$ | SIT Correlation $r$ | Spurious Equatorial Ice | Overall CRPS Performance |
| :--- | :---: | :---: | :---: | :--- |
| **Unconstrained Baseline** | 0.97 | 0.98 | Negative thickness & out-of-bound SIC | Severe Antarctic ice marginal distortion |
| **Postprocessing Clamping** | 0.97 | 0.98 | Hard zeroing leaves boundary artifacts | Feedback error unresolved in rollouts |
| **Output Soft Clamping** | 0.98 | 0.99 | Severe (equatorial ice blooms) | Ensemble members drift over time |
| **Soft Clamping + Density Channel (Ours)** | **0.99** | **0.99** | **Zero spurious ice accumulation** | **Best global CRPS across all ocean fields** |
| *Mesh: Icosahedral (6 splits)* | - | - | - | Sparse coastal nodes, discrete memory jumps |
| *Mesh: Spherical K-means Cluster (Ours)* | - | - | - | **3% to 10% lower RMSE and CRPS globally** |

### Key Findings

- **Decisive Superiority in Upper Ocean Surface Observations**: In independent validations against real-world buoy measurements, Njord achieves the lowest RMSE across all 1–10 day lead times for 0–5m temperature and SST, outperforming both operational GLO12 and all ML emulators. Ensemble averaging effectively filters out unorganized high-frequency noise, while detailed atmospheric forcing accurately captures sea-surface heat fluxes.
- **Ensemble Calibration Converges over Time**: The Spread-Skill Ratio (SSR) for the 20-member global ensemble shows mild underdispersion at early lead times but steadily rises toward 1.0 by days 6–10, confirming reliable probabilistic calibration. Spatial ensemble spread correctly concentrates along dynamic current systems (Gulf Stream, Kuroshio, Malvinas Confluence) and marginal ice zones (Kara Sea).
- **Vertical Resolution Bottleneck at Depth**: At intermediate depths (100–300m), Njord exhibits higher temperature and salinity error than GLO12 and XiHe. This stems directly from vertical subsampling: Njord models 6 discrete depth levels, whereas numerical systems integrate over dozens of continuous vertical layers.
- **Fast and Parallelizable Sampling**: Sampling a single forecast step takes only 3 seconds for global 0.25° and 1 second for regional Baltic Sea on a single AMD MI250X GPU. Because each step requires only one forward pass rather than iterative diffusion denoising, generating full 20-member ensembles is orders of magnitude faster than diffusion-based alternatives.

## Highlights & Insights

- **Single Forward-Pass Latent Variable Generation**: Successfully adapts the conditional latent variable framework of Graph-EFM to fluid dynamics, drawing samples from a diagonal Gaussian prior and decoding in a single pass. This achieves full probabilistic ensemble capabilities without the prohibitive latency of diffusion models.
- **Manifold-Adaptive Geometry via Spherical K-Means**: Constructs hierarchical graph meshes via spherical K-means clustering and Delaunay triangulation, ensuring seamless node distribution across narrow straits and archipelagos while enabling continuous control over mesh resolution.
- **Two-Stage Resolution and Operational Fine-Tuning**: Leverages Flexible Propagation Networks with mean aggregation to transfer models from 1° pretraining to 0.25° fine-tuning, capped by operational analysis tuning to align with real-world initial conditions.

## Limitations & Future Work

- **Sparse Vertical Depth Levels**: Predicting only 6 vertical layers (0m, 47m, 92m, 222m, 318m, 541m) limits vertical stratification accuracy in the thermocline and deep ocean, requiring future scaling to full vertical columns.
- **Regional SLA Variance Artifacts**: The Baltic Sea regional configuration displays minor visual banding in SLA standard deviation fields, likely caused by high observational noise in along-track satellite altimetry training targets.
- **One-Way Atmospheric Forcing**: Atmospheric fields are treated as prescribed boundary forcing from IFS forecasts; developing two-way ocean-atmosphere coupled ensemble foundation models represents the next major milestone.

## Related Work & Insights

- **vs GLONET / WenHai / XiHe**: These models are deterministic, trained with MSE, and suffer from excessive smoothing. Njord provides the first probabilistic generative alternative, delivering calibrated ensemble uncertainty while matching or exceeding deterministic accuracy.
- **vs GenCast / Diffusion-LAM**: Atmospheric diffusion models require dozens of iterative denoising steps per ensemble member. Njord's deep latent variable formulation requires only one evaluation per step, yielding an order-of-magnitude speedup.
- **vs Graph-EFM**: While Graph-EFM is restricted to atmospheric grids on icosahedral meshes, Njord resolves complex ocean coastlines via spherical K-means clustering, introduces heterogeneous-dimension GNN layers, and incorporates physically constrained sea ice modeling.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First generative probabilistic GNN ensemble model for global and regional ocean dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated on global 0.25° and Baltic 2km grids, OceanBench in-situ observations, and 30-day ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous mathematical formulation, and thorough appendix documentation.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly practical, computationally efficient paradigm for operational marine ensemble forecasting.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Graph-based Neural Space Weather Forecasting](../../NeurIPS2025/time_series/graph-based_neural_space_weather_forecasting.md)
- [\[NeurIPS 2025\] Simple and Efficient Heterogeneous Temporal Graph Neural Network](../../NeurIPS2025/time_series/simple_and_efficient_heterogeneous_temporal_graph_neural_network.md)
- [\[NeurIPS 2026\] Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting](tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting.md)
- [\[NeurIPS 2026\] TimeES: Probabilistic and Deterministic Time Series Forecasting via Evolutionary Spectra](https://en.papernotes.org/NeurIPS2026/time_series/timees_probabilistic_and_deterministic_time_series_forecasting_via_evolutionary_/)
- [\[NeurIPS 2025\] A Graph Neural Network Approach for Localized and High-Resolution Temperature Forecasting](../../NeurIPS2025/time_series/a_graph_neural_network_approach_for_localized_and_high-resolution_temperature_fo.md)

</div>

<!-- RELATED:END -->
