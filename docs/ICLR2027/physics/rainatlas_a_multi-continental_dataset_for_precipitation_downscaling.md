---
title: >-
  [Paper Note] RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling
description: >-
  [ICLR 2027][Physics & Scientific Computing][Precipitation Downscaling] Harmonizes km-scale hourly precipitation observations across North America, Europe, and East Asia onto 2 km equal-area grids and benchmarks geographical generalization of generative downscaling models.
tags:
  - ICLR 2027
  - "Physics & Scientific Computing"
  - Precipitation Downscaling
  - Geographical Generalization
  - Diffusion Models
date: 2026-12-19
content_hash: 3edd92eb4a6f62a9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/) for clean math rendering, diagrams, and cross-venue search.

# RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling

**Conference**: ICLR 2027  
**arXiv**: [2609.39833](https://arxiv.org/abs/2609.39833)  
**OpenReview**: [https://openreview.net/forum?id=zpBLtZDJlR](https://openreview.net/forum?id=zpBLtZDJlR)  
**Area**: Physics & Scientific Computing  
**Keywords**: Precipitation Downscaling, Earth Science Benchmark, Geographical Generalization, Diffusion Models, Climate Science  
**Web**: [https://en.papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/](https://en.papernotes.org/ICLR2027/physics/rainatlas_a_multi-continental_dataset_for_precipitation_downscaling/)  

## TL;DR
RainAtlas introduces the first ML-ready, multi-continental dataset and benchmark for hourly 2 km precipitation downscaling across North America, Europe, and East Asia (>1.2M samples), systematically evaluating deterministic and generative models on both in-domain skill and cross-continental geographical generalization.

## Background & Motivation
As climate change intensifies extreme rainfall events, kilometer-scale precipitation estimates are essential for capturing convective dynamics and local orographic effects that drive local risk management. Yet accurate km-scale observations remain scarce and unevenly distributed: fewer than 15% of the globe has reliable rain-gauge coverage, and ground-based weather radar networks leave continent-scale gaps across Africa, South America, and Central Asia. Globally available coarse reanalysis products such as ERA5 severely underestimate extreme rainfall, satellite estimates exhibit substantial bias, and physics-based convection-permitting climate models remain computationally prohibitive for widespread deployment.

Machine learning downscaling—particularly via conditional diffusion, consistency models, and flow matching—offers a fast statistical alternative, but practical transfer to data-sparse regions faces two persistent roadblocks. First, preparing multi-terabyte radar and gauge archives for ML requires heavy hydrological expertise and engineering, because regional products differ drastically in map projection, spatial resolution, quality control, and file format. Second, geographical generalization at km-scale remains largely untested: existing benchmarks are either restricted to a single region (such as RainNet on the U.S. East Coast) or stay at coarser ~10 km satellite-based targets (such as RainShift). Because local topography and regional climate regimes alter the statistical mapping from coarse atmospheric states to fine-scale rain, models trained on a single region often degrade sharply out of domain.

To close this gap, the authors build a modular harmonization and subsampling pipeline that aligns three heterogeneous continental radar-gauge products (MRMS in the U.S., EURADCLIM in Europe, and EA in East Asia) onto 2 km equal-area grids paired with globally available ERA5 reanalysis and static terrain covariates, and leverage the ~14-day atmospheric predictability limit to construct leak-free cross-regional evaluation splits. **Core idea: standardize multi-continental km-scale precipitation observations onto equal-area grids with rain-rate saturation importance sampling and a leave-one-region-out transfer protocol, establishing the first systematic km-scale benchmark for geographical generalization in ML precipitation downscaling.**

## Method

### Overall Architecture
RainAtlas operates as an end-to-end pipeline spanning multi-source observational harmonization, stochastic event subsampling, and cross-continental model benchmarking. It pairs hourly km-scale target fields from MRMS (United States), EURADCLIM (Europe), and EA (East Asia) with nine globally available ERA5 atmospheric predictors at 24 km resolution plus three static covariates (land-sea mask, elevation mean, and elevation standard deviation) for a 12× spatial downscaling task. The resulting cloud-optimized Zarr stores yield over 1.2M samples (~210,000 aligned low- and high-resolution pairs per partition), on which five ML paradigms sharing an identical UNet backbone and a bilinear baseline are evaluated across in-domain and out-of-domain continental splits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Continental Km-Scale Observations<br/>MRMS / EURADCLIM / EA"] --> B["Multi-Source Cleaning & Equal-Area Harmonization<br/>Quality Masking→Artifact Removal→Equal-Area 2 km Zarr"]
    C["Global Coarse Predictors<br/>9 ERA5 Variables + Static Terrain Covariates"] --> B
    B --> D["Rain-Rate Saturation Importance Subsampling<br/>256×256 Sliding Windows→Random Offsets→Weighted Sampling"]
    D --> E["Cross-Period & Leave-One-Region Transfer Splits<br/>Single/Dual-Region Training→Unseen Continent Testing"]
    E --> F["Shared UNet Backbone & Multi-Metric Evaluation<br/>CRPS / BIAS / LHD / FSS / Variogram / SSR"]
```

### Key Designs

**1. Multi-Source Cleaning & Equal-Area Harmonization: eliminating latitude area distortion and radar artifacts on a unified 12× grid**

Regular latitude-longitude grids distort physical cell area across latitudes—a $0.01^\circ \times 0.01^\circ$ cell spans $0.56\ \text{km}^2$ in Oslo versus $0.94\ \text{km}^2$ in San Diego—which undermines translation invariance in convolutional models and introduces regional bias. RainAtlas reprojects MRMS (2021–2025), EA (2017–2022), and their corresponding ERA5 and static fields onto region-centered Albers equal-area conic projections, while keeping EURADCLIM's (2017–2022) native Lambert azimuthal equal-area projection and projecting its inputs to match. All high-resolution targets are resampled via nearest neighbor to $2 \times 2\ \text{km}$ (EURADCLIM is natively 2 km) and ERA5 inputs to $24 \times 24\ \text{km}$, giving a uniform 12× downscaling factor.

Each observational archive undergoes targeted quality control before storage. In MRMS, peripheral areas lacking radar coverage are filled with upsampled coarse satellite/NWP data, so the pipeline masks them out using the radar-derived `PrecipFlag` variable. In EURADCLIM, radar artifacts create unphysical extremes up to $300\ \text{mm/h}$ (well above European historical records of ~150 mm/h); any timestep containing a cell above a conservative $125\ \text{mm/h}$ threshold (~5% of timesteps) is discarded, along with a 7-hour spatial artifact over Spain on 29 April 2019. In EA, 26 timesteps with linear grid-line artifacts between 5–7 May 2019 are removed. Using parallel lazy computation, 7.32 TB of preprocessed data are chunked temporally into lossless cloud-optimized Zarr stores occupying only ~150 GB per continent.

**2. Rain-Rate Saturation Importance Subsampling: countering extreme zero-inflation to enrich heavy rainfall regimes**

Precipitation fields are overwhelmingly dry: under uniform random sampling of $256 \times 256$ crops (~$512 \times 512\ \text{km}^2$), 82.8% to 96.7% of grid cells record zero rain, and fewer than 1% of crops in MRMS and EA contain more than 50% wet pixels. Training on uniform samples starves models of extreme events. RainAtlas delineates candidate crops with a stride-32, margin-32 sliding window (discarding crops with >75% missing data), applies random $[-32, 32]$ cell offsets upon sampling for full spatial coverage, and scores each candidate crop $x_n$ via a rain-rate saturation acceptance function:

$$S_n(x_n) = \min\left\{1, \frac{m}{C}\sum_{c=1}^{C}\left(1 - \exp(-x_{n,c}/s)\right)\right\}$$

where $C$ is the number of grid cells, $m$ is a scaling multiplier, and $s$ is a saturation constant ($m=0.1, s=1.0$ for train/validation; $m=0.2, s=30.0$ for test). Normalizing $S_n$ across all candidate crops yields the sampling probability. Because the exponential saturates at high intensities, the score prioritizes crops with broad spatial coverage of substantial rain rather than single-pixel spikes. Across 150k training crops, this raises mean crop intensity by up to 7× (e.g., from $0.07$ to $0.55\ \text{mm}$ in MRMS) and boosts the share of crops with >50% wet cells by more than an order of magnitude (0.88% to 14.47% in MRMS; 0.75% to 9.55% in EA).

**3. Cross-Period & Leave-One-Region Transfer Splits: preventing synoptic leakage while probing single- vs. multi-region transfer**

Because MRMS (2021–2025) only partially overlaps with EURADCLIM and EA (2017–2022), RainAtlas exploits the ~14-day effective predictability horizon of the chaotic atmosphere: training on later years while testing on earlier years does not leak weather-scale information. All three partitions share 2021 for validation and 2022 for testing, while training crops come from 2017–2020 for EURADCLIM and EA and from 2023–2025 for MRMS, keeping training and evaluation temporally disjoint to curb overfitting to global climate patterns. Geographical transfer is systematically probed under two regimes: single-region training evaluated on the two held-out continents, and dual-region training evaluated on the remaining continent.

**4. Shared UNet Backbone & Multi-Metric Evaluation: fair comparison across five ML paradigms without double-penalty blind spots**

To isolate modeling paradigms from architectural capacity, all five ML baselines share the same EDM UNet backbone (64 base channels, $[1, 2, 3, 4]$ multipliers across $256 \to 128 \to 64 \to 32$, decoder self-attention at the three deepest scales). Except for the land-sea mask, all variables undergo a fourth-root transform ($y = x^{0.25}$) and per-dataset z-score standardization, with ERA5 fields bilinearly upsampled as conditioning (no temporal context). The benchmark spans: a residual deterministic UNet, an EDM conditional diffusion model (100-step 2nd-order Heun sampler, 8-member ensemble), a two-stage Corrective Diffusion model (CorrDiff-style UNet conditional mean plus residual diffusion), SerpentFlow (an unpaired flow-matching model that uses low-pass Fourier filtering and a 3-layer CNN discriminator to find an indistinguishable cut-off frequency $\omega_c^*$ and construct pseudo-pairs), and a paired one-step Consistency model using Pseudo-Huber distance and EMA decay 0.

Because no single score captures precipitation quality—and pointwise metrics suffer from the double-penalty effect—the benchmark evaluates four complementary dimensions: pointwise/probabilistic accuracy (MAE, fair 8-member CRPS, and BIAS at native 2 km plus 4×/8×/12× spatial pooling), spatial and scale-dependent skill (Fractions Skill Score across $q \in \{1,5,10,20\}\ \text{mm/h}$ and neighborhoods 4–64 km; order-$0.5$ Variogram score up to 10 km), spectral and intensity fidelity (Radially Averaged Power Spectral Density and 300-bin Logarithmic Histogram Distance), and calibration (finite-ensemble Spread-Skill Ratio and Talagrand rank histograms with random tie-breaking below 0.1 mm).

### Loss & Training
All models are trained for 187,000 steps with batch size 32 using AdamW, mixed precision, gradient $L_2$-norm clipping at 1.0, a 2% linear warmup, and cosine annealing down to $10^{-6}$, repeated across three random seeds (4242, 8484, 126126). UNet and SerpentFlow use $L_2$ loss (UNet lr $2\times 10^{-4}$, weight decay $10^{-4}$; all other models lr $10^{-4}$, weight decay $10^{-2}$). Diffusion and the generative stage of Corrective Diffusion use the EDM denoising objective ($P_{\text{mean}}=-1.2, P_{\text{std}}=1.2, \sigma_{\text{data}}=0.5$). Consistency uses the Pseudo-Huber consistency loss ($c = 0.00054\sqrt{d}$, 10–50 discretization bins, single-step inference).

## Key Experimental Results

### Main Results
In-domain averages across all three continents on the importance-subsampled test sets at native 2 km resolution (8-member ensembles; full per-region breakdown in Table 4 of the paper):

| Model | Mean MAE / CRPS (↓) | Mean BIAS (→0) | Mean LHD (↓) | Mean SSR (→1) | Mean Variogram (↓) |
|-------|---------------------|----------------|--------------|---------------|---------------------|
| Bilinear (ERA5) | 0.7895 | -0.1408 | 18.2486 | - | - |
| UNet | 0.6499 ± 0.0037 | -0.4928 ± 0.0248 | 17.8444 ± 0.3891 | - | - |
| **Diffusion (EDM)** | **0.5289 ± 0.0048** | **-0.0093 ± 0.1699** | 5.9118 ± 0.9349 | **0.9351 ± 0.0885** | 0.1488 ± 0.0024 |
| Corrective Diffusion | 0.5446 ± 0.0354 | 0.0260 ± 0.1685 | **5.6255 ± 1.2814** | 0.8242 ± 0.0790 | **0.1480 ± 0.0039** |
| SerpentFlow (unpaired) | 0.5748 ± 0.0016 | -0.0122 ± 0.0232 | 9.6271 ± 0.6492 | 0.8875 ± 0.0403 | 0.1611 ± 0.0012 |
| Consistency (1-step) | 0.5375 ± 0.0067 | 0.1663 ± 0.0755 | 10.1096 ± 0.7404 | 1.1337 ± 0.0356 | 0.1598 ± 0.0049 |

Rankings remain consistent on the unweighted randomly-subsampled test sets (Table 5): Diffusion (mean CRPS 0.0701) and Corrective Diffusion (0.0707, with best LHD 5.1637, SSR 1.0598, and Variogram 0.0295) still substantially outperform UNet (0.0794, LHD 18.6130) and Bilinear interpolation (0.1272).

### Ablation Study
Summary of the paper's key geographical transfer analyses (§5.2) and subsampling ablations (Table 2):

| Analysis Dimension | Configuration | Key Metric Change | Note |
|--------------------|---------------|-------------------|------|
| OOD Transfer → EUR | Train MRMS vs. Train EA | Mean CRPS deg. 4.97% vs. 12.57%; Variogram deg. 3.36% vs. 13.64% | MRMS's unified radar network and climatic diversity generalize far better than EA alone |
| OOD Transfer → EA | Train MRMS vs. Train EUR | Mean CRPS deg. 1.36% vs. 6.89%; Variogram deg. 13.28% vs. 17.09% | MRMS-trained models again show the smallest drop |
| OOD Transfer → MRMS | Train EUR+EA vs. EUR / EA alone | Diffusion Variogram deg. drops to 1.21% (from 6.25% / 5.10%) | Multi-region training yields large gains when individual sources lack diversity or have biases |
| OOD Transfer (Model) | Corrective Diffusion vs. Diffusion | Corrective Diffusion CRPS deg. up to 11.24% on EUR; 3.80% Variogram deg. on MRMS (dual) | Two-stage cascade compounds UNet and diffusion OOD errors |
| Subsampling (150k) | Importance vs. Random (MRMS) | Mean rain $0.55$ vs. $0.07\ \text{mm}$; >50% wet crops 14.47% vs. 0.88% | Boosts heavy-rain coverage by over 10×; consistent gains on EUR and EA |

### Key Findings
- **Generative models decisively beat deterministic baselines**: Regressing the conditional mean causes UNet to over-smooth fields and miss heavy rainfall (LHD 17.84, sharp FSS collapse above 5 mm/h). EDM Diffusion achieves the strongest overall in-domain profile, placing first or second across nearly all metrics.
- **One-step Consistency and unpaired SerpentFlow show surprising OOD stability**: In domain, Consistency matches diffusion on CRPS (0.5375) but exhibits higher variance and right-tail overestimation (LHD 10.11, SSR 1.13). Out of domain, however, it keeps relative CRPS degradation under 5% in almost every configuration. SerpentFlow has weaker in-domain CRPS (0.5748) yet achieves near-zero bias (-0.0122) and very low OOD drop, highlighting unpaired alignment as a viable direction for transfer.
- **Corrective Diffusion compounds errors under geographical shift**: While competitive in domain, its first-stage UNet suffers poor spectral fidelity and the largest OOD CRPS drops (9.35% on EUR, 3.53% on EA), feeding degraded conditioning into the residual diffusion stage so that total OOD degradation roughly sums the UNet and diffusion drops.
- **Training-region diversity and observational homogeneity govern transferability**: Models trained solely on MRMS generalize best to EUR and EA; adding a second region to MRMS rarely improves over MRMS alone (though it consistently beats training solely on the second region). Conversely, when testing on MRMS, combining EUR+EA substantially outperforms either region alone, showing that multi-region mixing helps most when individual regions have narrower climate diversity or stronger observational artifacts.

## Highlights & Insights
- **Domain-grounded harmonization rather than naive grid stacking**: By projecting onto region-specific equal-area grids, masking pseudo-high-res MRMS fringes via `PrecipFlag`, filtering non-physical EURADCLIM radar spikes against historical records, and compressing 7.32 TB into 150 GB/region Zarr stores, the authors remove the heaviest practical barrier to multi-continental ML downscaling.
- **Counterintuitive nuance on multi-region training**: Multi-region pooling is not automatically superior to single-region training—a homogeneous, climatically diverse source (MRMS) already transfers strongly, whereas mixing helps dramatically when single regions are narrower or noisier (EUR+EA → MRMS). This points toward climate-zone-aware sampling (e.g., via Köppen-Geiger classes) instead of blind regional pooling.
- **Cascaded residual generation is vulnerable to OOD error compounding**: Two-stage mean-plus-residual diffusion (CorrDiff) is widely favored for in-domain sharpness, yet RainAtlas demonstrates that OOD errors in the deterministic stage directly amplify downstream generative error—a cautionary insight transferable to remote sensing super-resolution and physics-based emulation.

## Limitations & Future Work
- **Northern-Hemisphere geographic skew**: All three partitions lie in Northern Hemisphere mid-latitude/subtropical domains, leaving tropical convective regimes, the Southern Hemisphere, and polar regions untested; as noted in the ethics statement, operational use outside covered regions requires local validation.
- **No temporal context and untuned hyperparameters**: All baselines perform single-timestep downscaling without storm-evolution context, hyperparameters are inherited from prior work (e.g., Consistency's image-tuned Pseudo-Huber constant $c$), and a few multi-seed runs were still pending at submission.
- **Unexplored climate-conditioned sampling and physical constraints**: Future work could sample training crops conditioned on target Köppen-Geiger climate types or incorporate physical conservation constraints to narrow cross-continental transfer gaps.

## Related Work & Insights
- **vs RainNet (NeurIPS 2022)**: RainNet provides 4 km precipitation downscaling data restricted to the U.S. East Coast; RainAtlas pushes resolution to 2 km equal-area grids across three continents, enabling systematic cross-regional transfer evaluation.
- **vs RainShift (Scientific Reports 2026)**: RainShift benchmarks geographical transferability globally but at a coarser ~10 km resolution using biased satellite products as ground truth; RainAtlas uses km-scale radar-gauge ground truth to capture convective extremes faithfully.
- **vs CorrDiff (Communications Earth & Environment 2025) & SerpentFlow (2026)**: Prior evaluations of corrective diffusion and unpaired flow matching focused on single domains; placing them on a shared UNet backbone across continents reveals CorrDiff's OOD error compounding alongside the transfer stability of unpaired and consistency-based approaches.

## Rating
- Novelty: ⭐⭐⭐⭐ First harmonized, multi-continental 2 km precipitation downscaling dataset and geographical generalization benchmark filling a clear gap in Earth-system ML
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 methods, single/dual-region OOD splits, importance and random test sets, and 8 domain-specific meteorological metrics
- Writing Quality: ⭐⭐⭐⭐ Well-structured prose bridging atmospheric science and ML, with thorough documentation of preprocessing artifacts and metric definitions
- Value: ⭐⭐⭐⭐⭐ Public cloud-optimized Zarr stores and modular subsampling code provide high-leverage infrastructure for climate downscaling and OOD generalization research

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing](spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing.md)
- [\[NeurIPS 2025\] A Probabilistic U-Net Approach to Downscaling Climate Simulations](../../NeurIPS2025/physics/a_probabilistic_unet_approach_to_downscaling_climate_simulat.md)
- [\[NeurIPS 2025\] Reasoning With a Star: A Heliophysics Dataset and Benchmark for Agentic Scientific Reasoning](../../NeurIPS2025/remote_sensing/reasoning_with_a_star_a_heliophysics_dataset_and_benchmark_for_agentic_scientifi.md)
- [\[AAAI 2026\] MdaIF: Robust One-Stop Multi-Degradation-Aware Image Fusion with Language-Driven Semantics](../../AAAI2026/physics/mdaif_robust_one-stop_multi-degradation-aware_image_fusion_with_language-driven_.md)
- [\[ICLR 2027\] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)

</div>

<!-- RELATED:END -->
