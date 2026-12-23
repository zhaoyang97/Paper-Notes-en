---
title: >-
  [Paper Note] SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing
description: >-
  [ICLR 2027][Physics & Scientific Computing][Exploration Seismic Processing] SPBench standardizes 6 seismic processing tasks across 10 datasets, 43 settings, and 24 reproduced methods, introducing SCoRE and reference-free ridge-curvature diagnostics (RC_norm).
tags:
  - ICLR 2027
  - "Physics & Scientific Computing"
  - Exploration Seismic Processing
  - Multi-Task Benchmark
  - Domain-Aware Evaluation
  - Seismic Wavefield Reconstruction
date: 2026-12-19
content_hash: 191b4ac7adce846e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/) for clean math rendering, diagrams, and cross-venue search.

# SPBench: A Multi-Task Evaluation Benchmark for Exploration Seismic Processing

**Conference**: ICLR 2027  
**arXiv**: [2609.28925](https://arxiv.org/abs/2609.28925)  
**OpenReview**: [https://openreview.net/forum?id=NIDeTGy867](https://openreview.net/forum?id=NIDeTGy867)  
**Paper**: [SPBench Project Page](https://seismicprocessingbenchmark.github.io/SPBench/)  
**Area**: Physics & Scientific Computing  
**Keywords**: Exploration Seismic Processing, Multi-Task Benchmark, Domain-Aware Metrics, Synthetic-to-Field Consistency, Seismic Wavefield Reconstruction  
**Web**: [https://en.papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/](https://en.papernotes.org/ICLR2027/physics/spbench_a_multi-task_evaluation_benchmark_for_exploration_seismic_processing/)  

## TL;DR
SPBench introduces an open multi-task benchmark for exploration seismic processing spanning 6 representative tasks, 10 datasets, 43 standardized settings, and 24 reproduced supervised methods, alongside signal-component-resolved evaluation (SCoRE) and a reference-free ridge-curvature metric ($\mathrm{RC}_{\mathrm{norm}}$) that expose how model rankings shift across data domains and degradation regimes.

## Background & Motivation
Exploration seismic processing is the upstream foundation of subsurface imaging, inversion, and geological interpretation, where wavefield quality directly governs downstream exploration decisions. Although deep learning architectures—including CNNs, Transformers, GANs, diffusion models, and physics-constrained networks—have proliferated across denoising, interpolation, ground-roll suppression, multiple suppression, deblending, and first-arrival picking, comparing methods across papers has remained nearly impossible. A systematic audit of 368 supervised deep-learning seismic-processing papers published between 2018 and 2026 reveals two structural bottlenecks: most studies rely on private datasets or incompletely documented synthetic pipelines, and only 25 of the 368 papers provide a public code link. As a result, reported gains cannot reliably be separated from differences in splits, preprocessing, or evaluation scripts.

Existing open benchmarks in exploration geophysics do not close this gap. OpenFWI, E-FWI, and OpenSeisML target full-waveform inversion (estimating subsurface velocity models directly from wavefields), while FaultSeg3D and CIG-Bench address post-migration seismic interpretation; only HardPicks and Swell-noise cover isolated single processing tasks. The community still lacks unified cross-task evaluation protocols and public paired datasets for multiple suppression, seismic deblending, and ground-roll attenuation. Equally important, standard global metrics such as SNR, PSNR, and MAE compress performance into a single scalar dominated by high-amplitude reflections, concealing high-frequency oversmoothing or weak-signal distortion, while per-trace first-arrival error ignores the spatial continuity of travel times across neighboring source-receiver offsets.

To establish a reproducible foundation, the authors combine open SEG datasets, acoustic and elastic wave-equation forward modeling, and hardrock field picking surveys into a single auditable suite. **Core idea: unify six exploration seismic processing tasks under a shared degradation formulation and fixed evaluation protocols, release new physics-modeled paired datasets for ground roll, multiples, and deblending, reproduce 24 supervised baselines across 495 configurations, and pair global metrics with physics-aware diagnostics (SCoRE and reference-free $\mathrm{RC}_{\mathrm{norm}}$) to measure conditional model advantages across data domains and corruption strengths.**

## Method

### Overall Architecture
SPBench organizes benchmark construction and analysis into three stages: data and task standardization, unified baseline reproduction, and dual-track diagnostic evaluation. Starting from 10 synthetic and field datasets, the framework expresses six processing tasks through a unified degradation formulation across 43 standardized settings. All 24 supervised methods are trained and evaluated under fixed shot-level or FFID-level splits over three random seeds, yielding 495 model-setting configurations and over 1,000 released checkpoints. Alongside standard metrics, SCoRE decomposes reconstruction fidelity by frequency band and local reference energy, while $\mathrm{RC}_{\mathrm{norm}}$ evaluates first-arrival spatial continuity without ground-truth labels, enabling systematic analyses of synthetic-to-field ranking agreement and degradation robustness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Public & New Seismic Data<br/>10 synthetic & field datasets"] --> B["Unified Degradation & Multi-Task Protocol<br/>6 tasks / 43 standardized settings"]
    B --> C["Physics-Modeled Paired Datasets<br/>ground roll / multiples / deblending"]
    C --> D["Unified Baseline Reproduction<br/>24 methods / 495 configs / 3 seeds"]
    D --> E1["Signal-Component Evaluation SCoRE<br/>FB-FRE bands & EB-FE energy bins"]
    D --> E2["Reference-Free Ridge Curvature<br/>RC_norm offset-time continuity"]
    E1 --> F["Cross-Condition Analysis<br/>synthetic-vs-field / degradation / metrics"]
    E2 --> F
```

### Key Designs

**1. Unified Degradation & Multi-Task Protocol: eliminating fragmented task setups and data leakage**

To make cross-paper evaluation comparable, SPBench casts all five wavefield reconstruction tasks into one observation model mapping a clean shot gather $x$ through a task-specific degradation operator $\mathcal{C}_t$:

$$\tilde{x}=\mathcal{C}_{t}(x),\qquad \mathcal{C}_{t}(x)\in\{\,x+n,\;\;M\odot x,\;\;x+\alpha g,\;\;x+m,\;\;\bm{B}x\,\}$$

Here $n$ denotes seeded Gaussian or Poisson noise at prescribed input SNRs ($-5, 0, 5$ dB); $M\odot x$ applies random (30%/50%/70%), uniform (50%/75%), or consecutive (20/30/40 traces) missing-trace masks; $\alpha g$ scales elastically modeled ground roll across five amplitude levels (L1–L9); $m$ represents surface-related multiple energy; and $\bm{B}x$ sums time-shifted simultaneous-source responses. First-arrival picking operates directly on recorded gathers by predicting a per-trace binary step mask and reading the onset $t^*$ at the zero-to-one transition. For ground-roll and multiple suppression, models predict the interference component $\hat{y}$ and recover the clean signal by subtraction ($\hat{x}=\tilde{x}-\hat{y}$), whereas other reconstruction tasks predict clean wavefields directly.

All splits are enforced strictly at the shot or FFID level before corruption masks or noise realizations are generated, preventing gather-level leakage. Across 43 total settings (16 interpolation, 12 random noise, 6 ground roll, 4 deblending, 4 first-arrival picking, and 1 multiple suppression), four tasks pair synthetic and field datasets and three tasks sweep controlled degradation intensities, allowing controlled comparisons along both domain and severity axes.

**2. Physics-Modeled Paired Datasets: closing open data gaps for ground roll, multiples, and deblending**

While SEG C3, Mobil AVO Viking Graben Line 12, and HardPicks (Brunswick, Halfmile, Lalor) already support denoising, interpolation, and picking, paired open datasets with clean physical references have been absent for ground-roll attenuation, multiple suppression, and deblending. SPBench constructs and releases three new datasets grounded in wave-equation forward modeling. For ground roll, clean reflections on the SEG C3 geometry are simulated with the acoustic wave equation while ground roll is modeled with the isotropic elastic wave equation under a free-surface boundary; reflections are muted by apparent velocity in the offset domain to isolate pure ground roll, which is then scaled and superposed alongside a companion expert-processed field set.

For multiple suppression, dual forward simulations on the SEAM velocity model generate total wavefields (with a free surface) and mirror-source/receiver primaries ($p = p_1 + p_4 - p_2 - p_3$, without a free surface); removing direct waves and subtracting primaries from total data yields exact additive surface-related multiple labels. For deblending, 3D acoustic modeling produces 270 shots by 386 receivers that are recursively time-shifted and summed in the common-receiver domain across three blending factors ($bf \in \{0.2, 0.4, 0.6\}$), complemented by a semi-synthetic field setting built by applying streamer-style blending schedules to real Mobil AVO records.

**3. Unified Baseline Reproduction: establishing an auditable cross-family reference suite**

To ensure fair cross-architecture comparisons, SPBench reproduces 24 supervised deep-learning methods under shared splits, normalization, validation early stopping, and three random seeds per setting. Four widely adopted backbones—U-Net, ResUNet, DnCNN, and Attention U-Net (plus width-expanded `-L` variants)—serve as cross-task anchors across every benchmark task. Twenty task-specific methods represent diverse model families, including residual dense and feedback networks (CBD-RDN, FBResNet), specialized U-Net and attention designs (U-Net++, QUNet, CA-Unet, SANet, Enhanced Atten-UNet, DSU-Net, HUNet), Swin Transformer hybrids (SCRN, STUNet), GANs (Pix2Pix cGAN, SAGAN), conditional diffusion models (cDDPM), and physics-constrained networks (SPNet, Physics CNN). Every one of the 495 model-setting evaluations and over 1,000 trained checkpoints is linked to exact hyperparameter and seed configurations.

**4. Signal-Component Evaluation SCoRE: exposing frequency- and energy-dependent fidelity hidden by global SNR**

Because global SNR and RMSE weight errors by squared amplitude, strong primary reflections dominate aggregate scores, hiding high-frequency oversmoothing or severe errors in weak-signal zones. SCoRE evaluates partition-specific SNR over physically defined subsets $\mathcal{S}$ of the reference signal:

$$\mathrm{SNR}_{\mathcal{S}}=10\log_{10}\frac{\|r_{\mathcal{S}}\|_{2}^{2}}{\|p_{\mathcal{S}}-r_{\mathcal{S}}\|_{2}^{2}+\varepsilon}$$

Two complementary partitions are defined. Frequency-binned fidelity and recovery evaluation (FB-FRE) estimates the reference power spectrum via real FFT along time, identifies the effective bandwidth $[f_{\min}, f_{\max}]$ above $10^{-3}$ of peak power, splits it into four contiguous subbands (low, mid, high, very high with relative widths $0.20, 0.30, 0.30, 0.20$), and computes $\mathrm{SNR}_{\mathcal{S}}$ on band-masked inverse-FFT signals to pinpoint high-frequency loss. Energy-binned fidelity evaluation (EB-FE) builds a Gaussian-smoothed local reference energy map $E_i=\sqrt{\mathrm{gaussian\_filter}(r_i^2, \sigma)}$, removes strictly zero samples, and bins valid samples by percentile into very weak (5–20%), weak (20–40%), medium (40–70%), and strong (70–100%) regimes, isolating weak-signal recovery from dominant reflections.

**5. Reference-Free Ridge Curvature $\mathrm{RC}_{\mathrm{norm}}$: label-free ranking via offset-time travel-time continuity**

On field picking surveys, many traces lack reliable manual labels, and standard per-trace metrics (MAE, RMSE, $\mathrm{H@}k$) remain invariant if per-trace errors are arbitrarily permuted along the offset axis. Exploiting the physical prior that traces with similar source-receiver offsets in a survey share smoothly varying first-arrival times, SPBench introduces the normalized ridge curvature score $\mathrm{RC}_{\mathrm{norm}}$. Valid picks are sorted by absolute offset into $B$ equal-width bins, summarized by per-bin medians to reject isolated outliers, linearly interpolated across empty bins, smoothed with a $0.07B$ moving average, and recentered to form a discrete ridge $\{(\tilde{x}_j, \tilde{t}_j)\}_{j=1}^B$:

$$\mathrm{RC}_{\mathrm{norm}}=\frac{X_{\mathrm{range}}^{2}}{T_{\mathrm{range}}}\cdot\frac{1}{B-2}\sum_{j=3}^{B}\lvert c_{j}\rvert,\qquad c_{j}=\frac{d_{j}-d_{j-1}}{\tilde{x}_{j}-\tilde{x}_{j-1}},\qquad d_{j}=\frac{\tilde{t}_{j}-\tilde{t}_{j-1}}{\tilde{x}_{j}-\tilde{x}_{j-1}}$$

The prefactor $X_{\mathrm{range}}^2 / T_{\mathrm{range}}$ makes $\mathrm{RC}_{\mathrm{norm}}$ dimensionless and invariant to spatial or temporal rescaling. An affine travel-time curve scores zero while oscillatory mispicks inflate curvature. Because $\mathrm{RC}_{\mathrm{norm}}$ is invariant to a global constant time shift, it serves as a label-free geometric diagnostic complementing rather than replacing ground-truth MAE and hit rates.

## Key Experimental Results

### Main Results

The table below summarizes the top three methods per representative setting from Tables 2 and 3 (means ± std over three random seeds; reconstruction settings ranked by output SNR in dB, first-arrival picking ranked by MAE in samples).

| Task & Setting | Rank | Method | Params | Primary Metric (SNR / MAE) | FB-FRE Mid / VHigh or $\mathrm{RC}_{\mathrm{norm}}$ | EB-FE Med / Strong or H@5 / H@9 |
|---|---|---|---|---|---|---|
| Random Noise (SEG C3, G0) | 1 | SCRN | 0.43M | 14.38 ± 0.01 | 16.60 / 4.29 | 2.19 / 16.92 |
| Random Noise (SEG C3, G0) | 2 | DnCNN | 0.56M | 14.10 ± 0.06 | 16.40 / 3.93 | 1.91 / 16.67 |
| Random Noise (SEG C3, G0) | 3 | CBD-RDN | 1.49M | 13.58 ± 0.45 | 15.92 / 3.53 | 1.67 / 16.02 |
| Interpolation (SEG C3, R50) | 1 | DnCNN-L | 0.56M | 16.56 ± 0.01 | 21.25 / 10.59 | 11.88 / 19.62 |
| Interpolation (SEG C3, R50) | 2 | CA-Unet | 7.79M | 16.55 ± 0.11 | 20.96 / 10.73 | 11.84 / 19.76 |
| Interpolation (SEG C3, R50) | 3 | WRDL | 35.83M | 16.54 ± 0.46 | 21.51 / 10.49 | 12.22 / 20.10 |
| Ground Roll (SPBench, L5) | 1 | Attention UNet | 7.85M | 21.96 ± 1.06 | 24.22 / 17.55 | 11.97 / 22.96 |
| Ground Roll (SPBench, L5) | 2 | UNet-L | 31.04M | 20.39 ± 0.13 | 22.12 / 14.49 | 10.81 / 21.25 |
| Ground Roll (SPBench, L5) | 3 | Attention UNet-L | 31.39M | 20.23 ± 0.33 | 21.92 / 14.21 | 11.09 / 20.98 |
| Multiple (SPBench) | 1 | UNet-L | 31.04M | 22.75 ± 0.64 | 23.68 / 18.18 | -8.37 / 27.51 |
| Multiple (SPBench) | 2 | SAGAN | 32.34M | 22.44 ± 1.46 | 23.75 / 16.42 | -9.08 / 26.89 |
| Multiple (SPBench) | 3 | Attention UNet-L | 31.39M | 22.33 ± 0.46 | 23.23 / 18.53 | -8.94 / 27.44 |
| Deblending (SPBench, mod) | 1 | SCRN | 0.43M | 19.36 ± 0.04 | 20.16 / 13.12 | 11.93 / 19.94 |
| Deblending (SPBench, mod) | 2 | DnCNN | 0.56M | 17.40 ± 0.05 | 18.48 / 10.60 | 9.97 / 18.19 |
| Deblending (SPBench, mod) | 3 | cDDPM | 33.30M | 17.24 ± 0.23 | 19.50 / 11.60 | 8.80 / 19.51 |
| First Arrival (Lalor) | 1 | STUNet | 71.55M | 2.27 ± 0.31 | $\mathrm{RC}_{\mathrm{norm}}$ 18.78 ± 0.94 | 0.869 / 0.962 |
| First Arrival (Lalor) | 2 | DSU-Net | 1.99M | 5.69 ± 0.72 | $\mathrm{RC}_{\mathrm{norm}}$ 21.85 ± 4.43 | 0.885 / 0.949 |
| First Arrival (Lalor) | 3 | Attention UNet | 7.85M | 13.18 ± 0.83 | $\mathrm{RC}_{\mathrm{norm}}$ 31.88 ± 0.44 | 0.860 / 0.920 |

### Diagnostic & Consistency Analysis

Rather than a single-model ablation, SPBench evaluates ranking stability using Kendall's $\tau$ across data domains (§4.2), degradation severity (§4.3), and diagnostic metrics (Tables 4, 7, and 8).

| Analysis Axis | Comparison Pair / Scope | Kendall $\tau$ / Key Quantitative Result | Core Takeaway |
|---|---|---|---|
| Synthetic vs. Field (§4.2) | Noise / Interp. / Ground Roll / Deblend | $\tau = 0.73$ / $0.49$ / $0.38$ / $0.24$ | Synthetic rankings only partially predict field rankings; interpolation top-3 turn over completely, and 70% of denoisers lose >1 dB on field data |
| Degradation Robustness (§4.3) | Gaussian Noise / Deblend / Ground Roll (weak→strong) | $\tau = 0.75$ / $0.87$ / $0.42$ | Rankings stay moderately stable under random-like interference but reorder strongly under coherent ground roll (ResUNet drops 1st→7th; cDDPM collapses to 0.4 dB) |
| Reference-Free $\mathrm{RC}_{\mathrm{norm}}$ vs. MAE | Brunswick / Halfmile / Lalor | $0.778$ / $0.911$ / $0.956$ (mean **0.881**) | Closely tracks MAE-based rankings without labels; shot-macro vs. trace-weighted aggregation correlates at **0.970** |
| $\mathrm{RC}_{\mathrm{norm}}$ Tolerance Sweep | vs. $1-\mathrm{H@1}$ through $1-\mathrm{H@9}$ | $0.244 \to 0.511 \to 0.803 \to 0.847 \to 0.862$ | Monotonic rise confirms blindness to constant global time shifts under tight single-sample tolerances |
| SCoRE vs. Global SNR | FB-FRE VHigh / EB-FE Med across tasks | Down to $0.489$ (Deblend VHigh) and $0.505$ (Interp. Med) | Partition rankings diverge markedly from global SNR, proving aggregate scores hide component-level fidelity gaps |

### Key Findings
- **Compact classic baselines remain highly competitive**: Under standardized protocols, the 0.43M-parameter SCRN leads both random-noise attenuation and deblending; 0.56M DnCNN places in the top three across all three synthetic deblending levels; and U-Net variants win 9 of 16 interpolation settings while topping ground-roll and multiple suppression. By contrast, the 33.3M diffusion model cDDPM collapses from 13.5 dB to 0.4 dB under strong ground roll (L9).
- **Synthetic leaderboards do not reliably extrapolate to field data**: Even when models are trained and tested within each setting, synthetic-to-field ranking agreement varies sharply by task. Although SCRN leads both domains in denoising and deblending, overall deblending ranking agreement drops to $\tau=0.24$, and on Mobil AVO interpolation every model loses performance (median -2.7 dB) with a complete turnover of the top three.
- **Coherent interference exposes a distinct robustness axis**: On identical SEG C3 clean reference shots, increasing Gaussian noise or incoherent vertical blending bursts shifts model curves nearly in parallel, whereas dispersive, low-frequency coherent ground roll triggers rank reversals—UNet-L trails UNet by 1.8 dB at L1, ties at L3, and leads by 0.7 dB at L9.
- **Global scores conceal severe high-frequency and weak-energy deficits**: In multiple suppression, top-ranked UNet-L reaches 22.75 dB global SNR and 27.51 dB in the strong-energy bin, yet scores -8.37 dB in the medium-energy EB-FE bin. On Lalor picking, STUNet achieves the lowest MAE (2.27 samples) and $\mathrm{RC}_{\mathrm{norm}}$ (18.78), but its strict H@1 hit rate is only 0.236 versus 0.672 for Attention UNet-L, revealing smooth ridge geometry paired with small systematic onset offsets.

## Highlights & Insights
- **Grounded in a 368-paper reproducibility audit**: Rather than motivating the benchmark anecdotally, the authors quantify code availability (only 25/368 papers) and private-data reliance across nine English journals and Chinese geophysics venues, making the case for shared infrastructure concrete.
- **Physics-informed diagnostics beyond scalar error**: SCoRE adaptively partitions signals by effective power spectrum and local energy percentiles, while $\mathrm{RC}_{\mathrm{norm}}$ encodes offset-time travel-time smoothness into a scale-invariant, label-free geometric score—complete with an explicit counterexample and tolerance sweep documenting its shift-invariance boundary.
- **A transferable blueprint for scientific ML benchmarks**: Decomposing evaluation into synthetic-vs-field ranking agreement, weak-to-strong corruption stability, and component-resolved/reference-free diagnostics transfers directly to other inverse and wave-physics domains (such as medical imaging reconstruction, weather downscaling, or acoustic dereverberation) where simulation-to-real gaps and strong-signal masking prevail.

## Limitations & Future Work
- **Scope limited to 2D supervised deep learning**: As acknowledged by the authors, SPBench currently excludes classical geophysical processing workflows (e.g., $f$-$x$ filtering, Radon/SRME multiple attenuation, sparse-inversion interpolation), self-supervised or foundation models, and 3D acquisition geometries.
- **Imperfect field references and within-domain training**: The field ground-roll reference comes from expert processing rather than an ideal noise-free measurement, and field deblending is semi-synthetic (synthetic blending applied to Mobil AVO records), confounding domain difficulty with reference construction. Moreover, synthetic-vs-field comparisons train models separately in each setting, measuring ranking consistency rather than zero-shot cross-domain transfer.
- **Concrete next steps**: Incorporating classical signal-processing baselines to anchor deep-learning gains, adding hidden test splits to curb leaderboard overfitting, evaluating cross-survey transfer, and pairing $\mathrm{RC}_{\mathrm{norm}}$ with waveform-coherence or local-SNR checks to catch global time shifts are natural extensions.

## Related Work & Insights
- **vs OpenFWI / E-FWI / OpenSeisML**: Those benchmarks focus on acoustic or elastic full-waveform inversion (mapping wavefields directly to subsurface velocity models), whereas SPBench standardizes the upstream processing pipeline that cleans and prepares wavefields before imaging or inversion.
- **vs FaultSeg3D / CIG-Bench**: FaultSeg3D and CIG-Bench evaluate post-migration subsurface interpretation (faults, horizons, facies) on already processed volumes; SPBench fills the pre-imaging waveform-processing gap and introduces component-resolved and reference-free physical diagnostics absent from prior suites.
- **vs HardPicks / Swell-noise**: HardPicks and Swell-noise provide focused single-task datasets for first-arrival picking and marine swell-noise denoising; SPBench builds directly on three HardPicks mining surveys to validate $\mathrm{RC}_{\mathrm{norm}}$ while expanding to six processing tasks and 24 unified baselines.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First unified open multi-task benchmark across six exploration seismic processing tasks, paired with domain-aware SCoRE and reference-free $\mathrm{RC}_{\mathrm{norm}}$ diagnostics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive scale (10 datasets, 43 settings, 24 methods, 495 three-seed evaluations) with rigorous cross-condition rank-correlation analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, restrained exposition with a dedicated wave-equation primer for ML readers and transparent reporting of metric failure modes.
- Value: ⭐⭐⭐⭐⭐ Establishes a long-needed reproducible benchmark and practical model-selection guide for machine learning in exploration geophysics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] The Seismic Wavefield Common Task Framework](../../ICLR2026/physics/the_seismic_wavefield_common_task_framework.md)
- [\[ICLR 2027\] RainAtlas: A Multi-Continental Dataset for Precipitation Downscaling](rainatlas_a_multi-continental_dataset_for_precipitation_downscaling.md)
- [\[CVPR 2026\] SIGMA: A Physics-Based Benchmark for Gas Chimney Understanding in Seismic Images](../../CVPR2026/physics/sigma_a_physics-based_benchmark_for_gas_chimney_understanding_in_seismic_images.md)
- [\[ICLR 2027\] Symmetric Composition of Anisotropic Operators for Global Subseasonal-to-Seasonal Climate Forecasting](symmetric_composition_of_anisotropic_operators_for_global_subseasonal-to-seasona.md)
- [\[CVPR 2025\] GeoChemAD: Benchmarking Unsupervised Geochemical Anomaly Detection for Mineral Exploration](../../CVPR2025/remote_sensing/geochemad_benchmarking_unsupervised_geochemical_anomaly_detection_for_mineral_ex.md)

</div>

<!-- RELATED:END -->
