---
title: >-
  [Paper Note] RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy
description: >-
  [NeurIPS 2026][others][Raman Spectroscopy] The first large-scale reproducible benchmark unifying 77 Raman spectroscopy datasets (169 targets, 325k+ spectra) across four scientific domains, showing that tabular foundation models outperform domain-specific baselines.
tags:
  - NeurIPS 2026
  - others
  - Raman Spectroscopy
  - Benchmark
  - Tabular Foundation Models
date: 2026-10-30
content_hash: 4c3d2e1a8f9b7c6d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy/) for clean math rendering, diagrams, and cross-venue search.

# RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02003](https://arxiv.org/abs/2605.02003)  
**OpenReview**: [https://openreview.net/forum?id=7sQ3RroZKg](https://openreview.net/forum?id=7sQ3RroZKg)  
**Code**: [https://github.com/ml-lab-htw/RamanBench](https://github.com/ml-lab-htw/RamanBench)  
**Area**: Others  
**Keywords**: Raman spectroscopy, machine learning benchmark, tabular foundation models, time series classification, interdisciplinary benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy/](https://en.papernotes.org/NeurIPS2026/others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy/)  

## TL;DR
This paper introduces RamanBench, the first large-scale, fully reproducible benchmark unifying 77 datasets, 169 prediction targets, and over 325k spectra across four domains, showing under standardized evaluation of 28 models that tabular foundation models consistently outperform domain-specific architectures while significant headroom remains.

## Background & Motivation
Raman spectroscopy plays an indispensable role in bioprocess monitoring, pathogenic identification, early cancer diagnostics, mineral classification, and chemical process analysis due to its non-destructive, label-free capacity to probe vibrational transitions of molecular bonds. Driven by high-throughput detectors and automated instrumentation, machine learning (ML) and deep learning (DL) have become essential tools for automating spectral analysis. However, unlike computer vision, natural language processing, or generic tabular learning, machine learning for Raman spectroscopy has remained heavily fragmented and isolated. Public datasets are scattered across platforms such as Kaggle, Zenodo, Figshare, and institutional servers in incompatible formats (CSV, MAT, SPC, OPJ, etc.). Most prior studies evaluated algorithms on a single private or small dataset, benchmarking solely against decade-old baselines like Partial Least Squares (PLS) or Support Vector Machines (SVM), which conceals genuine algorithmic progress and generalizability.

The fundamental barriers to standardizing Raman spectroscopy benchmarks arise from its unique and extreme physical data distribution: Raman spectra exhibit very high feature dimensionality (typically 1,000 to 11,000 wavenumber channels) combined with very small sample sizes (the median dataset contains only 235 spectra, with some fewer than 20), placing it firmly in the "high-dimensional, low-sample" regime. Crucially, a Raman spectrum is neither an unordered tabular vector of independent features nor a generic time series from arbitrary sensors—its wavenumber axis carries rigorous molecular vibrational physics. Adjacent channels are strongly correlated due to peak broadening, spectra exhibit low-rank vibrational mode superposition, and signals are superimposed on dominant, sample-dependent non-linear background fluorescence and instrument drift. Generic tabular benchmarks (e.g., TabArena) or time series archives (UCR/UEA) cannot reflect these physically constrained, instrument-sensitive characteristics.

To resolve this data fragmentation and inconsistent evaluation, this work adheres to FAIR data management principles to aggregate 77 experimentally acquired Raman spectroscopy datasets across four scientific domains, while releasing 17 original datasets to the public for the first time. **Core idea: build RamanBench, the first reproducible, large-scale living benchmark containing 77 real-world datasets, 169 classification and regression targets, and over 325k measured spectra, evaluating 28 representative models across seven algorithmic paradigms to establish tabular foundation models (TFMs) as the new frontier for high-dimensional low-sample spectral ML.**

## Method

### Overall Architecture
RamanBench provides end-to-end reproducible benchmarking infrastructure spanning multi-source data ingestion, quality admission filtering, family-adaptive preprocessing, model training, and statistical aggregation. The pipeline ingests raw measured spectra and physicochemical targets from 11 platforms and produces unbiased leaderboard rankings and statistical significance assessments (Elo ratings, normalized scores, improvability metrics, and Critical Difference diagrams). The infrastructure is powered by two decoupled open-source Python packages: `raman-data` abstracts raw format and repository variations behind a unified API with local caching, while `raman-bench` orchestrates AutoGluon-wrapped model training, stratified splitting, family-adaptive preprocessing, and hyperparameter optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multi-Source Raman Spectra<br/>11 platforms / 77 datasets / 325k+ spectra"] --> B["Dataset Admission & Learnability Filter<br/>reject synthetic/rare-class<9/unlearnable targets"]
    B --> C["Dual-Package Benchmarking Engine<br/>raman-data loader + raman-bench orchestrator"]
    C --> D["Family-Adaptive Preprocessing Streams<br/>chemometrics(SG+BC+SNV) / DL(Gaussian aug) / TFMs(raw input)"]
    D --> E["28-Model Multi-Paradigm Evaluation Matrix<br/>classical / tree ensembles / GBDT / DL / TFMs / TSC"]
    E --> F["Robust Multi-Scale Statistical Aggregation<br/>Elo tournament / normalized scores / improvability / CD diagrams"]
```

### Key Designs

**1. Strict Dataset Admission and Learnability Verification: Guarding Against Noise Exploitation**
Addressing the poor curation of prior spectral collections, RamanBench establishes four strict admission criteria: data must be freely and publicly accessible; spectra must be experimentally measured on real hardware (synthetic data excluded); data must provide ground-truth supervised labels; and datasets must have at least 10 samples, with rare classes containing fewer than 9 spectra removed. To prevent models from artificially gaming rankings by fitting random measurement noise on uninformative targets, an explicit learnability rule is established: any regression target with best $R^2 \le 0.05$ or classification dataset with best macro-F1 not exceeding the majority-class Dummy baseline by at least $\Delta \text{F1} > 0.05$ is designated as "currently unlearnable." Such targets are scored as draws across all models in the Elo tournament, preserving them as a built-in open challenge set for future high-SNR algorithms without rewarding noise fitting today.

**2. Family-Adaptive Preprocessing Streams: Ensuring Fair Cross-Paradigm Comparisons**
Different algorithmic families exhibit contrasting sensitivities to baseline drift and high-frequency noise. Rather than imposing a single arbitrary transform that could disadvantage certain models, RamanBench tailors preprocessing to established domain conventions: Partial Least Squares (PLS) receives a triple cascade of Savitzky–Golay (SG) smoothing, asymmetric-least-squares Baseline Correction (BC), and Standard Normal Variate (SNV) scaling; the Linear Model receives BC and SNV; $k$-Nearest Neighbors (kNN) receives SNV alone. Deep learning architectures receive raw spectra with threefold additive Gaussian noise augmentation ($\sigma_{\text{noise}} = 0.01 \cdot \sigma_X$) when training samples $n < 2000$ to stabilize batch normalization. Tree ensembles (Random Forest, GBDT), time-series classifiers (ROCKET, Arsenal), and tabular foundation models (TabPFN, TabICL) operate directly on raw, unconditioned spectra, relying on their internal representations for noise invariance.

**3. Multi-Paradigm Cross-Domain Algorithm Evaluation: Breaking Algorithmic Silos**
The benchmark evaluates 28 models across seven distinct paradigms: (a) classical chemometrics and traditional ML (PLS, Ridge/Logistic Regression, kNN); (b) tree-based ensembles (Random Forest, Extra Trees); (c) gradient boosted decision trees (CatBoost, LightGBM, XGBoost); (d) modern tabular and deep neural networks (FastAI, PyTorch MLP, RealMLP, FCResNeXt, CoAtNet); (e) tabular foundation models (TabPFN v2, TabPFN v2.5, TabICL v2, MITRA, TabDPT, TabM); (f) Raman-specific deep architectures from recent literature (Deep CNN, SANet, RamanNet, RamanFormer, RamanTransformer); and (g) time series classifiers (ROCKET, Arsenal). For foundation models with native 10-class limits, Error-Correcting Output Codes (ECOC) wrappers are integrated, and feature-count limits are relaxed to process high-dimensional spectra directly.

**4. Scale-Invariant Robust Ranking and Multi-Scale Clustered Aggregation: Mitigating Multi-Instrument Bias**
To evaluate across 169 targets with divergent physical units, RamanBench avoids raw metric averaging by employing scale-invariant aggregations: pairwise Elo tournament ratings under the Bradley-Terry model with Random Forest anchored at 1,000 (computed over 200 random orderings with 95% bootstrap confidence intervals), median-normalized scores (clipping below median to 0 and best to 1), and error-gap improvability ($\mathcal{I} = \frac{\ell - \ell^*}{\ell} \times 100\%$). To verify that correlated experiments (e.g., 8 spectrometers measuring identical analytes) do not skew rankings, the evaluation performs hierarchical cluster re-analysis at the dataset, experimental collection, and application domain levels, as well as a family-capped entrant roster, confirming that model standings remain consistent.

### Loss & Training
Supervised classification models optimize standard Cross-Entropy loss, while regression targets optimize Mean Squared Error (MSE). Models are trained within AutoGluon 1.5 across fixed 80/20 stratified or group-aware splits on PyTorch using the AdamW optimizer with cosine annealing schedules. Python, NumPy, and PyTorch seeds are locked at every iteration, ensuring deterministic splitting and weight initialization across distributed A100 GPU cluster runs.

## Key Experimental Results

### Main Results
Across all 77 datasets and 169 prediction targets, tabular foundation models occupy the top tier in both classification and regression, with TabPFN v2.5 securing the highest overall Elo rating. Time-series classifiers exhibit remarkable competitiveness in classification, while classical PLS retains competitive win counts on specific targets.

| Model | Category | Combined Elo (↑) | Mean Rank (↓) | Target Wins | Improvability (↓) | Normalized RMSE (↑) | Normalized F1 (↑) |
|---|---|---|---|---|---|---|---|
| AutoGluon 1.5 (4h) | Upper Ensemble Ref. | 1562 ± 371 | 3.9 | — | 14.4% | 0.63 | 0.67 |
| **TabPFN v2.5** | Tabular Foundation Model | **1529 ± 296** | **4.3** | **52** | **19.0%** | **0.58** | **0.62** |
| **TabICL v2** | Tabular Foundation Model | 1444 ± 220 | 5.7 | 21 | 26.6% | 0.51 | 0.55 |
| **TabPFN v2** | Tabular Foundation Model | 1404 ± 377 | 6.3 | 25 | 30.5% | 0.52 | 0.36 |
| **MITRA** | Tabular Foundation Model | 1312 ± 403 | 8.1 | 5 | 37.2% | 0.38 | 0.33 |
| ROCKET | Time Series Classifier | 1240 ± 268 | 10.5 | 1 | 55.5% | — | 0.37 |
| Arsenal | Time Series Classifier | 1236 ± 358 | 10.5 | 1 | 58.3% | — | 0.40 |
| ReZeroNet | Raman-Specific DL | 1133 ± 313 | 11.8 | 5 | 43.1% | 0.17 | 0.48 |
| Deep CNN | Raman-Specific DL | 1006 ± 338 | 15.2 | 4 | 48.2% | 0.12 | 0.39 |
| PLS | Classical Chemometrics | 1004 ± 373 | 15.3 | 6 | 50.0% | 0.15 | 0.16 |
| Random Forest | Tree Ensemble | 1000 ± 262 | 15.6 | 1 | 52.4% | 0.13 | 0.10 |
| CatBoost | Gradient Boosting | 1069 ± 231 | 14.1 | 0 | 51.2% | 0.15 | 0.08 |
| XGBoost | Gradient Boosting | 922 ± 301 | 17.9 | 1 | 55.4% | 0.07 | 0.10 |
| SANet | Raman-Specific DL | 798 ± 369 | 20.5 | 0 | 61.7% | 0.05 | 0.24 |

### Ablation Study
To investigate model robustness in data-scarce scenarios, datasets are partitioned into small datasets ($N < 50$, 16 datasets, 24 targets) and larger datasets ($N \ge 50$, 62 datasets, 126 targets), evaluating shift $\Delta = \overline{\text{Score}}_{\text{Small}} - \overline{\text{Score}}_{\text{Larger}}$:

| Model | All Datasets (N=150) | Larger Datasets (N=126) | Small Datasets (N=24) | Shift $\Delta$ | Note |
|---|---|---|---|---|---|
| TabPFN v2.5 | 0.79 | 0.83 | 0.56 | -0.27 ↓ | Highest in small data, scales even stronger on large |
| TabICL v2 | 0.67 | 0.70 | 0.51 | -0.19 ↓ | In-context capacity expands consistently with sample size |
| MITRA | 0.51 | 0.52 | 0.49 | -0.03 | High stability across small and large regimes |
| Extra Trees | 0.14 | 0.10 | 0.38 | +0.29 ↑ | Random thresholds provide strong variance control |
| TabPFN v2 | 0.67 | 0.73 | 0.36 | -0.37 ↓ | Marked drop under extreme small-sample constraints |
| Random Forest | 0.11 | 0.06 | 0.32 | +0.26 ↑ | Subsampling ensembles challenge FMs when data is scarce |
| kNN | 0.16 | 0.13 | 0.31 | +0.18 ↑ | Instance-based prediction avoids parameter overfitting |
| PLS | 0.23 | 0.21 | 0.29 | +0.08 ↑ | Traditional baseline remains relatively competitive |
| ReZeroNet | 0.31 | 0.34 | 0.20 | -0.14 ↓ | Requires sufficient training samples to optimize depth |
| SANet | 0.07 | 0.08 | 0.03 | -0.05 | Multiscale blocks struggle under limited sample diversity |

Additionally, an ablation across 11 preprocessing recipes for chemometric baselines shows that even with a test-leaking Oracle preprocessing selection, the best normalized score for linear models reaches only 0.56, still substantially below raw-input TFMs (0.79), confirming that TFM superiority is not an artifact of baseline preprocessing.

### Key Findings
- **Cross-Modal Dominance of Tabular Foundation Models**: Pretrained purely on synthetic priors, TabPFN v2.5 and TabICL v2 surpass all Raman-specific architectures and tuned GBDTs, establishing strong performance on large datasets while retaining the top two ranks in the $N < 50$ regime.
- **Surprising Competitiveness of Time-Series Classifiers**: ROCKET and Arsenal achieve Elo ratings of 1255 and 1234 in classification, outranking all gradient boosted trees and most specialized Raman CNNs and Transformers, demonstrating that random convolutional kernels capture ordered spectral peak shifts effectively.
- **Limited Generalizability of Raman-Specific Architectures**: Models previously reported as SOTA on narrow datasets (e.g., SANet) drop toward the bottom on the comprehensive benchmark (Elo 798); only ReZeroNet maintains a leading non-foundation position (Elo 1133).
- **Substantial Headroom for Algorithmic Advance**: Even TabPFN v2.5 leaves a 19.0% improvability margin, significantly wider than the 5%–9% seen on TabArena, indicating that baseline variations, instrument drift, and subtle peak overlaps present an open challenge for ML.

## Highlights & Insights
- **Decoupled Open-Source Tooling Ecosystem**: Separating lightweight dataset ingestion (`raman-data`) from benchmark orchestration (`raman-bench`) allows researchers to access normalized spectra in a single line of Python without wrestling with legacy instrument formats.
- **Learnability-Based Draw Rule**: Defining an objective $R^2$ / $\Delta \text{F1}$ threshold avoids rewarding models that fit random spectral noise, automatically converting 22 noisy targets into a living open challenge set.
- **Cross-Modal Transfer of Prior-Fitted Networks**: TFMs trained on synthetic tabular priors generalize effectively to continuous, correlated physical spectra without domain fine-tuning, demonstrating the strong transferability of in-context attention mechanisms.

## Limitations & Future Work
- **Restricted to 1D Point Spectra**: RamanBench currently excludes 2D Raman hyperspectral chemical imaging cubes and line-scan mapping datasets.
- **High Latency for Wet-Lab Deployment**: Top-performing models like MITRA (~626 s/1k samples) and Arsenal (~2,800 s/1k samples) have inference latencies too high for real-time online bioreactor monitoring or portable point-of-care diagnostics.
- **Architectural Mechanics Unresolved**: The study does not ablate whether TFM success stems primarily from attention inductive bias or from the breadth of synthetic pretraining priors. Future work should develop lightweight, low-latency spectral foundation models.

## Related Work & Insights
- **vs. Single-Dataset Studies (Lange et al. [21] & Sineesh et al. [26])**: Prior work claimed CNNs or SANet were superior based on 1 to 3 datasets; RamanBench evaluates 77 datasets and 28 models, showing that earlier conclusions do not generalize and establishing TFM leadership.
- **vs. Generic Tabular / Time-Series Benchmarks (TabArena [9] & UCR/UEA [11, 12])**: TabArena targets unordered tabular features; UCR/UEA cover multi-sensor time series. RamanBench addresses high-dimensional, small-sample 1D signals grounded in vibrational physics.
- **vs. Adjacent Spectroscopy Benchmarks (MassSpecGym [51] & NMRNet [52])**: While Mass Spectrometry and NMR previously possessed large-scale benchmarks, RamanBench fills this critical gap for Raman spectroscopy with fully FAIR-compliant open data.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first large-scale, reproducible multi-domain benchmark for Raman spectroscopy and releases 17 original real-world datasets.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 77 datasets, 169 targets, and 28 models across extensive preprocessing ablations and hierarchical clustering analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Thorough explanation of the underlying physical spectroscopy principles, rigorous statistical evaluation, and transparent documentation.
- Value: ⭐⭐⭐⭐⭐ Eliminates evaluation fragmentation in the field, providing a clear roadmap and living testbed for spectral machine learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] STRABLE: Benchmarking Tabular Machine Learning with Strings](strable_benchmarking_tabular_machine_learning_with_strings.md)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better Machine Learning Systems](https://en.papernotes.org/NeurIPS2026/others/mls_bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_bett/)
- [\[NeurIPS 2026\] Political Neutrality as Balanced Approval: A Large-Scale Human Evaluation of AI Responses](https://en.papernotes.org/NeurIPS2026/llm_evaluation/political_neutrality_as_balanced_approval_a_large-scale_human_evaluation_of_ai_r/)
- [\[NeurIPS 2026\] RT-J: Large-Scale Pretraining of Relational Transformers for Context-Efficient Predictions](https://en.papernotes.org/NeurIPS2026/graph_learning/rt_j_large_scale_pretraining_of_relational_transformers_for_context_eff/)
- [\[NeurIPS 2026\] ScaLe-INR: Scale and Learn Implicit Neural Representations](https://en.papernotes.org/NeurIPS2026/generative_models/scale_inr_scale_and_learn_implicit_neural_representations/)

</div>

<!-- RELATED:END -->
