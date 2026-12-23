---
title: >-
  [Paper Note] Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping
description: >-
  [ICLR 2027][Others][Tabular Deep Regression] Benchmarks 18 regression objectives on 41 tabular datasets, exposes heteroskedastic early-stopping conflicts, and introduces input-dependent Adaptive Quantile Regression (AdaQR).
tags:
  - ICLR 2027
  - Others
  - Tabular Deep Regression
  - Quantile Loss
  - Heteroskedasticity
date: 2026-12-19
content_hash: 38c91c965889b27d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/) for clean math rendering, diagrams, and cross-venue search.

# Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping

**Conference**: ICLR 2027  
**arXiv**: [2610.13909](https://arxiv.org/abs/2610.13909)  
**OpenReview**: [https://openreview.net/forum?id=wfkAb1ORCz](https://openreview.net/forum?id=wfkAb1ORCz)  
**Code**: [https://github.com/yandex-research/tabular-regression](https://github.com/yandex-research/tabular-regression)  
**Area**: Others  
**Keywords**: Tabular Deep Regression, Quantile Loss, Heteroskedastic Noise, Global Early Stopping, Adaptive Smoothing  
**Web**: [https://en.papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/](https://en.papernotes.org/ICLR2027/others/revisiting_tabular_deep_regression_objectives_and_the_limits_of_global_early_sto/)  

## TL;DR
This paper benchmarks 18 regression objectives across 41 tabular datasets to show that quantile loss is the most consistent alternative to tuned MSE across backbones, uncovers how heteroskedastic noise causes conflicting optimal stopping epochs across uncertainty regions, and proposes Adaptive Quantile Regression (AdaQR) with input-dependent smoothing to mitigate this compromise.

## Background & Motivation
Despite rapid progress in deep learning for tabular data, choosing the right regression objective remains surprisingly unsettled in practice. Numerous alternatives to Mean Squared Error (MSE) have been proposed—spanning robust losses, Gaussian-smoothed binning (such as HL-Gaussian and Soft Binning), conditional distribution modeling (Gaussian NLL, MDN, quantile regression, autoregressive target decoding), and representation regularizers (Ordinal Entropy, ROT-REG)—yet prior works evaluate them on disparate datasets, backbones, and tuning budgets, leaving it unclear which objectives reliably outperform a well-tuned MSE baseline.

Re-evaluating 18 objectives on 41 BeyondArena datasets under a unified protocol (100 Optuna tuning trials with the Muon optimizer) reveals that most alternatives fail to beat tuned MSE consistently; only Gaussian-smoothed binning and quantile loss stand out on MLPs, with quantile loss transferring most reliably to modern backbones (TabPack, RealMLP, TabM). However, even with a flexible distributional objective like quantile regression, a deeper optimization tension persists under standard training: tabular datasets frequently exhibit heteroskedastic target noise, where high-uncertainty regions start overfitting much earlier than low-uncertainty regions finish fitting. A single global early-stopping checkpoint selected by aggregate validation error therefore imposes a compromise across uncertainty regions.

Directly storing and routing test inputs to per-cohort checkpoints confirms this performance penalty but is impractical at deployment. Instead, this paper embeds uncertainty awareness directly into the training objective. **Core idea: replace the Dirac point mass in the energy-distance formulation of quantile loss with a Gaussian target distribution whose variance is predicted from the input, paired with a linear scale penalty to form Adaptive Quantile Regression (AdaQR), which applies stronger smoothing in high-uncertainty regions to delay overfitting and ease the global early-stopping conflict.**

## Method

### Overall Architecture
The study proceeds in three stages: a unified multi-objective and multi-backbone benchmark identifying quantile loss as the strongest practical baseline; controlled synthetic and real-data cohort early-stopping diagnostics quantifying epoch misalignment under heteroskedasticity; and the AdaQR objective, which adds a single scalar smoothing-scale head alongside the quantile predictions (plus an auxiliary scale regularizer, AdaQR†, for RealMLP). During training, the quantile grid and input-dependent smoothing scale are learned jointly; at inference time, the smoothing head is discarded and the point prediction is simply the mean of the predicted quantiles, adding zero test-time overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Tabular input x & standardized target y"] --> B["Tabular DNN backbone<br/>MLP / TabPack / RealMLP / TabM"]
    B --> C["Unified benchmark & heteroskedastic diagnosis<br/>Identify quantile loss & stopping misalignment"]
    B --> D["Adaptive quantile smoothing objective (AdaQR)<br/>Predict N quantiles + input-dependent scale"]
    D --> E["Energy-distance smoothing loss + scale penalty<br/>Stronger smoothing in high-noise regions"]
    E -->|Enabled on RealMLP| F["Auxiliary scale regularization (AdaQR†)<br/>Calibrate quantile spread & scale via Gaussian CRPS"]
    E -->|Inference| G["Average predicted quantiles only<br/>Zero extra test-time cost"]
    F -->|Inference| G
```

### Key Designs

**1. Unified Benchmark & Heteroskedastic Early-Stopping Diagnosis: Isolating Objective Gains and Quantifying Epoch Misalignment**

To eliminate confounding differences in optimizers and tuning budgets, the authors benchmark 18 regression objectives on 41 BeyondArena datasets using identical preprocessing, Muon optimization, 100 Optuna TPE trials, and 15 random seeds, then transfer the top contenders (HL-Gaussian and quantile loss) to TabPack, RealMLP, and TabM. Focusing on quantile loss, they run two diagnostic experiments. First, they construct paired synthetic datasets sharing the exact same inputs and clean target function but injecting either heteroskedastic or homoskedastic training noise; uncertainty plots show that under heteroskedastic noise, earlier epochs achieve lower error on high-uncertainty points while later epochs favor low-uncertainty points, whereas this separation disappears in the homoskedastic control. Second, on the seven largest real datasets, they estimate per-point uncertainty using a Gaussian-NLL CatBoost model fit strictly on the training split, partition validation and test points into $K$ uncertainty cohorts using validation quantiles, and select separate checkpoints per cohort—comparing against equal-sized random cohorts to isolate the true cost of epoch misalignment from reduced validation-set size.

**2. Adaptive Quantile Smoothing Objective (AdaQR): Delaying High-Noise Overfitting via Input-Dependent Energy Distance**

On a uniform quantile grid, standard quantile loss approximates the Continuous Ranked Probability Score (CRPS), which equals half the squared Energy Distance between the predicted distribution and a Dirac point mass $\delta_y$ at the observed label. Because a point mass exposes high-noise regions to sharp gradients from individual noisy label realizations, those regions overfit prematurely. AdaQR replaces $\delta_y$ with an input-dependent Gaussian smoothing distribution $\mathcal{N}(y, \sigma_l(x)^2)$ centered at the target, regularized by a linear penalty $\lambda \sigma_l$ to prevent unbounded variance growth:

$$\mathcal{L}(F, y, \sigma_l) = \frac{1}{2}\mathcal{D}^2\bigl(F, \mathcal{N}(y, \sigma_l^2)\bigr) + \lambda \sigma_l$$

Expanded over $N$ predicted quantiles $q_i$ at probability levels $\tau_i$ (with standard normal CDF $\Phi$), the objective admits a closed-form expression:

$$\frac{1}{N}\sum_{i=1}^{N}\left((q_i - y)\left(2\Phi\!\left(\frac{q_i - y}{\sigma_l}\right)-1\right) + \frac{2\sigma_l}{\sqrt{2\pi}}e^{-\frac{(q_i - y)^2}{2\sigma_l^2}}\right) - \frac{1}{N}\sum_{i=1}^{N}(2\tau_i - 1)q_i - \frac{\sigma_l}{\sqrt{\pi}} + \lambda \sigma_l$$

Under Gaussian noise, sufficient quantile resolution, and $0 < \lambda < 1/\sqrt{\pi}$, the expected objective is strictly convex in $(\sigma_q, \sigma_l)$ and has a unique optimum satisfying $\sigma_l^2 = \frac{(1 - \sqrt{\pi}\lambda)^2}{1 - (1 - \sqrt{\pi}\lambda)^2}\sigma_t^2 \propto \mathrm{Var}[y \mid x]$. Thus, AdaQR learns an adaptive smoothing scale proportional to the true conditional noise variance end-to-end without any external uncertainty estimator, dampening updates in high-noise regions so low-noise regions can keep learning longer.

**3. Auxiliary Scale Regularization (AdaQR†): Correcting Absolute Scale Drift on RealMLP**

While Proposition 1 guarantees proportional uncertainty recovery at the population optimum, empirical inspection on the heteroskedastic synthetic dataset shows a backbone-dependent gap: TabM recovers accurate, consistent noise variances across ensemble members, whereas RealMLP ranks inputs well but exhibits large absolute scale deviations (especially at low uncertainty) and high cross-member variance, curbing vanilla AdaQR's gains.

Using the theoretical proportionality between the true noise standard deviation, the predicted quantile spread, and the smoothing scale, AdaQR† converts both the centered quantile spread and the learned smoothing output into noise-scale estimates and supervises them with closed-form Gaussian CRPS losses anchored at `stopgrad` of the predicted quantile mean. Detaching the mean prevents auxiliary gradients from distorting point predictions directly, while sharing the same idealized optimum as AdaQR without changing model architecture or inference cost.

### Loss & Training
- **Backbones & optimizer**: Hidden-layer weight matrices are optimized with Muon and biases plus output-layer weights with AdamW, without learning-rate schedules, using global gradient clipping at 1.0 and early stopping with `patience=16`.
- **AdaQR parameterization**: Alongside $N$ evenly spaced quantile levels in $[0.001, 0.999]$, the head predicts a scalar logit mapped via $|a_\theta(x) + b_0| + 10^{-5}$ with $b_0$ initialized so the training-set mean is 0.5 (in standardized target units); hyperparameter tuning searches $1 - \lambda\sqrt{\pi} \in [10^{-3}, 1.0]$ (fixed at 0.2 with 384 quantiles on TabPack).
- **Evaluation protocol**: Models are tuned on validation RMSE for up to 100 Optuna TPE trials (24-hour cap) and retrained across 15 random seeds; method wins/ties/losses (W/T/L) use the conservative criterion $A_\mu + A_\sigma < B_\mu$.

## Key Experimental Results

### Main Results

Table 1 reports median relative test RMSE improvement over a tuned MSE baseline on the same backbone across all 41 BeyondArena datasets (positive values indicate lower error).

| Backbone | HL-Gaussian Gain (%) | HL-Gaussian (W/T/L) | Quantile Loss Gain (%) | Quantile Loss (W/T/L) |
|----------|----------------------|---------------------|------------------------|-----------------------|
| MLP | +0.65 | 19 / 17 / 5 | +0.55 | 21 / 15 / 5 |
| TabPack | +0.06 | 8 / 20 / 13 | +0.46 | 18 / 21 / 2 |
| RealMLP | +0.12 | 13 / 17 / 11 | +0.40 | 20 / 16 / 5 |
| TabM | +0.54 | 17 / 19 / 5 | +0.58 | 20 / 16 / 5 |

Table 2 compares AdaQR against quantile loss and heteroskedastic baselines relative to MSE on the 28 datasets with at least 1,000 training samples (excluding the Tiny subset; RealMLP uses scale-regularized AdaQR†).

| Backbone | Objective | Median Gain vs. MSE (%) | W / T / L |
|----------|-----------|-------------------------|-----------|
| MLP | Gaussian NLL | +0.02 | 9 / 12 / 7 |
| MLP | $\beta$-NLL | +0.25 | 10 / 11 / 7 |
| MLP | Quantile Loss | +0.47 | 16 / 10 / 2 |
| MLP | AdaQR | +0.66 | 16 / 10 / 2 |
| TabPack | Quantile Loss | +0.22 | 12 / 14 / 2 |
| TabPack | AdaQR | +0.25 | 14 / 14 / 0 |
| RealMLP | Quantile Loss | +0.35 | 15 / 11 / 2 |
| RealMLP | AdaQR† | +0.82 | 19 / 6 / 3 |
| TabM | Quantile Loss | +0.39 | 12 / 12 / 4 |
| TabM | AdaQR | +0.97 | 14 / 11 / 3 |

### Ablation Study

Table 3 ablates instance-wise adaptive smoothing on RealMLP (28 non-Tiny datasets, relative to MSE), and Table 4 compares the residual benefit of uncertainty-cohort early stopping over global early stopping on the seven largest real datasets (MLP backbone).

| Config (RealMLP Ablation) | Median Gain vs. MSE (%) | W / T / L | Note |
|---------------------------|-------------------------|-----------|------|
| AdaQR† (input-dependent $\sigma_l(x)$) | +0.82 | 19 / 6 / 3 | full model, best performance |
| Quantile Loss | +0.35 | 15 / 11 / 2 | unsmoothed baseline |
| Global $\sigma_l$ | +0.14 | 11 / 10 / 7 | replacing adaptive scale with a tuned global constant degrades below quantile loss |

| Cohort Early Stopping (MLP, 7 Large Datasets) | $K=5$ Median Improv. (%) | $K=5$ (W/T/L) | $K=10$ Median Improv. (%) | $K=10$ (W/T/L) |
|-----------------------------------------------|--------------------------|---------------|---------------------------|----------------|
| Quantile Loss (Uncertainty cohorts vs. Global) | +0.180 | 3 / 4 / 0 | +0.114 | 3 / 4 / 0 |
| Quantile Loss (Random cohorts vs. Global) | -0.029 | 0 / 7 / 0 | -0.003 | 0 / 7 / 0 |
| AdaQR (Uncertainty cohorts vs. Global) | +0.092 | 1 / 6 / 0 | +0.085 | 2 / 5 / 0 |

### Key Findings
- **Optimizer and tuning rigor shift conclusions**: Switching an MSE-trained MLP from AdamW to Muon alone yields a +1.50% median RMSE gain; under a unified 100-trial tuning budget, most of the 18 objectives fail to beat MSE reliably, whereas quantile loss posts positive median gains and more wins than losses on all four backbones.
- **Instance-wise adaptivity drives AdaQR's gain**: Replacing per-sample $\sigma_l(x)$ with a single tuned global $\sigma_l$ on RealMLP slashes the median gain over MSE from +0.82% down to +0.14% (worse than standard quantile loss at +0.35%), confirming that smoothing must adapt to local uncertainty.
- **Stopping conflict is reduced but not eliminated**: On the seven largest real datasets, switching from quantile loss to AdaQR lowers the extra gain from cohort-based early stopping on five of seven datasets (median drop from +0.180% to +0.092% at $K=5$); across all 41 datasets including Tiny, AdaQR still outperforms quantile loss on MLP (+0.74%), RealMLP (+0.90%), and TabM (+0.93%), while matching it on TabPack (+0.45% vs. +0.46% under fixed default regularization).

## Highlights & Insights
- **Rigorous empirical reset for tabular regression**: Evaluating 18 objectives across 41 datasets, 4 modern backbones, 100 tuning trials, and 15 seeds gives practitioners a dependable takeaway—quantile loss is a stronger default than MSE or binning losses across architectures.
- **Exposing the optimization-dynamics side of heteroskedasticity**: The central "aha" insight is that representing heteroskedastic distributions does not synchronize convergence across noise levels; paired homoskedastic and random-cohort controls cleanly rule out input-space partitioning or validation-split noise.
- **Clean energy-distance derivation with zero inference overhead**: Extending label smoothing to continuous regression through CRPS and Energy Distance yields a closed-form loss whose theoretical optimum scales proportionally to true conditional variance; this input-dependent smoothing principle can transfer naturally to heteroskedastic forecasting or dense continuous prediction tasks.

## Limitations & Future Work
- **Residual stopping-time mismatch**: Even under AdaQR, cohort-based checkpoint selection still yields a small positive gain over global early stopping (+0.092% median at $K=5$), showing that adaptive smoothing mitigates rather than completely resolves uncertainty-dependent stopping conflicts.
- **Backbone sensitivity and tiny-dataset overhead**: Gains over quantile loss are modest on TabPack, RealMLP requires the auxiliary scale regularizer AdaQR† to achieve strong improvements, and the main evaluation excludes Tiny datasets (<1,000 samples) because jointly learning $\sigma_l$ and tuning $\lambda$ can complicate optimization on very small datasets.
- **Scope and distributional assumptions**: The study focuses on conventional tabular DNNs (excluding pretrained tabular foundation models like PFNs) and its theoretical proof assumes Gaussian label noise; future work could extend adaptive smoothing to heavy-tailed or skewed noise and pair it with uncertainty-aware schedules or checkpointing.

## Related Work & Insights
- **vs HL-Gaussian / Soft Binning**: Binning objectives discretize targets with Gaussian-smoothed categorical targets and perform well on plain MLPs, but require support-range construction and lose consistency on TabPack and RealMLP; quantile loss and AdaQR avoid discretization while transferring more reliably across backbones.
- **vs Gaussian NLL / $\beta$-NLL**: Parametric heteroskedastic likelihoods jointly predict mean and variance but suffer from gradient coupling that hurts point accuracy (+0.02% for NLL and +0.25% for $\beta$-NLL on MLP); AdaQR preserves strong point predictions via nonparametric quantiles while also learning uncertainty estimates strongly correlated with CatBoost.
- **vs TabICLv2 (Tabular PFNs)**: TabICLv2 adopts quantile loss over MSE and binning in an in-context learning setting; this paper complements that evidence with a systematic benchmark for conventional supervised tabular DNNs and uncovers the global early-stopping bottleneck.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Advances heteroskedastic tabular regression from distributional expressivity to epoch-misalignment dynamics, backed by a clean energy-distance formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 41 datasets, 18 objectives, 4 backbones, 100 tuning trials, 15 seeds, and careful synthetic/random-cohort controls make the evidence unusually solid.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression from benchmark to diagnosis to method, with candid discussion of residual limitations.
- Value: ⭐⭐⭐⭐⭐ Directly actionable for tabular deep learning practitioners and opens a concrete research direction on uncertainty-aware training dynamics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] MEXMA: Token-level Objectives Improve Sentence Representations](../../ACL2025/others/mexma_token-level_objectives_improve_sentence_representations.md)
- [\[ICML 2025\] Probably Approximately Global Robustness Certification](../../ICML2025/others/probably_approximately_global_robustness_certification.md)
- [\[NeurIPS 2026\] STRABLE: Benchmarking Tabular Machine Learning with Strings](../../NeurIPS2026/others/strable_benchmarking_tabular_machine_learning_with_strings.md)
- [\[CVPR 2026\] Global Information Thresholding for Sufficient and Necessary Circuits](../../CVPR2026/others/global_information_thresholding_for_sufficient_and_necessary_circuits.md)
- [\[CVPR 2026\] Adaptive Bayesian Early-Exit Networks for Efficient Non-Transferable Learning](../../CVPR2026/others/adaptive_bayesian_early-exit_networks_for_efficient_non-transferable_learning.md)

</div>

<!-- RELATED:END -->
