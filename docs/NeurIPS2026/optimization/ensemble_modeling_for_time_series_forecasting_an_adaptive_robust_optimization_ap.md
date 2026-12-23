---
title: >-
  [Paper Note] Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach
description: >-
  [NeurIPS 2026][Optimization][Ensemble Learning] A novel adaptive robust optimization framework for time series forecasting ensembles via affine decision rules, outperforming baselines by 16-26% in RMSE and 14-28% in CVaR.
tags:
  - NeurIPS 2026
  - Optimization
  - Time Series Forecasting
  - Adaptive Robust Optimization
  - Ensemble Learning
date: 2026-10-31
content_hash: 662be76a34464c2a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/ensemble_modeling_for_time_series_forecasting_an_adaptive_robust_optimization_ap/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/ensemble_modeling_for_time_series_forecasting_an_adaptive_robust_optimization_ap/) for clean math rendering, diagrams, and cross-venue search.

# Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach

**Conference**: NeurIPS 2026  
**arXiv**: [2304.04308](https://arxiv.org/abs/2304.04308)  
**Paper**: [https://arxiv.org/abs/2304.04308](https://arxiv.org/abs/2304.04308)  
**Code**: [https://github.com/leobix/hurricast](https://github.com/leobix/hurricast)  
**Area**: Optimization  
**Keywords**: Time Series Forecasting, Adaptive Robust Optimization, Ensemble Learning, Model Drift, Conditional Value at Risk  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/ensemble_modeling_for_time_series_forecasting_an_adaptive_robust_optimization_ap/](https://en.papernotes.org/NeurIPS2026/optimization/ensemble_modeling_for_time_series_forecasting_an_adaptive_robust_optimization_ap/)  

## TL;DR
This paper introduces an Adaptive Robust Optimization (ARO) framework for dynamic linear time series ensemble modeling, adjusting base model weights through an affine decision rule driven by past forecast errors and reformulating the adversarial min-max problem into an equivalent tractable regularized regression, significantly mitigating prediction error and tail risk.

## Background & Motivation
Time series forecasting plays a critical role in high-stakes operational decision-making across healthcare, energy grid management, financial markets, meteorological hazard prevention, and environmental protection. However, real-world time series generation mechanisms exhibit severe non-stationarity, complex multi-scale periodicities, and stochastic noise. Individual predictors—whether classical autoregressive methods, exponential smoothing, gradient-boosted decision trees, or modern deep learning architectures such as RNNs and Transformers—fail to consistently outperform competitors across all temporal regimes. When concept drift or data drift occurs, the relative accuracy of individual base models fluctuates dramatically.

Ensemble modeling provides an established paradigm to aggregate the diverse strengths of multiple forecasters to boost accuracy and generalization stability. Nevertheless, determining and dynamically adjusting ensemble weights over time remains challenging. Conventional static combinations (e.g., simple averaging, static Ridge/Lasso regression) cannot adapt to time-evolving data drift. Conversely, dynamic weighting methods based on multi-armed bandits (such as Exp3) or online margin updates (such as Passive-Aggressive algorithms) are often constrained to non-negative convex combinations or suffer from excessive volatility under localized noise, lacking worst-case structural error robustness guarantees and leading to catastrophic tail prediction errors in extreme events.

The core tension is that dynamic ensemble weighting must balance tracking continuous model drift with structural robustness against adversarial perturbations, yet traditional Robust Optimization (RO) is restricted to single-stage "here-and-now" decisions that cannot incorporate newly revealed forecast errors dynamically. **Core idea: incorporate multi-stage Adaptive Robust Optimization (ARO) into linear ensemble forecasting by modeling time-varying weights with an affine decision rule on recent forecast errors, and reformulating the adversarial min-max game into a tractable regularized convex optimization problem to achieve rigorous drift immunization.**

## Method

### Overall Architecture
Given $m$ base forecasting models producing predictions $\mathbf{X}_t = [x_t^1, \dots, x_t^m]^\top \in \mathbb{R}^m$ for the ground truth target $y_t$ at each time step $t$, the goal is to dynamically assign time-varying weights $\boldsymbol{\beta}_t = [\beta_t^1, \dots, \beta_t^m]^\top$ such that the ensemble prediction $\hat{y}_t = \mathbf{X}_t^\top \boldsymbol{\beta}_t$ accurately approximates $y_t$.

The operational pipeline consists of historical error tracking, affine decision rule parameterization, min-max robust formulation under bounded uncertainty sets, dual-norm reformulation into equivalent convex regularization, and real-time out-of-sample weighted forecasting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Base Model Forecast Inputs<br/>X_t in R^m and Historical Targets y_t"] --> B["Historical Error Tracker<br/>Sliding Window Residuals Z_t"]
    B --> C["Affine Decision Rule Formulation<br/>beta_t = beta_0 + V_0 * Z_t"]
    C --> D["Adaptive Robust Min-Max Formulation<br/>Uncertainty Set U for Worst-Case Drift"]
    D --> E["Dual Reformulation & Regularization<br/>Equivalent Adaptive Ridge Convex Problem"]
    E --> F["Real-Time Adaptive Inference<br/>y_hat_{T+k} = X_{T+k}^T beta_{T+k}^*"]
```

### Key Designs

**1. Historical Error Surrogates and Fixed-Window Affine Decision Rules**

To allow ensemble coefficients to adapt dynamically over time while maintaining parameter tractability, the method equips the decision vector $\boldsymbol{\beta}_t$ with an affine decision rule parameterized by the past $\tau$ historical time steps. The uncertainty of base models is approximated by their realized past residuals: $\widehat{\boldsymbol{\Delta}}_s = \mathbf{X}_s - y_s \boldsymbol{e}$ for $s < t$, where $\boldsymbol{e}$ is a vector of ones. The local sliding window error vector is structured as $\mathbf{Z}_t = [\widehat{\boldsymbol{\Delta}}_{t-\tau} \mid \dots \mid \widehat{\boldsymbol{\Delta}}_{t-1}] \in \mathbb{R}^{m \cdot \tau}$. The time-varying decision rule is explicitly formulated as:
$$
\boldsymbol{\beta}_t := \boldsymbol{\beta}_0 + \mathbf{V}_0 \cdot \mathbf{Z}_t
$$
where the base weight vector $\boldsymbol{\beta}_0 \in \mathbb{R}^m$ and the adaptation matrix $\mathbf{V}_0 \in \mathbb{R}^{m \times (m \cdot \tau)}$ act as the "here-and-now" decision variables determined during training. This formulation enables the ensemble to dynamically upweight well-performing models while allowing negative coefficients to actively cancel out persistent systematic biases among correlated base predictors.

**2. Adaptive Robust Min-Max Formulation over Uncertainty Sets**

Minimizing nominal empirical training error leads to severe overfitting in the presence of noise and structural data shifts. The proposed formulation embeds the block forecast matrix $\tilde{\mathbf{X}} = \operatorname{diag}(\mathbf{X}_1^\top, \dots, \mathbf{X}_T^\top) \in \mathbb{R}^{T \times (T \cdot m)}$ into an adversarial perturbation set $\boldsymbol{\Delta} \in \mathcal{U}$. Using an induced-norm or Frobenius-norm uncertainty set $\mathcal{U}_{F_p} = \{\boldsymbol{\Delta} \in \mathbb{R}^{T \times (T \cdot m)} : \|\boldsymbol{\Delta}\|_{F_p} \le \lambda\}$, with budget hyperparameter $\lambda > 0$, the adaptive ensemble problem is framed as a multi-stage robust game:
$$
\min_{\boldsymbol{\beta} \in \Omega_{\text{adapt}}} \max_{\boldsymbol{\Delta} \in \mathcal{U}} \left\| \mathbf{y} - (\tilde{\mathbf{X}} + \boldsymbol{\Delta})\boldsymbol{\beta} \right\|
$$
where $\Omega_{\text{adapt}}$ denotes the space of coefficients constrained by the affine decision rule. This adversarial formulation guarantees that the resulting dynamic weights remain protected against worst-case perturbations and model degradation on out-of-sample data.

**3. Dual Reformulation into Tractable Convex Regularized Regression**

Solving adversarial min-max optimization directly is computationally prohibitive due to infinite constraint sets and non-convex saddle structures. The paper establishes exact mathematical equivalences between the robust min-max formulation and single-stage regularized regressions. Specifically, for the Frobenius norm ball $\mathcal{U}_{F_2}$ under the $\ell_2$ loss ($p=q=2$), applying seminorm duality proves that the worst-case perturbation collapses into an exact additive norm penalty: $\max_{\boldsymbol{\Delta} \in \mathcal{U}_{F_2}} \|\mathbf{y} - (\tilde{\mathbf{X}} + \boldsymbol{\Delta})\boldsymbol{\beta}\|_2 = \|\mathbf{y} - \tilde{\mathbf{X}}\boldsymbol{\beta}\|_2 + \lambda \|\boldsymbol{\beta}\|_2$. Consequently, the robust problem is equivalent to Adaptive Ridge regression:
$$
\min_{\boldsymbol{\beta}_0, \mathbf{V}_0} \left\| \mathbf{y} - \tilde{\mathbf{X}}\boldsymbol{\beta}(\boldsymbol{\beta}_0, \mathbf{V}_0) \right\|_2 + \lambda \|\boldsymbol{\beta}(\boldsymbol{\beta}_0, \mathbf{V}_0)\|_2
$$
Similarly, taking $p=2, q=1$ yields the Adaptive Lasso. By eliminating the inner maximization variable $\boldsymbol{\Delta}$, the entire problem reduces to a standard convex quadratic or second-order cone program (SOCP) solvable in polynomial time with off-the-shelf solvers (e.g., Gurobi via JuMP), providing rigorous mathematical robustness with minimal operational overhead.

### Loss & Optimization Formulation
The core equivalence relies on the seminorm duality lemma from Bertsimas and Copenhaver (2018). For any non-zero seminorm $g$ and norm $h$, with induced-norm set $\mathcal{U}_{(h,g)} = \{\boldsymbol{\Delta} : \|\boldsymbol{\Delta}\|_{(h,g)} \le \lambda\}$, the identity holds:
$$
\max_{\boldsymbol{\Delta} \in \mathcal{U}_{(h,g)}} g(\mathbf{z} + \boldsymbol{\Delta}\boldsymbol{\beta}) = g(\mathbf{z}) + \lambda h(\boldsymbol{\beta})
$$
The worst-case adversary is realized by the rank-one perturbation $\widehat{\boldsymbol{\Delta}} = \frac{\lambda}{g(\mathbf{z})} \mathbf{z} \mathbf{v}^\top$ where $\mathbf{v} \in \operatorname{argmax}_{h^*(\mathbf{v})=1} \boldsymbol{\beta}^\top \mathbf{v}$. During test-time deployment, predictions for any horizon $T+k$ are evaluated in $O(m^2 \tau)$ time via $\hat{y}_{T+k} = \mathbf{X}_{T+k}^\top (\boldsymbol{\beta}_0^* + \mathbf{V}_0^* \mathbf{Z}_{T+k})$.

## Key Experimental Results

### Main Results
The method was evaluated across three distinct high-stakes real-world applications:
1. Industrial wind speed forecasting for air pollution control at Safi, Morocco (6 base models including meteorological forecasts, XGBoost, and decision tree variants);
2. Appliance energy consumption prediction on UCI low-energy building data (10 best machine learning predictors selected from 36 candidates);
3. 24-hour lead-time tropical cyclone intensity forecasting for the North Atlantic and Eastern Pacific basins (7 base models including dynamical models GFSO/HWRF, statistical-dynamical Decay-SHIPS, and Hurricast deep learning models, compared against NHC official consensus benchmarks FSSE and OFCL).

Table 1 summarizes the performance of Adaptive Ridge against competitive ensemble baselines and the best individual model identified in hindsight:

| Dataset / Application | Metric | Best Model in Hindsight | Ensemble Mean | Exp3 (Bandit) | Passive-Aggressive | Static Ridge | Adaptive Ridge (Ours) |
|---|---|---|---|---|---|---|---|
| Wind Speed (km/h) | MAE ↓ | 0.507 | 0.553 | 0.510 | 0.643 | 0.521 | **0.469** (-7.5%) |
| Wind Speed (km/h) | RMSE ↓ | 0.756 | 0.783 | 0.690 | 0.868 | 0.718 | **0.626** (-17.2%) |
| Wind Speed (km/h) | CVaR 15% ↓ | 1.46 | 1.52 | 1.36 | 1.72 | 1.42 | **1.25** (-14.4%) |
| Appliance Energy (Wh) | MAE ↓ | 31.1 | 33.3 | 32.9 | 52.2 | 35.3 | **26.3** (-15.4%) |
| Appliance Energy (Wh) | RMSE ↓ | 80.0 | 79.4 | 78.8 | 149.1 | 76.4 | **59.4** (-25.8%) |
| Appliance Energy (Wh) | CVaR 15% ↓ | 158.3 | 157.6 | 156.4 | 249.8 | 145.0 | **113.8** (-28.1%) |
| Cyclone Intensity (East Pacific, kt) | MAE ↓ | 11.3 | 10.9 | 10.3 | 17.9 | 9.7 | **8.8** (-22.1%) |
| Cyclone Intensity (East Pacific, kt) | RMSE ↓ | 15.3 | 14.6 | 14.9 | 22.9 | 13.6 | **12.1** (-20.9%) |
| Cyclone Intensity (East Pacific, kt) | CVaR 15% ↓ | 30.8 | 29.2 | 31.1 | 44.4 | 27.8 | **24.1** (-21.8%) |

*Note: On Eastern Pacific cyclones, the official NHC operational consensus OFCL achieved MAE 10.6, RMSE 15.6, and CVaR 15% 30.6. Adaptive Ridge improved over the official forecast by 17.0% in MAE and 21.2% in CVaR 15%.*

### Ablation Study
Synthetic experiments using 4,000-step sinusoidal series corrupted by Gaussian noise and drifting errors across 30 random seeds analyzed the sensitivity of hyperparameters, sample sizes, and drift patterns:

| Experimental Configuration | MAE | RMSE | CVaR 5% | CVaR 15% | Analysis & Mechanism |
|---|---|---|---|---|---|
| Baseline ($m=10, \tau=5, \text{Drift}=0.5$) | 0.17 | 0.22 | 0.44 | 0.32 | Well-balanced trade-off between memory and capacity |
| Short Window ($\tau=1$) | 0.19 | 0.24 | 0.49 | 0.36 | Insufficient historical memory to track smooth trends |
| Optimal Window ($\tau=3 \sim 4$) | **0.16** | **0.21** | **0.42** | **0.30** | Sweet spot capturing dynamics without parameter explosion |
| Large Window ($\tau=15 \sim 25$) | 0.23 | 0.30 | 0.62 | 0.45 | Excess parameters lead to overfitting on training residuals |
| Small Training Data ($T_{\text{train}} \le 300$) | 0.35 | 0.48 | 1.05 | 0.72 | Underdetermined $\mathbf{V}_0$; online PA and static Ridge perform better |
| Sufficient Training Data ($T_{\text{train}} \ge 750$) | **0.17** | **0.22** | **0.43** | **0.31** | Stable parameter estimation yielding consistent superiority |
| Discrete Switching Drift ($p_{\text{drift}}=0.5$) | 0.20 | 0.26 | 0.53 | 0.38 | Bounded variance under challenging bimodal distribution shifts |

### Key Findings
- **Substantial Reduction in Extreme Tail Errors**: Across all test beds, the largest relative improvements delivered by Adaptive Ridge appeared in the Conditional Value at Risk metrics (CVaR 5% and CVaR 15%, reducing risk by 14% to 28%), outperforming gains on standard average metrics (MAE/RMSE). This validates the min-max robust formulation's ability to protect against catastrophic errors.
- **Negative Weights Mitigate Correlated Biases**: In contrast to simplex-constrained convex combinations (e.g., Simple Mean, Exp3), Adaptive Ridge leverages negative coefficients to cancel correlated forecast errors among base models.
- **Window Size Regularization**: The optimal window size $\tau$ lies within a compact range ($\tau \in [2, 5]$). Larger windows dramatically increase parameter dimensions ($m \times m \cdot \tau$) and degrade test performance.
- **Data Regime Transition**: Adaptive Ridge requires a moderate historical sample size (approximately $T_{\text{train}} \ge 500$) to properly fit the affine matrix $\mathbf{V}_0$. In extremely low-data regimes ($T_{\text{train}} < 300$), online gradient methods like PA remain preferable.

## Highlights & Insights
- **Bridging Multi-Stage ARO and Machine Learning**: The framework establishes a clean mapping between wait-and-see optimization variables and time-adaptive ensemble weights, extending robust operations research principles into non-stationary machine learning.
- **Closed-Form Tractable Dual Equivalence**: By exploiting seminorm duality, the intractable adversarial game is mapped directly into an unconstrained regularized regression problem solvable via off-the-shelf convex optimization libraries.
- **Generalization to Dynamic Multimodal Feature Selection**: Beyond model ensembling, the same mathematical machinery directly extends to dynamic feature weighting in multi-channel tabular, sensor, and imaging pipelines.

## Limitations & Future Work
- **Training Data Requirement**: Fitting the adaptation matrix $\mathbf{V}_0$ requires hundreds of synchronized historical observations, making cold-start deployments challenging.
- **Linearity of Decision Rules**: The affine decision rule assumes linear error compensation; non-linear chaotic transitions or bifurcation events may require kernelized or neural decision rules.
- **Synchronous Alignment Dependency**: The formulation assumes regular, aligned forecast horizons; handling missing observations or asynchronous irregular multi-horizon forecasts requires prior imputation.

## Related Work & Insights
- **vs Exp3 / Multi-Armed Bandits**: Exp3 enforces probability simplex constraints with exponential loss updates, which cannot assign negative weights to cancel mutual errors and tends to fluctuate under sudden noisy spikes. Adaptive Ridge provides deterministic ellipsoidal robustness guarantees with unconstrained corrective weights.
- **vs Online Passive-Aggressive (PA)**: PA executes localized margin-based updates sample-by-sample without prior training requirements, excelling when data is very scarce; however, it lacks global multi-step trajectory memory and worst-case distributional immunization.
- **vs Static Ridge / Lasso Ensembles**: Static regularized linear regressions assume temporal stationarity. Adaptive Ridge maintains global $\ell_2$ parameter shrinkage while incorporating dynamic state-feedback error corrections.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of multi-stage adaptive robust optimization and affine decision rules for time series ensembling]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive synthetic ablations paired with three critical real-world physical and meteorological forecasting applications]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical formulation, complete duality proofs, and exceptionally clear algorithmic structure]
- Value: ⭐⭐⭐⭐⭐ [High practical impact for safety-critical domains including disaster response, pollution abatement, and energy management]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Distributionally Robust Optimization via Generative Ambiguity Modeling](../../ICLR2026/optimization/distributionally_robust_optimization_via_generative_ambiguity_modeling.md)
- [\[NeurIPS 2026\] EvoOptiGraph: Weakness-Driven Coevolution via Graph-Based Structural Generation for Optimization Modeling](https://en.papernotes.org/NeurIPS2026/optimization/evooptigraph_weakness-driven_coevolution_via_graph-based_structural_generation_f/)
- [\[NeurIPS 2025\] Abstain Mask Retain Core: Time Series Prediction by Adaptive Masking Loss with Representation Consistency](../../NeurIPS2025/optimization/abstain_mask_retain_core_time_series_prediction_by_adaptive.md)
- [\[NeurIPS 2026\] Co-Optimization for Adaptive Conformal Prediction](https://en.papernotes.org/NeurIPS2026/optimization/co_optimization_for_adaptive_conformal_prediction/)
- [\[NeurIPS 2026\] Group Distributionally Robust Optimization with Flexible Sample Queries](https://en.papernotes.org/NeurIPS2026/optimization/group_distributionally_robust_optimization_with_flexible_sample_queries/)

</div>

<!-- RELATED:END -->
