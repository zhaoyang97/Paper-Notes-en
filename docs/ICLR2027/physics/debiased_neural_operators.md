---
title: >-
  [Paper Note] Debiased Neural Operators
description: >-
  [ICLR 2027][Physics & Scientific Computing][Neural Operators] DOPE introduces a model-agnostic semiparametric Neyman-orthogonal estimator with automatic Riesz regression for scalar functionals of neural operator outputs under sparse irregular observations, reducing RMSE by up to 35.4%–90.8% over plug-in estimation.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Neural Operators
  - Debiased Machine Learning
  - Neyman Orthogonality
  - Riesz Regression
date: 2026-12-19
content_hash: eb137a953a44b6a7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/debiased_neural_operators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/debiased_neural_operators/) for clean math rendering, diagrams, and cross-venue search.

# Debiased Neural Operators

**Conference**: ICLR 2027  
**arXiv**: [2604.19296](https://arxiv.org/abs/2604.19296)  
**OpenReview**: [https://openreview.net/forum?id=mQdVK1aZXM](https://openreview.net/forum?id=mQdVK1aZXM)  
**Code**: [https://anonymous.4open.science/r/1C71](https://anonymous.4open.science/r/1C71)  
**Area**: Physics & Scientific Computing  
**Keywords**: Neural Operators, Debiased Machine Learning, Neyman Orthogonality, Riesz Regression, PDE Functional Inference  
**Web**: [https://en.papernotes.org/ICLR2027/physics/debiased_neural_operators/](https://en.papernotes.org/ICLR2027/physics/debiased_neural_operators/)  

## TL;DR
This paper introduces DOPE, a model-agnostic semiparametric framework for estimating scalar functionals of neural operator solution trajectories from sparse, irregular observations by treating the neural operator as an operator-valued nuisance and learning a Neyman-orthogonal Riesz correction via automatic differentiation, eliminating first-order plug-in bias and reducing RMSE by up to 35.4%–90.8% across pharmacokinetics, 2D Darcy flow, and real-world ETTh1 data.

## Background & Motivation
Neural operators such as FNO and DeepONet have become standard surrogates for learning solution maps of partial differential equations (PDEs) across varying input functions (coefficients, boundary conditions, or forcing terms). In many scientific and clinical workflows—ranging from pharmacokinetic drug monitoring and climate extreme-event forecasting to fluid flux accounting and control stability—the ultimate quantity of interest is not the full continuous solution field itself, but a scalar summary functional of the trajectory, such as area under the curve (AUC), time-above-threshold (TAT), smooth peak concentration (soft Cmax), or spatial excess above a threshold. Meanwhile, physical measurements and adaptive solvers typically yield only sparse, noisy point evaluations at irregular, input-dependent locations, so neither the full trajectory nor the ground-truth functional value is observed.

The prevailing practice is naive plug-in estimation: fit a neural operator on the sparse observations, evaluate the target functional on the predicted trajectory, and average across inputs. This paper demonstrates that plug-in estimation suffers from systematic first-order plug-in bias. Whenever the functional is nonlinear or the sampling design differs from the target reference measure, approximation errors in the learned operator do not cancel out; instead, they propagate linearly through the functional's Fréchet derivative. Achieving $\sqrt{n}$-rate inference and valid confidence intervals with plug-in estimation would require the neural operator error to vanish faster than $o(n^{-1/2})$, an unrealistic demand for infinite-dimensional function-space learning. While semiparametric orthogonalization and automatic debiased machine learning (Automatic DML) address plug-in bias for finite-dimensional or function-valued nuisances, they have not been extended to operator-valued nuisances observed only at sparse, input-dependent points.

The paper reframes the neural operator directly as a high-dimensional operator-valued nuisance and expresses the functional's first-order Fréchet derivative as an inner product with a conditional Riesz representer under the sampling design, allowing sparse pointwise residuals to reconstruct and cancel the leading plug-in bias. **Core idea: construct DOPE, a model-agnostic cross-fitted one-step Neyman-orthogonal estimator that pairs any neural operator with a debiasing-weight operator learned directly via variational Riesz regression and autodiff Jacobian-vector products—avoiding density estimation and inversion—so that nuisance estimation errors enter the functional bias only at second order.**

## Method

### Overall Architecture
DOPE operates on observations where each input function $A_i$ is accompanied by $K_i$ noisy point evaluations $(X_{ik}, Y_{ik})$ of the unknown solution trajectory $S_0(A_i)$, without requiring knowledge of the governing PDE, and targets either the population-average functional $\theta = \mathbb{E}[g(S_0(A))]$ or the input-specific functional $\theta_0(a) = g(S_0(a))$. Using $J$-fold cross-fitting, DOPE first trains a neural solution operator on sparse pointwise MSE in each training fold, then trains a debiasing-weight neural operator via variational Riesz regression using automatic differentiation of the discretized functional. On each held-out fold, DOPE adds the weighted pointwise residual correction to the plug-in functional value to form Neyman-orthogonal pseudo-outcomes, which are averaged for population inference (with optional PPI integration of unlabeled inputs) or regressed onto inputs in a second stage for input-specific prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input functions & sparse noisy observations<br/>(A_i, {(X_ik, Y_ik)})"] --> B["Cross-fitting split<br/>training folds / held-out fold"]
    B --> C["Solution operator learning<br/>neural operator on sparse-point MSE"]
    C --> D["Automatic Riesz regression for debiasing weights<br/>variational quadratic loss + autodiff JVP"]
    D --> E["Neyman-orthogonal one-step debiasing<br/>plug-in term + weighted point residuals"]
    E -->|population average functional| F["Fold average & CLT confidence intervals<br/>(optional PPI with unlabeled inputs)"]
    E -->|input-specific functional| G["Input-specific conditional debiasing<br/>second-stage regression of residual corrections"]
```

### Key Designs

**1. Neyman-orthogonal one-step debiasing: canceling first-order plug-in bias with weighted point residuals**

A second-order Fréchet expansion of the naive plug-in estimator around $S_0(A)$ leaves a leading linear bias term $\mathbb{E}[\mathrm{D}g_{S_0(A)}(\hat{S}(A)-S_0(A))]$ that scales linearly with operator error. Under a standard design overlap assumption (the reference measure $\mu$ is absolutely continuous with respect to the conditional sampling law $\mathbb{P}(\cdot\mid a)$ with bounded Radon–Nikodym derivative $\xi_0(a)(x) = \mathrm{d}\mu/\mathrm{d}\mathbb{P}(\cdot\mid a)$), the Fréchet derivative admits a unique conditional Riesz representer satisfying $\mathrm{D}g_{S_0(a)}(h) = \mathbb{E}[\beta_0(A)(X)h(X)\mid A=a]$. DOPE uses this identity to build sample-level one-step pseudo-outcomes:

$$\tilde{\psi}_i = g(\hat{S}(A_i)) + \frac{1}{K_i}\sum_{k=1}^{K_i} \hat{\beta}(A_i)(X_{ik})\big(Y_{ik} - \hat{S}(A_i)(X_{ik})\big)$$

In conditional expectation, the weighted residual term reconstructs the negative first-order functional derivative error and cancels the linear bias exactly, while normalizing by $1/K_i$ prevents subjects with more measurements from distorting the target population estimand. With cross-fitting, the score is Neyman-orthogonal and reduces the overall bias to a second-order remainder $\|\hat{S}-S_0\|_{L^2(\mathbb{P})}^2 + \|\hat{\beta}-\beta_0\|_{L^2(\mathbb{P})}^2$, enabling $\sqrt{n}$ asymptotic normality and valid CLT confidence intervals as long as both nuisance operators achieve $n^{-1/4}$-type rates. Moreover, when $n_2$ additional unlabeled inputs are available, evaluating the plug-in average over all $n_1+n_2$ inputs while keeping the residual correction on the $n_1$ partially observed samples yields a prediction-powered inference (PPI) extension for neural operators.

**2. Automatic Riesz regression for debiasing weights: variational learning without density inversion or analytic derivatives**

Proposition 4.7 shows that the true debiasing weight factorizes as $\beta_0(A)(x) = \xi_0(A)(x)\,w_g(S_0(A))(x)$, separating the functional sensitivity $w_g$ from the inverse-design weight $\xi_0$. Estimating this directly by fitting the conditional sampling density $\mathbb{P}(\cdot\mid A)$ and inverting it is numerically unstable near low-density regions, and deriving $w_g$ analytically can be cumbersome for complex functionals.

DOPE extends Automatic DML from function-valued to operator-valued nuisances by exploiting the primal variational characterization of the Riesz representer. Parameterizing $\beta_\eta$ with the same neural operator architecture as $\hat{S}$, DOPE minimizes the empirical quadratic Riesz risk:

$$\hat{\beta}^{(-j)} = \arg\min_{\beta_\eta \in \mathcal{B}} \frac{1}{|I_j^{\mathrm{train}}|}\sum_{i \in I_j^{\mathrm{train}}} \left[\frac{1}{K_i}\sum_{k=1}^{K_i} \beta_\eta(A_i)(X_{ik})^2 - 2\,\mathrm{JVP}(g_m, u_i; b_i)\right] + \lambda \|\eta\|^2$$

Here $u_i$ and $b_i$ are evaluations of $\hat{S}^{(-j)}(A_i)$ and $\beta_\eta(A_i)$ on a common discretization grid, and $\mathrm{JVP}(g_m, u_i; b_i) = \left.\frac{\mathrm{d}}{\mathrm{d}t}g_m(u_i+tb_i)\right|_{t=0}$ is computed via a single forward-mode automatic differentiation pass. Optimality implicitly enforces the Riesz identity without auxiliary test functions or density inversion, incurring only constant-factor training overhead, while $\lambda$ is tuned via inner cross-validation on the held-out unregularized Riesz loss. When $w_g$ is known in closed form, DOPE also supports a structured parameterization $\hat{\beta}(A)(x) = \hat{\xi}(A)(x)\,w_g(\hat{S}(A))(x)$ for lower estimation complexity and variance.

**3. Input-specific conditional debiasing: second-stage residual regression preserving the plug-in predictor**

For predicting the functional value $\theta_0(a) = g(S_0(a))$ of an individual new input $a$, regressing directly on the full pseudo-outcomes $\tilde{\psi}_i$ can degrade the baseline structure already captured by the solution operator. Instead, DOPE isolates the cross-fitted residual corrections $\hat{c}_i = \tilde{\psi}_i - g_m(\hat{S}^{(-j)}(A_i))$, fits a scalar-output neural operator $\hat{r}$ by regressing $\hat{c}_i$ onto $A_i$ under MSE, and forms the debiased predictor $\hat{\theta}(a) = \hat{\theta}_{\mathrm{plug}}(a) + \hat{r}(a)$. Theorem 4.4 establishes that this conditional correction remains Neyman-orthogonal and eliminates first-order nuisance bias for individual inputs.

### Loss & Training
- **Cross-fitting & shared backbone**: Main experiments use 2-fold cross-fitting on disjoint train/val/test splits (test observations enter DOPE only through the debiasing correction, never during nuisance training). Both $\hat{S}$ and $\hat{\beta}$ share the exact same neural operator backbone (FNO in main results, DeepONet in ablations) for fair comparison against the plug-in baseline.
- **Solution operator objective**: $\hat{S}^{(-j)}$ minimizes pointwise MSE evaluated exclusively at the observed sparse locations $(X_{ik}, Y_{ik})$.
- **Optimization hyperparameters**: All models use Adam with learning rate $10^{-3}$, weight decay $10^{-5}$, batch size 8, and up to 20 epochs. FNO uses 3 Fourier layers with 12 modes and 32 hidden channels on pharmacokinetics ($\lambda_{\mathrm{Riesz}}=0.001$) and $8\times 8$ modes with 24 hidden channels on 2D Darcy flow ($\lambda_{\mathrm{Riesz}}=0.01$). All results are averaged over 50 independent seeds.

## Key Experimental Results

### Main Results
The paper evaluates DOPE on a 1D pharmacokinetics (PK) ODE benchmark ($K=24$ sparse observations), a 2D elliptic Darcy-flow PDE ($17\times 17$ grid, $K=24$ adaptive inverse-energy observations, smooth excess-above-threshold functional), and the real-world ETTh1 electricity-transformer dataset (96-hour input predicting 24-hour oil temperature with $K=8$ retained future points), comparing against the naive plug-in estimator and an observation-only baseline equipped with oracle design weights $\xi_0$.

**Table 1: Population functional estimation RMSE $\pm$ SE on Pharmacokinetics (PK) and real-world ETTh1** (PK values $\times 100$, averaged over 50 runs; representative sampling irregularity levels $\rho$, from uniform $\rho=0$ to strongly concentrated $\rho=1$)

| Dataset & Functional | Sampling $\rho$ | Plug-in | Observation-only (oracle $\xi_0$) | DOPE (ours) | DOPE (structured $w_g$) | Gain vs. Plug-in |
|---|---|---|---|---|---|---|
| PK - AUC ($\times 100$) | $\rho=0.0$ | $1.12 \pm 0.09$ | $0.72 \pm 0.06$ | $0.72 \pm 0.06$ | $0.72 \pm 0.06$ | 35.4% |
| PK - AUC ($\times 100$) | $\rho=0.5$ | $1.06 \pm 0.10$ | $0.85 \pm 0.08$ | $0.75 \pm 0.06$ | $0.75 \pm 0.06$ | 29.6% |
| PK - AUC ($\times 100$) | $\rho=1.0$ | $0.97 \pm 0.10$ | $0.87 \pm 0.10$ | $0.75 \pm 0.07$ | $0.75 \pm 0.07$ | 22.8% |
| PK - TAT ($\times 100$) | $\rho=0.0$ | $0.94 \pm 0.08$ | $0.66 \pm 0.06$ | $0.65 \pm 0.06$ | $0.65 \pm 0.06$ | 30.3% |
| PK - TAT ($\times 100$) | $\rho=0.5$ | $0.87 \pm 0.08$ | $0.90 \pm 0.08$ | $0.68 \pm 0.06$ | $0.67 \pm 0.06$ | 21.3% |
| PK - TAT ($\times 100$) | $\rho=1.0$ | $0.86 \pm 0.08$ | $1.21 \pm 0.09$ | $0.71 \pm 0.06$ | $0.70 \pm 0.06$ | 18.1% |
| ETTh1 - AUC | $\rho=0.0$ | $1.226 \pm 0.043$ | — | $0.112 \pm 0.010$ | — | 90.8% |
| ETTh1 - AUC | $\rho=1.0$ | $1.976 \pm 0.094$ | — | $0.638 \pm 0.094$ | — | 67.7% |
| ETTh1 - Soft Cmax | $\rho=0.0$ | $1.171 \pm 0.041$ | — | $0.239 \pm 0.014$ | — | 79.6% |
| ETTh1 - Soft Cmax | $\rho=1.0$ | $2.212 \pm 0.117$ | — | $0.874 \pm 0.149$ | — | 60.5% |

**Table 2: Population and input-specific smooth excess-above-threshold estimation on 2D Darcy flow** (RMSE $\pm$ SE $\times 10^4$, 50 runs; higher $\kappa$ increases threshold sharpness)

| Task | Smoothness $\kappa$ | Plug-in | DOPE (ours) | Gain vs. Plug-in |
|---|---|---|---|---|
| Darcy population functional | $\kappa=0.0$ | $0.59 \pm 0.06$ | $0.45 \pm 0.06$ | 23.5% |
| Darcy population functional | $\kappa=0.4$ | $0.41 \pm 0.05$ | $0.33 \pm 0.05$ | 19.3% |
| Darcy population functional | $\kappa=0.8$ | $0.30 \pm 0.04$ | $0.26 \pm 0.05$ | 14.2% |
| Darcy population functional | $\kappa=1.0$ | $0.26 \pm 0.04$ | $0.23 \pm 0.05$ | 11.7% |
| Darcy input-specific functional | $\kappa=0.0$ | $1.678 \pm 0.127$ | $1.535 \pm 0.112$ | 8.5% |
| Darcy input-specific functional | $\kappa=0.4$ | $1.126 \pm 0.096$ | $1.038 \pm 0.087$ | 7.8% |
| Darcy input-specific functional | $\kappa=1.0$ | $0.634 \pm 0.068$ | $0.591 \pm 0.064$ | 6.7% |

### Ablation Study
Additional diagnostics isolate the local bias order, architecture independence (DeepONet), confidence interval validity, sampling concentration stability, and PPI scaling.

| Analysis Dimension | Config | Key Metric | Note |
|---|---|---|---|
| Nuisance perturbation order (PK TAT) | Plug-in vs. DOPE | Log-log slope: Plug-in $1.16 \pm 0.03$; DOPE $2.03 \pm 0.25$ ($S_0$-only), $2.02 \pm 0.12$ (joint $S_0,\beta_0$) | Empirically confirms first-order bias for plug-in vs. second-order bias for DOPE |
| Backbone swap (PK, DeepONet, $\rho=0.5$) | Plug-in vs. DOPE | AUC: $1.77 \pm 0.15 \to 0.84 \pm 0.07$ (-52.6%); TAT: $7.05 \pm 0.18 \to 6.49 \pm 0.11$ (-7.9%) | Consistent gains across all 18 settings with DeepONet |
| 95% CLT CI coverage (PK AUC) | Plug-in vs. DOPE | Plug-in: 0.68–0.88; DOPE: 0.90–0.96 across all 9 $\rho$ regimes | Plug-in severely under-covers due to bias; DOPE stays near nominal 95% |
| Sampling concentration ($\rho: 0 \to 1$) | Riesz error vs. score variance | Riesz RMSE rises +109%–153%, yet score variance grows only +0.28%–3.57% and CI length +0.08%–1.47% | Neyman orthogonality shields final inference from Riesz estimation error |
| PPI with unlabeled inputs (PK AUC, $n_2: 0 \to 4096$) | Plug-in vs. DOPE | Plug-in RMSE $1.06 \to 0.77$ (-26.9%); DOPE RMSE $0.72 \to 0.30$ (-58.6%) | DOPE extracts substantially larger gains from abundant unlabeled trajectories |
| Input-specific prediction (PK, FNO) | Plug-in vs. DOPE | AUC reduced by 8.2%–10.0% (e.g., $\rho=0.375$: $2.41 \to 2.17$); TAT reduced by 5.4%–8.0% | Second-stage conditional debiasing improves all 18 functional–sampling configs |

### Key Findings
- **Outperforming oracle-weighted observation-only estimation**: Under strongly concentrated sampling ($\rho=1$) on PK, DOPE lowers RMSE by 14.4% (AUC) and 41.8% (TAT) relative to the observation-only baseline even though that baseline has access to oracle design weights $\xi_0$, showing that combining a learned operator surrogate with Riesz-weighted residuals beats either component alone.
- **Robustness to Riesz regularization**: On PK TAT ($\rho=0.5$), increasing $\lambda$ from $10^{-3}$ to $1$ more than doubles Riesz RMSE (0.452 to 0.938), whereas DOPE's final RMSE increases only mildly (0.00628 to 0.00785), and oracle-free inner CV reliably avoids over-regularization.
- **Equivalent direct-solver Monte Carlo budget**: On PK, DOPE using only sparse noisy measurements from 256 test trajectories matches the RMSE of 166–355 complete numerical solves and the equal-width CI coverage of 192–512 full solves.
- **Remaining gap under weaker backbones**: With DeepONet on TAT ($\rho=0.5$), DOPE (6.49) still trails oracle-$\beta_0$ DOPE (0.97) by a wide margin, illustrating that when the base operator fits sharp threshold regions poorly, second-order cross-error terms remain non-negligible.

## Highlights & Insights
- **Reframing neural operators as operator-valued nuisances**: Rather than chasing ever-lower trajectory $L^2$ error, the paper acknowledges that infinite-dimensional operator learning inevitably converges slowly and applies semiparametric Neyman orthogonalization to push operator errors to second order—a reusable paradigm for any surrogate-to-summary scientific pipeline.
- **Practical infinite-dimensional Riesz regression via JVP**: Reducing the abstract function-space variational Riesz objective to a single forward-mode autodiff JVP $\mathrm{JVP}(g_m, u_i; b_i)$ on the operator's output grid eliminates both manual Fréchet-derivative derivations and unstable density-ratio inversion.
- **Natural compatibility with Prediction-Powered Inference (PPI)**: In scientific computing where generating input parameters is cheap but acquiring physical measurements is costly, DOPE's score structure seamlessly leverages large pools of unlabeled inputs to reduce variance while exploiting not just *whether* labels are observed, but *where* they are observed.

## Limitations & Future Work
- **Consistency and overlap requirements**: As the authors note, DOPE does not require knowing the governing PDE, but its guarantees depend on consistent nuisance estimation (no severe structural misspecification of $\hat{S}$) and positive design overlap ($\xi_0$ bounded); under extreme sparsity or blind spots with near-zero sampling probability, Riesz weight variance can still inflate.
- **Smoothness requirement on functionals**: The theory assumes twice Fréchet-differentiable functionals around $S_0(A)$, so nonsmooth targets such as exact indicator-based TAT or hard maximum require smooth surrogates (sigmoid or log-sum-exp), introducing a smoothness-vs-bias trade-off.
- **Modest physical scale of current benchmarks**: Experiments are limited to a 1D pharmacokinetic ODE, a $17\times 17$ 2D steady Darcy-flow grid, and 24-step ETTh1 series; validating Riesz operator stability on high-resolution 3D turbulent PDEs (e.g., Navier–Stokes) and irregular unstructured meshes—as well as tightening the second-stage regression error in input-specific debiasing—remains open.

## Related Work & Insights
- **vs Naive Neural Operator Plug-in (FNO / DeepONet)**: Standard neural operators optimize full-field trajectory error and suffer first-order bias when plugged into nonlinear downstream functionals; DOPE wraps any existing backbone with a second identically structured Riesz operator at constant-factor cost to achieve second-order bias and valid CLT inference.
- **vs End-to-End Parameter-to-Observable Learning (Huang et al., 2025)**: Direct parameter-to-observable models predict scalar functionals straight from inputs but require ground-truth functional labels $g(S_0(A_i))$; DOPE addresses the complementary and more realistic regime where only sparse, noisy pointwise field measurements are available.
- **vs Automatic DML / RieszNet (Chernozhukov et al., 2021, 2022)**: Prior automatic Riesz regression targets finite-dimensional or function-valued nuisances on tabular/low-dimensional inputs; DOPE extends the variational Riesz framework to function-space-to-function-space operator nuisances evaluated via autodiff JVPs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First principled extension of semiparametric Neyman-orthogonal debiasing and automatic Riesz regression to operator-valued neural operator nuisances.
- Experimental Thoroughness: ⭐⭐⭐⭐ Thorough verification across 1D ODE, 2D PDE, real time series, perturbation slopes, CI coverage, DeepONet, and PPI, though PDE resolution ($17\times 17$) and physical complexity are still relatively modest.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, rigorous notation, and tight alignment between main-text intuition, complete proofs, and reproducible algorithms.
- Value: ⭐⭐⭐⭐⭐ Provides a broadly applicable, architecture-agnostic debiasing and uncertainty-quantification toolkit for scientific decision-making on top of neural operators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Adaptive Mamba Neural Operators](../../ICLR2026/physics/adaptive_mamba_neural_operators.md)
- [\[CVPR 2025\] Accurate Differential Operators for Hybrid Neural Fields](../../CVPR2025/physics/accurate_differential_operators_for_hybrid_neural_fields.md)
- [\[NeurIPS 2025\] Towards Universal Neural Operators through Multiphysics Pretraining](../../NeurIPS2025/physics/towards_universal_neural_operators_through_multiphysics_pretraining.md)
- [\[ICLR 2026\] Learning Data-Efficient and Generalizable Neural Operators via Fundamental Physics Knowledge](../../ICLR2026/physics/learning_data-efficient_and_generalizable_neural_operators_via_fundamental_physi.md)
- [\[ICLR 2026\] Locally Subspace-Informed Neural Operators for Efficient Multiscale PDE Solving](../../ICLR2026/physics/locally_subspace-informed_neural_operators_for_efficient_multiscale_pde_solving.md)

</div>

<!-- RELATED:END -->
